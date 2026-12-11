# Bounded, atomic merge of disk shards into a search snapshot

This document describes the optional, Linux-only shard-merge subsystem added to
nanoflann in [`include/nanoflann_shard_merge.hpp`](../include/nanoflann_shard_merge.hpp).
It is self-contained: the upstream [`nanoflann.hpp`](../include/nanoflann.hpp)
and every existing entry point are unchanged.

## Problem

A *disk shard* is a self-describing binary file containing a disjoint subset of
`(uint64 key, float[dim])` records.  Two shards must be merged into one
searchable *snapshot* that answers exact nearest-neighbor and radius queries
over the union, survives cancellation and write failures, and can be reloaded
from disk.

A naive implementation reads every shard into heap memory, concatenates the
points, builds a KD-tree and publishes the resulting generation in place.  Two
failure modes follow:

1. **Unbounded memory** — all coordinate arrays, both shard copies and the tree
   coexist in RAM, which fails a fixed 700k×8 memory budget.
2. **Non-atomic publication** — cancellation or an I/O failure leaves a
   truncated file/generation at the published path, so search and
   serialization break for every later reader.

## Design

### Bounded memory

* Shards and the snapshot are streamed through fixed-size buffers
  (default 256 KiB; the benchmark checker uses 1 MiB).  Records are parsed by a
  bounded `BufferedFdReader`; there is no whole-shard or whole-dataset heap
  copy.
* The snapshot stores a **columnar** data layout: a `dim*float` coordinate
  block (`N*dim*4` bytes) followed by a `uint64` key block (`N*8` bytes).
* The KD-tree is nanoflann's exact
  `KDTreeSingleIndexAdaptor<L2_Simple_Adaptor<float, RowPointSource>, RowPointSource, -1, uint32_t>`
  built over a read-only `mmap(2)` of **only the coordinate block**.  The
  coordinate bytes are never copied to the heap; nanoflann partitions the
  compact `uint32_t` access permutation (`vAcc_`, `N*4` bytes) and a compact
  16-byte `Node` array.  Keys are in a separate block that is not touched
  during construction.
* Tree topology is serialized directly to the output fd through a
  `std::streambuf` (`FdOutputStreambuf`), so no multi-MiB serialization
  buffer is allocated.

For the 700k×8 acceptance set the merge process peak RSS is ~28.8 MiB with
`leaf_max_size=32` (and ~31.1 MiB with the library-default `leaf_max_size=10`),
of which the file-backed coordinate mapping is 21.4 MiB; all merge heap
allocations (permutation + nodes + I/O buffers) are below ~10 MiB.

### Atomic lifecycle

Every merge follows the same publish protocol:

1. Validate both shard headers and sizes **before** creating anything.
2. Create a unique temp file `<target>.<random>.tmp-XXXXXX` **in the target
   directory** (same filesystem → atomic `rename(2)`), mode `0644`.
3. Stream the two passes (coordinates, then keys) with cooperative
   `CancellationToken` checks at chunk boundaries and an optional progress
   callback.
4. `mmap` the coordinate block, build the tree, check cancellation again,
   stream nanoflann's own `saveIndex()` blob, write the 64-byte footer and the
   128-byte header (at offset 0 via `pwrite`), then `fsync`.
5. Close the temp fd and atomically `rename()` it over the target path, then
   fsync the parent directory (best effort).
6. Reload the committed file through `SearchSnapshot::load()` — which
   re-parses the container, re-opens the embedded nanoflann tree with
   `loadIndex()` (including nanoflann's magic/version/type and node-array
   validation) and checks the point count — and return the immutable snapshot.

RAII guards remove the temp file on any exception/cancellation before the
rename.  A final cooperative cancellation check runs immediately before the
irreversible close/rename commit; once `rename(2)` succeeds the merge is
committed and the complete new snapshot is returned/published, so a token
cancelled in the tiny commit window can never produce a registry/on-disk
split brain.  After a successful rename the temp guard is disarmed, so a later
failure during reload cannot delete the published file.

`SnapshotRegistry` holds the current generation as a
`std::shared_ptr<SearchSnapshot>` behind a mutex.  `current()` returns a
pinned copy; search threads therefore keep using a complete old generation
while `mergeAndPublish()` builds the new one, and the pointer swap is the only
publication point.  A cancelled/failed merge never calls `publish()`.

Consequences for the acceptance lifecycle gate:

* **Cancel** (pre-set token, token cancelled from a progress callback after the
  first chunk, or from a watchdog thread): `MergeCancelled` is thrown, the
  temp file is unlinked, the target path keeps its previous complete bytes, and
  the registry still points at the old generation object.
* **Concurrent search**: queries are `const` on an immutable snapshot and safe
  to run in parallel; a pinned `shared_ptr` keeps the old mmap/tree alive even
  after the path is renamed over.
* **Save failure** (e.g. target directory made read-only so `mkstemp` fails,
  or an injected write/progress fault): the error propagates, the temp file is
  cleaned up, the old snapshot file and registry generation are untouched.

### Format

All header fields are explicit little-endian; bulk payloads are native
x86-64 `float32`/`uint64` (the fixed WSL Linux acceptance environment).

Shard file (`NFSHDR01`, 128-byte header):

```
[ 128 B ShardHeaderWire ][ count * (8 + 4*dim) B records ]
record = uint64 key (LE) | float[dim] coordinates (native)
```

Snapshot file (`NFSNAP01`, 128-byte header + 4096-byte page-aligned header
region):

```
[ 4096 B header region (128 B SnapshotHeaderWire at offset 0) ]
[ N*dim*4 B coordinate block (row-major float) ]
[ N*8 B key block (uint64) ]
[ nanoflann saveIndex() blob (its own NFLN header + vAcc_ + nodes_) ]
[ 64 B SnapshotFooterWire ("NFSFOOT1") ]
```

The embedded tree is a standard nanoflann serialization for
`float`/runtime-dim/`uint32_t` indices, so it is validated and understood by
the upstream loader; the snapshot container merely adds the data blocks that
upstream `saveIndex()` intentionally omits.

## API sketch

```cpp
#include <nanoflann_shard_merge.hpp>
using namespace nanoflann::shardmerge;

// Write two shards (see ShardWriter / writeShardFile()).
// ...

MergeOptions opt;                 // leaf_max_size=10, 256 KiB buffers, durable
opt.token = token;                // copy shares the cancellation flag
opt.progress = [](uint64 done, uint64 total) { ... };

std::shared_ptr<SearchSnapshot> snap =
    mergeShards("shard_a.bin", "shard_b.bin", "snapshot.bin", opt);

std::vector<Neighbor> nn;
snap->knn(query8.data(), /*k=*/10, nn);      // sorted by (distance_sq, key)

std::vector<Neighbor> within;
snap->radius(query8.data(), /*radius_sq=*/0.5f, within); // exclusive boundary

auto reloaded = SearchSnapshot::load("snapshot.bin");     // reload + validate
snap->saveTo("copy.bin");                                 // atomic file copy

SnapshotRegistry registry(oldSnapshot);
registry.mergeAndPublish(a, b, "snapshot.bin", opt);    // build + atomic swap
auto current = registry.current();                         // pin generation
```

`Neighbor` carries `key` (the user identifier), `index` (position in the
merged snapshot) and `distance_sq` (squared Euclidean distance, exactly as
nanoflann's L2 metric reports).  Radius distances/radii are squared distances
and the boundary is exclusive (`dist < radius`), matching upstream
`RadiusResultSet`.

## Verification

One command builds everything with the system g++ (no CMake required) and runs
all four gates:

```bash
bash scripts/verify_shard_merge.sh
# optional knobs: CXX=clang++ BUILD_DIR=/tmp/sm-build WORK_DIR=/tmp/sm-work
```

It produces:

* `build-shard-merge/shard_merge_tests` — 12 gtest cases
  (`tests/test_shard_merge.cpp`), including deterministic brute-force
  equivalence at 5.5k and 120k points, pre-cancelled/mid-stream/watchdog
  cancellation, 4 searcher threads concurrent with a merge, read-only
  directory save failure, injected failure and empty-shard rejection; the
  suite is also clean under `-fsanitize=address,undefined`;
* `build-shard-merge/nanoflann_compat_basic` — the untouched upstream
  `test_kdtree_basic` suite (18 tests); the full upstream CMake/CTest target
  (all test translation units) also passes with the new Linux-only source
  added;
* `build-shard-merge/saveload_example` — upstream `saveIndex/loadIndex` smoke;
* `build-shard-merge/shard_merge_bench gen|once|check` — the fixed
  700k×8 workload and the independent oracle;
* gate verdicts from `scripts/shard_merge_gate.py`.

The benchmark CLI can also be driven directly:

```bash
B=build-shard-merge/shard_merge_bench
$B gen  /tmp/bench700k 350000 8 200 20261211
for i in 1 2 3; do SHARD_MERGE_LEAF=32 $B once /tmp/bench700k run$i 10; done
$B check /tmp/bench700k 64 10     # brute-force keys/distances/order/radius + reload
```

### Measured results on the acceptance machine

Environment: WSL2 Ubuntu 24.04.5 (kernel `6.18.58.1-microsoft-standard-WSL2`),
g++ 13.3.0, `-O2 -std=c++17`, 16 CPUs.  Workload: two shards of 350,000
8-dimensional `float32` points each (12 tight deterministic clusters,
±0.015 jitter around centers in [-2,2]; keys `1,000,000+i`), 200 queries from
the same distribution, k=10, seed `20261211`.

| profile | median merge+query (3 runs) | worst peak RSS (`ru_maxrss`) | gate |
| --- | --- | --- | --- |
| `leaf_max_size=32` (bounded profile) | **170.6 ms** (runs 170.6 / 192.3 / 160.0) | **29,540 KiB = 28.85 MiB** | ≤ 1200 ms, ≤ 32 MiB |
| `leaf_max_size=10` (library default) | **191.4 ms** (196.4 / 185.3 / 191.4) | **31,840 KiB = 31.09 MiB** | ≤ 1200 ms, ≤ 32 MiB |

The bench's self-reported peak RSS equals `/usr/bin/time -v`'s "Maximum
resident set size".  The `check` oracle (64 queries) reports
`CHECK_OK ... max_float_dist_rel_err=0.000000e+00 save_reload=OK`: ordered
keys and float distances are bit-identical to an independent brute-force
implementation, all 7,324 radius hits across the 64 queries match the
exclusive-boundary oracle (including a double-precision cross-check), and
`saveTo()` + fresh `load()` reproduces every answer.

The same numbers are regenerated by `scripts/verify_shard_merge.sh`; its full
log is saved alongside the task artifacts as
`artifacts/acceptance-verification.log`.

## CMake integration

The new test is part of the existing `nanoflann_unit_tests` target
(`tests/CMakeLists.txt`, C++17 feature required) and the benchmark is defined
via `DefineExample(shard_merge_bench)` in `examples/CMakeLists.txt`.  The new
header is installed with the library headers.  The standalone script above is
the fastest way to reproduce the gates on a bare WSL toolchain without CMake.

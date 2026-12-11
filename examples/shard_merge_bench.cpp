/***********************************************************************
 * shard_merge_bench.cpp
 *
 * Acceptance / benchmark driver for nanoflann_shard_merge.hpp.
 *
 * Subcommands:
 *   gen   <dir> [n_per_shard=350000] [dim=8] [queries=200] [seed=20261211]
 *         Create two high-density deterministic shards (total 700k points
 *         for the defaults) plus a query file and manifest.
 *
 *   once  <dir> [tag] [k=10]
 *         Run ONE bounded atomic merge of the two shards into
 *         <dir>/snap.bin, then answer the manifest query set with kNN.
 *         Emits one line  `SHARD_BENCH_JSON {...}` on stdout with merge /
 *         query / total milliseconds and the process peak RSS in KiB.
 *
 *   check <dir> [check_queries=64] [k=10]
 *         Independent brute-force oracle (separate code path, no
 *         nanoflann search) comparing neighbor keys, float/double
 *         distances, ordering and radius results against the reloaded
 *         snapshot; also exercises saveTo() + reload.  Exits 0 iff all
 *         gates of correctness hold.
 *
 * The shell wrapper scripts/verify_shard_merge.sh runs `gen`, three `once`
 * rounds (median timing + RSS gate) and `check`, plus the gtest lifecycle
 * suite and the upstream nanoflann tests.
 ***********************************************************************/

#include <nanoflann_shard_merge.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace nanoflann::shardmerge;

namespace
{

struct Manifest
{
    uint32_t dim = 8;
    uint64_t n_per_shard = 350000;
    uint64_t n_total = 700000;
    uint32_t queries = 200;
    uint32_t k = 10;
    uint64_t seed = 20261211;
    uint64_t key_base = 1'000'000;
};

std::string joinPath(const std::string& dir, const std::string& name)
{
    if (dir.empty() || dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

/// mkdir -p: create `dir` and every missing parent.
void mkdirP(const std::string& dir)
{
    if (dir.empty()) return;
    std::string prefix;
    for (size_t i = 0; i < dir.size(); ++i)
    {
        prefix.push_back(dir[i]);
        if (dir[i] != '/') continue;
        if (prefix.size() == 1) continue;  // root "/"
        // A trailing slash is accepted by mkdir(2); the prefix is a directory.
        if (::mkdir(prefix.c_str(), 0755) != 0 && errno != EEXIST)
            throw ShardMergeError("cannot create directory " + prefix + ": " + std::strerror(errno));
    }
    if (dir.back() != '/')
    {
        if (::mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST)
            throw ShardMergeError("cannot create directory " + dir + ": " + std::strerror(errno));
    }
}

// Deterministic splitmix64 generator (no reliance on std::random_device).
class SplitMix64
{
  public:
    explicit SplitMix64(uint64_t seed) : state_(seed) {}
    uint64_t nextU64()
    {
        uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float nextFloat01() { return static_cast<float>(nextU64() >> 11) / static_cast<float>(1ULL << 53); }

  private:
    uint64_t state_;
};

void writeManifest(const std::string& dir, const Manifest& m)
{
    std::ofstream out(joinPath(dir, "manifest.txt"), std::ios::trunc);
    out << "dim=" << m.dim << "\n"
        << "n_per_shard=" << m.n_per_shard << "\n"
        << "n_total=" << m.n_total << "\n"
        << "queries=" << m.queries << "\n"
        << "k=" << m.k << "\n"
        << "seed=" << m.seed << "\n"
        << "key_base=" << m.key_base << "\n";
}

Manifest readManifest(const std::string& dir)
{
    Manifest m;
    std::ifstream in(joinPath(dir, "manifest.txt"));
    if (!in) throw ShardMergeError("cannot read manifest.txt in " + dir);
    std::string line;
    while (std::getline(in, line))
    {
        const auto eq = line.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = line.substr(0, eq);
        const std::string val = line.substr(eq + 1);
        if (key == "dim") m.dim = static_cast<uint32_t>(std::stoul(val));
        else if (key == "n_per_shard") m.n_per_shard = std::stoull(val);
        else if (key == "n_total") m.n_total = std::stoull(val);
        else if (key == "queries") m.queries = static_cast<uint32_t>(std::stoul(val));
        else if (key == "k") m.k = static_cast<uint32_t>(std::stoul(val));
        else if (key == "seed") m.seed = std::stoull(val);
        else if (key == "key_base") m.key_base = std::stoull(val);
    }
    m.n_total = 2 * m.n_per_shard;
    return m;
}

/// High-density clustered 8-D generator: `clusters` tight blobs whose
/// centers are deterministic functions of the seed.
void generatePoints(uint64_t seed, uint64_t count, uint32_t dim, uint64_t keyBase,
                     const std::string& shardPath)
{
    constexpr uint32_t kClusters = 12;
    SplitMix64 centerRng(seed ^ 0x5eed'1234ULL);
    std::vector<float> centers(static_cast<size_t>(kClusters) * dim);
    for (auto& c : centers) c = centerRng.nextFloat01() * 4.0f - 2.0f;  // [-2, 2]

    ShardWriter writer(shardPath, dim, count);
    std::vector<float> row(dim);
    SplitMix64 rng(seed ^ 0xabcdef'01234567ULL);
    for (uint64_t i = 0; i < count; ++i)
    {
        const uint32_t cluster = static_cast<uint32_t>(rng.nextU64() % kClusters);
        for (uint32_t d = 0; d < dim; ++d)
        {
            // Tight jitter (+-0.015): very high local density.
            row[d] = centers[static_cast<size_t>(cluster) * dim + d] +
                     (rng.nextFloat01() - 0.5f) * 0.03f;
        }
        writer.append(keyBase + i, row.data());
    }
    writer.close();
}

std::vector<float> generateQueries(uint64_t seed, uint32_t qCount, uint32_t dim)
{
    constexpr uint32_t kClusters = 12;
    SplitMix64 centerRng(seed ^ 0x5eed'1234ULL);
    std::vector<float> centers(static_cast<size_t>(kClusters) * dim);
    for (auto& c : centers) c = centerRng.nextFloat01() * 4.0f - 2.0f;

    std::vector<float> queries(static_cast<size_t>(qCount) * dim);
    SplitMix64 rng(seed ^ 0x9999'aaaa'bbbb'ccccULL);
    for (uint32_t q = 0; q < qCount; ++q)
    {
        const uint32_t cluster = static_cast<uint32_t>(rng.nextU64() % kClusters);
        for (uint32_t d = 0; d < dim; ++d)
            queries[static_cast<size_t>(q) * dim + d] =
                centers[static_cast<size_t>(cluster) * dim + d] +
                (rng.nextFloat01() - 0.5f) * 0.03f;
    }
    return queries;
}

int cmdGen(const std::string& dir, int argc, char** argv)
{
    Manifest m;
    if (argc > 0) m.n_per_shard = std::stoull(argv[0]);
    if (argc > 1) m.dim = static_cast<uint32_t>(std::stoul(argv[1]));
    if (argc > 2) m.queries = static_cast<uint32_t>(std::stoul(argv[2]));
    if (argc > 3) m.seed = std::stoull(argv[3]);
    m.n_total = 2 * m.n_per_shard;

    mkdirP(dir);

    std::cerr << "[gen] dir=" << dir << " n_per_shard=" << m.n_per_shard
              << " dim=" << m.dim << " queries=" << m.queries << " seed=" << m.seed << "\n";

    generatePoints(m.seed, m.n_per_shard, m.dim, m.key_base, joinPath(dir, "shard_a.bin"));
    generatePoints(m.seed + 1, m.n_per_shard, m.dim, m.key_base + m.n_per_shard,
                   joinPath(dir, "shard_b.bin"));

    const auto queries = generateQueries(m.seed, m.queries, m.dim);
    {
        std::ofstream qout(joinPath(dir, "queries.bin"), std::ios::binary | std::ios::trunc);
        qout.write(reinterpret_cast<const char*>(queries.data()),
                   static_cast<std::streamsize>(queries.size() * sizeof(float)));
    }
    writeManifest(dir, m);

    std::cout << "GEN_OK dir=" << dir << " total_points=" << m.n_total << " dim=" << m.dim
              << " queries=" << m.queries << "\n";
    return 0;
}

using Clock = std::chrono::steady_clock;

double msSince(Clock::time_point t0, Clock::time_point t1)
{
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int cmdOnce(const std::string& dir, const std::string& tag, uint32_t k)
{
    const Manifest m = readManifest(dir);
    const std::string snapPath = joinPath(dir, "snap.bin");
    const std::string pathA = joinPath(dir, "shard_a.bin");
    const std::string pathB = joinPath(dir, "shard_b.bin");

    std::vector<float> queries(static_cast<size_t>(m.queries) * m.dim);
    {
        std::ifstream qin(joinPath(dir, "queries.bin"), std::ios::binary);
        if (!qin) throw ShardMergeError("cannot read queries.bin");
        qin.read(reinterpret_cast<char*>(queries.data()),
                 static_cast<std::streamsize>(queries.size() * sizeof(float)));
    }

    MergeOptions opt;
    opt.leaf_max_size = 10;
    if (const char* leafEnv = std::getenv("SHARD_MERGE_LEAF"))
        opt.leaf_max_size = static_cast<size_t>(std::stoul(leafEnv));
    opt.durable = true;
    opt.io_buffer_bytes = 1u << 18;

    const auto t0 = Clock::now();
    auto snap = mergeShards(pathA, pathB, snapPath, opt);
    const auto tMerge = Clock::now();

    // Run the query set; accumulate a checksum so results cannot be elided.
    uint64_t checksum = 0;
    double distSum = 0.0;
    std::vector<Neighbor> nn;
    for (uint32_t q = 0; q < m.queries; ++q)
    {
        const float* qp = queries.data() + static_cast<size_t>(q) * m.dim;
        const size_t got = snap->knn(qp, k, nn);
        if (got != k) throw ShardMergeError("knn returned fewer than k neighbors");
        for (const Neighbor& n : nn)
        {
            checksum ^= n.key + 0x9e3779b97f4a7c15ULL + (checksum << 1) + (checksum >> 7);
            distSum += static_cast<double>(n.distance_sq);
        }
    }
    const auto tEnd = Clock::now();

    const double mergeMs = msSince(t0, tMerge);
    const double queryMs = msSince(tMerge, tEnd);
    const double totalMs = msSince(t0, tEnd);
    const uint64_t rssKb = detail::peakRssKbSelf();

    struct stat st;
    uint64_t snapBytes = 0;
    if (::stat(snapPath.c_str(), &st) == 0) snapBytes = static_cast<uint64_t>(st.st_size);

    std::ostringstream js;
    js << std::fixed << std::setprecision(3)
       << "SHARD_BENCH_JSON {\"tag\":\"" << tag << "\",\"n\":" << m.n_total
       << ",\"dim\":" << m.dim << ",\"queries\":" << m.queries << ",\"k\":" << k
       << ",\"leaf\":" << opt.leaf_max_size
       << ",\"merge_ms\":" << mergeMs << ",\"query_ms\":" << queryMs
       << ",\"total_ms\":" << totalMs << ",\"peak_rss_kb\":" << rssKb
       << ",\"snap_bytes\":" << snapBytes << ",\"checksum\":" << checksum
       << ",\"dist_sum\":" << std::setprecision(6) << distSum << "}\n";
    std::cout << js.str();
    std::cerr << "[once:" << tag << "] leaf=" << opt.leaf_max_size << " merge=" << mergeMs
              << "ms query=" << queryMs << "ms total=" << totalMs << "ms peak_rss="
              << (static_cast<double>(rssKb) / 1024.0) << "MiB\n";
    return 0;
}

struct OraclePair
{
    float dist;
    uint64_t key;
};

/// Load all records of both shards into a single row-major array in merged
/// global order (A then B), returning keys and float coordinates.
void loadMergedShards(const std::string& dir, const Manifest& m,
                       std::vector<uint64_t>& keys, std::vector<float>& coords)
{
    keys.resize(static_cast<size_t>(m.n_total));
    coords.resize(static_cast<size_t>(m.n_total) * m.dim);
    const char* names[2] = {"shard_a.bin", "shard_b.bin"};
    uint64_t offset = 0;
    for (int sh = 0; sh < 2; ++sh)
    {
        const std::string path = joinPath(dir, names[sh]);
        const ShardInfo info = readShardInfo(path);
        if (info.dim != m.dim || info.count != m.n_per_shard)
            throw ShardMergeError("unexpected shard geometry during check");
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw ShardMergeError("check: open shard");
        uint8_t shardHeader[kWireHeaderSize];
        detail::readAll(fd, shardHeader, sizeof(shardHeader), "check read shard header");
        std::vector<uint8_t> rec(info.record_stride);
        BufferedFdReader reader(fd, 1u << 20);
        for (uint64_t i = 0; i < info.count; ++i)
        {
            reader.readExact(rec.data(), rec.size(), "check read record");
            keys[static_cast<size_t>(offset + i)] = getLE64(rec.data());
            std::memcpy(coords.data() + static_cast<size_t>(offset + i) * m.dim,
                        rec.data() + 8, static_cast<size_t>(m.dim) * sizeof(float));
        }
        ::close(fd);
        offset += info.count;
    }
}

float bruteDistanceFloat(const float* q, const float* row, uint32_t dim)
{
    // Same accumulation order/type as nanoflann's L2_Simple_Adaptor so the
    // comparison is meaningful bit-for-bit under the default (non-fast-math)
    // build.  This is an independent implementation.
    float acc = 0.0f;
    for (uint32_t d = 0; d < dim; ++d)
    {
        const float diff = q[d] - row[d];
        acc += diff * diff;
    }
    return acc;
}

double bruteDistanceDouble(const float* q, const float* row, uint32_t dim)
{
    double acc = 0.0;
    for (uint32_t d = 0; d < dim; ++d)
    {
        const double diff = static_cast<double>(q[d]) - static_cast<double>(row[d]);
        acc += diff * diff;
    }
    return acc;
}

int cmdCheck(const std::string& dir, uint32_t checkQueries, uint32_t k)
{
    const Manifest m = readManifest(dir);
    checkQueries = std::min(checkQueries, m.queries);
    k = std::min(k, m.k);

    std::cerr << "[check] loading merged snapshot from " << joinPath(dir, "snap.bin") << "\n";
    auto snap = SearchSnapshot::load(joinPath(dir, "snap.bin"));
    if (snap->count() != m.n_total || snap->dim() != m.dim)
        throw ShardMergeError("loaded snapshot geometry differs from manifest");

    std::vector<uint64_t> keys;
    std::vector<float> coords;
    loadMergedShards(dir, m, keys, coords);

    std::vector<float> queries(static_cast<size_t>(m.queries) * m.dim);
    {
        std::ifstream qin(joinPath(dir, "queries.bin"), std::ios::binary);
        if (!qin) throw ShardMergeError("cannot read queries.bin");
        qin.read(reinterpret_cast<char*>(queries.data()),
                 static_cast<std::streamsize>(queries.size() * sizeof(float)));
    }

    double maxRelDistErr = 0.0;
    uint64_t totalRadiusHits = 0;
    uint32_t doubleKeyMismatches = 0;

    std::vector<OraclePair> pairs(static_cast<size_t>(m.n_total));
    std::vector<Neighbor> snapNN, snapRad;

    for (uint32_t q = 0; q < checkQueries; ++q)
    {
        const float* qp = queries.data() + static_cast<size_t>(q) * m.dim;

        // Independent brute force over every point.
        for (uint64_t i = 0; i < m.n_total; ++i)
        {
            const float* row = coords.data() + static_cast<size_t>(i) * m.dim;
            pairs[i] = {bruteDistanceFloat(qp, row, m.dim), keys[i]};
        }

        // Top-K via partial_sort (O(N log K)); first K become sorted.
        const size_t kk = std::min<size_t>(k, static_cast<size_t>(m.n_total));
        std::partial_sort(pairs.begin(), pairs.begin() + kk, pairs.end(),
                          [](const OraclePair& a, const OraclePair& b) {
                              if (a.dist != b.dist) return a.dist < b.dist;
                              return a.key < b.key;
                          });
        std::sort(pairs.begin(), pairs.begin() + kk, [](const OraclePair& a, const OraclePair& b) {
            if (a.dist != b.dist) return a.dist < b.dist;
            return a.key < b.key;
        });

        const size_t got = snap->knn(qp, k, snapNN);
        if (got != kk)
        {
            std::cerr << "CHECK_FAIL q=" << q << " knn count " << got << " != " << kk << "\n";
            return 2;
        }
        for (size_t i = 0; i < kk; ++i)
        {
            if (snapNN[i].key != pairs[i].key)
            {
                std::cerr << "CHECK_FAIL q=" << q << " rank=" << i
                          << " snapshot key=" << snapNN[i].key << " dist=" << snapNN[i].distance_sq
                          << " oracle key=" << pairs[i].key << " dist=" << pairs[i].dist << "\n";
                return 2;
            }
            const double denom = std::max(1e-12, static_cast<double>(pairs[i].dist));
            maxRelDistErr = std::max(
                maxRelDistErr,
                std::abs(static_cast<double>(snapNN[i].distance_sq) -
                         static_cast<double>(pairs[i].dist)) / denom);
        }

        // High-precision double oracle for the first 8 queries: key sets
        // must agree even if float/double rounding shifts sub-ULP distances.
        if (q < 8)
        {
            std::vector<std::pair<double, uint64_t>> dp(static_cast<size_t>(m.n_total));
            for (uint64_t i = 0; i < m.n_total; ++i)
            {
                const float* row = coords.data() + static_cast<size_t>(i) * m.dim;
                dp[i] = {bruteDistanceDouble(qp, row, m.dim), keys[i]};
            }
            std::partial_sort(dp.begin(), dp.begin() + kk, dp.end(),
                             [](const auto& a, const auto& b) {
                                 if (a.first != b.first) return a.first < b.first;
                                 return a.second < b.second;
                             });
            for (size_t i = 0; i < kk; ++i)
                if (snapNN[i].key != dp[i].second) ++doubleKeyMismatches;
        }

        // Radius check with an exclusive boundary (nanoflann semantics).
        const float radius = pairs[kk - 1].dist * 2.0f;
        std::vector<OraclePair> within;
        for (const auto& p : pairs)
            if (p.dist < radius) within.push_back(p);
        std::sort(within.begin(), within.end(), [](const OraclePair& a, const OraclePair& b) {
            if (a.dist != b.dist) return a.dist < b.dist;
            return a.key < b.key;
        });
        const size_t radGot = snap->radius(qp, radius, snapRad);
        totalRadiusHits += static_cast<uint64_t>(radGot);
        if (radGot != within.size())
        {
            std::cerr << "CHECK_FAIL q=" << q << " radius count " << radGot
                      << " != oracle " << within.size() << " radius=" << radius << "\n";
            return 2;
        }
        for (size_t i = 0; i < within.size(); ++i)
        {
            if (snapRad[i].key != within[i].key)
            {
                std::cerr << "CHECK_FAIL q=" << q << " radius rank=" << i
                          << " snap key=" << snapRad[i].key << " oracle key=" << within[i].key
                          << "\n";
                return 2;
            }
        }
    }

    // Standalone save() entry + fresh reload must reproduce every checked
    // answer (gate: 重载结果一致 / serialization entry).
    const std::string copyPath = joinPath(dir, "snap-copy.bin");
    snap->saveTo(copyPath);
    auto snap2 = SearchSnapshot::load(copyPath);
    for (uint32_t q = 0; q < checkQueries; ++q)
    {
        const float* qp = queries.data() + static_cast<size_t>(q) * m.dim;
        std::vector<Neighbor> a, b;
        snap->knn(qp, k, a);
        snap2->knn(qp, k, b);
        if (a.size() != b.size())
        {
            std::cerr << "CHECK_FAIL save/reload count mismatch q=" << q << "\n";
            return 2;
        }
        for (size_t i = 0; i < a.size(); ++i)
            if (a[i].key != b[i].key || a[i].distance_sq != b[i].distance_sq)
            {
                std::cerr << "CHECK_FAIL save/reload mismatch q=" << q << " rank=" << i << "\n";
                return 2;
            }
    }

    if (doubleKeyMismatches != 0)
    {
        std::cerr << "CHECK_FAIL double-precision oracle key mismatches=" << doubleKeyMismatches
                  << "\n";
        return 2;
    }

    std::cout << "CHECK_OK checked_queries=" << checkQueries << " k=" << k
              << " radius_results=" << totalRadiusHits
              << " max_float_dist_rel_err=" << std::scientific << maxRelDistErr << std::fixed
              << " save_reload=OK\n";
    return 0;
}

void printUsage()
{
    std::cerr << "Usage:\n"
              << "  shard_merge_bench gen   <dir> [n_per_shard] [dim] [queries] [seed]\n"
              << "  shard_merge_bench once  <dir> [tag] [k]\n"
              << "  shard_merge_bench check <dir> [check_queries] [k]\n";
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        printUsage();
        return 64;
    }
    const std::string cmd = argv[1];
    try
    {
        if (cmd == "gen")
        {
            if (argc < 3)
            {
                printUsage();
                return 64;
            }
            return cmdGen(argv[2], argc - 3, argv + 3);
        }
        if (cmd == "once")
        {
            if (argc < 3)
            {
                printUsage();
                return 64;
            }
            const std::string tag = argc > 3 ? argv[3] : "run";
            const uint32_t k = argc > 4 ? static_cast<uint32_t>(std::stoul(argv[4])) : 10;
            return cmdOnce(argv[2], tag, k);
        }
        if (cmd == "check")
        {
            if (argc < 3)
            {
                printUsage();
                return 64;
            }
            const uint32_t cq = argc > 3 ? static_cast<uint32_t>(std::stoul(argv[3])) : 64;
            const uint32_t k = argc > 4 ? static_cast<uint32_t>(std::stoul(argv[4])) : 10;
            return cmdCheck(argv[2], cq, k);
        }
        printUsage();
        return 64;
    }
    catch (const MergeCancelled& e)
    {
        std::cerr << "BENCH_CANCELLED: " << e.what() << "\n";
        return 3;
    }
    catch (const std::exception& e)
    {
        std::cerr << "BENCH_ERROR: " << e.what() << "\n";
        return 1;
    }
}

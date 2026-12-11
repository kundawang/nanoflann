#!/usr/bin/env bash
#
# verify_shard_merge.sh -- one-command acceptance for the bounded, atomic
# two-shard merge delivered in include/nanoflann_shard_merge.hpp.
#
# It builds (direct g++/clang++, no cmake required) and runs:
#   1. tests/test_shard_merge.cpp ....... 11 lifecycle/correctness tests
#                                         (cancel, concurrency, save failure,
#                                          brute-force equivalence, reload)
#   2. the upstream nanoflann basic suite .. compatibility of existing build /
#                                         search / radius / serialization API
#   3. examples/saveload_example ......... upstream saveIndex/loadIndex smoke
#   4. examples/shard_merge_bench gen ... fixed 700k x 8 high-density set
#   5. three `once` rounds per leaf profile, with median-time and peak-RSS
#      gates enforced by scripts/shard_merge_gate.py:
#         * leaf=32 bounded profile (headline memory margin)
#         * leaf=10 library default (nanoflann's conventional leaf size)
#      thresholds: median merge+query <= 1200 ms; max peak RSS <= 32 MiB
#   6. `shard_merge_bench check` ........ independent brute-force oracle for
#                                         keys/distances/order/radius plus
#                                         saveTo()+reload verification
#
# Override knobs: CXX, BUILD_DIR, WORK_DIR, KEEP_WORK=1.
#
# Exit code is 0 only when every acceptance stage passes.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
CXX="${CXX:-g++}"
PY="${PYTHON:-python3}"
BUILD="${BUILD_DIR:-$REPO/build-shard-merge}"
WORK="${WORK_DIR:-$BUILD/work/bench700k}"
GTEST_ROOT="$REPO/tests/gtest-1.8.0"
COMMON_CXX="-std=c++17 -O2 -Wall -Wextra"
INC="-I$REPO/include -I$GTEST_ROOT/include"
THREADS="-pthread"

FAILURES=0
STAGE=0

log() { printf '\n===== %s =====\n' "$*"; }
ok()   { printf '  [PASS] %s\n' "$*"; }
bad()  { printf '  [FAIL] %s\n' "$*"; FAILURES=$((FAILURES + 1)); }

run_stage() {
    # run_stage <name> <command...> : prints output; records failure.
    local name="$1"; shift
    STAGE=$((STAGE + 1))
    log "Stage $STAGE: $name"
    if "$@"; then
        ok "$name"
    else
        bad "$name (command exited $?)"
    fi
}

mkdir -p "$BUILD"

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
log "Building acceptance binaries with $CXX (build dir: $BUILD)"

if ! "$CXX" $COMMON_CXX -I"$GTEST_ROOT" -I"$GTEST_ROOT/include" \
        -c "$GTEST_ROOT/src/gtest-all.cc" -o "$BUILD/gtest-all.o" $THREADS \
        >"$BUILD/gtest-build.log" 2>&1; then
    cat "$BUILD/gtest-build.log"
    bad "vendored gtest build"
fi

build_ok=1
"$CXX" $COMMON_CXX $INC \
    "$REPO/examples/shard_merge_bench.cpp" -o "$BUILD/shard_merge_bench" $THREADS \
    >"$BUILD/bench-build.log" 2>&1 || { cat "$BUILD/bench-build.log"; build_ok=0; bad "shard_merge_bench build"; }

"$CXX" $COMMON_CXX $INC \
    "$REPO/tests/test_shard_merge.cpp" "$REPO/tests/test_main.cpp" "$BUILD/gtest-all.o" \
    -o "$BUILD/shard_merge_tests" $THREADS \
    >"$BUILD/merge-tests-build.log" 2>&1 || { cat "$BUILD/merge-tests-build.log"; build_ok=0; bad "shard_merge_tests build"; }

"$CXX" $COMMON_CXX $INC -I"$REPO/tests" \
    "$REPO/tests/test_kdtree_basic.cpp" "$REPO/tests/test_main.cpp" "$BUILD/gtest-all.o" \
    -o "$BUILD/nanoflann_compat_basic" $THREADS \
    >"$BUILD/compat-build.log" 2>&1 || { cat "$BUILD/compat-build.log"; build_ok=0; bad "upstream compat tests build"; }

"$CXX" $COMMON_CXX -I"$REPO/include" \
    "$REPO/examples/saveload_example.cpp" -o "$BUILD/saveload_example" $THREADS \
    >"$BUILD/saveload-build.log" 2>&1 || { cat "$BUILD/saveload-build.log"; build_ok=0; bad "saveload_example build"; }

if [ "$build_ok" -eq 1 ]; then ok "all binaries built"; fi

if [ "$FAILURES" -ne 0 ]; then
    printf '\nVERIFY_ABORT: build failures (%d)\n' "$FAILURES"
    exit 1
fi

# ---------------------------------------------------------------------------
# Gate 3 + Gate 1 (lifecycle and correctness unit tests)
# ---------------------------------------------------------------------------
run_stage "shard merge lifecycle/correctness gtest suite" \
    "$BUILD/shard_merge_tests" --gtest_color=no

# ---------------------------------------------------------------------------
# Gate 4: upstream compatibility
# ---------------------------------------------------------------------------
run_stage "upstream nanoflann kdtree basic suite (18 tests)" \
    "$BUILD/nanoflann_compat_basic" --gtest_color=no

mkdir -p "$BUILD/sl-run"
( cd "$BUILD/sl-run" && "$BUILD/saveload_example" ) \
    >"$BUILD/saveload-run.log" 2>&1 && ok "upstream saveload_example ran" \
    || { cat "$BUILD/saveload-run.log"; bad "saveload_example run"; }

# ---------------------------------------------------------------------------
# Gate 2: fixed 700k x 8 benchmark
# ---------------------------------------------------------------------------
mkdir -p "$WORK"
run_stage "generate fixed 700k x 8 high-density shards" \
    "$BUILD/shard_merge_bench" gen "$WORK" 350000 8 200 20261211

for profile in leaf32 leaf10; do
    jsonl="$BUILD/gate_${profile}.jsonl"
    errlog="$BUILD/gate_${profile}.stderr"
    : >"$jsonl"
    : >"$errlog"
    for i in 1 2 3; do
        log "Benchmark round $profile #$i (merge 700k x 8 + 200 kNN queries)"
        if [ "$profile" = "leaf32" ]; then
            SHARD_MERGE_LEAF=32 "$BUILD/shard_merge_bench" once "$WORK" "${profile}-${i}" 10 \
                >>"$jsonl" 2>>"$errlog"
        else
            "$BUILD/shard_merge_bench" once "$WORK" "${profile}-${i}" 10 \
                >>"$jsonl" 2>>"$errlog"
        fi
        rc=$?
        cat "$errlog" | tail -1 || true
        if [ "$rc" -ne 0 ]; then
            cat "$errlog"
            bad "benchmark round $profile #$i exited $rc"
        fi
    done
    if [ -s "$jsonl" ]; then
        if "$PY" "$SCRIPT_DIR/shard_merge_gate.py" "$profile" "$jsonl" \
                --max-total-ms 1200 --max-rss-kb 32768; then
            ok "quantitative gate ($profile): median <= 1200 ms and peak RSS <= 32 MiB"
        else
            bad "quantitative gate ($profile)"
        fi
    else
        bad "no JSON metrics collected for $profile"
    fi
done

# ---------------------------------------------------------------------------
# Gate 1 at full scale: independent brute force + radius + save/reload
# ---------------------------------------------------------------------------
run_stage "700k brute-force equivalence / radius / reload check" \
    "$BUILD/shard_merge_bench" check "$WORK" 64 10

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
log "Acceptance summary"
echo "  repo:        $REPO"
echo "  build dir:   $BUILD"
echo "  work dir:    $WORK"
echo "  python:      $($PY --version 2>&1)"
echo "  compiler:    $($CXX --version 2>/dev/null | head -1)"
if [ "$FAILURES" -eq 0 ]; then
    echo
    echo "=================================================================="
    echo " ALL FOUR ACCEPTANCE GATES PASSED"
    echo "  1. correctness vs independent brute force (keys/dist/order/reload)"
    echo "  2. 700k x 8 merge+query median <= 1.2 s; extra peak RSS <= 32 MiB"
    echo "  3. cancel / concurrent search / save failure -> old or new only"
    echo "  4. existing nanoflann build/search/radius/serialization compatible"
    echo "=================================================================="
    exit 0
fi
echo
echo "VERIFY_FAILED: $FAILURES stage(s) failed. Logs in $BUILD/*.log"
exit 1

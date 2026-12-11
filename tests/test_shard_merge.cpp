/***********************************************************************
 * test_shard_merge.cpp
 *
 * Acceptance tests for nanoflann_shard_merge.hpp covering the four gates:
 *   1. correctness vs an independent brute-force oracle (keys, distances,
 *      ordering, radius, reload/save round-trips);
 *   2. (performance/memory gate is exercised by examples/shard_merge_bench.cpp
 *      and scripts/verify_shard_merge.sh, not by gtest);
 *   3. state lifecycle: cancellation (pre-set, mid-stream callback, watchdog
 *      thread), concurrent searches during merge, read-only-directory save
 *      failure and injected write failure -- observers only ever see the
 *      complete old or complete new generation;
 *   4. compatibility: the upstream nanoflann build/search/save/load API keeps
 *      working in the same translation unit.
 ***********************************************************************/

#include <gtest/gtest.h>

#include <nanoflann_shard_merge.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dirent.h>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace nanoflann::shardmerge;

namespace
{

// Scratch root under /tmp (always writable on Linux); the per-test leaf adds
// the pid so parallel test invocations never collide.
const std::string kWorkRoot = "/tmp/uid8-shardmerge-gtest";

std::string path(const std::string& dir, const std::string& name)
{
    return dir + "/" + name;
}

void ensureDir(const std::string& d)
{
    ::mkdir(d.c_str(), 0755);  // EEXIST is fine
}

void removeAll(const std::string& d)
{
    // Best-effort recursive cleanup of the test workspace.
    std::string cmd = "rm -rf -- '" + d + "'";
    const int rc = std::system(cmd.c_str());
    (void)rc;
}

struct RefPoint
{
    uint64_t key;
    std::vector<float> x;
};

/// Deterministic PRNG data: uniform in a compact cube (high density).
std::vector<RefPoint> makePoints(uint64_t seed, size_t n, uint32_t dim, uint64_t keyBase,
                                 uint64_t keyStep)
{
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    std::vector<RefPoint> pts;
    pts.reserve(n);
    for (size_t i = 0; i < n; ++i)
    {
        RefPoint p;
        p.key = keyBase + static_cast<uint64_t>(i) * keyStep;
        p.x.resize(dim);
        for (uint32_t d = 0; d < dim; ++d) p.x[d] = uni(rng);
        pts.push_back(std::move(p));
    }
    return pts;
}

void writeShardFromPoints(const std::string& file, uint32_t dim,
                          const std::vector<RefPoint>& pts)
{
    ShardWriter w(file, dim, pts.size());
    for (const auto& p : pts) w.append(p.key, p.x.data());
    w.close();
}

struct RefNeighbor
{
    uint64_t key;
    float dist_sq;
};

/// Independent brute-force kNN with the same float accumulation order as
/// nanoflann's L2_Simple adaptor, deterministic (distance, key) ordering.
std::vector<RefNeighbor> bruteKnn(const std::vector<RefPoint>& pts, const float* q,
                                  uint32_t dim, size_t k)
{
    std::vector<std::pair<float, uint64_t>> all;
    all.reserve(pts.size());
    for (const auto& p : pts)
    {
        float acc = 0.0f;
        for (uint32_t d = 0; d < dim; ++d)
        {
            const float diff = q[d] - p.x[d];
            acc += diff * diff;
        }
        all.emplace_back(acc, p.key);
    }
    k = std::min(k, all.size());
    std::partial_sort(all.begin(), all.begin() + k, all.end(),
                     [](const auto& a, const auto& b) {
                         if (a.first != b.first) return a.first < b.first;
                         return a.second < b.second;
                     });
    std::vector<RefNeighbor> out;
    out.resize(k);
    for (size_t i = 0; i < k; ++i) out[i] = {all[i].second, all[i].first};
    return out;
}

/// Independent brute-force radius with the library's exclusive boundary.
std::vector<RefNeighbor> bruteRadius(const std::vector<RefPoint>& pts, const float* q,
                                     uint32_t dim, float radiusSq)
{
    std::vector<RefNeighbor> out;
    for (const auto& p : pts)
    {
        float acc = 0.0f;
        for (uint32_t d = 0; d < dim; ++d)
        {
            const float diff = q[d] - p.x[d];
            acc += diff * diff;
        }
        if (acc < radiusSq) out.push_back({p.key, acc});
    }
    std::sort(out.begin(), out.end(), [](const RefNeighbor& a, const RefNeighbor& b) {
        if (a.dist_sq != b.dist_sq) return a.dist_sq < b.dist_sq;
        return a.key < b.key;
    });
    return out;
}

void expectKnnMatchesOracle(const SearchSnapshot& snap, const std::vector<RefPoint>& all,
                           const std::vector<float>& queries, uint32_t dim, size_t k,
                           uint32_t qCount)
{
    for (uint32_t q = 0; q < qCount; ++q)
    {
        const float* qp = queries.data() + static_cast<size_t>(q) * dim;
        const auto expected = bruteKnn(all, qp, dim, k);
        std::vector<Neighbor> got;
        const size_t n = snap.knn(qp, k, got);
        ASSERT_EQ(n, expected.size()) << "q=" << q;
        ASSERT_EQ(got.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i)
        {
            EXPECT_EQ(got[i].key, expected[i].key) << "q=" << q << " rank=" << i;
            EXPECT_NEAR(got[i].distance_sq, expected[i].dist_sq, 1e-5f * std::max(1.0f, expected[i].dist_sq))
                << "q=" << q << " rank=" << i;
            // The reported index must point at a row whose recomputed
            // distance agrees with the reported one.
            float recomputed = 0.0f;
            const float* row = snap.coordinateRow(got[i].index);
            for (uint32_t d = 0; d < dim; ++d)
            {
                const float diff = qp[d] - row[d];
                recomputed += diff * diff;
            }
            EXPECT_NEAR(got[i].distance_sq, recomputed, 1e-6f * std::max(1.0f, recomputed))
                << "q=" << q << " rank=" << i;
        }
    }
}

std::vector<std::string> listTmpFiles(const std::string& dir)
{
    std::vector<std::string> names;
    DIR* dp = ::opendir(dir.c_str());
    if (!dp) return names;
    while (dirent* e = ::readdir(dp))
    {
        std::string n = e->d_name;
        if (n.find(".tmp-") != std::string::npos) names.push_back(n);
    }
    ::closedir(dp);
    return names;
}

std::string readFileBytes(const std::string& p)
{
    std::ifstream in(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

/// Minimal upstream-style adaptor used by the compatibility test (defined at
/// namespace scope because local classes cannot declare member templates).
struct PlainCloud
{
    std::vector<float> p;
    size_t kdtree_get_point_count() const { return p.size() / 3; }
    float kdtree_get_pt(size_t i, size_t d) const { return p[i * 3 + d]; }
    template <class B>
    bool kdtree_get_bbox(B&) const
    {
        return false;
    }
};

class ShardMergeTest : public ::testing::Test
{
  protected:
    void SetUp() override
    {
        removeAll(kWorkRoot);
        ensureDir(kWorkRoot);
        // The platform runs many agents concurrently; use a uid-independent
        // unique leaf so parallel test invocations never collide.
        work_ = kWorkRoot + "/t" + std::to_string(static_cast<unsigned long>(::getpid()));
        ensureDir(work_);
    }
    void TearDown() override { removeAll(kWorkRoot); }
    std::string work_;
};

// ---------------------------------------------------------------------------
// Gate 1: functional correctness against an independent brute force.
// ---------------------------------------------------------------------------

TEST_F(ShardMergeTest, KnnAndRadiusMatchBruteForceAndReload)
{
    const uint32_t dim = 8;
    const size_t nA = 3000;
    const size_t nB = 2500;
    // Deliberately non-index keys with a stride so key mapping is exercised.
    auto ptsA = makePoints(101, nA, dim, 7'000'000ULL, 131);
    auto ptsB = makePoints(202, nB, dim, 9'000'000ULL, 17);
    const std::string a = path(work_, "shard_a.bin");
    const std::string b = path(work_, "shard_b.bin");
    writeShardFromPoints(a, dim, ptsA);
    writeShardFromPoints(b, dim, ptsB);

    std::vector<RefPoint> all;
    all.reserve(ptsA.size() + ptsB.size());
    all.insert(all.end(), ptsA.begin(), ptsA.end());
    all.insert(all.end(), ptsB.begin(), ptsB.end());

    std::vector<float> queries;
    {
        std::mt19937_64 rng(777);
        std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
        const uint32_t qCount = 24;
        queries.resize(static_cast<size_t>(qCount) * dim);
        for (auto& v : queries) v = uni(rng);
    }

    const std::string snapPath = path(work_, "snap.bin");
    MergeOptions opt;
    opt.leaf_max_size = 10;
    auto snap = mergeShards(a, b, snapPath, opt);
    ASSERT_EQ(snap->count(), nA + nB);
    ASSERT_EQ(snap->dim(), dim);

    expectKnnMatchesOracle(*snap, all, queries, dim, 10, 24);

    // Radius: pick a per-query radius from the oracle's 10th neighbor and
    // compare the full ordered result list under the exclusive boundary.
    for (uint32_t q = 0; q < 24; ++q)
    {
        const float* qp = queries.data() + static_cast<size_t>(q) * dim;
        auto knn = bruteKnn(all, qp, dim, 10);
        const float radius = knn.back().dist_sq * 2.0f + 1e-7f;
        auto expectedRad = bruteRadius(all, qp, dim, radius);
        std::vector<Neighbor> gotRad;
        snap->radius(qp, radius, gotRad);
        ASSERT_EQ(gotRad.size(), expectedRad.size()) << "q=" << q;
        for (size_t i = 0; i < expectedRad.size(); ++i)
        {
            EXPECT_EQ(gotRad[i].key, expectedRad[i].key) << "q=" << q << " rad rank=" << i;
            EXPECT_NEAR(gotRad[i].distance_sq, expectedRad[i].dist_sq,
                         1e-5f * std::max(1.0f, expectedRad[i].dist_sq));
        }
    }

    // Reload from disk through the public entry and re-check.
    auto reloaded = SearchSnapshot::load(snapPath);
    expectKnnMatchesOracle(*reloaded, all, queries, dim, 10, 24);

    // Standalone saveTo() + another reload must be byte-content equivalent
    // in answer space.
    const std::string copyPath = path(work_, "snap-copy.bin");
    snap->saveTo(copyPath);
    auto copy = SearchSnapshot::load(copyPath);
    expectKnnMatchesOracle(*copy, all, queries, dim, 10, 24);
    EXPECT_TRUE(listTmpFiles(work_).empty());
}

TEST_F(ShardMergeTest, DuplicateHeavyDataReturnsValidTieGroup)
{
    // Exact coordinate ties are the one case where an exact kNN index is not
    // required to return a canonical (distance,key) subset: nanoflann keeps
    // the first candidates it visits at the tie distance.  The contract we
    // must hold is: every returned neighbor is a true nearest point with the
    // correct distance, keys are distinct and belong to the tied group, and
    // our post-sort orders the returned list by (distance, key).
    const uint32_t dim = 2;
    auto ptsA = makePoints(1, 400, dim, 10, 1);
    auto ptsB = makePoints(2, 300, dim, 1000, 1);
    for (auto& p : ptsA) p.x = {0.0f, 0.0f};
    for (auto& p : ptsB) p.x = {1.0f, 1.0f};
    writeShardFromPoints(path(work_, "a.bin"), dim, ptsA);
    writeShardFromPoints(path(work_, "b.bin"), dim, ptsB);

    std::set<uint64_t> zeroKeys;
    for (const auto& p : ptsA) zeroKeys.insert(p.key);

    auto snap = mergeShards(path(work_, "a.bin"), path(work_, "b.bin"), path(work_, "s.bin"));
    std::vector<float> q = {0.0f, 0.0f};
    std::vector<Neighbor> nn;
    ASSERT_EQ(snap->knn(q.data(), 5, nn), 5u);
    std::set<uint64_t> seen;
    for (size_t i = 0; i < nn.size(); ++i)
    {
        EXPECT_EQ(nn[i].distance_sq, 0.0f);
        EXPECT_TRUE(zeroKeys.count(nn[i].key)) << "returned key outside the zero-distance group";
        EXPECT_TRUE(seen.insert(nn[i].key).second) << "duplicate key in result";
        if (i > 0)
        {
            EXPECT_TRUE(nn[i - 1].distance_sq < nn[i].distance_sq ||
                        (nn[i - 1].distance_sq == nn[i].distance_sq && nn[i - 1].key <= nn[i].key));
        }
    }

    // A radius query at a tiny radius around (0,0) returns the whole tied
    // group (all 400), sorted by key within the equal distance.
    std::vector<Neighbor> rad;
    ASSERT_EQ(snap->radius(q.data(), 1e-6f, rad), zeroKeys.size());
    for (size_t i = 0; i < rad.size(); ++i)
    {
        EXPECT_EQ(rad[i].distance_sq, 0.0f);
        if (i > 0) { EXPECT_LT(rad[i - 1].key, rad[i].key); }
    }
}

TEST_F(ShardMergeTest, LargeEightDimMergeMatchesBruteForce)
{
    const uint32_t dim = 8;
    const size_t nA = 60000;
    const size_t nB = 60000;
    auto ptsA = makePoints(303, nA, dim, 1ULL << 40, 1);
    auto ptsB = makePoints(404, nB, dim, 2ULL << 40, 1);
    writeShardFromPoints(path(work_, "a.bin"), dim, ptsA);
    writeShardFromPoints(path(work_, "b.bin"), dim, ptsB);
    std::vector<RefPoint> all = ptsA;
    all.insert(all.end(), ptsB.begin(), ptsB.end());

    std::vector<float> queries(static_cast<size_t>(16) * dim);
    std::mt19937_64 rng(909);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    for (auto& v : queries) v = uni(rng);

    auto snap = mergeShards(path(work_, "a.bin"), path(work_, "b.bin"), path(work_, "s.bin"));
    EXPECT_EQ(snap->count(), 120000u);
    expectKnnMatchesOracle(*snap, all, queries, dim, 10, 16);
}

// ---------------------------------------------------------------------------
// Gate 3: state lifecycle -- cancellation, concurrency, save failure.
// ---------------------------------------------------------------------------

TEST_F(ShardMergeTest, PreCancelledTokenPublishesNothing)
{
    const uint32_t dim = 4;
    auto ptsA = makePoints(1, 500, dim, 1, 1);
    auto ptsB = makePoints(2, 500, dim, 100000, 1);
    writeShardFromPoints(path(work_, "a.bin"), dim, ptsA);
    writeShardFromPoints(path(work_, "b.bin"), dim, ptsB);

    const std::string snapPath = path(work_, "snap.bin");
    auto old = mergeShards(path(work_, "a.bin"), path(work_, "b.bin"), snapPath);
    const std::string oldBytes = readFileBytes(snapPath);
    const uint64_t oldCount = old->count();
    std::vector<float> q(dim, 0.1f);
    std::vector<Neighbor> oldRes;
    old->knn(q.data(), 5, oldRes);

    CancellationToken tok;
    tok.cancel();
    MergeOptions opt;
    opt.token = tok;
    EXPECT_THROW(mergeShards(path(work_, "a.bin"), path(work_, "b.bin"), snapPath, opt),
                 MergeCancelled);

    // Old snapshot file byte-identical and still searchable.
    EXPECT_EQ(readFileBytes(snapPath), oldBytes);
    auto stillOld = SearchSnapshot::load(snapPath);
    EXPECT_EQ(stillOld->count(), oldCount);
    std::vector<Neighbor> newRes;
    stillOld->knn(q.data(), 5, newRes);
    ASSERT_EQ(newRes.size(), oldRes.size());
    for (size_t i = 0; i < oldRes.size(); ++i)
        EXPECT_EQ(newRes[i].key, oldRes[i].key);
    EXPECT_TRUE(listTmpFiles(work_).empty());
}

TEST_F(ShardMergeTest, CancellationDuringStreamingLeavesOldGeneration)
{
    const uint32_t dim = 8;
    // Large enough that the per-4096-record progress hook fires.
    auto oldA = makePoints(11, 1000, dim, 1, 1);
    auto oldB = makePoints(12, 1000, dim, 900000, 1);
    writeShardFromPoints(path(work_, "old_a.bin"), dim, oldA);
    writeShardFromPoints(path(work_, "old_b.bin"), dim, oldB);
    const std::string snapPath = path(work_, "live.bin");
    auto oldSnap = mergeShards(path(work_, "old_a.bin"), path(work_, "old_b.bin"), snapPath);
    SnapshotRegistry registry(oldSnap);
    const SearchSnapshot* oldRaw = registry.currentRaw();

    auto bigA = makePoints(21, 40000, dim, 5'000'000, 7);
    auto bigB = makePoints(22, 40000, dim, 6'000'000, 7);
    writeShardFromPoints(path(work_, "big_a.bin"), dim, bigA);
    writeShardFromPoints(path(work_, "big_b.bin"), dim, bigB);

    CancellationToken tok;
    MergeOptions opt;
    opt.token = tok;
    opt.progress = [&tok](uint64_t done, uint64_t total) {
        (void)total;
        if (done >= 4096 * 8u * 4u) tok.cancel();  // after the first chunk boundary
    };

    EXPECT_THROW(registry.mergeAndPublish(path(work_, "big_a.bin"), path(work_, "big_b.bin"),
                                          snapPath, opt),
                 MergeCancelled);

    // Registry still exposes the exact old generation object.
    EXPECT_EQ(registry.currentRaw(), oldRaw);
    EXPECT_EQ(registry.current()->count(), oldSnap->count());
    EXPECT_TRUE(listTmpFiles(work_).empty());
    // The committed file is still the complete old snapshot.
    auto onDisk = SearchSnapshot::load(snapPath);
    EXPECT_EQ(onDisk->count(), oldSnap->count());
}

TEST_F(ShardMergeTest, WatchdogCancelFromAnotherThread)
{
    const uint32_t dim = 8;
    auto a = makePoints(31, 120000, dim, 1, 1);
    auto b = makePoints(32, 120000, dim, 9'000'000, 1);
    writeShardFromPoints(path(work_, "a.bin"), dim, a);
    writeShardFromPoints(path(work_, "b.bin"), dim, b);
    const std::string snapPath = path(work_, "snap.bin");
    auto old = mergeShards(path(work_, "a.bin"), path(work_, "b.bin"), snapPath);
    const uint64_t oldCount = old->count();

    CancellationToken tok;
    MergeOptions opt;
    opt.token = tok;
    std::thread watchdog([&tok]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        tok.cancel();
    });
    EXPECT_THROW(mergeShards(path(work_, "a.bin"), path(work_, "b.bin"), snapPath, opt),
                 MergeCancelled);
    watchdog.join();

    EXPECT_EQ(SearchSnapshot::load(snapPath)->count(), oldCount);
    EXPECT_TRUE(listTmpFiles(work_).empty());
}

TEST_F(ShardMergeTest, ConcurrentSearchesDuringMergeAlwaysSeeCompleteGeneration)
{
    const uint32_t dim = 8;
    const size_t oldN = 2000;
    const size_t newN = 20000;
    auto oldA = makePoints(51, oldN / 2, dim, 1, 1);
    auto oldB = makePoints(52, oldN / 2, dim, 1'000'000, 1);
    writeShardFromPoints(path(work_, "a.bin"), dim, oldA);
    writeShardFromPoints(path(work_, "b.bin"), dim, oldB);
    const std::string snapPath = path(work_, "live.bin");
    auto oldSnap = mergeShards(path(work_, "a.bin"), path(work_, "b.bin"), snapPath);
    SnapshotRegistry registry(oldSnap);

    auto newA = makePoints(61, newN / 2, dim, 7'000'000, 1);
    auto newB = makePoints(62, newN / 2, dim, 8'000'000, 1);
    writeShardFromPoints(path(work_, "a.bin"), dim, newA);  // truncate+rewrite
    writeShardFromPoints(path(work_, "b.bin"), dim, newB);

    std::vector<float> query(dim);
    std::mt19937_64 rng(4242);
    std::uniform_real_distribution<float> uni(-1.0f, 1.0f);
    for (auto& v : query) v = uni(rng);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> searchErrors{0};
    std::atomic<uint64_t> searchesDone{0};
    std::mutex observedCountsMutex;
    std::set<uint64_t> observedCounts;

    auto searcher = [&]() {
        std::vector<Neighbor> nn;
        while (!stop.load(std::memory_order_relaxed))
        {
            try
            {
                auto snap = registry.current();  // pins the generation
                if (!snap)
                {
                    ++searchErrors;
                    continue;
                }
                const size_t got = snap->knn(query.data(), 5, nn);
                if (got != 5)
                {
                    ++searchErrors;
                    continue;
                }
                for (size_t i = 1; i < nn.size(); ++i)
                {
                    if (nn[i - 1].distance_sq > nn[i].distance_sq ||
                        (nn[i - 1].distance_sq == nn[i].distance_sq && nn[i - 1].key > nn[i].key))
                    {
                        ++searchErrors;  // ordering invariant broken
                    }
                }
                {
                    std::lock_guard<std::mutex> lk(observedCountsMutex);
                    observedCounts.insert(snap->count());
                }
                ++searchesDone;
            }
            catch (...)
            {
                ++searchErrors;
            }
        }
    };

    constexpr int kSearchers = 4;
    std::vector<std::thread> threads;
    for (int i = 0; i < kSearchers; ++i) threads.emplace_back(searcher);

    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    MergeOptions opt;
    opt.leaf_max_size = 10;
    auto published = registry.mergeAndPublish(path(work_, "a.bin"), path(work_, "b.bin"),
                                              snapPath, opt);
    ASSERT_EQ(published->count(), newN);

    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    stop.store(true);
    for (auto& t : threads) t.join();

    EXPECT_EQ(searchErrors.load(), 0u) << "concurrent search errors";
    EXPECT_GT(searchesDone.load(), 1000u);
    // Every pinned generation was one of the two complete snapshots.
    for (uint64_t c : observedCounts) EXPECT_TRUE(c == oldN || c == newN);

    // The old generation stays alive and fully answerable via its pin.
    std::vector<Neighbor> oldRes;
    ASSERT_EQ(oldSnap->knn(query.data(), 5, oldRes), 5u);
    // The new generation matches the independent brute force.
    std::vector<RefPoint> allNew = newA;
    allNew.insert(allNew.end(), newB.begin(), newB.end());
    auto expected = bruteKnn(allNew, query.data(), dim, 5);
    std::vector<Neighbor> newRes;
    published->knn(query.data(), 5, newRes);
    for (size_t i = 0; i < 5; ++i) EXPECT_EQ(newRes[i].key, expected[i].key);
    EXPECT_TRUE(listTmpFiles(work_).empty());
}

TEST_F(ShardMergeTest, SaveFailureInReadOnlyDirectoryKeepsOldSnapshot)
{
    if (::geteuid() == 0)
    {
        GTEST_LOG_(INFO) << "read-only directory test skipped for root";
        return;  // root bypasses directory permission bits
    }
    const uint32_t dim = 4;
    auto a = makePoints(71, 300, dim, 1, 1);
    auto b = makePoints(72, 300, dim, 500000, 1);
    writeShardFromPoints(path(work_, "a.bin"), dim, a);
    writeShardFromPoints(path(work_, "b.bin"), dim, b);

    const std::string roDir = path(work_, "rodir");
    ensureDir(roDir);
    const std::string snapPath = path(roDir, "snap.bin");
    auto oldSnap = mergeShards(path(work_, "a.bin"), path(work_, "b.bin"), snapPath);
    const std::string oldBytes = readFileBytes(snapPath);

    SnapshotRegistry registry(oldSnap);
    const SearchSnapshot* oldRaw = registry.currentRaw();

    // Make the directory unwritable: temp-file creation (and rename) must fail.
    ASSERT_EQ(::chmod(roDir.c_str(), 0555), 0);
    struct ChmodRestore
    {
        std::string d;
        ~ChmodRestore() { ::chmod(d.c_str(), 0755); }
    } restore{roDir};

    MergeOptions opt;
    EXPECT_THROW(registry.mergeAndPublish(path(work_, "a.bin"), path(work_, "b.bin"),
                                          snapPath, opt),
                 ShardMergeError);

    // Old snapshot untouched and still the registry's generation.
    EXPECT_EQ(registry.currentRaw(), oldRaw);
    EXPECT_EQ(readFileBytes(snapPath), oldBytes);
    EXPECT_EQ(SearchSnapshot::load(snapPath)->count(), oldSnap->count());
    // No temp file may linger in the read-only directory.
    EXPECT_TRUE(listTmpFiles(roDir).empty());

    // The standalone save entry fails atomically too.
    const std::string badSave = path(roDir, "copy.bin");
    CancellationToken none;
    EXPECT_THROW(oldSnap->saveTo(badSave, none), ShardMergeError);
    EXPECT_TRUE(listTmpFiles(roDir).empty());
}

TEST_F(ShardMergeTest, InjectedFailureDuringStreamingCleansTempAndKeepsOld)
{
    const uint32_t dim = 4;
    auto a = makePoints(81, 2000, dim, 1, 1);
    auto b = makePoints(82, 2000, dim, 400000, 1);
    writeShardFromPoints(path(work_, "a.bin"), dim, a);
    writeShardFromPoints(path(work_, "b.bin"), dim, b);
    const std::string snapPath = path(work_, "snap.bin");
    auto old = mergeShards(path(work_, "a.bin"), path(work_, "b.bin"), snapPath);
    const std::string oldBytes = readFileBytes(snapPath);

    MergeOptions opt;
    opt.progress = [](uint64_t, uint64_t) { throw std::runtime_error("injected save fault"); };
    EXPECT_THROW(mergeShards(path(work_, "a.bin"), path(work_, "b.bin"), snapPath, opt),
                 std::runtime_error);
    EXPECT_EQ(readFileBytes(snapPath), oldBytes);
    EXPECT_EQ(SearchSnapshot::load(snapPath)->count(), old->count());
    EXPECT_TRUE(listTmpFiles(work_).empty());
}

// ---------------------------------------------------------------------------
// Input validation / format robustness.
// ---------------------------------------------------------------------------

TEST_F(ShardMergeTest, RejectsBadInputsWithoutTouchingTarget)
{
    const std::string garbage = path(work_, "garbage.bin");
    {
        std::ofstream out(garbage, std::ios::binary);
        out << "this is not a shard file at all";
    }
    EXPECT_THROW(readShardInfo(garbage), ShardMergeError);

    auto a8 = makePoints(1, 100, 8, 1, 1);
    auto b4 = makePoints(2, 100, 4, 2, 1);
    writeShardFromPoints(path(work_, "a8.bin"), 8, a8);
    writeShardFromPoints(path(work_, "b4.bin"), 4, b4);

    const std::string target = path(work_, "target.bin");
    EXPECT_THROW(mergeShards(path(work_, "a8.bin"), path(work_, "b4.bin"), target),
                 ShardMergeError);
    EXPECT_FALSE(std::ifstream(target).good());
    EXPECT_TRUE(listTmpFiles(work_).empty());

    // A snapshot path containing garbage is rejected by load().
    {
        std::ofstream out(target, std::ios::binary);
        out << "NFSNAP01" << std::string(200, 'x');
    }
    EXPECT_THROW(SearchSnapshot::load(target), ShardMergeError);
}

TEST_F(ShardMergeTest, EmptyShardUnionIsRejectedAtomically)
{
    const uint32_t dim = 8;
    ShardWriter emptyA(path(work_, "empty_a.bin"), dim, 0);
    emptyA.close();
    ShardWriter emptyB(path(work_, "empty_b.bin"), dim, 0);
    emptyB.close();

    const std::string target = path(work_, "empty-snap.bin");
    EXPECT_THROW(mergeShards(path(work_, "empty_a.bin"), path(work_, "empty_b.bin"), target),
                 ShardMergeError);
    // No target file and no temp leftover: the guard runs before temp creation.
    EXPECT_FALSE(std::ifstream(target).good());
    EXPECT_TRUE(listTmpFiles(work_).empty());
}

// ---------------------------------------------------------------------------
// Gate 4: upstream nanoflann entry points remain fully compatible.
// ---------------------------------------------------------------------------

TEST_F(ShardMergeTest, UpstreamNanoflannApiStillWorks)
{
    EXPECT_EQ(static_cast<unsigned>(NANOFLANN_VERSION), 0x020002u);

    PlainCloud cloud{{0, 0, 0, 1, 0, 0, 0, 1, 0, 10, 10, 10}};
    nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, PlainCloud>,
                                        PlainCloud, -1, size_t>
        tree(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));

    float q[3] = {0.2f, 0.1f, 0.0f};
    size_t idx[2];
    float dist[2];
    const size_t n = tree.knnSearch(q, 2, idx, dist);
    ASSERT_EQ(n, 2u);
    EXPECT_EQ(idx[0], 0u);
    EXPECT_NEAR(dist[0], 0.05f, 1e-6f);

    // Upstream serialization round-trip (saveIndex/loadIndex) still works.
    std::ostringstream blob;
    tree.saveIndex(blob);
    nanoflann::KDTreeSingleIndexAdaptor<nanoflann::L2_Simple_Adaptor<float, PlainCloud>,
                                        PlainCloud, -1, size_t>
        tree2(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(
                            10, nanoflann::KDTreeSingleIndexAdaptorFlags::SkipInitialBuildIndex));
    std::istringstream in(blob.str());
    tree2.loadIndex(in);
    size_t idx2[2];
    float dist2[2];
    (void)tree2.knnSearch(q, 2, idx2, dist2);
    EXPECT_EQ(idx2[0], idx[0]);
    EXPECT_EQ(dist2[0], dist[0]);

    // Upstream radius query entry works.
    std::vector<nanoflann::ResultItem<size_t, float>> hits;
    const size_t rn = tree.radiusSearch(q, 2.0f, hits);
    EXPECT_EQ(rn, 3u);  // (0,0,0),(1,0,0),(0,1,0) within exclusive 2.0
}

}  // namespace

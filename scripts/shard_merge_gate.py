#!/usr/bin/env python3
"""Parse `shard_merge_bench once` JSON lines and enforce the two quantitative
acceptance gates of the nanoflann shard-merge task:

  * median merge+query wall time of the rounds <= --max-total-ms (1200);
  * maximum process peak RSS (ru_maxrss, KiB) across the rounds
    <= --max-rss-kb (32 MiB = 32768 KiB).

Usage:
    shard_merge_gate.py <label> <rounds.jsonl> [<rounds2.jsonl> ...] \
        [--max-total-ms 1200] [--max-rss-kb 32768] [--min-rounds 3]

The bench prints one line prefixed with `SHARD_BENCH_JSON ` per `once`
invocation (all human-readable timing goes to stderr).  Exit code is 0 only
when every group satisfies both thresholds.
"""

import argparse
import json
import statistics
import sys

PREFIX = "SHARD_BENCH_JSON "


def load_rounds(paths):
    rounds = []
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    idx = line.find(PREFIX)
                    if idx < 0:
                        continue
                    payload = line[idx + len(PREFIX):].strip()
                    if not payload:
                        continue
                    rounds.append(json.loads(payload))
        except OSError as exc:
            print(f"[gate] cannot read {path}: {exc}", file=sys.stderr)
            raise SystemExit(2)
    return rounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("label")
    ap.add_argument("jsonl", nargs="+")
    ap.add_argument("--max-total-ms", type=float, default=1200.0)
    ap.add_argument("--max-rss-kb", type=int, default=32 * 1024)  # 32 MiB
    ap.add_argument("--min-rounds", type=int, default=3)
    args = ap.parse_args()

    rounds = load_rounds(args.jsonl)
    if len(rounds) < args.min_rounds:
        print(f"[gate:{args.label}] FAIL: only {len(rounds)} round(s), "
              f"need >= {args.min_rounds}")
        return 1

    totals = [float(r["total_ms"]) for r in rounds]
    merges = [float(r["merge_ms"]) for r in rounds]
    queries = [float(r["query_ms"]) for r in rounds]
    rss = [int(r["peak_rss_kb"]) for r in rounds]
    leaves = {r.get("leaf", "?") for r in rounds}
    ns = {r.get("n", "?") for r in rounds}
    dims = {r.get("dim", "?") for r in rounds}

    median_total = statistics.median(totals)
    median_merge = statistics.median(merges)
    median_query = statistics.median(queries)
    max_rss = max(rss)
    median_rss_mib = statistics.median(rss) / 1024.0
    max_rss_mib = max_rss / 1024.0

    print(f"[gate:{args.label}] rounds={len(rounds)} n={sorted(ns)} dim={sorted(dims)} "
          f"leaf={sorted(leaves)}")
    for i, r in enumerate(rounds, 1):
        print(f"  round {i}: total={r['total_ms']:8.3f} ms "
              f"(merge={r['merge_ms']:8.3f}, query={r['query_ms']:6.3f}) "
              f"peak_rss={int(r['peak_rss_kb']):6d} KiB "
              f"({int(r['peak_rss_kb']) / 1024:.2f} MiB)")
    print(f"  median total = {median_total:.3f} ms  "
          f"(merge {median_merge:.3f} + query {median_query:.3f}); "
          f"limit {args.max_total_ms:.0f} ms")
    print(f"  peak RSS max = {max_rss} KiB ({max_rss_mib:.2f} MiB); "
          f"median peak = {median_rss_mib:.2f} MiB; limit {args.max_rss_kb} KiB "
          f"({args.max_rss_kb / 1024:.0f} MiB)")

    ok_time = median_total <= args.max_total_ms
    ok_mem = max_rss <= args.max_rss_kb
    if ok_time and ok_mem:
        print(f"[gate:{args.label}] PASS  (time and bounded-memory gates)")
        return 0

    if not ok_time:
        print(f"[gate:{args.label}] FAIL: median total {median_total:.3f} ms "
              f"> {args.max_total_ms:.0f} ms")
    if not ok_mem:
        print(f"[gate:{args.label}] FAIL: max peak RSS {max_rss} KiB > "
              f"{args.max_rss_kb} KiB")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Compare bvLLM sweep runs request by request: TTFT, cache reuse, affinity, balance, and paired bootstrap intervals."""
import argparse
import csv
import os
import random
from collections import defaultdict


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {(int(r["session"]), int(r["turn"])): r for r in rows if r["status"] == "200"}


def pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(q * len(v)))]


def summarize(rows):
    ttft = [float(r["ttft_ms"]) for r in rows.values()]
    prompt = sum(int(r["prompt_tokens"]) for r in rows.values())
    cached = sum(int(r["cached_tokens"]) for r in rows.values())
    # affinity: share of turns 2+ sent to the same backend as the session's previous turn
    same = total = 0
    for (s, t), r in rows.items():
        prev = rows.get((s, t - 1))
        if t > 1 and prev:
            total += 1
            same += r["backend"] == prev["backend"]
    work = defaultdict(int)  # uncached prompt tokens per backend
    for r in rows.values():
        work[r["backend"]] += int(r["prompt_tokens"]) - int(r["cached_tokens"])
    all_work = sum(work.values())
    return {
        "n": len(rows),
        "p50": pct(ttft, 0.5),
        "p99": pct(ttft, 0.99),
        "reuse": 100 * cached / prompt if prompt else float("nan"),
        "uncached": prompt - cached,
        "affinity": 100 * same / total if total else float("nan"),
        "busiest": 100 * max(work.values()) / all_work if all_work else float("nan"),
        "used": len(work),
    }


def paired_bootstrap(a, b, q, n, seed=1):
    """95% interval for quantile q of TTFT, run a minus run b, resampling whole sessions."""
    keys = sorted(set(a) & set(b))
    mismatch = sum(a[k]["prompt_tokens"] != b[k]["prompt_tokens"] for k in keys)
    by_session = defaultdict(list)
    for k in keys:
        by_session[k[0]].append(k)
    sessions = list(by_session)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n):
        pick = [k for s in rng.choices(sessions, k=len(sessions)) for k in by_session[s]]
        da = pct([float(a[k]["ttft_ms"]) for k in pick], q)
        db = pct([float(b[k]["ttft_ms"]) for k in pick], q)
        diffs.append(da - db)
    diffs.sort()
    point = pct([float(a[k]["ttft_ms"]) for k in keys], q) - pct([float(b[k]["ttft_ms"]) for k in keys], q)
    return point, diffs[int(0.025 * n)], diffs[int(0.975 * n)], len(keys), mismatch


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        epilog='example: python3 scripts/compare.py "new=bench/results/sweep-B/predicted-ttft-rate{rate}.csv" '
        '"sticky=bench/results/sweep-A/sticky-rate{rate}.csv"',
    )
    ap.add_argument("runs", nargs="+", metavar="NAME=PATTERN",
                    help="a run's name and its CSV path with {rate} where the rate goes; the first run is compared with each of the others")
    ap.add_argument("--rates", default="0.5 1 1.5 2", help="rates to read, space-separated (default: %(default)s)")
    ap.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples (default: %(default)s)")
    args = ap.parse_args()

    runs = {}
    for arg in args.runs:
        name, sep, pattern = arg.partition("=")
        if not sep or "{rate}" not in pattern:
            ap.error(f"{arg!r}: want NAME=PATTERN, with {{rate}} in the pattern")
        runs[name] = pattern
    rates = args.rates.split()

    # a sweep skips a policy's higher rates once it breaks, so a missing file just leaves that rate out
    data = {}
    for name, pattern in runs.items():
        for rate in rates:
            path = pattern.format(rate=rate)
            if os.path.exists(path):
                data[(name, rate)] = load(path)
    if not data:
        ap.error("none of the CSV files exist")

    print(f"{'rate':>4} {'run':<15} {'reqs':>5} {'p50 ms':>7} {'p99 ms':>8} {'reuse %':>7} {'uncached':>9} {'affinity %':>10} {'busiest %':>9} {'servers':>7}")
    for rate in rates:
        for name in runs:
            if (name, rate) not in data:
                continue
            s = summarize(data[(name, rate)])
            print(f"{rate:>4} {name:<15} {s['n']:>5} {s['p50']:>7.0f} {s['p99']:>8.0f} {s['reuse']:>7.1f} {s['uncached']:>9} {s['affinity']:>10.1f} {s['busiest']:>9.0f} {s['used']:>7}")

    if len(runs) < 2:
        return
    new = next(iter(runs))
    print(f"\npaired differences, {new} minus each other run (negative = {new} faster), 95% interval from {args.resamples} session resamples:")
    for rate in rates:
        for base in runs:
            if base == new or (new, rate) not in data or (base, rate) not in data:
                continue
            for q, label in ((0.5, "p50"), (0.99, "p99")):
                point, lo, hi, n, mm = paired_bootstrap(data[(new, rate)], data[(base, rate)], q, args.resamples)
                # real = the interval excludes zero; tiny = it does, but by less than a millisecond, which no user notices
                verdict = ("real" if abs(point) >= 1 else "tiny") if hi < 0 or lo > 0 else "noise"
                print(f"{rate:>4} vs {base:<13} {label}: {point:>+9.0f} ms  [{lo:>+9.0f}, {hi:>+9.0f}]  {verdict:<5}  ({n} paired requests, {mm} prompt mismatches)")


main()

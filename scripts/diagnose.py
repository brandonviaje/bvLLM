#!/usr/bin/env python3
# Explain why turns left their server in one run, by rebuilding each backend's queue at every arrival from the run's CSV
import argparse
import csv
import statistics


def load(path):
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "200"]
    for r in rows:
        r["start"] = float(r["start_ms"])
        r["first"] = r["start"] + float(r["ttft_ms"])
        r["end"] = r["start"] + float(r["latency_ms"])
        r["prompt"] = int(r["prompt_tokens"])
        r["cached"] = int(r["cached_tokens"])
        r["uncached"] = r["prompt"] - r["cached"]
    return rows


def queues_at(rows, t, exclude):
    """Per backend: (requests waiting for a first token, their whole-prompt tokens, their uncached tokens) at time t."""
    q = {}
    for r in rows:
        if r is not exclude and r["start"] < t < r["first"]:
            n, full, unc = q.get(r["backend"], (0, 0, 0))
            q[r["backend"]] = (n + 1, full + r["prompt"], unc + r["uncached"])
    return q


def running_at(rows, t, backend, exclude):
    """Requests on backend at time t that were sent and not yet finished."""
    return sum(1 for r in rows if r is not exclude and r["backend"] == backend and r["start"] < t < r["end"])


def explain_moves(rows, moved, stayed, system_tokens):
    print(f"mean uncached tokens: stayed {statistics.mean(r['uncached'] for r, _ in stayed):.0f}, moved {statistics.mean(r['uncached'] for r, _ in moved):.0f}")
    print(f"mean TTFT ms:         stayed {statistics.mean(float(r['ttft_ms']) for r, _ in stayed):.0f}, moved {statistics.mean(float(r['ttft_ms']) for r, _ in moved):.0f}")
    backends = sorted({r["backend"] for r in rows})
    busy = full_q = unc_q = savings = by_full = by_unc = 0
    for r, prev in moved:
        q = queues_at(rows, r["start"], r)
        n, full, unc = q.get(prev["backend"], (0, 0, 0))
        alts = [q.get(b, (0, 0, 0)) for b in backends if b != prev["backend"]]
        save = prev["prompt"] - system_tokens  # the session's own history, which only its old server holds
        busy += n > 0
        full_q += full
        unc_q += unc
        savings += save
        # the old server loses when its extra queue is at least the history it holds; test that rule with each way of counting the queue
        by_full += full - min((a[1] for a in alts), default=0) >= save
        by_unc += unc - min((a[2] for a in alts), default=0) >= save
    m = len(moved)
    print(f"moved turns whose old server had a request waiting for its first token: {busy} of {m} ({100 * busy / m:.0f}%)")
    print(f"old server's queue when a turn moved, mean: {full_q / m:.0f} tokens in whole prompts, {unc_q / m:.0f} tokens uncached")
    print(f"history the old server held for that session, mean: {savings / m:.0f} tokens")
    print(f"moves where the old server's extra queue was at least that history: {by_full} of {m} counting whole prompts, {by_unc} of {m} counting uncached tokens")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="one run's CSV from loadgen, such as bench/results/sweep-.../predicted-ttft-rate1.csv")
    ap.add_argument("--system-tokens", type=int, default=507,
                    help="prompt tokens every session shares, so not part of any session's own history (default: %(default)s, multiturn's 500-token system prompt plus its preamble)")
    ap.add_argument("--slots", type=int, default=4, help="requests each server runs at once (default: %(default)s, fakellm's)")
    args = ap.parse_args()

    rows = load(args.csv)
    by_key = {(int(r["session"]), int(r["turn"])): r for r in rows}
    moved, stayed = [], []
    for (s, t), r in by_key.items():
        prev = by_key.get((s, t - 1))
        if t > 1 and prev:
            (stayed if r["backend"] == prev["backend"] else moved).append((r, prev))

    total = len(moved) + len(stayed)
    print(f"turns 2+: {len(stayed)} stayed, {len(moved)} moved ({100 * len(moved) / total if total else 0:.1f}%)")
    evicted = sum(r["cached"] < 0.5 * p["prompt"] for r, p in stayed)
    print(f"stayed on the same server but most of the history was gone (the server evicted it): {evicted}")
    if moved and stayed:
        explain_moves(rows, moved, stayed, args.system_tokens)

    # a request that finds every slot taken waits for a whole reply to finish, which the router's prefill queue doesn't count
    running = {id(r): running_at(rows, r["start"], r["backend"], r) for r in rows}
    crowded = sum(n >= args.slots for n in running.values())
    print(f"requests that arrived with {args.slots} or more others running on their server: {crowded} of {len(rows)} ({100 * crowded / len(rows):.1f}%)")

    worst = sorted(rows, key=lambda r: float(r["ttft_ms"]), reverse=True)[: max(1, len(rows) // 100)]
    kinds = {"turn 1": 0, "moved": 0, "stayed": 0}
    for r in worst:
        prev = by_key.get((int(r["session"]), int(r["turn"]) - 1))
        kinds["turn 1" if not prev else ("stayed" if prev["backend"] == r["backend"] else "moved")] += 1
    print(f"slowest 1% ({len(worst)} requests): {kinds}, mean uncached {statistics.mean(r['uncached'] for r in worst):.0f} tokens, "
          f"mean {statistics.mean(running[id(r)] for r in worst):.1f} others running at arrival")


main()

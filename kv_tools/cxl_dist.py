#!/usr/bin/env python3
"""Time to read every batch's K/V over CXL, for all batches of a traced run (config B, no PNM).

Simulating all batches is not needed if the time of a batch is its bytes divided by one data rate. This script
first tests that on the batches that were simulated (--sim, the results.csv of run_xerxes_b.py --split-rw), and
stops if any of them is off by more than --tolerance. Then it applies the rate to every batch.

  python3 cxl_dist.py kv_trace_b_pf0.csv.summary.csv --sim cxl_sample/results.csv

With --sim left out it prints the same tables, marked as not checked.

"hit batches" are the batches with at least one hit. "per batch" below is the average over all batches, the number
that matters for throughput. The last table combines it with two measured times per batch (--recompute-ms, --gpu-ms):
  serial   the GPU waits for the K/V, then computes
  hidden   the K/V arrive while the GPU works on something else; a lower bound that needs a perfect prefetch
"""

import argparse
import csv
import re
import sys

from run_xerxes_b import REAL

PCIE4 = ("GPU PCIe 4.0 x16", 25.0)          # assumed; the L40S has this link, its copy rate is still to be measured


def pct(v, p):
    v = sorted(v)
    k = (len(v) - 1) * p
    i = int(k)
    return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (k - i)


def check(path, bytes_of, rates, tolerance):
    """Return True if every simulated read of a whole batch took bytes / rate."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [r for r in rows if r["problems"]]
    if bad:
        sys.exit(f"{path}: {len(bad)} runs failed a check, first: {bad[0]['problems']}")
    t, scaled = {}, set()
    for r in rows:
        m = re.fullmatch(r"batch(\d+)-R", r["trace"])
        if m and (int(r.get("queue") or 512), int(r.get("extra_latency_ns") or 0)) == (512, 0):
            t.setdefault((int(m[1]), r["memory"]), {})[int(r["ns_per_pkt"])] = float(r["ms"])
            if int(r["lines"]) < int(r["total_lines"]):
                scaled.add(int(m[1]))
            if int(r["total_lines"]) * 64 != bytes_of[int(m[1])]:
                sys.exit(f"batch {m[1]}: {path} and the summary disagree on its bytes")
    if len({b for b, _ in t}) < 3:
        sys.exit(f"{path}: fewer than 3 batches without a capacity limit (batchNNNN-R); cannot check")
    print(f"simulated against bytes / rate, {len({b for b, _ in t})} batches"
          + (f" (only the first part of {sorted(scaled)} was simulated)" if scaled else ", every line simulated"))
    ok = True
    print(f"{'batch':>6} {'memory':22}{'MB':>7}" + "".join(f"{n:>13}{'error':>8}" for n, _ in rates))
    for (b, mem), ms in sorted(t.items()):
        line = f"{b:6d} {mem:22}{bytes_of[b] / 1e6:7.1f}"
        for (_, gbs), (_, ns) in zip(rates, REAL):
            sim = max(ms[3] * ns["R"] / 3, ms[1])
            err = sim / (bytes_of[b] / gbs / 1e6) - 1
            ok &= abs(err) <= tolerance
            line += f"{sim:10.2f} ms{err:+8.2%}"
        print(line)
    print(f"check: {'PASS' if ok else 'FAIL'}, limit {tolerance:.0%}\n")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("summary", help="<log>.summary.csv written by kv2trace.py")
    ap.add_argument("--sim", help="results.csv of run_xerxes_b.py --split-rw on some of the batches")
    ap.add_argument("--tolerance", type=float, default=0.02)
    ap.add_argument("--recompute-ms", type=float, default=47.3,
                    help="measured time per batch without K/V reuse (default: L40S, one run)")
    ap.add_argument("--gpu-ms", type=float, default=25.4,
                    help="measured time per batch with the K/V already on the GPU (default: L40S, one run)")
    ap.add_argument("--out", default="cxl_dist.csv")
    a = ap.parse_args()
    with open(a.summary, newline="") as f:
        rows = list(csv.DictReader(f))
    size = {int(r["batch"]): int(r["r_bytes"]) for r in rows}
    rates = [(n, 64 / ns["R"]) for n, ns in REAL]
    if a.sim and not check(a.sim, size, rates, a.tolerance):
        sys.exit("time is not bytes / rate; do not use one rate for all batches")
    if not a.sim:
        print("NOT CHECKED against a simulation (no --sim)\n")

    links, hit = rates + [PCIE4], [v for v in size.values() if v]
    print(f"{len(size)} batches, {len(hit)} with hits, {sum(size.values()) / len(size) / 1e6:.1f} MB read per batch")
    print(f"{'K/V read, ms':20}{'GB/s':>7}{'per batch':>11}   hit batches:{'p50':>8}{'p95':>8}{'max':>8}")
    for n, g in links:
        ms = [v / g / 1e6 for v in hit]
        print(f"{n:20}{g:7.2f}{sum(ms) / len(size):11.2f}   {'':12}{pct(ms, .5):8.2f}{pct(ms, .95):8.2f}{max(ms):8.2f}")
    print("The GPU link is a limit of its own: the K/V cross both, and the slower one sets the time.")

    mean = sum(size.values()) / len(size) / 1e6
    print(f"\nms per batch, from measured {a.recompute_ms} (recompute) and {a.gpu_ms} (K/V on the GPU)")
    print(f"{'':20}{'serial':>9}{'speed-up':>10}{'hidden':>9}{'speed-up':>10}")
    for n, g in links:
        s, h = a.gpu_ms + mean / g, max(a.gpu_ms, mean / g)
        print(f"{n:20}{s:9.1f}{a.recompute_ms / s:9.2f}x{h:9.1f}{a.recompute_ms / h:9.2f}x")
    print(f"A serial read beats recomputing only above {mean / (a.recompute_ms - a.gpu_ms):.1f} GB/s.")
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch", "hits", "read_mb"] + [n + " ms" for n, _ in links])
        for r in rows:
            b = size[int(r["batch"])]
            w.writerow([r["batch"], r["hits"], round(b / 1e6, 3)] + [round(b / g / 1e6, 4) for _, g in links])
    print(f"results -> {a.out}")


if __name__ == "__main__":
    main()

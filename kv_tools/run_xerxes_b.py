#!/usr/bin/env python3
"""Run config-B K/V traces through Xerxes at several link speeds (one device).

For every trace (from kv2trace.py --compact --split) and every link setting it
builds a config with configs/aim-multi.py, runs Xerxes, checks that the run is
complete, and reports how long the batch occupies the link.

Why three link settings: Xerxes charges a whole number of ns per packet, and a
64 B read or write is 72 B on the wire (frame_size 8). CXL 2.0 x8 (32 B/ns)
needs 2.25 ns and CXL 3.0 x8 (64 B/ns) needs 1.125 ns, neither of which a 1 ns
clock can express. So the script simulates 3, 2 and 1 ns per packet, checks that
the batch time is linear in between, and interpolates:

  width 256 bit -> 3 ns, 21.3 GB/s   the frozen Baseline-1 link (2.0 x8, rounded up)
  width 512 bit -> 2 ns, 32.0 GB/s
  width 576 bit -> 1 ns, 64.0 GB/s

"CXL 3.0 x8" here means its link speed only: no 256 B flits, no peer-to-peer.

Run from anywhere:
  python3 run_xerxes_b.py --xerxes ~/Xerxes --lines 1000000 traces/batch0141.trace   # smoke
  python3 run_xerxes_b.py --xerxes ~/Xerxes traces/batch*.trace                      # full
"""

import argparse
import csv
import itertools
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

WIDTHS = {256: 3, 512: 2, 576: 1}          # bus width in bits -> ns per 72 B packet
REAL = (("CXL 2.0 x8", 2.25), ("CXL 3.0 x8", 1.125))


def golden_check(x, binary):
    """Baseline-1 must still reproduce before any new number is trusted."""
    subprocess.run(binary + ["golden/golden-sat.toml"], cwd=x, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    now = subprocess.run([sys.executable, "configs/summarize.py", "output/golden-sat.csv"],
                         cwd=x, check=True, stdout=subprocess.PIPE, universal_newlines=True).stdout
    with open(os.path.join(x, "golden", "saturated.txt")) as f:
        return now.split() == f.read().split()


def prepare(path, out, limit):
    """Return (trace path, lines, R lines); with a limit, write the first lines to out."""
    name = os.path.splitext(os.path.basename(path))[0]
    if limit:
        name += f"-first{limit}"
        dst = os.path.join(out, name + ".trace")
        with open(path) as f, open(dst, "w") as g:
            g.writelines(itertools.islice(f, limit))
        path = dst
    n = r = 0
    with open(path) as f:
        for line in f:
            n += 1
            r += " R " in line
    return name, os.path.abspath(path), n, r


def run(x, binary, out, name, trace, lines, width):
    tag = os.path.join(out, f"{name}-w{width}")
    gen = [sys.executable, "configs/aim-multi.py", "--trace", trace, "--ports", "1",
           "--devs-per-port", "1", "--mode", "sat", "--bus-width", str(width),
           "--max-clock", "2000000000", "--log", "/dev/null"]
    with open(tag + ".toml", "w") as f:
        subprocess.run(gen, cwd=x, check=True, stdout=f)
    t0 = time.time()
    with open(tag + ".err", "w") as e:
        rc = subprocess.run(binary + [tag + ".toml"], cwd=x, stdout=subprocess.DEVNULL,
                            stderr=e).returncode
    wall = time.time() - t0
    with open(tag + ".err", errors="replace") as f:
        text = f.read()

    def num(pat, s=text):
        m = re.search(pat, s)
        return float(m.group(1)) if m else float("nan")

    agg = text[text.rfind("* Aggregate"):] if "* Aggregate" in text else ""
    bw = num(r"Bandwidth \(GB/s\): *([0-9.eE+-]+)", agg)
    issued, recv = num(r"Issued packets: *(\d+)"), num(r"received: *(\d+)")
    oor = num(r"out of rng: *(\d+)")
    # The trace reader issues one extra request at end of file, and the device
    # also receives one end-of-trace marker.
    problems = []
    if rc != 0:
        problems.append(f"exit code {rc}")
    if issued != lines + 1:
        problems.append(f"issued {issued:.0f}, expected {lines + 1}")
    if recv != lines + 2:
        problems.append(f"received {recv:.0f}, expected {lines + 2}")
    if oor != 0:
        problems.append(f"out of range {oor:.0f}")
    if not bw > 0:
        problems.append("no bandwidth in the output")
    ms = lines * 64 / bw / 1e6 if bw > 0 else float("nan")
    return dict(trace=name, width=width, ns_per_pkt=WIDTHS.get(width, ""), lines=lines,
                gbps=bw, ms=ms, avg_lat_ns=num(r"Average latency \(ns\): *([0-9.eE+-]+)", agg),
                wall_s=wall, problems="; ".join(problems))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--xerxes", default="~/Xerxes", help="Xerxes checkout with golden/")
    ap.add_argument("--binary", default="build/Xerxes", help="simulator, relative to --xerxes")
    ap.add_argument("--out", default="kv_xerxes_out", help="directory for configs and results")
    ap.add_argument("--lines", type=int, default=0, help="only the first N lines (smoke test)")
    ap.add_argument("--jobs", type=int, default=3, help="simulations to run at the same time")
    ap.add_argument("--skip-golden", action="store_true")
    args = ap.parse_args()

    x = os.path.abspath(os.path.expanduser(args.xerxes))
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    binary = shlex.split(args.binary)
    traces = [os.path.abspath(t) for t in args.traces]

    if not args.skip_golden:
        if not golden_check(x, binary):
            sys.exit("golden-sat: DIFFERENT from golden/saturated.txt; stop and fix this first")
        print("golden-sat: same as Baseline-1", flush=True)

    todo = [prepare(t, out, args.lines) for t in traces]
    info = {n: (k, r) for n, _, k, r in todo}
    with ThreadPoolExecutor(args.jobs) as pool:
        futs = [pool.submit(run, x, binary, out, n, p, k, w)
                for n, p, k, _ in todo for w in WIDTHS]
        res = []
        for f in futs:
            r = f.result()
            res.append(r)
            print(f"{r['trace']} width {r['width']}: {r['gbps']:.2f} GB/s, {r['ms']:.2f} ms, "
                  f"wall {r['wall_s']:.0f} s, {r['problems'] or 'OK'}", flush=True)

    res_csv = os.path.join(out, "results.csv")
    with open(res_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)

    print("\nLink time per batch (ms)")
    print(f"{'trace':28}{'R MB':>8}{'W MB':>8}{'3 ns':>8}{'2 ns':>8}{'1 ns':>8}"
          + "".join(f"{n:>12}" for n, _ in REAL) + "  linear?")
    bad = False
    for n, _, _, _ in todo:
        t = {r["ns_per_pkt"]: r["ms"] for r in res if r["trace"] == n}
        bad |= any(r["problems"] for r in res if r["trace"] == n)
        k, rd = info[n]
        v20 = t[2] + (t[3] - t[2]) * 0.25          # 2.25 ns, between 2 and 3
        v30 = t[1] + (t[2] - t[1]) * 0.125         # 1.125 ns, between 1 and 2
        step1, step2 = t[2] - t[1], t[3] - t[2]
        lin = abs(step1 - step2) <= 0.05 * max(abs(step2), 1e-9)
        print(f"{n:28}{rd * 64 / 1e6:8.1f}{(k - rd) * 64 / 1e6:8.1f}{t[3]:8.2f}{t[2]:8.2f}"
              f"{t[1]:8.2f}{v20:12.2f}{v30:12.2f}  {'yes' if lin else 'NO: not link-bound'}")
    print(f"\nresults -> {res_csv}")
    if bad:
        sys.exit("some runs failed a check (see above); do not use those numbers")


if __name__ == "__main__":
    main()

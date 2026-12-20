#!/usr/bin/env python3
"""Run config-B K/V traces through Xerxes at several link speeds (one device).

For every trace (from kv2trace.py --compact --split) and every link setting it
builds a config with configs/aim-multi.py, runs Xerxes, checks that the run is
complete, and reports how long the batch takes.

--dram picks the memory behind the link: ddr5-4800 (default, 2 DDR5 channels,
64 GiB, kv_tools/ramulator/ddr5_4800_2ch.yaml) or gddr6 (Baseline-1's GDDR6-AiM
device, 16 GiB). The GDDR6 golden check always runs first, because it tells
whether the simulator itself still behaves as it did when Baseline-1 was frozen.
--baseline also records the unloaded and saturated latency of the chosen DRAM.

Why three link settings: Xerxes charges a whole number of ns per packet, and a
64 B read or write is 72 B on the wire (frame_size 8). Real links fall between
whole ns (see REAL), so the script simulates 3, 2 and 1 ns per packet. If the link
is the limit, time grows in proportion to ns per packet; the 1 ns run gives the
floor set by DRAM. The estimate is the larger of the two:

  width 256 bit -> 3 ns, 21.3 GB/s   the frozen Baseline-1 link (2.0 x8, rounded up)
  width 512 bit -> 2 ns, 32.0 GB/s
  width 576 bit -> 1 ns, 64.0 GB/s

The real links use the data rates published for a Type-3 device, which include flit,
CRC/FEC and header slots: Das Sharma et al., "An Introduction to the Compute Express
Link Interconnect" (arXiv 2306.11227), Table 4, 100% reads: 54.0 GB/s for 3.0 x8 with
256 B flits and 53.5 / 2 for 2.0 x8 with 68 B flits. The table has no 100% write row;
the write rates follow its method (15/16 or 0.939 link efficiency, 4 data slots in 5).
Earlier versions of this script used 64 of 72 B (56.9 and 28.4 GB/s, 5-6% too fast).
Not modelled: peer-to-peer, back-invalidation, and the GPU's own PCIe link.
Real 2.0 x8 (PCIe 5.0) devices measure 22-24 GB/s (arXiv 2409.14317, Table 1).

--extra-latency and --queue test whether the result depends on the assumed latency.
The model's unloaded latency is 133 ns; real devices measure 214-394 ns in the same
table. A queue of Q requests cannot move more than Q x 64 B per round trip.

--mapping picks how addresses spread over the DRAM: mop4clxor puts neighbouring
lines in different bank groups, robaracoch (Baseline-1's) fills one bank first.
On DDR5 one bank group alone gives 51.2 GB/s for reads and 25.6 GB/s for writes;
the controller also starts on the next rank early, so runs reached 55 and 45 GB/s.
That is below a CXL 3.0 x8 link, so the choice can decide what the limit is. Report
both ("--mapping both") rather than only the faster one.

Needs patch_xerxes_clock.py applied to the Xerxes checkout. Without it the DRAM
clock advances per simulator event instead of per ns, which fixes every write at
about 8 ns and makes all DRAM times wrong. The script refuses to start without
the patch, and checks in every run that both clocks agree. Only the golden check
uses the old clock, because that is how Baseline-1 was frozen.

--split-rw times a batch's reads and writes separately. Reads hold up the
inference; writes can go out in the background. The device acknowledges a write
on arrival, before DRAM has taken it, but every run ends with one read that waits
for the queued writes, so the time of a W run includes writing them to DRAM. Any
write still not accepted after that is charged at the rate DRAM achieved.
Only the first WRITE_SAMPLE writes are simulated and scaled up, because the
device's backlog of waiting writes gets very slow to simulate when it is long.

Run from anywhere:
  python3 run_xerxes_b.py --xerxes ~/Xerxes --lines 1000000 traces/batch0141.trace   # smoke
  python3 run_xerxes_b.py --xerxes ~/Xerxes traces/batch*.trace                      # full
  python3 run_xerxes_b.py --xerxes ~/Xerxes --split-rw traces/batch0141-cap*.trace   # R and W apart
  python3 run_xerxes_b.py --xerxes ~/Xerxes --split-rw --mapping both traces/batch0141-cap8.trace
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
# ns per 64 B of data, for reads and for writes (sources above)
REAL = (("CXL 2.0 x8", {"R": 64 / 26.75, "W": 64 / (32 * 0.939 * 4 / 5)}),
        ("CXL 3.0 x8", {"R": 64 / 54.0, "W": 64 / (64 * 15 / 16 * 4 / 5)}))
FRAMING_NS = 20                            # Baseline-1's framing time, charged once in each direction
QUEUE = 512                                # Baseline-1's outstanding requests
WRITE_SAMPLE = 100000                      # writes simulated per trace with --split-rw
HERE = os.path.dirname(os.path.abspath(__file__))
DRAMS = {  # name -> (Ramulator config, device capacity in GiB); relative to the Xerxes checkout
    "ddr5-4800": (os.path.join(HERE, "ramulator", "ddr5_4800_2ch.yaml"), 64),
    "gddr6": (os.path.join("configs", "ramulator", "plain.yaml"), 16),
}
MAPPERS = {"mop4clxor": "MOP4CLXOR", "robaracoch": "RoBaRaCoCh"}


def memory_configs(x, out, dram, choice):
    """Write one Ramulator config per address mapping to out; return (label, path, GiB) each."""
    path, cap = DRAMS[dram]
    with open(os.path.join(x, path)) as f:
        text = f.read()
    rx = re.compile(r"(AddrMapper:[ \t]*\n[ \t]*impl:[ \t]*)(\w+)")
    found = rx.findall(text)
    if len(found) != 1:
        sys.exit(f"{path}: expected one AddrMapper, found {len(found)}")
    own = found[0][1]
    names = {"own": [own], "both": list(MAPPERS.values())}.get(choice) or [MAPPERS[choice]]
    res = []
    for name in names:
        dst = os.path.join(out, f"{dram}-{name.lower()}.yaml")
        with open(dst, "w") as f:
            f.write(rx.sub(lambda m: m.group(1) + name, text))
        res.append((f"{dram}-{name.lower()}", dst, cap))
    return res


def generate(x, toml, trace, mem, extra):
    _, cfg, cap = mem
    gen = [sys.executable, "configs/aim-multi.py", "--trace", trace, "--ports", "1",
           "--devs-per-port", "1", "--dev-capacity", str(cap),
           "--max-clock", "2000000000", "--ramulator-config", cfg] + extra
    text = subprocess.run(gen, cwd=x, check=True, stdout=subprocess.PIPE,
                          universal_newlines=True).stdout
    # 0 = memory follows simulated time (patch_xerxes_clock.py)
    text, n = re.subn(r"(?m)^clock_granu = \d+$", "clock_granu = 0", text)
    if n != 1:
        sys.exit("configs/aim-multi.py did not write one clock_granu line")
    with open(toml, "w") as f:
        f.write(text)


def check_patch(x, binary):
    main_cc = os.path.join(x, "main.cc")
    with open(main_cc) as f:
        if "next_event_tick" not in f.read():
            sys.exit(f"Xerxes still has the old memory clock. Run:\n"
                     f"  python3 {os.path.join(HERE, 'patch_xerxes_clock.py')} {x}\n"
                     f"  cmake --build {os.path.join(x, 'build')} --target Xerxes")
    exe = os.path.join(x, binary[0])
    if os.path.isfile(exe) and os.path.getmtime(exe) < os.path.getmtime(main_cc):
        sys.exit("Xerxes is patched but not rebuilt. Run:\n"
                 f"  cmake --build {os.path.join(x, 'build')} --target Xerxes")


def clock_ratio(text):
    """Time the DRAM model ran divided by the simulated time; must be 1."""
    def num(pat):
        m = re.findall(pat, text)
        return float(m[-1]) if m else float("nan")
    gbps = num(r"Bandwidth \(GB/s\): *([0-9.eE+-]+)")
    dram_ns = num(r"ram cycles: *(\d+)") * num(r"tCK = ([0-9.]+) ns")
    return dram_ns * gbps / (num(r"Issued packets: *(\d+)") * 64)


def last_lines(path, n=5):
    """The end of a simulator's stderr, where an exception says what went wrong."""
    with open(path, errors="replace") as f:
        return "".join(f"    {line.rstrip()}\n" for line in f.readlines()[-n:])


def summarize(x, log):
    return subprocess.run([sys.executable, "configs/summarize.py", log], cwd=x, check=True,
                          stdout=subprocess.PIPE, universal_newlines=True).stdout


def baseline(x, binary, out, mem, trace):
    """Unloaded and saturated latency of this DRAM with the trace golden/ uses."""
    dram = mem[0]
    for mode, name in (("unl", "unloaded"), ("sat", "saturated")):
        tag = os.path.join(out, f"{dram}-{name}")
        generate(x, tag + ".toml", trace, mem, ["--mode", mode, "--log", tag + ".csv"])
        with open(tag + ".err", "w") as e:
            rc = subprocess.run(binary + [tag + ".toml"], cwd=x,
                                stdout=subprocess.DEVNULL, stderr=e).returncode
        if rc:
            sys.exit(f"{dram} {name}: the simulator stopped with code {rc}. End of {tag}.err:\n"
                     + last_lines(tag + ".err"))
        with open(tag + ".err", errors="replace") as f:
            ratio = clock_ratio(f.read())
        if not abs(ratio - 1) < 0.02:
            sys.exit(f"{dram} {name}: the memory clock ran {ratio:.2f}x the simulated time")
        text = summarize(x, tag + ".csv")
        with open(tag + ".txt", "w") as f:
            f.write(text)
        print(f"--- {dram} {name} -> {tag}.txt\n{text}", flush=True)


def compare_golden(old, new, tol=0.2):
    """Return (differing line pairs, acceptable).

    Averages may drift by tol ns: one request more or less in 50,002 moves the last
    digit after a rebuild. The request count, percentiles and residual may not.
    """
    a = [line.split() for line in old.splitlines() if line.strip()]
    b = [line.split() for line in new.splitlines() if line.strip()]
    if len(a) != len(b):
        return [(old, new)], False
    num = re.compile(r"-?\d+\.?\d*")
    diffs, ok = [], True
    for p, q in ((" ".join(p), " ".join(q)) for p, q in zip(a, b) if p != q):
        diffs.append((p, q))
        m, n = [float(v) for v in num.findall(p)], [float(v) for v in num.findall(q)]
        ok &= (not p.startswith(("requests", "p50", "residual"))
               and num.sub("", p) == num.sub("", q)
               and all(abs(u - v) <= tol + 1e-9 for u, v in zip(m, n)))
    return diffs, ok


def golden_check(x, binary):
    """Baseline-1 must still reproduce before any new number is trusted."""
    subprocess.run(binary + ["golden/golden-sat.toml"], cwd=x, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    now = summarize(x, "output/golden-sat.csv")
    with open(os.path.join(x, "golden", "saturated.txt")) as f:
        return compare_golden(f.read(), now)


def prepare(path, out, limit, split):
    """Return the runs a trace needs: dicts of name, path, kind, lines to simulate, total lines."""
    name = os.path.splitext(os.path.basename(path))[0]
    if not split:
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
        return [dict(name=name, path=os.path.abspath(path), kind="RW", lines=n, total=n, reads=r)]

    parts = []
    for kind, cap in (("R", limit), ("W", min(limit or WRITE_SAMPLE, WRITE_SAMPLE))):
        dst = os.path.join(out, f"{name}-{kind}.trace")
        n = total = 0
        with open(path) as f, open(dst, "w") as g:
            for line in f:
                if (" R " in line) == (kind == "R"):
                    total += 1
                    if not cap or n < cap:
                        g.write(line)
                        n += 1
        if n:
            parts.append(dict(name=f"{name}-{kind}", path=dst, kind=kind, lines=n, total=total,
                              reads=total if kind == "R" else 0))
    return parts


def run(x, binary, out, mem, part, width, queue, extra):
    name, trace, lines = part["name"], part["path"], part["lines"]
    tag = os.path.join(out, f"{name}-{mem[0]}-w{width}"
                       + (f"-q{queue}-lat{extra}" if (queue, extra) != (QUEUE, 0) else ""))
    generate(x, tag + ".toml", trace, mem,
             ["--mode", "sat", "--bus-width", str(width), "--log", "/dev/null", "--q-capacity", str(queue),
              "--framing-time", str(FRAMING_NS + extra // 2)])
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
        problems.append(f"exit code {rc}: " + " ".join(last_lines(tag + ".err", 2).split()))
    if issued != lines + 1:
        problems.append(f"issued {issued:.0f}, expected {lines + 1}")
    if recv != lines + 2:
        problems.append(f"received {recv:.0f}, expected {lines + 2}")
    if oor != 0:
        problems.append(f"out of range {oor:.0f}")
    if not bw > 0:
        problems.append("no bandwidth in the output")
    ratio = clock_ratio(text)
    if not abs(ratio - 1) < 0.02:
        problems.append(f"memory clock ran {ratio:.2f}x the simulated time")
    ms = lines * 64 / bw / 1e6 if bw > 0 else float("nan")
    # Writes acknowledged to the host but still refused by DRAM when the run ended.
    left = num(r"ram retry: *(\d+)")
    if part["kind"] == "W" and 0 < left < lines:
        ms *= lines / (lines - left)
        bw *= (lines - left) / lines
    elif part["kind"] == "RW" and left > 0.001 * lines:
        problems.append(f"{left:.0f} writes had not reached DRAM; use --split-rw")
    ms *= part["total"] / lines
    return dict(trace=name, memory=mem[0], queue=queue, extra_latency_ns=extra, width=width,
                ns_per_pkt=WIDTHS.get(width, ""), lines=lines,
                total_lines=part["total"], writes_left=left, clock_ratio=ratio,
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
    ap.add_argument("--split-rw", action="store_true",
                    help="time reads and writes separately; --lines then applies to each, and "
                         "times are scaled to the whole batch")
    ap.add_argument("--jobs", type=int, default=3, help="simulations to run at the same time")
    ap.add_argument("--dram", choices=sorted(DRAMS), default="ddr5-4800")
    ap.add_argument("--mapping", choices=["own", "both"] + sorted(MAPPERS), default="own",
                    help="address mapping; own = the one in the DRAM's config (default)")
    ap.add_argument("--widths", default=",".join(str(w) for w in WIDTHS),
                    help="bus widths to simulate; 256,576 is enough for the CXL estimates")
    ap.add_argument("--queue", default=str(QUEUE), help="outstanding requests, comma list")
    ap.add_argument("--extra-latency", default="0", help="ns added to every round trip, comma list of even numbers")
    ap.add_argument("--baseline", action="store_true",
                    help="also record this DRAM's unloaded and saturated latency")
    ap.add_argument("--baseline-trace", default="traces/BTree-mini.trace",
                    help="trace for --baseline, relative to --xerxes")
    ap.add_argument("--skip-golden", action="store_true")
    args = ap.parse_args()
    widths, queues, extras = ([int(v) for v in t.split(",")] for t in (args.widths, args.queue, args.extra_latency))
    if not {256, 576} <= set(widths) <= set(WIDTHS) or min(queues) < 1 or any(e < 0 or e % 2 for e in extras):
        ap.error("--widths needs 256 and 576; --queue at least 1; --extra-latency even numbers")

    x = os.path.abspath(os.path.expanduser(args.xerxes))
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    binary = shlex.split(args.binary)
    traces = [os.path.abspath(t) for t in args.traces]

    check_patch(x, binary)
    if not args.skip_golden:
        diffs, ok = golden_check(x, binary)
        for old, new in diffs:
            print(f"  golden: {old}\n  now:    {new}")
        if not ok:
            sys.exit("golden-sat: DIFFERENT from golden/saturated.txt; stop and fix this first")
        print("golden-sat: same as Baseline-1" + (" (averages within 0.2 ns)" if diffs else ""),
              flush=True)
    mems = memory_configs(x, out, args.dram, args.mapping)
    if args.baseline:
        for mem in mems:
            baseline(x, binary, out, mem, args.baseline_trace)

    todo = [p for t in traces for p in prepare(t, out, args.lines, args.split_rw)]
    with ThreadPoolExecutor(args.jobs) as pool:
        futs = [pool.submit(run, x, binary, out, mem, p, w, q, e)
                for p in todo for mem in mems for q in queues for e in extras for w in widths]
        res = []
        for f in futs:
            r = f.result()
            res.append(r)
            vary = (f" queue {r['queue']} +{r['extra_latency_ns']} ns" if (len(queues), len(extras)) != (1, 1)
                    or (queues, extras) != ([QUEUE], [0]) else "")
            print(f"{r['trace']} {r['memory']}{vary} width {r['width']}: {r['gbps']:.2f} GB/s, {r['ms']:.2f} ms, "
                  f"wall {r['wall_s']:.0f} s, {r['problems'] or 'OK'}", flush=True)

    res_csv = os.path.join(out, "results.csv")
    with open(res_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)

    print(f"\nTime per batch (ms), {args.dram}. CXL columns: estimate and what limits it")
    print(f"{'trace':26}{'mapping':>11}{'queue':>6}{'+ns':>5}{'R MB':>8}{'W MB':>8}"
          + "".join(f"{WIDTHS[w]:>5} ns" for w in widths) + "".join(f"{n:>18}" for n, _ in REAL))
    for p, (mem, _, _), q, e in itertools.product(todo, mems, queues, extras):
        n, k, rd = p["name"], p["total"], p["reads"]
        t = {r["ns_per_pkt"]: r["ms"] for r in res
             if (r["trace"], r["memory"], r["queue"], r["extra_latency_ns"]) == (n, mem, q, e)}
        cells = ""
        for _, rate in REAL:
            link, floor = t[3] * rate["W" if p["kind"] == "W" else "R"] / 3, t[1]
            why = "link" if link >= floor else "DRAM" if (q, e) == (QUEUE, 0) else "floor"
            cells += f"{max(link, floor):>11.2f} {why:<6}"
        print(f"{n:26}{mem[len(args.dram) + 1:]:>11}{q:6d}{e:5d}{rd * 64 / 1e6:8.1f}{(k - rd) * 64 / 1e6:8.1f}"
              + "".join(f"{t[WIDTHS[w]]:8.2f}" for w in widths) + cells)
        ideal = k * 3e-6
        if abs(t[3] / ideal - 1) > 0.02 and rd in (0, k):
            print(f"  note: the 3 ns run is not link-bound ({t[3]:.2f} ms, link alone {ideal:.2f});"
                  " something else limits every speed here")
    if (queues, extras) != ([QUEUE], [0]):
        print("floor: the 1 ns run, limited by DRAM or by queue x 64 B per round trip")
    for p in todo:
        if p["lines"] < p["total"]:
            print(f"{p['name']}: scaled from the first {p['lines']} of {p['total']} lines")
    bad = any(r["problems"] for r in res)
    print(f"\nresults -> {res_csv}")
    if bad:
        sys.exit("some runs failed a check (see above); do not use those numbers")


if __name__ == "__main__":
    main()

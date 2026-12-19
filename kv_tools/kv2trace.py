#!/usr/bin/env python3
"""Turn a KV_TRACE log (config B, K/V in host memory standing in for CXL) into
a Xerxes memory trace.

The log (written by stu.py when KV_TRACE=<path> is set) records logical K/V
transfers only: which entry, which layer, which rows, read or write. It holds
no addresses, because pinned host pointers say nothing about where the K/V
would sit on a CXL device. This script is where placement is decided:

  * Every host entry (eid) gets one contiguous region, allocated in the order
    the entries were created and aligned to --align bytes. Its capacity is the
    one the run used (rows incl. headroom), so appends stay inside it.
  * A region holds K then V, each laid out [layer][row][dim] like the
    [L, cap, dim] tensors in the run. One row of one layer is dim * elem bytes
    (512 * 2 = 1 KiB here) = 16 Xerxes lines of 64 B.
  * --devices N > 1 interleaves the address space over N devices every --gran
    bytes and places device d at d * --dev-cap, so a Xerxes build that picks
    the endpoint by address range sends each line to its device.

Events become lines in log order, which is the order the copies were issued:

  R  read  CXL->GPU  one layer of one user: K rows, then V rows      -> "R"
  W  write GPU->CXL  rows [r0, r1) of every layer: per layer K, V    -> "W"
  G  regrow copy inside CXL (host memcpy): read old, write new      -> "R"/"W"
                     alternating per line
  P/Q/N/M/CLEAR      bookkeeping, no lines

Ticks are 0 so that the requester's issue_delay and q_capacity set the pace:
the trace answers "how long do these bytes take on the link". Absolute ticks
from the log are not used, because Xerxes jumps its clock to any nonzero tick
and host timestamps are not DMA times.

Only events after the last CLEAR are used (the official run) unless
--include-warmup is given. Batches are numbered 0.. in official-run order.

Checks (exit status 1 if one fails):
  * R bytes == h2d_bytes and W bytes == d2h_bytes from the run's stats line
    (pass --stats "<the kv-cache line>" or --h2d/--d2h).
  * lines * 64 == bytes for every event (holds when rows are 64 B multiples).

Examples:
  # summary and checks only, no trace written
  python kv2trace.py kv_trace_b_pf0.csv --stats "$(grep 'kv-cache hit=' run.log)"
  # batches 0-9 into one trace
  python kv2trace.py kv_trace_b_pf0.csv --batches 0:10 -o b_pf0_b0-9.trace
  # one file per batch for batches 50, 100, 150
  python kv2trace.py kv_trace_b_pf0.csv --batches 50,100,150 --split traces_b_pf0/
"""

import argparse
import csv
import os
import re
import sys
from collections import OrderedDict, defaultdict

LINE = 64  # Xerxes block_size


def parse_batches(spec, n):
    if not spec:
        return list(range(n))
    out = []
    for part in spec.split(","):
        if ":" in part:
            a, b = part.split(":")
            out.extend(range(int(a or 0), int(b or n)))
        else:
            out.append(int(part))
    bad = [b for b in out if not 0 <= b < n]
    if bad:
        sys.exit(f"batches out of range 0..{n - 1}: {bad[:5]}")
    return sorted(set(out))


def parse_stats(line):
    got = dict(re.findall(r"(\w+)=(\d+)", line or ""))
    return (int(got["h2d_bytes"]) if "h2d_bytes" in got else None,
            int(got["d2h_bytes"]) if "d2h_bytes" in got else None)


class Layout:
    """Region of each entry and the device interleave."""

    def __init__(self, L, dk, dv, esize, align, devices, gran, dev_cap):
        self.L, self.dk, self.dv, self.es = L, dk, dv, esize
        self.align, self.devices, self.gran, self.dev_cap = align, devices, gran, dev_cap
        self.region = {}       # eid -> (base, cap)
        self.top = 0
        self.anon = 0          # regions made for writes with no usable entry

    def alloc(self, cap):
        base = self.top
        size = self.L * cap * (self.dk + self.dv) * self.es
        self.top += (size + self.align - 1) // self.align * self.align
        return base

    def add(self, eid, cap):
        self.region[eid] = (self.alloc(cap), cap)

    def get(self, eid, rows_needed):
        r = self.region.get(eid)
        if r is None or r[1] < rows_needed:
            self.anon += 1
            return (self.alloc(rows_needed), rows_needed)
        return r

    def k_off(self, cap, layer, row):
        return (layer * cap + row) * self.dk * self.es

    def v_off(self, cap, layer, row):
        return self.L * cap * self.dk * self.es + (layer * cap + row) * self.dv * self.es

    def phys(self, a):
        if self.devices == 1:
            return a
        g = a // self.gran
        dev = g % self.devices
        local = (g // self.devices) * self.gran + a % self.gran
        return dev * self.dev_cap + local


def blocks(start, nbytes):
    """64 B line addresses covering [start, start + nbytes)."""
    a = start - start % LINE
    end = start + nbytes
    return range(a, end, LINE)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", help="KV_TRACE csv written by the run")
    ap.add_argument("-o", "--out", help="trace file for all selected batches")
    ap.add_argument("--split", help="directory: one trace file per selected batch")
    ap.add_argument("--batches", help="official-run batch numbers, e.g. 0:10 or 5,50,100 "
                                      "(default: all; only matters with -o/--split)")
    ap.add_argument("--summary", help="per-batch summary csv (default: <log>.summary.csv)")
    ap.add_argument("--stats", help="the run's 'kv-cache hit=... h2d_bytes=... d2h_bytes=...' line")
    ap.add_argument("--h2d", type=int, help="expected h2d_bytes (overrides --stats)")
    ap.add_argument("--d2h", type=int, help="expected d2h_bytes (overrides --stats)")
    ap.add_argument("--include-warmup", action="store_true",
                    help="keep events before the last CLEAR")
    ap.add_argument("--align", type=int, default=4096, help="region alignment in bytes")
    ap.add_argument("--devices", type=int, default=1, help="CXL devices to interleave over")
    ap.add_argument("--gran", type=int, default=256, help="interleave granularity in bytes")
    ap.add_argument("--dev-cap", type=int, default=16 << 30,
                    help="bytes per device; device d starts at d * dev-cap")
    args = ap.parse_args()

    with open(args.log, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("empty log")

    shape = [r for r in rows if r["kind"] == "M"]
    if not shape:
        sys.exit("no M row: the run never moved K/V (was KV_STORE=host?)")
    m = shape[-1]
    L, dk, dv, es = int(m["layer"]), int(m["r0"]), int(m["r1"]), int(m["aux"])

    clears = [i for i, r in enumerate(rows) if r["kind"] == "CLEAR"]
    if clears and not args.include_warmup:
        rows = rows[clears[-1] + 1:]
    elif not clears:
        print("warning: no CLEAR row; using every event (warmup included)", file=sys.stderr)

    # Batch numbers in official-run order (first P row of each batch id).
    order = OrderedDict()
    for r in rows:
        if r["kind"] == "P":
            order.setdefault(int(r["batch"]), len(order))
    nb = len(order)
    sel = set(parse_batches(args.batches, nb))
    want_lines = bool(args.out or args.split)

    lay = Layout(L, dk, dv, es, args.align, args.devices, args.gran, args.dev_cap)
    row_k, row_v = dk * es, dv * es

    per = defaultdict(lambda: defaultdict(int))  # batch no -> counters
    tot = defaultdict(int)
    misaligned = 0

    out_all = open(args.out, "w") if args.out else None
    if args.split:
        os.makedirs(args.split, exist_ok=True)
    cur_file, cur_b = None, None

    def sink(b):
        nonlocal cur_file, cur_b
        if out_all is not None:
            return out_all
        if cur_b != b:
            if cur_file is not None:
                cur_file.close()
            cur_file = open(os.path.join(args.split, f"batch{b:04d}.trace"), "w")
            cur_b = b
        return cur_file

    def emit(f, op, start, nbytes):
        nonlocal misaligned
        lines = blocks(start, nbytes)
        if len(lines) * LINE != nbytes:
            misaligned += 1
        if f is not None:
            ph = lay.phys
            f.write("".join(f"{ph(a):#x} {op} 0\n" for a in lines))
        return len(lines)

    for r in rows:
        kind = r["kind"]
        if kind == "N":
            lay.add(int(r["eid"]), int(r["aux"]))
            continue
        if kind not in ("P", "Q", "R", "W", "G"):
            continue
        b = order.get(int(r["batch"]))
        if b is None:
            continue  # event of a batch planned before the CLEAR
        c = per[b]
        f = sink(b) if (want_lines and b in sel) else None
        r0, r1 = int(r["r0"]), int(r["r1"])

        if kind == "P":
            c["users"] += 1
            c["hits"] += 1 if r0 > 0 else 0
            c["cached_rows"] += r0
            c["seq_rows"] += r1
        elif kind == "Q":
            c["candidates"] += int(r["aux"])
        elif kind == "R":
            base, cap = lay.get(int(r["eid"]), r1)
            layer, n = int(r["layer"]), r1 - r0
            c["r_bytes"] += n * (row_k + row_v)
            c["lines"] += emit(f, "R", base + lay.k_off(cap, layer, r0), n * row_k)
            c["lines"] += emit(f, "R", base + lay.v_off(cap, layer, r0), n * row_v)
        elif kind == "W":
            base, cap = lay.get(int(r["eid"]), r1)
            n = r1 - r0
            c["w_bytes"] += n * L * (row_k + row_v)
            c["w_" + r["aux"]] += 1
            for layer in range(L):
                c["lines"] += emit(f, "W", base + lay.k_off(cap, layer, r0), n * row_k)
                c["lines"] += emit(f, "W", base + lay.v_off(cap, layer, r0), n * row_v)
        elif kind == "G":
            src, scap = lay.get(int(r["aux"]), r1)
            dst, dcap = lay.get(int(r["eid"]), r1)
            n = r1 - r0
            c["g_bytes"] += n * L * (row_k + row_v)
            for layer in range(L):
                for off_fn, rb in ((lay.k_off, row_k), (lay.v_off, row_v)):
                    s = blocks(src + off_fn(scap, layer, r0), n * rb)
                    d = blocks(dst + off_fn(dcap, layer, r0), n * rb)
                    if f is not None:
                        ph = lay.phys
                        f.write("".join(f"{ph(a):#x} R 0\n{ph(w):#x} W 0\n"
                                        for a, w in zip(s, d)))
                    c["lines"] += len(s) + len(d)

    if out_all is not None:
        out_all.close()
    if cur_file is not None:
        cur_file.close()

    keys = ["users", "hits", "candidates", "cached_rows", "seq_rows", "r_bytes", "w_bytes",
            "g_bytes", "lines", "w_new", "w_app", "w_grow", "w_dup", "w_lost"]
    summ = args.summary or args.log + ".summary.csv"
    with open(summ, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch"] + keys)
        for b in range(nb):
            w.writerow([b] + [per[b][k] for k in keys])
            for k in keys:
                tot[k] += per[b][k]

    gib = 1 << 30
    print(f"shape: L={L} dk={dk} dv={dv} elem={es} B  -> {L * (row_k + row_v)} B per token")
    print(f"batches={nb} users={tot['users']} hits={tot['hits']} candidates={tot['candidates']}")
    print(f"R bytes={tot['r_bytes']} ({tot['r_bytes'] / gib:.2f} GiB)  "
          f"W bytes={tot['w_bytes']} ({tot['w_bytes'] / gib:.2f} GiB)  "
          f"G bytes={tot['g_bytes']}")
    print(f"W cases: new={tot['w_new']} app={tot['w_app']} grow={tot['w_grow']} "
          f"dup={tot['w_dup']} lost={tot['w_lost']}")
    print(f"entries={len(lay.region)} address space={lay.top / gib:.2f} GiB "
          f"anonymous regions={lay.anon}")
    if lay.top > args.devices * args.dev_cap:
        print(f"warning: {lay.top / gib:.2f} GiB of regions exceed {args.devices} x "
              f"{args.dev_cap / gib:.0f} GiB; raise --devices or --dev-cap, or Xerxes "
              f"will wrap addresses", file=sys.stderr)
    nsel = len(sel) if want_lines else 0
    print(f"lines (all batches)={tot['lines']}  selected batches={nsel}  "
          f"summary -> {summ}")

    h2d, d2h = parse_stats(args.stats)
    h2d = args.h2d if args.h2d is not None else h2d
    d2h = args.d2h if args.d2h is not None else d2h
    ok = True
    for name, got, exp in (("h2d", tot["r_bytes"], h2d), ("d2h", tot["w_bytes"], d2h)):
        if exp is None:
            print(f"check {name}: skipped (no expected value)")
        elif got == exp:
            print(f"check {name}: PASS ({got})")
        else:
            print(f"check {name}: FAIL trace={got} run={exp} diff={got - exp}")
            ok = False
    if misaligned:
        print(f"check 64 B alignment: FAIL ({misaligned} ranges are not 64 B multiples)")
        ok = False
    else:
        print("check 64 B alignment: PASS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

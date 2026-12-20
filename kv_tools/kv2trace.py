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
  * --compact gives addresses only to the entries the selected batches touch.
    With --split every batch then starts at address 0, so one batch (at most
    ~10 users, about 1 GiB) fits one 16 GiB device. Sizes, order and the layout
    inside an entry do not change; only the region base addresses do.

  * --capacity G replays the log with room for only G GiB of K/V (see replay()).
    A user whose K/V was evicted becomes a miss: no reads, and the whole sequence
    is written again. Evicted data is dropped, not copied, so it costs no lines.
    Several values (8,16,24) give one table and, with --split, one set of files
    each, named batchNNNN-capG.trace. The address map does not reuse evicted
    space, so write traces with --split --compact.
  * --config-c also writes what config C needs, where a PNM next to the K/V computes
    the attention of every hit user (see config_c()): a link trace with q going in and
    the result coming out, and a work list for kv_tools/pnm/run_pnm_c.py.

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
  * --capacity: with unlimited room the replay reproduces the log event by event,
    and at every capacity R + W bytes equal the requested rows (each row of a
    request is either read or written, unless another batch stored it meanwhile).

Examples:
  # summary and checks only, no trace written
  python kv2trace.py kv_trace_b_pf0.csv --stats "$(grep 'kv-cache hit=' run.log)"
  # batches 0-9 into one trace
  python kv2trace.py kv_trace_b_pf0.csv --batches 0:10 -o b_pf0_b0-9.trace
  # one file per batch for batches 50, 100, 150
  python kv2trace.py kv_trace_b_pf0.csv --batches 50,100,150 --split traces_b_pf0/ --compact
  # hit rate and traffic if the CXL device held only 8, 16 or 24 GiB of K/V
  python kv2trace.py kv_trace_b_pf0.csv --capacity 8,16,24
  # the same batch for config B and config C
  python kv2trace.py kv_trace_b_pf0.csv --capacity 8,16,24 --batches 141 --compact --split traces --config-c
"""

import argparse
import csv
import json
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

    def __init__(self, L, dk, dv, esize, align, devices, gran, dev_cap, caps=None):
        self.caps = caps       # --compact: eid -> capacity, regions made on first use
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
        if r is None and self.caps is not None and eid in self.caps:
            self.add(eid, self.caps[eid])
            r = self.region[eid]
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


class Entry:
    __slots__ = ("eid", "n", "cap")

    def __init__(self, eid, n, cap):
        self.eid, self.n, self.cap = eid, n, cap


def replay(rows, row_bytes, limit, headroom, count_headroom=False):
    """The log's events as they would be with `limit` bytes of K/V storage.

    Follows KVCache.plan / _update_host / _evict in stu.py: LRU per user, look-up
    at the P row, insert and evict at the W row, entries a batch planned with stay
    readable until it finishes. The order of events is the logged run's. A real
    run with less room also recomputes more, which shifts how batches overlap.

    Returns (rows, stats).
    """
    cache = OrderedDict()      # uid -> Entry, least recently used first
    out, plans, pending = [], {}, defaultdict(list)
    last = {r["batch"]: i for i, r in enumerate(rows)}
    logged = {(r["batch"], r["uid"]) for r in rows if r["kind"] == "W"}
    prepared = set()
    st = dict(evictions=0, peak=0, peak_alloc=0, rows=0)   # rows: to read or write
    used = alloc = eids = 0

    def size(e):
        return (e.cap if count_headroom else e.n) * row_bytes

    def put(uid, e):
        nonlocal used, alloc
        old = cache.pop(uid, None)
        if old is not None:
            used, alloc = used - size(old), alloc - old.cap * row_bytes
        cache[uid] = e
        used, alloc = used + size(e), alloc + e.cap * row_bytes
        while limit is not None and used > limit and len(cache) > 1:
            _, ev = cache.popitem(last=False)
            used, alloc = used - size(ev), alloc - ev.cap * row_bytes
            st["evictions"] += 1
        st["peak"], st["peak_alloc"] = max(st["peak"], used), max(st["peak_alloc"], alloc)

    def write(r, uid, start, end, base):
        nonlocal used, eids

        def ev(kind, eid, r0, r1, aux):
            out.append(dict(r, kind=kind, uid=uid, eid=eid, layer=-1, r0=r0, r1=r1, aux=aux))

        old = cache.get(uid)
        if old is not None and old.n >= end:
            return ev("W", old.eid, start, end, "dup")
        if start:
            if old is not None and old.n >= start:
                base = old
            if base is None or base.n < start:
                return ev("W", base.eid if base else -1, start, end, "lost")
            if base is old and old.cap >= end:
                ev("W", old.eid, start, end, "app")
                # In place: batches that planned with this entry keep seeing it.
                used -= size(old)
                old.n = end
                used += size(old)
                return put(uid, old)
        eids += 1
        new = Entry(eids, end, int(end * (1 + headroom)) + 1)
        ev("N", new.eid, 0, 0, new.cap)
        if start:
            ev("G", new.eid, 0, start, base.eid)
        ev("W", new.eid, start, end, "grow" if start else "new")
        put(uid, new)

    for i, r in enumerate(rows):
        kind, b, uid = r["kind"], r["batch"], r["uid"]
        if b in pending and b not in prepared and (kind == "W" or last[b] == i):
            # _prepare_host: before a batch stores anything, drop users with nothing new.
            prepared.add(b)
            todo = []
            for x in pending[b]:
                u, n, end, _ = x
                if (b, u) in logged or end > (cache[u].n if u in cache else 0):
                    todo.append(x)
                else:
                    st["rows"] -= end - n
            pending[b] = todo
        if kind == "P":
            end, e = int(r["r1"]), cache.get(uid)
            n = min(e.n, end) if e is not None else 0
            if e is not None:
                cache.move_to_end(uid)
            plans[b, uid] = (n, e)
            pending[b].append((uid, n, end, e))
            st["rows"] += end
            out.append(dict(r, eid=e.eid if e else -1, r0=n))
        elif kind == "R":
            n, e = plans.get((b, uid), (0, None))
            if n:
                out.append(dict(r, eid=e.eid, r1=n))
        elif kind == "W":
            k = next((k for k, x in enumerate(pending[b]) if x[0] == uid), None)
            if k is not None:
                _, n, end, e = pending[b].pop(k)
                write(r, uid, n, end, e)
        elif kind not in ("N", "G"):
            out.append(r)
        if last[b] == i:
            # Writes the logged run did not need, because its cache still had the rows.
            for u, n, end, e in pending.pop(b, []):
                write(r, u, n, end, e)
    return out, st


def same_events(a, b):
    """(rows that differ, rows compared) per batch, with entries renamed by first use."""
    def keys(rows):
        planned = {r["batch"] for r in rows if r["kind"] == "P"}
        names, got = {}, defaultdict(list)
        for r in rows:
            if r["kind"] == "N" and r["batch"] in planned:
                names[str(r["eid"])] = len(names)
        for r in rows:
            if r["kind"] in "PRWNG" and r["batch"] in planned:
                aux = names.get(str(r["aux"])) if r["kind"] == "G" else r["aux"]
                got[r["batch"]].append(tuple(str(x) for x in (
                    r["kind"], r["uid"], names.get(str(r["eid"])), r["layer"], r["r0"], r["r1"], aux)))
        return got
    x, y = keys(a), keys(b)
    diff = sum(sum(p != q for p, q in zip(x[k], y[k])) + abs(len(x[k]) - len(y[k]))
               for k in set(x) | set(y))
    return diff, sum(len(v) for v in x.values())


def config_c(args, rows, shape, order, sel, tag):
    """Config C's link trace (batchNNNN-C.trace) and PNM work list (batchNNNN-C.json) per batch.

    Per layer, a hit user sends q for the rows the cache does not cover (new history rows
    and all candidates) plus K and V of the new history rows, and gets one output row back
    for each q row. The K/V read of config B never crosses the link. Writes of a layer come
    first, then its reads. Users that miss are left out: the GPU computes them, and their
    K/V is written to CXL in the background, the same as in config B.
    """
    L, dk, dv, es = shape
    if dk != dv or dk % args.heads:
        sys.exit(f"--config-c needs dk == dv, a multiple of --heads (got {dk}, {dv}, {args.heads})")
    users, cand = defaultdict(list), {}
    for r in rows:
        b = order.get(int(r["batch"]))
        if r["kind"] == "P" and b in sel:
            users[b].append((r["uid"], int(r["r0"]), int(r["r1"])))
        elif r["kind"] == "Q" and b in sel:
            cand[b, r["uid"]] = int(r["aux"])
    for b in sorted(sel):
        lay = Layout(L, dk, dv, es, args.align, args.devices, args.gran, args.dev_cap)
        name = os.path.join(args.split, f"batch{b:04d}{tag}-C")
        work, place = [], []
        for uid, r0, r1 in users[b]:
            if not r0:
                continue
            if (b, uid) not in cand:
                sys.exit(f"batch {b}: no Q row for user {uid}; --config-c needs the number of candidates")
            q = r1 - r0 + cand[b, uid]
            work.append(dict(uid=uid, q_rows=q, kv_rows=r1, cached_rows=r0))
            place.append((lay.alloc(r1), lay.alloc(q)))   # K/V, then q and outputs of all layers
        sent = got = 0
        if work:
            with open(name + ".trace", "w", newline="\n") as f:
                def put(op, start, nbytes):
                    f.write("".join(f"{lay.phys(a):#x} {op} 0\n" for a in blocks(start, nbytes)))
                    return nbytes
                for layer in range(L):
                    for w, (kv, io) in zip(work, place):
                        n, r0, q = w["kv_rows"], w["cached_rows"], w["q_rows"]
                        sent += put("W", kv + lay.k_off(n, layer, r0), (n - r0) * dk * es)
                        sent += put("W", kv + lay.v_off(n, layer, r0), (n - r0) * dv * es)
                        sent += put("W", io + lay.k_off(q, layer, 0), q * dk * es)
                    for w, (_, io) in zip(work, place):
                        got += put("R", io + lay.v_off(w["q_rows"], layer, 0), w["q_rows"] * dv * es)
            with open(name + ".json", "w", newline="\n") as f:
                json.dump(dict(batch=b, layers=L, heads=args.heads, dim=dk // args.heads, elem_bytes=es,
                               users_in_batch=len(users[b]), sent_bytes=sent, received_bytes=got, users=work),
                          f, indent=1)
        kept = sum(w["cached_rows"] for w in work) * L * (dk + dv) * es
        print(f"  batch {b} config C: {len(work)} hits, to CXL {sent / 1e6:.1f} MB, back {got / 1e6:.1f} MB, "
              f"K/V read inside the device instead of over the link {kept / 1e6:.1f} MB"
              + (f" -> {name}.trace, .json" if work else ""))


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
    ap.add_argument("--compact", action="store_true",
                    help="give addresses only to entries the selected batches touch; "
                         "with --split every batch starts at address 0")
    ap.add_argument("--capacity", help="GiB of K/V the device can hold, e.g. 16 or 8,16,24. "
                                       "Counts valid rows, like KV_MAX_GB in the run")
    ap.add_argument("--count-headroom", action="store_true",
                    help="--capacity also counts the spare rows reserved for appends, "
                         "i.e. the space a real device must have")
    ap.add_argument("--headroom", type=float, default=0.25, help="KV_HEADROOM of the run")
    ap.add_argument("--config-c", action="store_true",
                    help="with --split: also write config C's link trace and PNM work list")
    ap.add_argument("--heads", type=int, default=4, help="attention heads, for --config-c")
    args = ap.parse_args()
    if args.config_c and not args.split:
        ap.error("--config-c needs --split")

    with open(args.log, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("empty log")

    shape = [r for r in rows if r["kind"] == "M"]
    if not shape:
        sys.exit("no M row: the run never moved K/V (was KV_STORE=host?)")
    m = shape[-1]
    shape = int(m["layer"]), int(m["r0"]), int(m["r1"]), int(m["aux"])

    clears = [i for i, r in enumerate(rows) if r["kind"] == "CLEAR"]
    if clears and not args.include_warmup:
        rows = rows[clears[-1] + 1:]
    elif not clears:
        print("warning: no CLEAR row; using every event (warmup included)", file=sys.stderr)

    h2d, d2h = parse_stats(args.stats)
    h2d = args.h2d if args.h2d is not None else h2d
    d2h = args.d2h if args.d2h is not None else d2h
    if not args.capacity:
        sys.exit(0 if convert(args, rows, shape, h2d, d2h)[0] else 1)

    caps = [float(x) for x in args.capacity.split(",")]
    if args.out and len(caps) > 1:
        sys.exit("several capacities need --split, not -o")
    L, dk, dv, es = shape
    row_bytes = L * (dk + dv) * es
    print("=== the run as logged")
    ok = convert(args, rows, shape, h2d, d2h, write=False)[0]
    diff, n = same_events(rows, replay(rows, row_bytes, None, args.headroom)[0])
    print(f"check replay (unlimited room == log): "
          f"{'PASS' if not diff else 'FAIL'} ({n - diff} of {n} events equal)")
    if diff:
        sys.exit("The replay does not reproduce this log, so --capacity would be wrong. Did the run "
                 "itself evict (KV_MAX_GB), or use another KV_HEADROOM (see --headroom)?")
    table = []
    for g in caps:
        print(f"\n=== {g:g} GiB of K/V")
        new, st = replay(rows, row_bytes, g * 2**30, args.headroom, args.count_headroom)
        good, t = convert(args, new, shape, None, None, tag=f"-cap{g:g}",
                          total=st["rows"] * row_bytes)
        ok &= good
        table.append((g, t, st))
    nb = len({r["batch"] for r in rows if r["kind"] == "P"})
    print(f"\n{'GiB':>6}{'hit rate':>10}{'evictions':>11}{'R MB/batch':>12}{'W MB/batch':>12}"
          f"{'regrow MB':>11}{'peak GiB':>10}{'with headroom':>15}")
    for g, t, st in table:
        print(f"{g:6g}{t['hits'] / t['users']:10.1%}{st['evictions']:11d}"
              f"{t['r_bytes'] / nb / 1e6:12.1f}{t['w_bytes'] / nb / 1e6:12.1f}"
              f"{t['g_bytes'] / 1e6:11.1f}{st['peak'] / 2**30:10.2f}{st['peak_alloc'] / 2**30:15.2f}")
    sys.exit(0 if ok else 1)


def convert(args, rows, shape, h2d, d2h, tag="", write=True, total=None):
    """Count, check and (if write) emit the lines of `rows`. Returns (ok, totals)."""
    L, dk, dv, es = shape

    # Batch numbers in official-run order (first P row of each batch id).
    order = OrderedDict()
    for r in rows:
        if r["kind"] == "P":
            order.setdefault(int(r["batch"]), len(order))
    nb = len(order)
    sel = set(parse_batches(args.batches, nb))
    want_lines = write and bool(args.out or args.split)

    caps = {} if args.compact else None

    def new_layout():
        return Layout(L, dk, dv, es, args.align, args.devices, args.gran, args.dev_cap, caps)

    shared = new_layout()      # one address space, unless --compact --split
    layouts = {}               # batch no -> Layout (--compact --split only)
    entries = 0
    row_k, row_v = dk * es, dv * es

    per = defaultdict(lambda: defaultdict(int))  # batch no -> counters
    tot = defaultdict(int)
    misaligned = 0

    out_all = open(args.out, "w", newline="\n") if want_lines and args.out else None
    if want_lines and args.split:
        os.makedirs(args.split, exist_ok=True)
    files = {}  # batch no -> open file; batches overlap in the log, so keep all open

    def sink(b):
        if out_all is not None:
            return out_all
        if b not in files:
            files[b] = open(os.path.join(args.split, f"batch{b:04d}{tag}.trace"),
                            "w", newline="\n")
        return files[b]

    def region(lay, eid, rows_needed):
        # Unselected batches only need line counts in --compact mode: any base will do.
        return (0, rows_needed) if lay is None else lay.get(eid, rows_needed)

    def emit(f, op, start, nbytes):
        nonlocal misaligned
        lines = blocks(start, nbytes)
        if len(lines) * LINE != nbytes:
            misaligned += 1
        if f is not None:
            ph = shared.phys
            f.write("".join([f"{ph(a):#x} {op} 0\n" for a in lines]))
        return len(lines)

    for r in rows:
        kind = r["kind"]
        if kind == "N":
            entries += 1
            if args.compact:
                caps[int(r["eid"])] = int(r["aux"])
            else:
                shared.add(int(r["eid"]), int(r["aux"]))
            continue
        if kind not in ("P", "Q", "R", "W", "G"):
            continue
        b = order.get(int(r["batch"]))
        if b is None:
            continue  # event of a batch planned before the CLEAR
        c = per[b]
        f = sink(b) if (want_lines and b in sel) else None
        if not args.compact:
            lay = shared
        elif f is None:
            lay = None
        elif args.split and out_all is None:
            if b not in layouts:
                layouts[b] = new_layout()
            lay = layouts[b]
        else:
            lay = shared
        r0, r1 = int(r["r0"]), int(r["r1"])

        if kind == "P":
            c["users"] += 1
            c["hits"] += 1 if r0 > 0 else 0
            c["cached_rows"] += r0
            c["seq_rows"] += r1
        elif kind == "Q":
            c["candidates"] += int(r["aux"])
        elif kind == "R":
            base, cap = region(lay, int(r["eid"]), r1)
            layer, n = int(r["layer"]), r1 - r0
            c["r_bytes"] += n * (row_k + row_v)
            c["lines"] += emit(f, "R", base + shared.k_off(cap, layer, r0), n * row_k)
            c["lines"] += emit(f, "R", base + shared.v_off(cap, layer, r0), n * row_v)
        elif kind == "W":
            base, cap = region(lay, int(r["eid"]), r1)
            n = r1 - r0
            c["w_bytes"] += n * L * (row_k + row_v)
            c["w_" + r["aux"]] += 1
            for layer in range(L):
                c["lines"] += emit(f, "W", base + shared.k_off(cap, layer, r0), n * row_k)
                c["lines"] += emit(f, "W", base + shared.v_off(cap, layer, r0), n * row_v)
        elif kind == "G":
            src, scap = region(lay, int(r["aux"]), r1)
            dst, dcap = region(lay, int(r["eid"]), r1)
            n = r1 - r0
            c["g_bytes"] += n * L * (row_k + row_v)
            for layer in range(L):
                for off_fn, rb in ((shared.k_off, row_k), (shared.v_off, row_v)):
                    s = blocks(src + off_fn(scap, layer, r0), n * rb)
                    d = blocks(dst + off_fn(dcap, layer, r0), n * rb)
                    if f is not None:
                        ph = shared.phys
                        f.write("".join(f"{ph(a):#x} R 0\n{ph(w):#x} W 0\n"
                                        for a, w in zip(s, d)))
                    c["lines"] += len(s) + len(d)

    if out_all is not None:
        out_all.close()
    for fh in files.values():
        fh.close()

    keys = ["users", "hits", "candidates", "cached_rows", "seq_rows", "r_bytes", "w_bytes",
            "g_bytes", "lines", "w_new", "w_app", "w_grow", "w_dup", "w_lost"]
    summ = args.summary or args.log + ".summary.csv"
    if tag:
        summ = re.sub(r"(\.summary)?\.csv$", "", summ) + tag + ".summary.csv"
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
    used = list(layouts.values()) or [shared]
    top, anon = max(x.top for x in used), sum(x.anon for x in used)
    what = "largest address space per file" if layouts else "address space"
    placed = want_lines or not args.capacity   # else no addresses are used
    print(f"entries={entries}" + (f" {what}={top / gib:.2f} GiB anonymous regions={anon}"
                                  if placed else ""))
    for b in sorted(files):
        print(f"  batch {b}: {per[b]['lines']} lines, R {per[b]['r_bytes'] / 1e6:.1f} MB, "
              f"W {per[b]['w_bytes'] / 1e6:.1f} MB -> {files[b].name}")
    if args.config_c and write:
        config_c(args, rows, shape, order, sel, tag)
    if placed and top > args.devices * args.dev_cap:
        print(f"warning: {top / gib:.2f} GiB of regions exceed {args.devices} x "
              f"{args.dev_cap / gib:.0f} GiB; use --compact or raise --devices/--dev-cap, or Xerxes "
              f"will wrap addresses", file=sys.stderr)
    nsel = len(sel) if want_lines else 0
    print(f"lines (all batches)={tot['lines']}  selected batches={nsel}  "
          f"summary -> {summ}")

    ok = True
    checks = [("h2d", tot["r_bytes"], h2d), ("d2h", tot["w_bytes"], d2h)]
    if total is not None:
        checks = [("R + W == requested rows", tot["r_bytes"] + tot["w_bytes"], total)]
    for name, got, exp in checks:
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
    return ok, tot


if __name__ == "__main__":
    main()

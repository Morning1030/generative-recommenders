#!/usr/bin/env python3
"""Check a KV_TRACE log against the memory copies that Nsight Systems recorded.

The totals kv2trace.py checks come from the same program that writes the trace, so a
bug in that program could make both wrong in the same way. Nsight gets its copy records
from the NVIDIA driver (CUPTI): size, direction, kind of memory, start and end of every
copy. This script compares the two, copy by copy and in both directions.

  1. From Nsight alone: every copy whose API call was made inside the NVTX ranges
     "kv gather" / "kv prefetch" (reads) or "kv writeback" (writes) of stu.py is a K/V
     copy. Each "kv writeback" closes one batch of its thread.
  2. From the trace alone: an R row stands for 2 copies (K, then V) and a W row for
     2 copies per layer, each of rows * dim * element bytes.
  3. Every batch must have the same copies in the same order on both sides, so a copy
     that is missing, extra, reordered or of another size fails the check.
  4. The two clocks must agree: the trace row is written right after the copy call
     returns, so the distance between them has to stay the same for the whole run.

Record both in one run (about 5 minutes, GPU not shared):

  mkdir -p ~/kv_traces profile
  KV_TRACE=$HOME/kv_traces/check.csv KV_STORE=host KV_PREFETCH=0 KV_PREALLOC_GB=28 \\
  WORLD_SIZE=1 NSYS_NVTX_PROFILER_REGISTER_ONLY=0 \\
  nsys profile -o profile/trace_check --force-overwrite=true -t cuda,nvtx \\
    --capture-range=nvtx --nvtx-capture="DLRMv3::Official Run" --capture-range-end=stop \\
    --stats=true python generative_recommenders/dlrm_v3/inference/main.py \\
    --dataset sampled-streaming-100b > ~/kv_traces/check.log 2>&1

  python kv_tools/check_trace_nsys.py profile/trace_check.sqlite --trace ~/kv_traces/check.csv

Without --trace it only lists the copies in the profile. Exit status 1 if a check fails.
Only the official run (rows after the last CLEAR) is compared.
"""

import argparse
import bisect
import csv
import os
import sqlite3
import sys
from collections import Counter, defaultdict

READ, WRITE = ("kv gather", "kv prefetch"), "kv writeback"
HTOD, DTOH = 1, 2                                   # copyKind
KIND = {0: "pageable", 1: "pinned", 2: "device"}    # used when the profile has no enum table
SLACK = 1e9                                         # ns, for the edges of the official run


# ---------------------------------------------------------------- Nsight side
class Copy:
    __slots__ = ("start", "end", "bytes", "op", "src", "dst", "api0", "api1", "tid", "label")

    def host_kind(self):
        return self.src if self.op == HTOD else self.dst


def columns(db, table):
    return {r[1] for r in db.execute(f"PRAGMA table_info({table})")}


def load_profile(path):
    """Copies (with their API call and thread) and the K/V NVTX ranges per thread."""
    if not os.path.exists(path):
        sys.exit(f"{path} does not exist")
    db = sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro".replace("\\", "/"), uri=True)
    mem, api = "CUPTI_ACTIVITY_KIND_MEMCPY", "CUPTI_ACTIVITY_KIND_RUNTIME"
    for t, need in ((mem, {"start", "end", "bytes", "copyKind", "srcKind", "dstKind", "correlationId"}),
                    (api, {"start", "end", "globalTid", "correlationId"})):
        miss = need - columns(db, t)
        if miss:
            sys.exit(f"{path}: table {t} lacks {sorted(miss)}; was the run profiled with -t cuda,nvtx?")
    kinds = dict(KIND)
    if columns(db, "ENUM_CUDA_MEM_KIND"):
        kinds = {i: n.lower().replace("cuda_memopr_memory_kind_", "")
                 for i, n in db.execute("SELECT id, name FROM ENUM_CUDA_MEM_KIND")}

    # A correlation id is unique within a process only.
    calls = {}
    for s, e, tid, cid in db.execute(
            f"SELECT start, end, globalTid, correlationId FROM {api} "
            f"WHERE correlationId IN (SELECT correlationId FROM {mem})"):
        key = (tid >> 24, cid)
        old = calls.get(key)
        calls[key] = (min(s, old[0]), max(e, old[1]), tid) if old else (s, e, tid)
    pids = {k[0] for k in calls}
    has_pid = "globalPid" in columns(db, mem)
    if not has_pid and len(pids) > 1:
        sys.exit(f"{path}: copies from {len(pids)} processes but no globalPid column to tell them apart")

    copies, orphans = [], 0
    for s, e, n, op, src, dst, cid, pid in db.execute(
            f"SELECT start, end, bytes, copyKind, srcKind, dstKind, correlationId, "
            f"{'globalPid' if has_pid else 'NULL'} FROM {mem}"):
        call = calls.get((pid >> 24 if pid is not None else next(iter(pids), 0), cid))
        if call is None:
            orphans += 1
            continue
        c = Copy()
        c.start, c.end, c.bytes, c.op = s, e, n, op
        c.src, c.dst = kinds.get(src, str(src)), kinds.get(dst, str(dst))
        c.api0, c.api1, c.tid = call
        c.label = None
        copies.append(c)
    copies.sort(key=lambda c: c.api0)

    ranges = defaultdict(list)
    cols = columns(db, "NVTX_EVENTS")
    if cols:
        text = "n.text"
        join = ""
        if "textId" in cols:
            text, join = "COALESCE(n.text, s.value)", "LEFT JOIN StringIds s ON s.id = n.textId"
        for s, e, tid, name in db.execute(
                f"SELECT n.start, n.end, n.globalTid, {text} AS name FROM NVTX_EVENTS n {join} "
                f"WHERE n.end IS NOT NULL AND name IN (?, ?, ?)", (*READ, WRITE)):
            ranges[tid].append((s, e, name))
    db.close()
    for r in ranges.values():
        r.sort()
    return copies, orphans, ranges


def profile_batches(copies, ranges):
    """Label the K/V copies and split them into batches, using the profile only."""
    per = defaultdict(list)
    for c in copies:
        per[c.tid].append(c)
    batches = []
    for tid, rs in ranges.items():
        starts = [r[0] for r in rs]
        inside = defaultdict(list)
        for c in per.get(tid, ()):
            i = bisect.bisect_right(starts, c.api0) - 1
            if i >= 0 and c.api0 <= rs[i][1] and c.op in (HTOD, DTOH):
                c.label = "R" if rs[i][2] in READ else "W"
                inside[i].append(c)
        cur, t0 = [], None
        for i, (s, _, name) in enumerate(rs):
            t0 = s if t0 is None else t0
            if name == WRITE:
                batches.append({"tid": tid, "t0": t0, "t1": rs[i][1], "R": cur, "W": inside[i]})
                cur, t0 = [], None
            else:
                cur = cur + inside[i]
    batches.sort(key=lambda b: b["t0"])
    return batches


# ---------------------------------------------------------------- trace side
def load_trace(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    shape = next((r for r in rows if r["kind"] == "M"), None)
    if shape is None:
        sys.exit(f"{path}: no M row, the run never moved K/V (was KV_STORE=host?)")
    layers, dk, dv, es = (int(shape[k]) for k in ("layer", "r0", "r1", "aux"))
    last = max((i for i, r in enumerate(rows) if r["kind"] == "CLEAR"), default=-1)
    out = {}
    for r in rows[last + 1:]:
        if r["kind"] not in "PRW":
            continue
        b = out.setdefault(int(r["batch"]), {"tid": r["tid"], "t0": int(r["t_ns"]), "R": [], "W": [], "tR": []})
        t = int(r["t_ns"])
        b["t1"] = t
        n = int(r["r1"]) - int(r["r0"])
        if r["kind"] == "R":
            b["R"] += [n * dk * es, n * dv * es]
            b["tR"].append(t)
        elif r["kind"] == "W":
            b["W"] += [n * dk * es, n * dv * es] * layers
    return out


# ---------------------------------------------------------------- comparison
def sizes(b):
    return tuple(c.bytes for c in b["R"]), tuple(c.bytes for c in b["W"])


def first_difference(want, got):
    for i, (a, b) in enumerate(zip(want, got)):
        if a != b:
            return f"copy {i}: trace {a} B, Nsight {b} B"
    return f"trace has {len(want)} copies, Nsight {len(got)}"


def busy_ns(copies):
    total, end = 0, 0
    for s, e in sorted((c.start, c.end) for c in copies):
        total += max(0, e - max(s, end))
        end = max(end, e)
    return total


def median(x):
    x = sorted(x)
    return x[len(x) // 2]


def table(copies, title):
    names = {HTOD: "CPU to GPU", DTOH: "GPU to CPU"}
    groups = defaultdict(lambda: [0, 0])
    for c in copies:
        g = groups[(names.get(c.op, f"other (copyKind {c.op})"), c.host_kind() if c.op in names else "")]
        g[0] += 1
        g[1] += c.bytes
    print(title)
    for (d, k), (n, b) in sorted(groups.items()):
        print(f"  {d:22s} {k:9s} {n:8d} copies {b / 1e6:12.1f} MB")


def compare(trace, prof):
    """Pair batches of equal copies first, then use the clock distance they give for the rest.
    Returns (all checks passed, (start, end) of the compared batches in profile time)."""
    results = []

    def check(name, ok, detail):
        results.append(ok)
        print(f"check {name}: {'PASS' if ok else 'FAIL'} ({detail})")

    by_size = defaultdict(list)
    for j, p in enumerate(prof):
        by_size[sizes(p)].append(j)
    pairs = {}
    for b, t in trace.items():
        js = by_size.get((tuple(t["R"]), tuple(t["W"])), [])
        if len(js) == 1:
            pairs[b] = js[0]
    if len(pairs) < max(1, len(trace) // 2):
        check("same run", False, f"only {len(pairs)} of {len(trace)} batches have the same copies; "
                                 "is this the trace of the profiled run?")
        for b in list(trace)[:3]:
            j = min(range(len(prof)), key=lambda j: abs(len(prof[j]["W"]) - len(trace[b]["W"])), default=None)
            if j is not None:
                print(f"  batch {b}: {first_difference(trace[b]['W'], sizes(prof[j])[1])}")
        return False, None
    dist = median([trace[b]["t0"] - prof[j]["t0"] for b, j in pairs.items()])
    # Batches with a twin (the warmup replays the first requests): take the nearest in time.
    taken = set(pairs.values())
    for b, t in trace.items():
        js = [j for j in by_size.get((tuple(t["R"]), tuple(t["W"])), []) if j not in taken]
        if b not in pairs and js:
            pairs[b] = min(js, key=lambda j: abs(t["t0"] - dist - prof[j]["t0"]))
            taken.add(pairs[b])

    # Batches of the profile outside the official run (a capture that includes the warmup).
    lo = min(t["t0"] for t in trace.values()) - dist - SLACK
    hi = max(t["t1"] for t in trace.values()) - dist + SLACK
    inside = {j for j, p in enumerate(prof) if lo <= p["t0"] <= hi} | set(pairs.values())
    if len(inside) < len(prof):
        print(f"{len(prof) - len(inside)} batches of the profile are outside the official run, ignored")

    # Pair what is left by time, to show where the two sides differ.
    free = sorted(inside - set(pairs.values()))
    bad = []
    for b, t in trace.items():
        if b in pairs:
            continue
        j = min(free, key=lambda j: abs(t["t0"] - dist - prof[j]["t0"]), default=None)
        if j is None:
            bad.append(f"batch {b}: not in the profile")
            continue
        free.remove(j)
        pairs[b] = j
        for d in "RW":
            got = [c.bytes for c in prof[j][d]]
            if t[d] != got:
                bad.append(f"batch {b} {'reads' if d == 'R' else 'writes'}: {first_difference(t[d], got)}")
    bad += [f"profile batch at {prof[j]['t0'] / 1e9:.3f} s: not in the trace" for j in free]
    used = [prof[j] for j in inside]

    check("batches", not bad and len(inside) == len(trace),
          f"trace {len(trace)}, Nsight {len(inside)}, {len(bad)} differences")
    for line in bad[:10]:
        print("  " + line)
    for d, name in (("R", "reads CPU to GPU"), ("W", "writes GPU to CPU")):
        want = [n for t in trace.values() for n in t[d]]
        got = [c for p in used for c in p[d]]
        check(name, len(want) == len(got) and sum(want) == sum(c.bytes for c in got),
              f"trace {len(want)} copies {sum(want)} B, Nsight {len(got)} copies {sum(c.bytes for c in got)} B")
        op = HTOD if d == "R" else DTOH
        odd = Counter((c.op, c.src, c.dst) for c in got if c.op != op or c.host_kind() != "pinned")
        check(f"{name.split()[0]} use pinned memory in the right direction", not odd,
              f"{sum(odd.values())} others {dict(odd) if odd else ''}".strip())

    # A thread of the trace must be one thread of the profile.
    threads = defaultdict(set)
    for b, j in pairs.items():
        threads[trace[b]["tid"]].add(prof[j]["tid"])
    ok = all(len(v) == 1 for v in threads.values()) and len({min(v) for v in threads.values()}) == len(threads)
    check("threads", ok, f"{len(threads)} in the trace, {len(set().union(*threads.values()))} in the profile")

    # Row time minus the end of the V copy's API call: constant if both describe the same copy.
    gap = []
    for b, j in pairs.items():
        t, p = trace[b], prof[j]
        if len(t["tR"]) * 2 == len(p["R"]):
            gap += [tr - p["R"][2 * i + 1].api1 for i, tr in enumerate(t["tR"])]
    if gap:
        gap.sort()
        base = gap[0]
        q = [(gap[int(f * (len(gap) - 1))] - base) / 1e3 for f in (0.5, 0.99, 1)]
        check("clocks", q[0] < 1000 and q[1] < 100000,
              f"trace row after its copy call: median {q[0]:.0f} us, 99% {q[1]:.0f} us, max {q[2]:.0f} us "
              f"above the smallest, {len(gap)} rows")

    print()
    for d, name in (("R", "CPU to GPU"), ("W", "GPU to CPU")):
        got = [c for p in used for c in p[d]]
        ns = busy_ns(got)
        if ns:
            n = sum(c.bytes for c in got)
            print(f"K/V {name}: {n / len(trace) / 1e6:.0f} MB and {ns / len(trace) / 1e6:.1f} ms of copying per batch, "
                  f"{n / ns:.1f} GB/s while copying")
    return all(results), (min(p["t0"] for p in used), max(p["t1"] for p in used))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profile", help="SQLite export of the Nsight Systems report")
    ap.add_argument("--trace", help="KV_TRACE log of the same run")
    a = ap.parse_args()

    copies, orphans, ranges = load_profile(a.profile)
    prof = profile_batches(copies, ranges)
    print(f"{len(copies)} copies, {len(prof)} K/V batches on {len(ranges)} threads"
          + (f", {orphans} copies without an API call (left out)" if orphans else ""))
    if not a.trace:
        table([c for c in copies if c.label], "K/V copies:")
        table([c for c in copies if not c.label], "other copies:")
        return
    if not prof:
        sys.exit("no K/V ranges in the profile (nsys needs -t cuda,nvtx)")
    ok, span = compare(load_trace(a.trace), prof)
    if span:
        table([c for c in copies if not c.label and span[0] <= c.api0 <= span[1]],
              "copies outside the K/V code during the same time (not in the trace on purpose):")
    ok = ok and not orphans
    print("ALL PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

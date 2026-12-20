#!/usr/bin/env python3
"""Config C: time of the PNM that computes a batch's hit attention next to the K/V (ONNXim).

Runs inside the image built from ./Dockerfile. Input: the work lists that kv2trace.py --config-c writes
(batchNNNN-capG-C.json: for every hit user of the batch, the rows of q and of K/V).

What is simulated: one layer of the batch. Its users and heads are independent of each other, so they are the
tiles ONNXim spreads over the arrays. The next layer needs this layer's output to go through the GPU first, so
the batch takes layers x this time. Per head the op reads q, K and V from DRAM, computes
O = silu(q K^T) V / n block by block without writing the scores out, and writes O to DRAM.

Memory: the same DDR5-4800 device as config B (../ramulator/ddr5_4800_2ch.yaml, 2 DDR5 channels = 4 sub-channels
of 2 ranks, 76.8 GB/s peak, with refresh). ONNXim runs one Ramulator 2 per sub-channel and picks the sub-channel
itself, with a hash of the address; timing, ranks and bank mapping are those of the file. K and V are laid out per
head, so a head is one sequential stream. (Config B's copies use [row][all heads]; the bytes are the same.)

Designs: n arrays of 128 x 128 MACs at 1 GHz with 64 SiLU lanes each. 2x is the smallest one that was worth
building in the earlier HBM2 study, 4x doubles it, and 8x is only there to show the limit set by DRAM.

Not simulated here: the CXL link (run_xerxes_b.py on the -C.trace files), the GPU's share of each layer, a
candidate's attention to itself (one key; the GPU can add it), other traffic on the DRAM at the same time, and the
real SRAM size (ONNXim cannot reuse an address inside a tile, so spad_size in the config is not the design's).

    python3 run_pnm_c.py --check                                  # image and DDR5 set-up, about 2 min
    python3 run_pnm_c.py --out /data/pnm_c /data/traces/batch0141-cap*-C.json

Python 3.8 compatible.
"""

import argparse
import copy
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DDR5 = HERE.parent / "ramulator" / "ddr5_4800_2ch.yaml"
BASE_CONFIG = "configs/systolic_ws_128x128_c4_simple_noc_tpuv4.json"
WIDTH, MHZ, LANES = 128, 1000, 64
DESIGNS = {"2x128x128": 2, "4x128x128": 4, "8x128x128": 8}   # name -> arrays (ONNXim cores)
MAPPERS = {"mop4clxor": "MOP4CLXOR", "robaracoch": "RoBaRaCoCh"}
# channels, DRAM MHz, bytes per request, ns per DRAM clock
MEM = {"ddr5": (4, 2400, 64, 0.416), "hbm2": (32, 1200, 32, 0.833)}
PEAK_GBS = {"ddr5": 76.8, "hbm2": 614.4}                      # pins x transfer rate, before refresh and turnarounds
ACC = 4                                                       # bytes of a score or accumulator on chip


def ddr5_config(out, mapping):
    """The device file of config B, cut down to the one sub-channel each Ramulator 2 instance models."""
    text = DDR5.read_text()
    for rx, new in ((r"(?m)^(      channel: )4\b", r"\g<1>1"),
                    (r"(AddrMapper:[ \t]*\n[ \t]*impl:[ \t]*)\w+", r"\g<1>" + MAPPERS[mapping])):
        text, n = re.subn(rx, new, text)
        if n != 1:
            sys.exit(f"{DDR5}: {rx} matched {n} times, expected 1")
    path = out / f"ddr5-4800-{mapping}-1ch.yaml"
    path.write_text(text)
    return path


def write_model(home, name, work):
    """One HSTUAttention node; every head of every user is one entry of q_lens / kv_lens."""
    from onnx import TensorProto, helper, save
    q = [u["q_rows"] for u in work["users"] for _ in range(work["heads"])]
    n = [u["kv_rows"] for u in work["users"] for _ in range(work["heads"])]
    node = helper.make_node("HSTUAttention", ["q", "k", "v"], ["o"], name="hstu_attention", domain="hstu",
                            block_keys=WIDTH, lookahead=1, q_lens=q, kv_lens=n)
    f16, h, d = TensorProto.FLOAT16, len(q), work["dim"]
    info = helper.make_tensor_value_info
    graph = helper.make_graph([node], name,
                              [info("q", f16, [h, max(q), d]), info("k", f16, [h, max(n), d]),
                               info("v", f16, [h, max(n), d])], [info("o", f16, [h, max(q), d])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13), helper.make_opsetid("hstu", 1)])
    (home / "models" / name).mkdir(parents=True, exist_ok=True)
    (home / "model_lists").mkdir(parents=True, exist_ok=True)
    save(model, str(home / "models" / name / f"{name}.onnx"))
    path = home / "model_lists" / f"{name}.json"
    path.write_text(json.dumps({"models": [{"name": name, "request_time": 0}]}))
    return path


def make_config(base, work, cores, mem, dram_yaml):
    channels, dram_mhz, req, _ = MEM[mem]
    q, n = max(u["q_rows"] for u in work["users"]), max(u["kv_rows"] for u in work["users"])
    row = math.ceil(work["dim"] * work["elem_bytes"] / req) * req
    kb = lambda b: 1 << max(10, math.ceil(math.log2(b / 1024)))  # noqa: E731
    cfg = copy.deepcopy(base)
    core = dict(base["core_config"]["core_0"], core_width=WIDTH, core_height=WIDTH, vector_process_bit=LANES * 32,
                spad_size=kb(2 * (q + 2 * n) * row), accum_spad_size=kb(2 * (q * work["dim"] + 2 * q * WIDTH) * ACC))
    cfg.update(num_cores=cores, core_freq=MHZ, dram_channels=channels, dram_freq=dram_mhz, dram_req_size=req,
               dram_config_path=str(dram_yaml), core_config={f"core_{i}": dict(core) for i in range(cores)})
    return cfg


def expected(work, req):
    """DRAM requests (exact) and FLOP of one layer."""
    r = math.ceil(work["dim"] * work["elem_bytes"] / req) * work["heads"]
    reads = sum(u["q_rows"] + 2 * u["kv_rows"] for u in work["users"]) * r
    writes = sum(u["q_rows"] for u in work["users"]) * r
    flop = sum(4 * u["q_rows"] * u["kv_rows"] for u in work["users"]) * work["dim"] * work["heads"]
    return reads, writes, flop


def compute_floor(work, cores):
    """Cycles of the busiest array if DRAM were free: tiles go round robin, and each 128 x 128 weight tile holds
    the array for q rounded up to 128 rows (the time to load the next weights)."""
    busy = [0] * cores
    tiles = [u for u in work["users"] for _ in range(work["heads"])]
    for i, u in enumerate(tiles):
        blocks = math.ceil(u["kv_rows"] / WIDTH)
        busy[i % cores] += 2 * blocks * math.ceil(work["dim"] / WIDTH) * WIDTH * math.ceil(u["q_rows"] / WIDTH)
    return max(busy)


def last(pattern, text, count):
    got = [float(v) for v in re.findall(pattern, text)]
    return got[-count:] if len(got) >= count else None


def simulate(a, base, home, out, name, work, design, cores, mem, dram_yaml):
    channels, _, req, tck = MEM[mem]
    tag = f"{name}-{design}" + (f"-{a.mapping}" if mem == "ddr5" else "")
    cfg = out / "configs" / f"{tag}.json"
    cfg.write_text(json.dumps(make_config(base, work, cores, mem, dram_yaml), indent=1))
    models = write_model(home, tag, work)
    log, t0, problems = out / "logs" / f"{tag}.log", time.time(), []
    with open(log, "w") as f:
        try:
            rc = subprocess.run([str(a.sim), "--config", str(cfg), "--models_list", str(models)], cwd=str(out),
                                env=dict(os.environ, ONNXIM_HOME=str(home)), stdout=f, stderr=subprocess.STDOUT,
                                timeout=a.timeout).returncode
        except subprocess.TimeoutExpired:
            rc = f"none, stopped after {a.timeout} s"
    text = log.read_text(errors="replace")
    reads, writes, flop = expected(work, req)
    peak = 2 * WIDTH * WIDTH * cores * MHZ / 1e6
    row = dict(work=name, design=design, mapping=a.mapping if mem == "ddr5" else "", hits=len(work["users"]),
               layers=work["layers"], peak_tflops=peak, dram_peak_gbs=PEAK_GBS[mem])
    done = re.search(r"Simulation Finished at (\d+) cycle", text)
    if rc != 0 or not done:
        end = " ".join(text.split("\n")[-4:]).strip()
        return dict(row, problems=f"exit code {rc}: {end[-300:]}")
    cycles = int(done.group(1))
    sec = cycles / (MHZ * 1e6)
    got_r = last(r"total_num_read_requests:\s*(\d+)", text, channels)
    got_w = last(r"total_num_write_requests:\s*(\d+)", text, channels)
    clk = last(r"memory_system_cycles:\s*(\d+)", text, channels)
    if not (got_r and got_w and clk):
        problems.append("DRAM counters not found")
        got_r, got_w, clk = got_r or [0], got_w or [0], clk or [0]
    elif (sum(got_r), sum(got_w)) != (reads, writes):
        problems.append(f"DRAM requests R {sum(got_r):.0f} W {sum(got_w):.0f}, expected R {reads} W {writes}")
    ratio = clk[0] * tck * 1e-9 / sec                # DRAM time / simulated time
    if not abs(ratio - 1) < 0.02:
        problems.append(f"memory clock ran {ratio:.2f}x the simulated time")
    floor = compute_floor(work, cores)
    if cycles < 0.99 * floor:
        problems.append(f"faster than the arrays allow ({cycles} < {floor} cycles)")
    hits = re.findall(r"Row hits:\s*(\d+), Row misses:\s*(\d+), Row conflicts:\s*(\d+)", text)[-channels:]
    total = sum(int(v) for h in hits for v in h)
    sa, vec = (last(p, text, cores) or [float("nan")] for p in
               (r"Systolic Array Utilization\(%\) ([\d.]+)", r"Vector Unit Utilization\(%\) ([\d.]+)"))
    gbs = (sum(got_r) + sum(got_w)) * req / sec / 1e9
    row.update(layer_ms=sec * 1e3, batch_ms=sec * 1e3 * work["layers"], compute_floor_ms=floor / MHZ / 1e3 *
               work["layers"], effective_tflops=flop / sec / 1e12, dram_gbs=gbs,
               dram_mb=(sum(got_r) + sum(got_w)) * req * work["layers"] / 1e6, array_util_pct=sum(sa) / len(sa),
               silu_util_pct=sum(vec) / len(vec), row_conflict_pct=100 * sum(int(h[2]) for h in hits) / total
               if total else float("nan"), clock_ratio=ratio, wall_s=time.time() - t0, problems="; ".join(problems))
    return row


def show(r):
    if "batch_ms" not in r:
        return f"{r['work']:24} {r['design']:>10}  FAILED: {r['problems']}"
    limit = ("arrays" if r["batch_ms"] < 1.05 * r["compute_floor_ms"] else
             "DRAM" if r["dram_gbs"] > 0.85 * r["dram_peak_gbs"] else "waits")
    return (f"{r['work']:24} {r['design']:>10} {r['hits']:5d} {r['batch_ms']:9.2f} {r['compute_floor_ms']:9.2f} "
            f"{limit:>7} {r['effective_tflops']:7.1f} {r['dram_gbs']:6.1f} {r['array_util_pct']:6.1f} "
            f"{r['silu_util_pct']:6.1f} {r['row_conflict_pct']:6.1f}  {r['problems'] or 'OK'}")


HEAD = (f"{'work':24} {'design':>10} {'hits':>5} {'batch ms':>9} {'arrays ms':>9} {'limit':>7} {'TFLOPS':>7} "
        f"{'GB/s':>6} {'array%':>6} {'SiLU%':>6} {'confl%':>6}")


def check(a, base, home, out, dram_yaml):
    """Two runs that say whether the image is right before any result is used."""
    def user(q, n):
        return dict(q_rows=q, kv_rows=n)
    small = dict(heads=2, dim=128, elem_bytes=2, layers=1, users=[user(256, 1024), user(300, 777), user(130, 1500)])
    old = dict(heads=20, dim=128, elem_bytes=2, layers=1, users=[user(2048, 7000)])
    hbm2 = a.onnxim / "configs" / "ramulator2_configs" / "HBM2.yaml"
    with ThreadPoolExecutor(2) as pool:
        runs = [pool.submit(simulate, a, base, home, out, *r) for r in
                (("check-ddr5-mixed-lengths", small, "2x128x128", 2, "ddr5", dram_yaml),
                 ("check-hbm2-old-result", old, "2x128x128", 2, "hbm2", hbm2))]
        s, o = (r.result() for r in runs)
    print(HEAD + "\n" + show(s) + "\n" + show(o))
    ok = not s["problems"] and not o["problems"]
    if "batch_ms" in o:
        same = abs(o["batch_ms"] / 2.301 - 1) < 0.005
        print(f"HBM2, 32 channels, 20 heads x 2,048 x 7,000: {o['batch_ms']:.3f} ms; the first version of this op "
              f"gave 2.301 ms: {'same' if same else 'DIFFERENT'}")
        ok &= same
    print("check: PASS" if ok else "check: FAIL; do not use this image yet")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", nargs="*", help="batchNNNN-capG-C.json files from kv2trace.py --config-c")
    ap.add_argument("--check", action="store_true", help="check the image and the DDR5 set-up, then stop")
    ap.add_argument("--onnxim", type=Path, default=Path("/workspace/ONNXim"))
    ap.add_argument("--out", default="pnm_c")
    ap.add_argument("--designs", default=",".join(DESIGNS), help="comma-separated, from: " + ", ".join(DESIGNS))
    ap.add_argument("--mapping", choices=sorted(MAPPERS), default="mop4clxor")
    ap.add_argument("--jobs", type=int, default=4, help="simulations to run at the same time")
    ap.add_argument("--timeout", type=int, default=3600, help="seconds per simulation")
    a = ap.parse_args()
    a.onnxim = a.onnxim.resolve()                # simulations run in --out, so no relative paths
    a.sim = a.onnxim / "build" / "bin" / "Simulator"
    if not a.sim.exists():
        sys.exit(f"{a.sim} not found; run this inside the image built from {HERE / 'Dockerfile'}")
    designs = [d for d in a.designs.split(",") if d]
    if not set(designs) <= set(DESIGNS) or not (a.work or a.check):
        ap.error("give work lists (or --check) and designs from: " + ", ".join(DESIGNS))

    out = Path(a.out).resolve()
    for d in ("configs", "logs", "home"):
        (out / d).mkdir(parents=True, exist_ok=True)
    home, dram_yaml = out / "home", ddr5_config(out, a.mapping)
    base = json.loads((a.onnxim / BASE_CONFIG).read_text())
    if a.check:
        check(a, base, home, out, dram_yaml)

    print(HEAD, flush=True)
    with ThreadPoolExecutor(a.jobs) as pool:
        futs = [pool.submit(simulate, a, base, home, out, Path(w).stem, json.loads(Path(w).read_text()), d,
                            DESIGNS[d], "ddr5", dram_yaml) for w in a.work for d in designs]
        rows = []
        for f in futs:
            rows.append(f.result())
            print(show(rows[-1]), flush=True)
    path = out / "results.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(max(rows, key=len)), restval="")
        w.writeheader()
        w.writerows(rows)
    print("\n'batch ms' = PNM time for all layers of the batch's hits; 'arrays ms' = the same if DRAM were free."
          "\nlimit: 'arrays' within 5% of that; 'DRAM' bandwidth above 85% of the peak; 'waits' neither: the arrays "
          "wait although the DRAM has bandwidth left"
          f"\nresults -> {path}")
    if any(r["problems"] for r in rows):
        sys.exit("some runs failed a check (see above); do not use those numbers")


if __name__ == "__main__":
    main()

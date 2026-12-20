#!/usr/bin/env python3
"""Put config B and config C side by side for the attention of a batch's hit users.

  B: the K/V cross the link, then the GPU computes the attention.
  C: q (and the K/V of new history rows) cross the link, the PNM computes the attention
     next to the K/V, and the result comes back.

Inputs are the results.csv of three runs on the same traces and the same DRAM:
  --b     run_xerxes_b.py --split-rw  on batchNNNN-capG.trace
  --link  run_xerxes_b.py --split-rw  on batchNNNN-capG-C.trace
  --pnm   pnm/run_pnm_c.py            on batchNNNN-capG-C.json

Left out, because it is the same in B and C: the rest of each layer on the GPU, users that
miss, and their K/V written to CXL in the background.

The GPU attention time of B is measured, not simulated: pass the csv of gpu_attn.py, run on
the GPU in question, as --gpu. Without it, --gpu-attn-ms is used for every hit user; its
default, 1.94 ms, was measured on an A100 (2,048 candidates, 7,000 history rows, batch of
8), not on the L40S that produced the traces.

Two schedules, which bracket a real one:
  serial   every step waits for the one before: B = K/V + GPU, C = in + PNM + out
  overlap  B fetches the next layer's K/V while the GPU computes this one. C cannot look
           ahead a layer, because the next q depends on this layer's result, so it only
           streams user after user within a layer. DRAM contention is ignored: optimistic.

  python3 compare_b_c.py --b cap_ddr5_map/results.csv --link c_link/results.csv --pnm pnm_c/results.csv \\
      --gpu gpu_attn_l40s.csv
"""

import argparse
import csv
import sys

from run_xerxes_b import REAL as LINKS          # link rates and their source: run_xerxes_b.py


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    bad = [r for r in rows if r.get("problems")]
    if bad:
        sys.exit(f"{path}: {len(bad)} runs failed a check, first: {bad[0]['problems']}")
    return rows


def link_ms(rows, trace, memory, ns):
    """Same estimate as run_xerxes_b.py: the 3 ns run scaled to the real link, or the DRAM floor."""
    t = {int(r["ns_per_pkt"]): float(r["ms"]) for r in rows if (r["trace"], r["memory"]) == (trace, memory)}
    if not {1, 3} <= set(t):
        sys.exit(f"no 3 ns and 1 ns results for {trace} on {memory}")
    return max(t[3] * ns / 3, t[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("b", "link", "pnm"):
        ap.add_argument("--" + name, required=True)
    ap.add_argument("--gpu-attn-ms", type=float, default=1.94, help="GPU attention per hit user in config B")
    ap.add_argument("--gpu", help="csv of gpu_attn.py: measured attention time of the same batches")
    ap.add_argument("--dram", default="ddr5-4800")
    ap.add_argument("--out", default="b_vs_c.csv")
    a = ap.parse_args()
    b, link, pnm = read(a.b), read(a.link), read(a.pnm)
    measured = {r["work"]: r for r in read(a.gpu)} if a.gpu else None

    out = []
    for p in pnm:
        base, mem = p["work"][:-len("-C")], f"{a.dram}-{p['mapping']}"
        hits, L, pn = int(p["hits"]), int(p["layers"]), float(p["batch_ms"])
        gpu = hits * a.gpu_attn_ms
        if measured is not None:
            m = measured.get(p["work"])
            if not m or int(m["hits"]) != hits or int(m["layers"]) != L:
                sys.exit(f"{a.gpu}: no measurement of {p['work']} with {hits} hits and {L} layers")
            gpu = float(m["attn_ms"])
        for name, ns in LINKS:
            kv = link_ms(b, base + "-R", mem, ns["R"])
            qi, oo = link_ms(link, base + "-C-W", mem, ns["W"]), link_ms(link, base + "-C-R", mem, ns["R"])
            out.append(dict(batch=base, hits=hits, link=name, mapping=p["mapping"], design=p["design"],
                            b_kv_ms=kv, b_gpu_ms=gpu, c_in_ms=qi, c_pnm_ms=pn, c_out_ms=oo,
                            b_serial_ms=kv + gpu, c_serial_ms=qi + pn + oo,
                            b_overlap_ms=(kv + gpu + (L - 1) * max(kv, gpu)) / L,
                            c_overlap_ms=(qi + pn + oo + (hits - 1) * max(qi, pn, oo)) / hits))
    cols = (("K/V", "b_kv_ms"), ("GPU", "b_gpu_ms"), ("in", "c_in_ms"), ("PNM", "c_pnm_ms"), ("out", "c_out_ms"),
            ("B serial", "b_serial_ms"), ("C serial", "c_serial_ms"), ("B overl.", "b_overlap_ms"),
            ("C overl.", "c_overlap_ms"))
    source = (f"measured on {next(iter(measured.values()))['gpu']}" if measured else
              f"{a.gpu_attn_ms} ms per hit user, not measured on these batches")
    print(f"ms per batch, hit users' attention only; GPU attention: {source}")
    print(f"{'batch':18}{'hits':>5} {'link':11}{'PNM design':>11}" + "".join(f"{c:>9}" for c, _ in cols)
          + f"{'C/B serial':>12}{'C/B overl.':>12}")
    for r in sorted(out, key=lambda r: (r["link"], r["hits"], r["batch"], r["mapping"], r["design"])):
        print(f"{r['batch']:18}{r['hits']:5d} {r['link']:11}{r['design']:>11}"
              + "".join(f"{r[k]:9.2f}" for _, k in cols)
              + f"{r['c_serial_ms'] / r['b_serial_ms']:12.2f}{r['c_overlap_ms'] / r['b_overlap_ms']:12.2f}")
    print("C/B below 1: the PNM finishes first. In C the GPU is free for other work during 'PNM'; in B it is not "
          "free during 'GPU'.")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"results -> {a.out}")


if __name__ == "__main__":
    main()

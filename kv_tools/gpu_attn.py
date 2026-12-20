#!/usr/bin/env python3
"""Time config B's GPU attention for the hit users of a traced batch, with their real lengths.

Both timed steps are the functions STULayer.cached_forward calls (this repo's code, Triton kernels, bfloat16):
  concat     _construct_full_kv: cached K/V + the K/V of the new rows -> one buffer per layer
  attention  delta_hstu_mha: q of the new history rows and all candidates against that buffer
compare_b_c.py uses the attention only. The concat is reported on its own: B as written needs it, C does not.

Every layer has its own tensors, because one layer of K/V is about the size of an L40S's L2 cache.
The kernel is tuned for each batch shape before it is timed, so this is the GPU at its best.

  conda activate dlrm_py311
  python kv_tools/gpu_attn.py ~/c_work/batch0141-cap*-C.json --out ~/gpu_attn_l40s.csv

The work lists come from kv2trace.py --config-c. The case "a100-shape" (8 users, 2,048 candidates, 7,000 history
rows) is added to compare with the 1.94 ms per user measured on an A100. Nothing else should use the GPU meanwhile:
the script lists other GPU processes before and after, and marks the results if there are any.
"""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from itertools import accumulate
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def official():
    import generative_recommenders.common as common
    from generative_recommenders.modules.stu import _construct_full_kv
    from generative_recommenders.ops.hstu_attention import delta_hstu_mha
    common.set_use_runtime_max_seq_len(True)         # tune every length on its own, not on the first shape seen
    return _construct_full_kv, delta_hstu_mha, common.HammerKernel.TRITON


class Batch:
    """Inputs of one layer stack. Per user: r0 cached rows, then q rows = new history rows + candidates."""

    def __init__(self, work, dtype, device, scale=0.1):
        users = work["users"]
        self.h, self.d, self.layers = work["heads"], work["dim"], work["layers"]
        self.q = [u["q_rows"] for u in users]
        self.n = [u["kv_rows"] for u in users]
        self.r0 = [u["cached_rows"] for u in users]
        self.cand = [q - (n - r) for q, n, r in zip(self.q, self.n, self.r0)]
        if min(self.cand) < 1 or min(self.r0) < 1:
            sys.exit("work list has a user without candidates or cached rows")
        self.n_max = max(self.r0) + max(self.q)      # max_seq_len as _construct_full_kv returns it

        def rand(rows):
            return torch.empty(rows, self.h * self.d, dtype=dtype, device=device).uniform_(-scale, scale)

        def offsets(lens):
            return torch.tensor([0] + list(accumulate(lens)), dtype=torch.int64, device=device)
        self.cache = [(rand(sum(self.r0)), rand(sum(self.r0))) for _ in range(self.layers)]
        self.delta = [tuple(rand(sum(self.q)) for _ in range(3)) for _ in range(self.layers)]    # q, k, v
        self.kv_off, self.q_off = offsets(self.r0), offsets(self.q)
        self.targets = torch.tensor(self.cand, dtype=torch.int64, device=device)

    def concat(self, fn, i):
        _, dk, dv = self.delta[i]
        return fn(delta_k=dk, delta_v=dv, k_cache=self.cache[i][0], v_cache=self.cache[i][1],
                  max_kv_caching_len=max(self.r0), max_delta_len=max(self.q),
                  kv_caching_offsets=self.kv_off, delta_offsets=self.q_off)

    def attention(self, fn, kernel, i, kv):
        k, v, max_seq_len, seq_off = kv
        return fn(max_seq_len=max_seq_len, max_delta_len=max(self.q), alpha=self.d ** -0.5,
                  delta_q=self.delta[i][0].view(-1, self.h, self.d), k=k.view(-1, self.h, self.d),
                  v=v.view(-1, self.h, self.d), seq_offsets=seq_off, delta_offsets=self.q_off,
                  num_targets=self.targets, max_attn_len=0, contextual_seq_len=0, kernel=kernel)

    def reference(self, i):
        """The same result from the definition, in float64: a row sees the history before it, and itself."""
        out = []
        for b in range(len(self.q)):
            cut = [slice(int(o[b]), int(o[b + 1])) for o in (self.kv_off, self.q_off)]
            dq, dk, dv = (t[cut[1]].double() for t in self.delta[i])
            k = torch.cat([self.cache[i][0][cut[0]].double(), dk]).view(-1, self.h, self.d)
            v = torch.cat([self.cache[i][1][cut[0]].double(), dv]).view(-1, self.h, self.d)
            row = torch.arange(self.r0[b], self.r0[b] + self.q[b], device=k.device).view(-1, 1)
            col = torch.arange(k.shape[0], device=k.device).view(1, -1)
            mask = (col == row) | ((col < row) & (col < self.n[b]))
            s = torch.einsum("qhd,khd->hqk", dq.view(-1, self.h, self.d), k) * self.d ** -0.5
            out.append(torch.einsum("hqk,khd->qhd", F.silu(s) / self.n_max * mask, v))
        return torch.cat(out)


def user(q, n, r0):
    return dict(q_rows=q, kv_rows=n, cached_rows=r0)


def check(concat, attn, kernel, device):
    """Mixed lengths, small, float32: the kernel must give what the definition gives."""
    tf32, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, False
    work = dict(heads=4, dim=128, layers=1, users=[user(150, 700, 650), user(101, 333, 332), user(260, 1000, 840)])
    b = Batch(work, torch.float32, device, scale=1.0)
    got, ref = b.attention(attn, kernel, 0, b.concat(concat, 0)).double(), b.reference(0)
    torch.backends.cuda.matmul.allow_tf32 = tf32
    err = float((got.view_as(ref) - ref).abs().max() / ref.abs().max())
    print(f"check: kernel against the definition, mixed lengths: largest error {err:.1e} of the largest value: "
          f"{'PASS' if err < 1e-4 else 'FAIL'}", flush=True)
    return err < 1e-4


def other_processes():
    """Other compute processes on any GPU, or None if nvidia-smi cannot say."""
    try:
        text = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return [line for line in text.splitlines() if line.strip() and int(line.split(",")[0]) != os.getpid()]


def measure(name, work, concat, attn, kernel, device, reps):
    b, t = Batch(work, torch.bfloat16, device), [[], []]
    for rep in range(-5, reps):                      # the first runs compile and tune the kernel
        marks = []
        for i in range(b.layers):
            e = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            e[0].record()
            kv = b.concat(concat, i)
            e[1].record()
            b.attention(attn, kernel, i, kv)
            e[2].record()
            marks.append(e)
        torch.cuda.synchronize()
        if rep >= 0:
            for j in (0, 1):
                t[j].append(sum(e[j].elapsed_time(e[j + 1]) for e in marks))
    ms, hits = statistics.median(t[1]), len(b.q)
    flop = 4 * b.h * b.d * b.layers * sum(q * n for q, n in zip(b.q, b.n))
    cuts = statistics.quantiles(t[1], n=20)
    return dict(work=name, hits=hits, layers=b.layers, attn_ms=ms, attn_ms_per_hit=ms / hits,
                attn_p5_ms=cuts[0], attn_p95_ms=cuts[-1], concat_ms=statistics.median(t[0]),
                effective_tflops=flop / ms / 1e9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", nargs="+", help="batchNNNN-capG-C.json files from kv2trace.py --config-c")
    ap.add_argument("--out", default="gpu_attn.csv")
    ap.add_argument("--reps", type=int, default=100)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("no CUDA device")
    works = [(Path(p).stem, json.loads(Path(p).read_text())) for p in a.work]
    works.append(("a100-shape", dict(heads=4, dim=128, layers=5, users=[user(2048, 7000, 7000)] * 8)))
    device, gpu = torch.device("cuda"), torch.cuda.get_device_name()
    concat, attn, kernel = official()
    before = other_processes()
    print(f"{gpu}, torch {torch.__version__}, median of {a.reps} runs after tuning", flush=True)
    good = check(concat, attn, kernel, device)
    rows = []
    print(f"{'work':18}{'hits':>5}{'attention ms':>14}{'per hit ms':>12}{'p5 - p95 ms':>18}{'concat ms':>11}{'TFLOPS':>8}")
    for name, work in works:
        r = measure(name, work, concat, attn, kernel, device, a.reps)
        rows.append(r)
        spread = f"{r['attn_p5_ms']:.2f} - {r['attn_p95_ms']:.2f}"
        print(f"{name:18}{r['hits']:5d}{r['attn_ms']:14.3f}{r['attn_ms_per_hit']:12.3f}{spread:>18}"
              f"{r['concat_ms']:11.3f}{r['effective_tflops']:8.1f}", flush=True)
    problems, after = [] if good else ["kernel differs from the definition"], other_processes()
    if before is None or after is None:
        print("note: nvidia-smi could not list GPU processes; check yourself that the GPU was free")
    elif before or after:
        problems.append("other processes on the GPU")
        print("other GPU processes (pid, memory):", sorted(set(before + after)))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["gpu", "problems"])
        w.writeheader()
        w.writerows(dict(r, gpu=gpu, problems="; ".join(problems)) for r in rows)
    print(f"results -> {a.out}")
    if problems:
        sys.exit("do not use these numbers: " + "; ".join(problems))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Unit test for the config-B KVCache (KV_STORE=host) against the original GPU store,
and for its pre-allocated memory (KV_PREALLOC_GB).

Run from the repo root (dlrmv3_gr) so that generative_recommenders is importable:
    python kv_tools/kv_host_test.py
Without CUDA it falls back to CPU tensors and skips the prefetch test.

Ground truth: the K/V row of (user, layer, position) is a fixed function of the three,
so every gathered prefix can be checked exactly.
"""
import ast
import bisect
import os
import random
import sys
import threading
import time
import types
from collections import deque, OrderedDict
from typing import List, Optional, Tuple

import torch

sys.path.insert(0, os.getcwd())

L, DK, DV = 5, 8, 8
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float32
if DEV == "cpu":               # a CPU build of torch has no NVTX
    torch.cuda.nvtx.range_push = torch.cuda.nvtx.range_pop = lambda *a: None


def load_classes():
    """Import KVCache and STUStack.forward; fall back to extracting them from stu.py."""
    try:
        from generative_recommenders.modules import stu

        return stu.KVCache, stu.STUStack.forward
    except Exception as exc:  # missing triton/fbgemm on a laptop
        print(f"note: normal import failed ({type(exc).__name__}), extracting classes from stu.py")
        path = os.path.join("generative_recommenders", "modules", "stu.py")
        src = open(path, encoding="utf-8").read()
        tree = ast.parse(src)
        keep = [
            n
            for n in tree.body
            if (isinstance(n, ast.ClassDef) and n.name in ("_KVTrace", "_Slot", "_PinnedPool", "_HostEntry", "KVCache"))
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "_kv_logger" for t in n.targets))
            or (isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "_TRACE")
        ]
        stack = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "STUStack")
        fwd = next(n for n in stack.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
        mod = ast.Module(body=keep + [fwd], type_ignores=[])
        import atexit
        import logging

        g = {"torch": torch, "OrderedDict": OrderedDict, "deque": deque, "bisect": bisect, "threading": threading, "os": os,
             "time": time, "atexit": atexit, "Optional": Optional, "List": List, "Tuple": Tuple,
             "logging": logging, "__name__": "stu_extract"}
        exec(compile(mod, path, "exec"), g)
        return g["KVCache"], g["forward"]


KVCache, stack_forward = load_classes()


def truth(uid, layer, lo, hi, d, which):
    pos = torch.arange(lo, hi, dtype=DT).unsqueeze(1)
    col = torch.arange(d, dtype=DT).unsqueeze(0)
    base = uid * 100000 + layer * 10000 + (0 if which == "k" else 5000)
    return (base + pos * 0.5 + col * 0.01).to(DEV)


ROW = L * (DK + DV) * 4          # bytes per token (float32)
SLOT = 8192                      # a 10-token entry with headroom, rounded up by the pool


def make_cache(store, max_gb=None, headroom=None, prefetch=False, slots=0):
    """slots > 0 turns on the pre-allocated pool with room for that many small entries."""
    os.environ["KV_PREALLOC_GB"] = repr(slots * SLOT / 2**30)
    os.environ["KV_STORE"] = store
    os.environ["KV_PREFETCH"] = "1" if prefetch else "0"
    for key, val in (("KV_MAX_GB", max_gb), ("KV_HEADROOM", headroom)):
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = str(val)
    return KVCache(max_bytes=1 << 40)


def run_batch(kv, uids, uih_lens, ncand=3, use_prefetch=False):
    """One request batch: plan, check the gathered prefix, write back, finish."""
    cached, ents = kv.plan(uids, uih_lens)
    like = torch.empty(0, device=DEV, dtype=DT)
    if any(cached):
        if use_prefetch:
            pre = kv.prefetch_all(L, ents, cached, like, DK, DV)
        for i in range(L):
            if use_prefetch:
                k, v, ev = pre[i]
                torch.cuda.current_stream().wait_event(ev)
            else:
                k, v = kv.gather(i, ents, cached, like, DK, DV)
            exp_k = [truth(u, i, 0, c, DK, "k") for u, c in zip(uids, cached) if c]
            exp_v = [truth(u, i, 0, c, DV, "v") for u, c in zip(uids, cached) if c]
            assert torch.equal(k, torch.cat(exp_k)), f"layer {i} k mismatch"
            assert torch.equal(v, torch.cat(exp_v)), f"layer {i} v mismatch"
    full_lens = [n + ncand for n in uih_lens]
    kv_out = []
    for i in range(L):
        ks, vs = [], []
        for u, n in zip(uids, uih_lens):
            ks += [truth(u, i, 0, n, DK, "k"), torch.full((ncand, DK), -1.0, device=DEV, dtype=DT)]
            vs += [truth(u, i, 0, n, DV, "v"), torch.full((ncand, DV), -1.0, device=DEV, dtype=DT)]
        kv_out.append((torch.cat(ks), torch.cat(vs)))
    if any(cached):
        pending = kv.prepare(kv_out, uids, uih_lens, full_lens, cached, ents)
    else:
        pending = kv.prepare(kv_out, uids, uih_lens, full_lens)
    kv.stash(pending, ents)
    if DEV == "cuda":
        torch.cuda.current_stream().synchronize()
    kv.finish()
    return cached


def check_lengths(kv, expect):
    for uid, n in expect.items():
        got = kv.length(uid)
        assert got == n, f"user {uid}: length {got} != {n}"


def scenario(store, headroom=None, prefetch=False, slots=0):
    kv = make_cache(store, headroom=headroom, prefetch=prefetch, slots=slots)
    # miss, then hits that grow (in-place append or regrow), then a hit with no growth
    run_batch(kv, [1, 2], [10, 20], use_prefetch=prefetch)
    assert kv.hit == 0 and kv.tot == 2
    c = run_batch(kv, [1, 2, 3], [12, 20, 7], use_prefetch=prefetch)
    assert c == [10, 20, 0], c
    c = run_batch(kv, [1, 3], [30, 9], use_prefetch=prefetch)
    assert c == [12, 7], c
    c = run_batch(kv, [1], [25], use_prefetch=prefetch)  # shorter request: uses 25 cached rows
    assert c == [25], c
    check_lengths(kv, {1: 30, 2: 20, 3: 9})
    return kv


def test_single_thread():
    g = scenario("gpu")
    h = scenario("host")
    assert (g.hit, g.tot, g._bytes) == (h.hit, h.tot, h._bytes), (g.stats(), h.stats())
    h0 = scenario("host", headroom=0.0)  # every growth reallocates
    assert h0.regrows > 0, h0.stats()
    h_big = scenario("host", headroom=2.0)  # growth fits in place
    assert h_big.regrows == 0, h_big.stats()
    print("single-thread ok:", h.stats())
    print("  headroom 0:", h0.stats())


def test_eviction():
    for store, slots in (("gpu", 0), ("host", 0), ("host", 6)):
        kv = make_cache(store, max_gb=(25 * ROW) / 2**30, slots=slots)
        run_batch(kv, [1], [10])
        run_batch(kv, [2], [10])
        run_batch(kv, [3], [10])  # 30 rows > 25: user 1 is evicted
        assert kv.evictions == 1 and kv.length(1) == 0, kv.stats()
        c = run_batch(kv, [1, 3], [10, 12])
        assert c == [0, 10], c
    print("eviction ok")


def test_merge():
    """Random takes and returns: pieces never overlap, and everything merges back."""
    kv = make_cache("host", slots=64)
    pool, rnd, held = kv._get_pool(), random.Random(1), []
    total = pool.available()
    for step in range(4000):
        if held and rnd.random() < 0.5:
            held.pop(rnd.randrange(len(held)))
        else:
            got = pool.take(rnd.randint(1, 5 * SLOT))
            if got[1] is not None:
                assert got[1].end - got[1].start >= len(got[0])
                held.append(got[1])
            del got          # a leftover reference would keep the piece taken
        used = sorted((s.chunk, s.start, s.end) for s in held)
        assert all(a[0] != b[0] or a[2] <= b[1] for a, b in zip(used, used[1:])), f"overlap at step {step}"
        assert pool.available() + sum(e - s for _, s, e in used) == total, f"lost memory at step {step}"
    held.clear()
    assert pool.available() == total and len(pool._free) == len(pool.chunks), pool._free
    print("merge ok")


def test_pool():
    g, h = scenario("gpu"), scenario("host", slots=16)
    assert (g.hit, g.tot, g._bytes) == (h.hit, h.tot, h._bytes), (g.stats(), h.stats())
    assert h._pool.misses == 0 and h._pool.taken >= 3, h.stats()
    h0 = scenario("host", headroom=0.0, slots=16)        # regrown entries come from the pool too
    assert h0.regrows > 0 and h0._pool.misses == 0, h0.stats()

    # memory for 4 entries serves 50 users one after another, because evicted entries return theirs
    kv = make_cache("host", max_gb=(25 * ROW) / 2**30, slots=4)
    for u in range(50):
        run_batch(kv, [u], [10])
    assert kv._pool.misses == 0 and kv._pool.taken == 50 and kv.evictions == 48, kv.stats()

    # an entry that a batch still reads keeps its slot after it was evicted
    cached, ents = kv.plan([49], [10])
    assert cached == [10]
    for u in range(100, 120):
        run_batch(kv, [u], [10])
    assert kv.length(49) == 0, "user 49 should be evicted"
    for i in range(L):
        assert torch.equal(ents[0].k[i, :10].to(DEV), truth(49, i, 0, 10, DK, "k")), "slot reused while in use"
        assert torch.equal(ents[0].v[i, :10].to(DEV), truth(49, i, 0, 10, DV, "v")), "slot reused while in use"
    before = kv._pool.available()
    del ents
    assert kv._pool.available() == before + SLOT, "slot not returned"

    # a full pool falls back to normal allocations, and clear() returns everything
    kv = make_cache("host", slots=2)
    run_batch(kv, [1, 2, 3, 4], [10, 300, 12, 13])
    assert kv._pool.misses >= 2, kv.stats()
    run_batch(kv, [1, 2, 3, 4], [11, 301, 13, 14])
    kv = make_cache("host", slots=8)
    run_batch(kv, [1, 2, 3], [10, 11, 12])
    kv.clear()
    assert kv._pool.available() == 8 * SLOT and kv._pool.taken == 0 and kv.pin_calls == 0, kv.stats()
    print("pool ok:", h.stats())


def test_recompute():
    """KV_MAX_GB=0 must run the layers without any K/V work; other capacities must not change."""
    for max_gb in (0, 1):
        seen = []

        def layer(x, kv_caching_lengths, kv_out, **_):
            seen.append((kv_caching_lengths, kv_out))
            if kv_out is not None:
                kv_out.append((torch.zeros(13, DK, device=DEV), torch.zeros(13, DV, device=DEV)))
            return x + 1

        kv = make_cache("gpu", max_gb=max_gb)
        stack = types.SimpleNamespace(kv_cache=kv, _stu_layers=[layer] * L)
        lengths = torch.tensor([10])
        x = stack_forward(stack, x=torch.zeros(1), x_lengths=None, x_offsets=None, max_seq_len=13,
                          num_targets=None, max_kv_caching_len=10, kv_caching_lengths=lengths,
                          user_ids=[7], uih_lens=[10], full_lens=[13])
        kv.finish()
        assert x.item() == L and len(seen) == L
        if max_gb == 0:
            assert all(a is None and b is None for a, b in seen), "recompute still does K/V work"
            assert kv.length(7) == 0
        else:
            assert all(a is lengths and b is not None for a, b in seen) and kv.length(7) == 10
    print("recompute ok")


def test_threads(store, prefetch=False, n_threads=4, n_batches=60, seed=0, slots=0, max_rows=None):
    kv = make_cache(store, headroom=0.1, prefetch=prefetch, slots=slots,
                    max_gb=max_rows * ROW / 2**30 if max_rows else None)
    lens = {u: 5 for u in range(8)}
    lock = threading.Lock()
    errors = []

    def worker(tid):
        rnd = random.Random(seed + tid)
        try:
            for _ in range(n_batches):
                uids = rnd.sample(range(8), 3)
                with lock:
                    for u in uids:
                        lens[u] += rnd.randint(0, 4)
                    uih = [lens[u] for u in uids]
                run_batch(kv, uids, uih, use_prefetch=prefetch)
        except Exception as exc:  # report instead of dying silently
            errors.append(repr(exc))

    ts = [threading.Thread(target=worker, args=(t,)) for t in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert not errors, errors[:3]
    print(f"threads ok ({store}, prefetch={int(prefetch)}, slots={slots}):", kv.stats())
    return kv


if __name__ == "__main__":
    print(f"device={DEV}")
    test_single_thread()
    test_eviction()
    test_threads("gpu")
    test_threads("host")
    test_merge()
    test_pool()
    test_recompute()
    for seed in range(3):            # few users fit, so memory is recycled under load
        kv = test_threads("host", seed=100 * seed, slots=128, max_rows=400)
        assert kv.evictions > 0 and kv._pool.misses == 0 and kv._pool.taken > 3 * 128, kv.stats()
    if DEV == "cuda":
        scenario("host", prefetch=True)
        test_threads("host", prefetch=True)
        scenario("host", prefetch=True, slots=16)
        kv = test_threads("host", prefetch=True, slots=128, max_rows=400)
        assert kv.evictions > 0 and kv._pool.misses == 0, kv.stats()
        print("prefetch ok")
    else:
        print("prefetch test skipped (no CUDA)")
    print("ALL PASSED")

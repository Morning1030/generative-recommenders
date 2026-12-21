# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#!/usr/bin/env python3

# pyre-strict
import abc
import atexit
import bisect
import logging
import os
import threading
import time
from collections import deque, OrderedDict
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from generative_recommenders.common import fx_unwrap_optional_tensor, HammerModule, HammerKernel
from generative_recommenders.ops.hstu_attention import delta_hstu_mha
from generative_recommenders.ops.hstu_compute import (
    hstu_compute_output,
    hstu_compute_uqvk,
    hstu_preprocess_and_attention,
)
from generative_recommenders.ops.jagged_tensors import concat_2D_jagged, split_2D_jagged
from torch.autograd.profiler import record_function


try:
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops")
    torch.ops.load_library("//deeplearning/fbgemm/fbgemm_gpu:sparse_ops_cpu")
except OSError:
    pass


_kv_logger = logging.getLogger(__name__)


class _KVTrace:
    """Logical K/V transfer log for building CXL simulator traces (KV_TRACE=<path>).

    One CSV row per event and no addresses: kv2trace.py decides where each entry
    lives, because host pointers say nothing about CXL placement.
    Columns: kind,batch,tid,t_ns,uid,eid,layer,r0,r1,aux

      M      tensor shape, once per process      layer=L, r0=dk, r1=dv, aux=element bytes
      CLEAR  cache cleared (warmup ends here)
      P      plan, one row per user of a batch   eid of the hit entry (-1 = miss),
                                                 r0=cached rows, r1=sequence rows
      Q      candidates, one row per user        aux=number of candidates
      N      new host entry                      eid, aux=capacity in rows
      R      read CXL->GPU, one layer of a user  eid, layer, rows [r0, r1)
      W      write GPU->CXL, every layer         eid (-1 = no entry), rows [r0, r1),
                                                 aux=new|app|grow|dup|lost
      G      regrow copy inside CXL, every layer eid=destination, rows [r0, r1), aux=source eid

    R bytes add up to h2d_bytes and W bytes to d2h_bytes exactly; kv2trace.py checks it.
    """

    def __init__(self, path: str) -> None:
        self._f = open(path, "w", buffering=1 << 20)
        self._lock = threading.Lock()
        self._next_batch = 0
        self._f.write("kind,batch,tid,t_ns,uid,eid,layer,r0,r1,aux\n")
        atexit.register(self.close)

    def new_batch(self) -> int:
        with self._lock:
            b = self._next_batch
            self._next_batch += 1
            return b

    def log(self, kind, batch, uid, eid, layer, r0, r1, aux) -> None:
        line = (f"{kind},{batch},{threading.get_ident()},{time.perf_counter_ns()},"
                f"{uid},{eid},{layer},{r0},{r1},{aux}\n")
        with self._lock:
            if not self._f.closed:
                self._f.write(line)

    def flush(self) -> None:
        with self._lock:
            if not self._f.closed:
                self._f.flush()

    def close(self) -> None:
        with self._lock:
            if not self._f.closed:
                self._f.close()


_TRACE: Optional[_KVTrace] = (
    _KVTrace(os.environ["KV_TRACE"]) if os.environ.get("KV_TRACE") else None
)


class _Slot:
    """A piece of a _PinnedPool. It goes back to the pool when its last reference is dropped.

    Every batch holds the entries it reads or writes until its GPU stream is
    synchronized (stash/finish), so a slot is never reused under a running copy.
    """

    __slots__ = ("pool", "chunk", "start", "end")

    def __init__(self, pool: "_PinnedPool", chunk: int, start: int, end: int) -> None:
        self.pool, self.chunk, self.start, self.end = pool, chunk, start, end

    def __del__(self) -> None:
        # No lock: this can run anywhere, and deque.append is atomic.
        self.pool.returned.append((self.chunk, self.start, self.end))


class _PinnedPool:
    """Pinned host memory allocated once, so a new user costs no cudaHostAlloc (KV_PREALLOC_GB).

    First fit over a sorted list of free pieces; returned pieces merge with their
    neighbours. If nothing fits, the caller falls back to a normal pinned allocation.
    """

    CHUNK = 4 * 2**30   # a power of two: PyTorch's pinned allocator rounds sizes up to one
    ALIGN = 4096

    def __init__(self, total_bytes: int, pin: bool) -> None:
        size = min(self.CHUNK, total_bytes)
        n = -(-total_bytes // size)
        self.chunks = [torch.empty(size, dtype=torch.uint8, pin_memory=pin) for _ in range(n)]
        self._free = [(c, 0, size) for c in range(n)]   # (chunk, start, end), sorted
        self.returned = deque()                         # pieces given back, not merged yet
        self._lock = threading.Lock()
        self.taken = self.misses = 0

    def take(self, nbytes: int):
        """Return (uint8 tensor of nbytes, its slot), or (None, None) if nothing fits."""
        size = -(-nbytes // self.ALIGN) * self.ALIGN
        with self._lock:
            self._merge()
            for i, (c, start, end) in enumerate(self._free):
                if end - start >= size:
                    if end - start == size:
                        del self._free[i]
                    else:
                        self._free[i] = (c, start + size, end)
                    self.taken += 1
                    return self.chunks[c][start:start + nbytes], _Slot(self, c, start, start + size)
            self.misses += 1
        return None, None

    def available(self) -> int:
        with self._lock:
            self._merge()
            return sum(end - start for _, start, end in self._free)

    def _merge(self) -> None:
        while self.returned:
            c, start, end = self.returned.popleft()
            i = bisect.bisect_left(self._free, (c, start, end))
            if i < len(self._free) and self._free[i][:2] == (c, end):
                end = self._free.pop(i)[2]
            if i and self._free[i - 1][0] == c and self._free[i - 1][2] == start:
                i -= 1
                start = self._free.pop(i)[1]
            self._free.insert(i, (c, start, end))


class _HostEntry:
    """K/V of one user in pinned host memory (config B: host memory stands in for CXL).

    k, v: [num_layers, cap, dim]; rows [0, n) are valid. Rows below n are never
    overwritten, so a reader that planned with length <= n can copy them while
    another thread appends rows at n and beyond. eid names the entry in KV_TRACE.
    slot owns the memory of k and v when it comes from the pre-allocated pool.
    """

    __slots__ = ("k", "v", "n", "eid", "slot")

    def __init__(self, k: torch.Tensor, v: torch.Tensor, n: int, eid: int = -1, slot=None) -> None:
        self.k, self.v, self.n, self.eid, self.slot = k, v, n, eid, slot

    @property
    def cap(self) -> int:
        return self.k.shape[1]


class KVCache():
    """Per-user K/V cache.

    KV_STORE=gpu (default) keeps the original GPU-resident cache.
    KV_STORE=host is config B: K/V live in pinned host memory, each layer's cached
    prefix is copied to the GPU when needed, and only new rows are written back.
    KV_PREFETCH=1 (host only) copies all layers on a side stream up front so the
    copies overlap with compute; otherwise each layer's copy is issued on the
    current stream right before that layer (no overlap, upper bound).
    KV_MAX_GB overrides the capacity (0 = never store, plain recompute).
    KV_HEADROOM is the spare fraction of rows
    reserved per host entry so appends rarely reallocate.
    KV_PREALLOC_GB (host only, default 0 = off) allocates that much pinned memory once,
    at the first write during warmup, and places all entries in it.
    stats() reports the time spent in pinned allocations since the last clear (pin_*).
    """

    def __init__(self, max_bytes: int):
        self.store = os.environ.get("KV_STORE", "gpu")
        assert self.store in ("gpu", "host"), f"unknown KV_STORE={self.store}"
        if "KV_MAX_GB" in os.environ:
            max_bytes = int(float(os.environ["KV_MAX_GB"]) * 2**30)
        self.prefetch = self.store == "host" and os.environ.get("KV_PREFETCH", "0") == "1"
        self.headroom = float(os.environ.get("KV_HEADROOM", "0.25"))
        self.prealloc = int(float(os.environ.get("KV_PREALLOC_GB", "0")) * 2**30)
        self._pool, self._pool_lock = None, threading.Lock()
        self._pin = torch.cuda.is_available()
        self._pin_lock = threading.Lock()
        self._reset_pin_stats()
        self._dict, self._bytes, self._max_bytes = OrderedDict(), 0, max_bytes
        self._lock = threading.Lock()
        self._tls = threading.local()
        self.hit = self.tot = self.evictions = 0
        self.h2d_bytes = self.d2h_bytes = self.regrows = 0
        self._eid = 0                # next host entry id (KV_TRACE)
        self._traced_shape = False   # M row written
        _kv_logger.warning(
            f"KVCache store={self.store} prefetch={int(self.prefetch)} "
            f"max_bytes={max_bytes} headroom={self.headroom} prealloc={self.prealloc} "
            f"trace={os.environ.get('KV_TRACE', '')}"
        )

    # ---- pinned host memory ----
    def _reset_pin_stats(self):
        self.pin_calls = self.pin_slow = 0
        self.pin_ms = self.pin_max_ms = 0.0

    def _pinned(self, shape, dtype):
        t = time.perf_counter()
        x = torch.empty(shape, dtype=dtype, pin_memory=self._pin)
        ms = (time.perf_counter() - t) * 1e3
        with self._pin_lock:
            self.pin_calls += 1
            self.pin_slow += ms > 1
            self.pin_ms += ms
            self.pin_max_ms = max(self.pin_max_ms, ms)
        return x

    def _get_pool(self):
        # Created on first use, not in __init__: the model may be built under another
        # device context, and the first write happens during warmup, before any timing.
        if self._pool is None and self.prealloc and self.store == "host":
            with self._pool_lock:
                if self._pool is None:
                    t = time.perf_counter()
                    self._pool = _PinnedPool(self.prealloc, self._pin)
                    _kv_logger.warning(
                        f"KVCache pool: {self.prealloc / 2**30:.1f} GiB in {time.perf_counter() - t:.1f} s"
                    )
        return self._pool

    def _entry_memory(self, L, cap, dk, dv, dt):
        """Memory for one entry: k [L, cap, dk], v [L, cap, dv] and the slot that owns it (or None)."""
        pool = self._get_pool()
        if pool is not None:
            esize = torch.empty(0, dtype=dt).element_size()
            buf, slot = pool.take(L * cap * (dk + dv) * esize)
            if slot is not None:
                nk = L * cap * dk * esize
                return buf[:nk].view(dt).view(L, cap, dk), buf[nk:].view(dt).view(L, cap, dv), slot
        return self._pinned((L, cap, dk), dt), self._pinned((L, cap, dv), dt), None

    # ---- KV_TRACE helpers: no-ops unless KV_TRACE is set ----
    def _tr(self, kind, uid=-1, eid=-1, layer=-1, r0=0, r1=0, aux=""):
        if _TRACE is not None:
            _TRACE.log(kind, getattr(self._tls, "batch", -1), uid, eid, layer, r0, r1, aux)

    def _tr_shape(self, L, dk, dv, esize):
        if _TRACE is not None and not self._traced_shape:
            self._traced_shape = True
            self._tr("M", layer=L, r0=dk, r1=dv, aux=esize)

    def _tr_uids(self, n):
        uids = getattr(self._tls, "uids", None) if _TRACE is not None else None
        return uids if uids is not None and len(uids) == n else [-1] * n

    def _new_eid(self):          # call with self._lock held
        self._eid += 1
        return self._eid

    def trace_candidates(self, num_candidates):
        # One Q row per user of the batch this thread planned last.
        if _TRACE is None:
            return
        for u, nc in zip(self._tr_uids(len(num_candidates)), num_candidates):
            self._tr("Q", u, aux=nc)

    @property
    def max_bytes(self):
        return self._max_bytes

    @staticmethod
    def _len(e):
        return e.n if isinstance(e, _HostEntry) else e[0].shape[1]

    @staticmethod
    def _nbytes(e):
        # bytes of a entry = number of elements * bytes per element * 2
        if isinstance(e, _HostEntry):
            # count valid rows only, so eviction behaves like the GPU store
            return e.n * (e.k.shape[0] * e.k.shape[2] + e.v.shape[0] * e.v.shape[2]) * e.k.element_size()
        return e[0].numel() * e[0].element_size() * 2

    def _evict(self):
        while self._bytes > self._max_bytes and len(self._dict) > 1:
            _, ev = self._dict.popitem(last=False)
            self._bytes -= self._nbytes(ev)
            self.evictions += 1

    def length(self, uid):
        e = self._dict.get(uid)
        return self._len(e) if e is not None else 0

    def clear(self):
        with self._lock:
            self._dict.clear()
            self._bytes = 0
            self.hit = self.tot = self.evictions = 0
            self.h2d_bytes = self.d2h_bytes = self.regrows = 0
            with self._pin_lock:
                self._reset_pin_stats()
            if self._pool is not None:
                self._pool.taken = self._pool.misses = 0
            self._tr("CLEAR")
        if _TRACE is not None:
            _TRACE.flush()

    def stats(self) -> str:
        if _TRACE is not None:
            _TRACE.flush()
        with self._lock:
            if self.store == "host":
                alloc = sum((e.k.numel() + e.v.numel()) * e.k.element_size() for e in self._dict.values())
            else:
                alloc = self._bytes
            return (
                f"hit={self.hit} tot={self.tot} evictions={self.evictions} bytes={self._bytes} "
                f"store={self.store} prefetch={int(self.prefetch)} alloc_bytes={alloc} "
                f"h2d_bytes={self.h2d_bytes} d2h_bytes={self.d2h_bytes} regrows={self.regrows} "
                f"pin_calls={self.pin_calls} pin_slow={self.pin_slow} pin_ms={self.pin_ms:.0f} "
                f"pin_max_ms={self.pin_max_ms:.1f} pool_gb={self.prealloc / 2**30:g} "
                f"pool_taken={self._pool.taken if self._pool else 0} "
                f"pool_misses={self._pool.misses if self._pool else 0}"
            )

    def update(self, uid, k, v):
        with self._lock:
            old = self._dict.get(uid)
            if old is not None:
                if old[0].shape[1] >= k.shape[1]:
                    return
                self._bytes -= self._nbytes(old)
            self._dict[uid] = (k, v)
            self._dict.move_to_end(uid)
            self._bytes += self._nbytes((k, v))
            self._evict()

    def _update_host(self, uid, start, end, hk, hv, base, slot=None):
        # hk/hv hold rows [start, end) of every layer. For a miss (start == 0) they are
        # already sized with headroom and become the entry itself.
        # KV_TRACE: every call logs exactly one W row for the rows [start, end) that
        # _prepare_host copied off the GPU, aimed at the entry a direct CXL write
        # would land in (the pinned staging buffer is an artifact of host emulation).
        with self._lock:
            old = self._dict.get(uid)
            if old is not None and old.n >= end:
                self._tr("W", uid, old.eid, -1, start, end, "dup")
                return
            if start == 0:
                new = _HostEntry(hk, hv, end, self._new_eid(), slot)
                self._tr("N", uid, new.eid, aux=new.cap)
                self._tr("W", uid, new.eid, -1, 0, end, "new")
            else:
                if old is not None and old.n >= start:
                    base = old
                if base is None or base.n < start:
                    self._tr("W", uid, getattr(base, "eid", -1), -1, start, end, "lost")
                    return  # rows [0, start) are gone; skip like a lost race
                if base is old and old.cap >= end:
                    a = old.n - start  # rows [start, old.n) are already there
                    old.k[:, old.n:end].copy_(hk[:, a:])
                    old.v[:, old.n:end].copy_(hv[:, a:])
                    self._tr("W", uid, old.eid, -1, start, end, "app")
                    self._bytes -= self._nbytes(old)
                    old.n = end
                    self._bytes += self._nbytes(old)
                    self._dict.move_to_end(uid)
                    self._evict()
                    return
                cap = int(end * (1 + self.headroom)) + 1
                k, v, slot = self._entry_memory(hk.shape[0], cap, hk.shape[2], hv.shape[2], hk.dtype)
                k[:, :start].copy_(base.k[:, :start])
                v[:, :start].copy_(base.v[:, :start])
                k[:, start:end].copy_(hk)
                v[:, start:end].copy_(hv)
                new = _HostEntry(k, v, end, self._new_eid(), slot)
                self._tr("N", uid, new.eid, aux=cap)
                self._tr("G", uid, new.eid, -1, 0, start, base.eid)
                self._tr("W", uid, new.eid, -1, start, end, "grow")
                self.regrows += 1
            if old is not None:
                self._bytes -= self._nbytes(old)
            self._dict[uid] = new
            self._dict.move_to_end(uid)
            self._bytes += self._nbytes(new)
            self._evict()

    def plan(self, user_ids, uih_lens):
        ents, cached = [], []
        with self._lock:
            for u, n in zip(user_ids, uih_lens):
                e = self._dict.get(u)               # e would be a tuple of (k, v)
                if e is not None:
                    self._dict.move_to_end(u)
                    ents.append(e)
                    cached.append(min(self._len(e), n))
                else:
                    ents.append(None)
                    cached.append(0)
            self.hit += sum(1 for c in cached if c)
            self.tot += len(cached)
        if _TRACE is not None:
            # plan -> dense forward -> finish all run on this thread, so the batch id
            # and user order travel in thread-local storage.
            self._tls.batch = _TRACE.new_batch()
            self._tls.uids = list(user_ids)
            for u, n, c, e in zip(user_ids, uih_lens, cached, ents):
                self._tr("P", u, getattr(e, "eid", -1), -1, c, n)
        return cached, ents

    def gather(self, i, ents, cached_lens, like, dk, dv):   # 取代 load()，不碰 layer
        if self.store == "host":
            return self._gather_host(i, ents, cached_lens, like, dk, dv)
        k = [e[0][i, :c] for e, c in zip(ents, cached_lens) if c]
        v = [e[1][i, :c] for e, c in zip(ents, cached_lens) if c]
        return (torch.cat(k) if k else like.new_empty((0, dk)),
                torch.cat(v) if v else like.new_empty((0, dv)))

    def _gather_host(self, i, ents, cached_lens, like, dk, dv):
        # Copy layer i's cached prefix of every hit user from host to one jagged GPU tensor.
        dt = next((e.k.dtype for e, c in zip(ents, cached_lens) if c), like.dtype)
        tot = sum(cached_lens)
        k = torch.empty((tot, dk), dtype=dt, device=like.device)
        v = torch.empty((tot, dv), dtype=dt, device=like.device)
        o = 0
        for u, e, c in zip(self._tr_uids(len(ents)), ents, cached_lens):
            if c:
                k[o:o + c].copy_(e.k[i, :c], non_blocking=True)
                v[o:o + c].copy_(e.v[i, :c], non_blocking=True)
                o += c
                self._tr_shape(e.k.shape[0], e.k.shape[2], e.v.shape[2], e.k.element_size())
                self._tr("R", u, e.eid, i, 0, c)
        with self._lock:
            self.h2d_bytes += (k.numel() + v.numel()) * k.element_size()
        return k, v

    def prefetch_all(self, num_layers, ents, cached_lens, like, dk, dv):
        # Issue every layer's host-to-GPU copy on a per-thread side stream; the caller
        # waits on layer i's event right before layer i, so copies overlap compute.
        side = getattr(self._tls, "stream", None)
        if side is None:
            side = self._tls.stream = torch.cuda.Stream(device=like.device)
        main = torch.cuda.current_stream(like.device)
        out = []
        for i in range(num_layers):
            with torch.cuda.stream(side):
                k, v = self._gather_host(i, ents, cached_lens, like, dk, dv)
                ev = torch.cuda.Event()
                ev.record(side)
            # k, v were allocated on the side stream and are used on main
            k.record_stream(main)
            v.record_stream(main)
            out.append((k, v, ev))
        return out

    def prepare(self, kv_out, user_ids, uih_lens, full_lens, cached_lens=None, ents=None):          # 只做 stack，不放進字典
        offs = [0]
        for n in full_lens:
            offs.append(offs[-1] + n)
        if self.store == "host":
            return self._prepare_host(kv_out, user_ids, uih_lens, offs, cached_lens, ents)
        pending = []
        for i, uid in enumerate(user_ids):
            if uih_lens[i] > self.length(uid):
                s, e = offs[i], offs[i] + uih_lens[i]
                pending.append((uid,
                                torch.stack([k[s:e] for k, _ in kv_out]),
                                torch.stack([v[s:e] for _, v in kv_out])))
        return pending

    def _prepare_host(self, kv_out, user_ids, uih_lens, offs, cached_lens, ents):
        # Start the GPU-to-host copy of only the rows the cache does not have yet.
        # The copies finish before finish() runs (it follows a stream synchronize).
        L = len(kv_out)
        dk, dv = kv_out[0][0].shape[1], kv_out[0][1].shape[1]
        dt = kv_out[0][0].dtype
        self._tr_shape(L, dk, dv, kv_out[0][0].element_size())
        pending, nbytes = [], 0
        for i, uid in enumerate(user_ids):
            end = uih_lens[i]
            if end <= self.length(uid):
                continue
            start = cached_lens[i] if cached_lens is not None else 0
            base = ents[i] if (ents is not None and start) else None
            rows = end - start
            if start == 0:           # this memory becomes the entry
                cap = int(end * (1 + self.headroom)) + 1
                hk, hv, slot = self._entry_memory(L, cap, dk, dv, dt)
            else:                    # small staging buffer for the appended rows
                hk, hv, slot = self._pinned((L, rows, dk), dt), self._pinned((L, rows, dv), dt), None
            s = offs[i]
            for j, (k, v) in enumerate(kv_out):
                hk[j, :rows].copy_(k[s + start:s + end], non_blocking=True)
                hv[j, :rows].copy_(v[s + start:s + end], non_blocking=True)
            pending.append((uid, start, end, hk, hv, base, slot))
            nbytes += rows * L * (dk + dv) * hk.element_size()
        with self._lock:
            self.d2h_bytes += nbytes
        return pending

    def stash(self, pending, held):                         # held：讓用到的 entry 活到 finish()
        self._tls.pending, self._tls.held = pending, held

    def finish(self):                                       # 必須在 stream synchronize 之後呼叫
        for item in getattr(self._tls, "pending", []):
            if self.store == "host":
                self._update_host(*item)
            else:
                self.update(*item)
        self._tls.pending, self._tls.held = [], []
            
class STU(HammerModule, abc.ABC):
    def cached_forward(
        self,
        delta_x: torch.Tensor,
        num_targets: torch.Tensor,
        max_kv_caching_len: int = 0,
        kv_caching_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    @abc.abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        x_offsets: torch.Tensor,
        max_seq_len: int,
        num_targets: torch.Tensor,
        max_kv_caching_len: int = 0,
        kv_caching_lengths: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pass


@dataclass
class STULayerConfig:
    embedding_dim: int
    num_heads: int
    hidden_dim: int
    attention_dim: int
    output_dropout_ratio: float = 0.3
    causal: bool = True
    target_aware: bool = True
    max_attn_len: Optional[int] = None
    attn_alpha: Optional[float] = None
    use_group_norm: bool = False
    recompute_normed_x: bool = True
    recompute_uvqk: bool = True
    recompute_y: bool = True
    sort_by_length: bool = True
    contextual_seq_len: int = 0


@torch.fx.wrap
def _update_kv_cache(
    max_seq_len: int,
    seq_offsets: torch.Tensor,
    k: Optional[torch.Tensor],
    v: Optional[torch.Tensor],
    max_kv_caching_len: int,
    kv_caching_lengths: Optional[torch.Tensor],
    orig_k_cache: Optional[torch.Tensor],
    orig_v_cache: Optional[torch.Tensor],
    orig_max_kv_caching_len: int,
    orig_kv_caching_offsets: Optional[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], int, Optional[torch.Tensor]]:
    if kv_caching_lengths is not None:
        kv_caching_offsets = torch.ops.fbgemm.asynchronous_complete_cumsum(
            kv_caching_lengths
        )
        delta_offsets = seq_offsets - kv_caching_offsets
        k2 = fx_unwrap_optional_tensor(k); k2 = k2.flatten(1, 2) if k2.dim() == 3 else k2
        v2 = fx_unwrap_optional_tensor(v); v2 = v2.flatten(1, 2) if v2.dim() == 3 else v2
        k_cache, _ = split_2D_jagged(
            max_seq_len=max_seq_len,
            values=k2,
            max_len_left=None,
            max_len_right=None,
            offsets_left=kv_caching_offsets,
            offsets_right=delta_offsets,
            kernel=HammerKernel.TRITON
        )
        v_cache, _ = split_2D_jagged(
            max_seq_len=max_seq_len,
            values=v2,
            max_len_left=None,
            max_len_right=None,
            offsets_left=kv_caching_offsets,
            offsets_right=delta_offsets,
            kernel=HammerKernel.TRITON
        )
        if max_kv_caching_len == 0:
            max_kv_caching_len = int(kv_caching_lengths.max().item())
        return (
            k_cache,
            v_cache,
            max_kv_caching_len,
            kv_caching_offsets,
        )
    else:
        return (
            orig_k_cache,
            orig_v_cache,
            orig_max_kv_caching_len,
            orig_kv_caching_offsets,
        )


@torch.fx.wrap
def _construct_full_kv(
    delta_k: torch.Tensor,
    delta_v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    max_kv_caching_len: int,
    max_delta_len: int,
    kv_caching_offsets: torch.Tensor,
    delta_offsets: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
    # L is the row of all the requests adding
    # B is batch size
    L, _ = delta_k.shape
    B = kv_caching_offsets.shape[0] - 1
    # delta_size = L // B
    full_k = concat_2D_jagged(
        max_seq_len=max_kv_caching_len + max_delta_len,
        values_left=k_cache,
        values_right=delta_k,
        max_len_left=max_kv_caching_len,
        max_len_right=None,
        offsets_left=kv_caching_offsets,
        offsets_right=delta_offsets,
        kernel=HammerKernel.TRITON
    )
    full_v = concat_2D_jagged(
        max_seq_len=max_kv_caching_len + max_delta_len,
        values_left=v_cache,
        values_right=delta_v,
        max_len_left=max_kv_caching_len,
        max_len_right=None,
        offsets_left=kv_caching_offsets,
        offsets_right=delta_offsets,
        kernel=HammerKernel.TRITON
    )
    full_kv_caching_offsets = kv_caching_offsets + delta_offsets
    return (
        full_k,
        full_v,
        max_kv_caching_len + max_delta_len,
        full_kv_caching_offsets,
    )


class STULayer(STU):
    max_kv_caching_len: int
    k_cache: Optional[torch.Tensor]
    v_cache: Optional[torch.Tensor]
    kv_caching_offsets: Optional[torch.Tensor]

    def __init__(
        self,
        config: STULayerConfig,
        is_inference: bool = False,
    ) -> None:
        super().__init__(
            is_inference=is_inference,
        )
        self.reset_kv_cache()
        self._num_heads: int = config.num_heads
        self._embedding_dim: int = config.embedding_dim
        self._hidden_dim: int = config.hidden_dim
        self._attention_dim: int = config.attention_dim
        self._output_dropout_ratio: float = config.output_dropout_ratio
        self._target_aware: bool = config.target_aware
        self._causal: bool = config.causal
        self._max_attn_len: int = config.max_attn_len or 0
        self._attn_alpha: float = config.attn_alpha or 1.0 / (self._attention_dim**0.5)
        self._use_group_norm: bool = config.use_group_norm
        self._recompute_normed_x: bool = config.recompute_normed_x
        self._recompute_uvqk: bool = config.recompute_uvqk
        self._recompute_y: bool = config.recompute_y
        self._sort_by_length: bool = config.sort_by_length
        self._contextual_seq_len: int = config.contextual_seq_len

        self._uvqk_weight: torch.nn.Parameter = torch.nn.Parameter(
            torch.empty(
                (
                    self._embedding_dim,
                    (self._hidden_dim * 2 + self._attention_dim * 2) * self._num_heads,
                )
            ),
        )
        torch.nn.init.xavier_uniform_(self._uvqk_weight)
        self._uvqk_beta: torch.nn.Parameter = torch.nn.Parameter(
            torch.zeros(
                (self._hidden_dim * 2 + self._attention_dim * 2) * self._num_heads,
            ),
        )
        self._input_norm_weight: torch.nn.Parameter = torch.nn.Parameter(
            torch.ones((self._embedding_dim,)),
        )
        self._input_norm_bias: torch.nn.Parameter = torch.nn.Parameter(
            torch.zeros((self._embedding_dim,)),
        )
        self._output_weight = torch.nn.Parameter(
            torch.empty(
                (
                    self._hidden_dim * self._num_heads * 3,
                    self._embedding_dim,
                )
            ),
        )
        torch.nn.init.xavier_uniform_(self._output_weight)
        output_norm_shape: int = (
            self._hidden_dim * self._num_heads
            if not self._use_group_norm
            else self._num_heads
        )
        self._output_norm_weight: torch.nn.Parameter = torch.nn.Parameter(
            torch.ones((output_norm_shape,)),
        )
        self._output_norm_bias: torch.nn.Parameter = torch.nn.Parameter(
            torch.zeros((output_norm_shape,)),
        )

    def reset_kv_cache(self) -> None:
        self.k_cache = None
        self.v_cache = None
        self.kv_caching_offsets = None
        self.max_kv_caching_len = 0

    def update_kv_cache(
        self,
        max_seq_len: int,
        seq_offsets: torch.Tensor,
        k: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        max_kv_caching_len: int,
        kv_caching_lengths: Optional[torch.Tensor],
    ) -> None:
        self.k_cache, self.v_cache, self.max_kv_caching_len, self.kv_caching_offsets = (
            _update_kv_cache(
                max_seq_len=max_seq_len,
                seq_offsets=seq_offsets,
                k=k,
                v=v,
                max_kv_caching_len=max_kv_caching_len,
                kv_caching_lengths=kv_caching_lengths,
                orig_k_cache=self.k_cache,
                orig_v_cache=self.v_cache,
                orig_max_kv_caching_len=self.max_kv_caching_len,
                orig_kv_caching_offsets=self.kv_caching_offsets,
            )
        )

    def construct_full_kv(
        self,
        delta_k: torch.Tensor,
        delta_v: torch.Tensor,
        max_delta_len: int,
        delta_offsets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, int, torch.Tensor]:
        return _construct_full_kv(
            delta_k=delta_k,
            delta_v=delta_v,
            k_cache=fx_unwrap_optional_tensor(self.k_cache),
            v_cache=fx_unwrap_optional_tensor(self.v_cache),
            max_kv_caching_len=self.max_kv_caching_len,
            max_delta_len=max_delta_len,
            # pyrefly: ignore [bad-argument-type]
            kv_caching_offsets=self.kv_caching_offsets,
            delta_offsets=delta_offsets
        )

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        x_offsets: torch.Tensor,
        max_seq_len: int,
        num_targets: torch.Tensor,
        max_kv_caching_len: int = 0,
        kv_caching_lengths: Optional[torch.Tensor] = None,
        kv_out: Optional[list] = None
    ) -> torch.Tensor:
        with record_function("## stu_preprocess_and_attention ##"):
            u, attn_output, k, v = hstu_preprocess_and_attention(
                x=x,
                norm_weight=self._input_norm_weight.to(x.dtype),
                norm_bias=self._input_norm_bias.to(x.dtype),
                norm_eps=1e-6,
                num_heads=self._num_heads,
                attn_dim=self._attention_dim,
                hidden_dim=self._hidden_dim,
                uvqk_weight=self._uvqk_weight.to(x.dtype),
                uvqk_bias=self._uvqk_beta.to(x.dtype),
                max_seq_len=max_seq_len,
                seq_offsets=x_offsets,
                attn_alpha=self._attn_alpha,
                causal=self._causal,
                num_targets=num_targets if self._target_aware else None,
                max_attn_len=self._max_attn_len,
                contextual_seq_len=self._contextual_seq_len,
                recompute_uvqk_in_backward=self._recompute_uvqk,
                recompute_normed_x_in_backward=self._recompute_normed_x,
                sort_by_length=self._sort_by_length,
                prefill=kv_caching_lengths is not None,
                kernel=self.hammer_kernel(),
            )

        if kv_out is not None:
            # nk, nv, _, _ = _update_kv_cache(
            #     max_seq_len=max_seq_len,
            #     seq_offsets=x_offsets,
            #     k=k,
            #     v=v,
            #     max_kv_caching_len=max_kv_caching_len,
            #     kv_caching_lengths=kv_caching_lengths,
            #     orig_k_cache=None, orig_v_cache=None,
            #     orig_max_kv_caching_len=0, orig_kv_caching_offsets=None)
            kv_out.append((
                k.flatten(1, 2) if k.dim() == 3 else k,
                v.flatten(1, 2) if v.dim() == 3 else v,
            ))
        else:
            self.update_kv_cache(
                max_seq_len=max_seq_len,
                seq_offsets=x_offsets,
                k=k,
                v=v,
                max_kv_caching_len=max_kv_caching_len,
                kv_caching_lengths=kv_caching_lengths
        )
        with record_function("## stu_compute_output ##"):
            return hstu_compute_output(
                attn=attn_output,
                u=u,
                x=x,
                norm_weight=self._output_norm_weight.to(x.dtype),
                norm_bias=self._output_norm_bias.to(x.dtype),
                norm_eps=1e-6,
                dropout_ratio=self._output_dropout_ratio,
                output_weight=self._output_weight.to(x.dtype),
                group_norm=self._use_group_norm,
                num_heads=self._num_heads,
                linear_dim=self._hidden_dim,
                concat_u=True,
                concat_x=True,
                mul_u_activation_type="none",
                training=self.training,
                kernel=self.hammer_kernel(),
                recompute_y_in_backward=self._recompute_y,
            )

    def cached_forward(
        self,
        delta_x: torch.Tensor,
        num_targets: torch.Tensor,
        max_kv_caching_len: int = 0,
        max_delta_len: int = 0,
        kv_caching_lengths: Optional[torch.Tensor] = None,
        delta_offsets: Optional[torch.Tensor] = None,
        k_cache: Optional[torch.Tensor] = None,
        v_cache: Optional[torch.Tensor] = None,
        kv_caching_offsets: Optional[torch.Tensor] = None,
        kv_out: Optional[list] = None,
    ) -> torch.Tensor:
        with record_function("## stu_compute_uqvk ##"):
            delta_u, delta_q, delta_k, delta_v = hstu_compute_uqvk(
                x=delta_x,
                norm_weight=self._input_norm_weight.to(delta_x.dtype),
                norm_bias=self._input_norm_bias.to(delta_x.dtype),
                norm_eps=1e-6,
                num_heads=self._num_heads,
                attn_dim=self._attention_dim,
                hidden_dim=self._hidden_dim,
                uvqk_weight=self._uvqk_weight.to(delta_x.dtype),
                uvqk_bias=self._uvqk_beta.to(delta_x.dtype),
                kernel=self.hammer_kernel(),
            )
        k, v, max_seq_len, seq_offsets = _construct_full_kv(
            delta_k=delta_k.flatten(1, 2),
            delta_v=delta_v.flatten(1, 2),
            k_cache=k_cache,
            v_cache=v_cache,
            max_kv_caching_len=max_kv_caching_len,
            max_delta_len=max_delta_len,
            kv_caching_offsets=kv_caching_offsets,
            delta_offsets=delta_offsets
        )
        if kv_out is not None:
            # nk, nv, _, _ = _update_kv_cache(
            #     max_seq_len=max_seq_len,
            #     seq_offsets=seq_offsets,
            #     k=k,
            #     v=v,
            #     max_kv_caching_len=max_kv_caching_len,
            #     kv_caching_lengths=kv_caching_lengths,
            #     orig_k_cache=None,
            #     orig_v_cache=None,
            #     orig_max_kv_caching_len=0,
            #     orig_kv_caching_offsets=None)
            kv_out.append((k, v))
            
        k = k.view(-1, self._num_heads, self._attention_dim)
        v = v.view(-1, self._num_heads, self._hidden_dim)
        with record_function("## delta_hstu_mha ##"):
            delta_attn_output = delta_hstu_mha(
                max_seq_len=max_seq_len,
                max_delta_len=max_delta_len,
                alpha=self._attn_alpha,
                delta_q=delta_q,
                k=k,
                v=v,
                seq_offsets=seq_offsets,
                delta_offsets=delta_offsets,
                num_targets=num_targets if self._target_aware else None,
                max_attn_len=self._max_attn_len,
                contextual_seq_len=self._contextual_seq_len,
                kernel=self.hammer_kernel(),
            ).view(-1, self._hidden_dim * self._num_heads)
        with record_function("## stu_compute_output ##"):
            return hstu_compute_output(
                attn=delta_attn_output,
                u=delta_u,
                x=delta_x,
                norm_weight=self._output_norm_weight.to(delta_x.dtype),
                norm_bias=self._output_norm_bias.to(delta_x.dtype),
                norm_eps=1e-6,
                dropout_ratio=self._output_dropout_ratio,
                output_weight=self._output_weight.to(delta_x.dtype),
                group_norm=self._use_group_norm,
                num_heads=self._num_heads,
                linear_dim=self._hidden_dim,
                concat_u=True,
                concat_x=True,
                mul_u_activation_type="none",
                training=self.training,
                kernel=self.hammer_kernel(),
                recompute_y_in_backward=self._recompute_y,
            )


class STUStack(STU):
    def __init__(
        self,
        kv_cache: KVCache,
        stu_list: List[STU],
        is_inference: bool = False,
    ) -> None:
        super().__init__(is_inference=is_inference)
        self.kv_cache = kv_cache
        self._stu_layers: torch.nn.ModuleList = torch.nn.ModuleList(modules=stu_list)
        # self._fwd_lock = threading.RLock()

    def forward(
        self,
        x: torch.Tensor,
        x_lengths: torch.Tensor,
        x_offsets: torch.Tensor,
        max_seq_len: int,
        num_targets: torch.Tensor,
        max_kv_caching_len: int = 0,
        kv_caching_lengths: Optional[torch.Tensor] = None,
        user_ids: Optional[List[int]] = None,
        uih_lens=None,
        full_lens=None
    ) -> torch.Tensor:
        # print(f'IN STUStack FORWARD')
        # breakpoint()
        if self.kv_cache.max_bytes <= 0:
            # Capacity 0 is the recompute baseline. Without lengths the layers take the
            # original MLPerf path; with them, each layer would still split its K/V into
            # copies that nobody reads (update_kv_cache).
            kv_caching_lengths = None
        use_cache = user_ids is not None and kv_caching_lengths is not None
        kv_out = [] if use_cache else None
        for layer in self._stu_layers:
            x = layer(
                x=x,
                x_lengths=x_lengths,
                x_offsets=x_offsets,
                max_seq_len=max_seq_len,
                num_targets=num_targets,
                max_kv_caching_len=max_kv_caching_len,
                kv_caching_lengths=kv_caching_lengths,
                kv_out=kv_out
            )
        if use_cache:
            torch.cuda.nvtx.range_push("kv writeback")
            pending = self.kv_cache.prepare(kv_out, user_ids, uih_lens, full_lens)
            torch.cuda.nvtx.range_pop()
            self.kv_cache.stash(pending, [])
        return x

    def cached_forward(
        self,
        delta_x: torch.Tensor,
        num_targets: torch.Tensor,
        max_kv_caching_len: int = 0,
        max_delta_len: int = 0,
        kv_caching_lengths: Optional[torch.Tensor] = None,  # seq_len - num_targets
        delta_offsets: Optional[torch.Tensor] = None,
        user_ids: Optional[List[int]] = None,
        cached_lens=None,
        cache_offsets=None,
        kv_entries=None,
        uih_lens=None,
        full_lens=None
    ) -> torch.Tensor:
        # print(f'IN STUStack CACHED_FORWARD')
        # breakpoint()
        kv_out = []
        pre = None
        if self.kv_cache.prefetch:
            l0 = self._stu_layers[0]
            torch.cuda.nvtx.range_push("kv prefetch")
            pre = self.kv_cache.prefetch_all(
                len(self._stu_layers),
                kv_entries,
                cached_lens,
                delta_x,
                l0._num_heads * l0._attention_dim,
                l0._num_heads * l0._hidden_dim
            )
            torch.cuda.nvtx.range_pop()
        for i, layer in enumerate(self._stu_layers):
            if pre is not None:
                k_cache, v_cache, ev = pre[i]
                torch.cuda.current_stream().wait_event(ev)
            else:
                torch.cuda.nvtx.range_push("kv gather")
                k_cache, v_cache = self.kv_cache.gather(
                    i,
                    kv_entries,
                    cached_lens,
                    delta_x,
                    layer._num_heads * layer._attention_dim,
                    layer._num_heads * layer._hidden_dim
                )
                torch.cuda.nvtx.range_pop()

            delta_x = layer.cached_forward(  # pyre-ignore [29]
                delta_x=delta_x,
                num_targets=num_targets,
                max_kv_caching_len=max_kv_caching_len,
                max_delta_len=max_delta_len,
                kv_caching_lengths=kv_caching_lengths,
                delta_offsets=delta_offsets,
                k_cache=k_cache,
                v_cache=v_cache,
                kv_caching_offsets=cache_offsets,
                kv_out=kv_out
            )
                
        torch.cuda.nvtx.range_push("kv writeback")
        pending = self.kv_cache.prepare(kv_out, user_ids, uih_lens, full_lens, cached_lens, kv_entries)
        torch.cuda.nvtx.range_pop()
        self.kv_cache.stash(pending, kv_entries)
        return delta_x

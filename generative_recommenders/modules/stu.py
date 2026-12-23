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
import time
import threading
from collections import OrderedDict, defaultdict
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


class KVCache():
    def __init__(self, max_bytes: int, offload: bool = True, device="cuda"):
        self._gpu = OrderedDict()
        self._cpu = {}
        self._bytes = 0
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._tls = threading.local()
        self.hit = self.tot = self.evictions = 0
        self.cpu_hit = self.demotions = self.promotions = 0
        
        self._offload = offload
        if offload:
            self._d2h = torch.cuda.Stream(device=device)
            self._h2d = torch.cuda.Stream(device=device)
        self._pool = defaultdict(list)   # (shape, dtype) -> [pinned tensors]
        self._draining = []              # (event, k_gpu, v_gpu): D2H 還在跑，保住 GPU tensor
        self._returning = []             # (event, kc, vc): H2D 還在跑，結束後 pinned 還給 pool
        self._ready = {}
        self.len_hist = defaultdict(int)

    
    def prewarm_hist(self, layers, dk, dtype, hist, scale=1.0):
        esz = torch.empty((), dtype=dtype).element_size()
        bufs = []
        for Lr, cnt in hist.items():
            nbytes = layers * Lr * dk * esz
            for _ in range(int(cnt * scale) * 2):           # k 和 v
                bufs.append(torch.empty(nbytes, dtype=torch.uint8, pin_memory=True))
        del bufs

    
    @staticmethod
    def _nbytes(e):
        # bytes of a entry = number of elements * bytes per element * 2
        return e[0].numel() * e[0].element_size() * 2
    
    def _pin_alloc(self, like):
        return torch.empty(like.shape, dtype=like.dtype, pin_memory=True)

    def _pin_free(self, t):
        pass   # 交給 PyTorch 的 host allocator 回收
    # def _pin_alloc(self, like):
    #     key = (tuple(like.shape), like.dtype)
    #     lst = self._pool[key]
    #     return lst.pop() if lst else torch.empty(like.shape, dtype=like.dtype, pin_memory=True)

    # def _pin_free(self, t):
    #     self._pool[(tuple(t.shape), t.dtype)].append(t)
    
    def _reap(self):                     # 在 lock 內呼叫
        if self._draining:
            self._draining = [x for x in self._draining if not x[0].query()]
        if self._returning:
            keep = []
            for ev, kc, vc in self._returning:
                if ev.query():
                    self._pin_free(kc); self._pin_free(vc)
                else:
                    keep.append((ev, kc, vc))
            self._returning = keep
    
    def length(self, uid):
        e = self._gpu.get(uid)
        if e is None:
            # in cpu
            e = self._cpu.get(uid)
        return e[0].shape[1] if e is not None else 0 # the shape[1] of k
    
    def clear(self):
        with self._lock:
            if self._offload:
                torch.cuda.synchronize()
            self._gpu.clear()
            self._cpu.clear()
            self._draining.clear()
            self._returning.clear()
            self._bytes = 0
            self.hit = self.tot = self.evictions = 0
            self.cpu_hit = self.demotions = self.promotions = 0
                    
    def _demote(self, uid, k, v):
        t0 = time.perf_counter()
        self.len_hist[(k.shape[1] + 127) // 128 * 128] += 1
        self.evictions += 1
        if not self._offload:
            return
        kc, vc = self._pin_alloc(k), self._pin_alloc(v)     # alloc pin memory space for k and v on cpu
        t1 = time.perf_counter()
        
        ev_ready = self._ready.pop(uid, None)
        if ev_ready is not None:
            self._d2h.wait_event(ev_ready)
        with torch.cuda.stream(self._d2h):
            kc.copy_(k, non_blocking=True)
            vc.copy_(v, non_blocking=True)
            ev = torch.cuda.Event(); ev.record(self._d2h)
        t2 = time.perf_counter()
        if t2 - t0 > 0.05:
            print(f"[demote slow] total={1e3*(t2-t0):.0f}ms pin={1e3*(t1-t0):.0f}ms "
                f"copy={1e3*(t2-t1):.0f}ms bytes={self._nbytes((k,v))/2**20:.0f}MB")
        self._draining.append((ev, k, v))                   # 保住 GPU tensor 直到 D2H 完成
        self._cpu[uid] = (kc, vc, ev)
        self.demotions += 1
        
    def evict(self):
        torch.cuda.nvtx.range_push("demote kv")
        try:
            with self._lock:
                self._reap()
                self._evict_gpu()
        finally:
            torch.cuda.nvtx.range_pop()
            
            
    def _evict_gpu(self):                # 在 lock 內呼叫
        while self._bytes > self._max_bytes and len(self._gpu) > 1:
            u, e = self._gpu.popitem(last=False)    # pop out uid, (k, v)
            self._bytes -= self._nbytes(e)
            self._demote(u, *e)
            # print("pop kv_cache")
    
    def update(self, uid, k, v):
        with self._lock:
            self._reap()
            old = self._gpu.get(uid)
            if old is not None:
                if old[0].shape[1] >= k.shape[1]:
                    return
                self._bytes -= self._nbytes(old)
            self._ready.pop(uid, None)
            c = self._cpu.get(uid)
            if c is not None:
                if c[0].shape[1] >= k.shape[1]:
                        return
                del self._cpu[uid]
                c[2].synchronize()       # 確保 D2H 完成才能把 buffer 還給 pool
                self._pin_free(c[0]); self._pin_free(c[1])

            self._gpu[uid] = (k, v)
            self._gpu.move_to_end(uid)
            self._bytes += self._nbytes((k, v))
            # self._evict_gpu()
                
    def plan(self, user_ids, uih_lens):
        self._tls.stalls = []
        # self._tls.meters = []
        self._tls.plan_stream = torch.cuda.current_stream()
        self._tls.layer_evs = None
        ents, cached, pend, hit_evs = [], [], [], []
        with self._lock:
            self._reap()
            for idx, (u, n) in enumerate(zip(user_ids, uih_lens)):
                e = self._gpu.get(u)
                if e is not None:
                    r = self._ready.get(u)
                    if r is not None and not r.query():
                        hit_evs.append(r)
                    self._gpu.move_to_end(u)
                    ents.append(e); cached.append(min(e[0].shape[1], n))
                elif u in self._cpu:
                    kc, vc, ev = self._cpu.pop(u)       # 先取走，別人看不到
                    pend.append((idx, u, kc, vc, ev))
                    ents.append(None)                    # 佔位，launch 時填回
                    cached.append(min(kc.shape[1], n))
                else:
                    ents.append(None); cached.append(0)
            self._tls.hit_evs = hit_evs
            self.hit += sum(1 for c in cached if c)
            self.cpu_hit += len(pend)
            self.tot += len(cached)
        self._tls.promote_jobs, self._tls.ents = pend, ents   # ents 要和回傳的是同一個 list 物件
        return cached, ents
    
    def launch_promotes(self):
        pend, ents = self._tls.promote_jobs, self._tls.ents
        self._tls.promote_jobs = []
        if not pend:
            return
        cur = torch.cuda.current_stream()
        with self._lock:
            # the entries that are already allocated and wait to be send
            tosend = []
            for idx, u, kc, vc, ev in pend:
                k = torch.empty(kc.shape, dtype=kc.dtype, device="cuda")
                v = torch.empty(vc.shape, dtype=vc.dtype, device="cuda")
                self._h2d.wait_event(ev)
                tosend.append((idx, u, kc, vc, k, v))
            
            self._h2d.wait_stream(cur)
    
            n_layers = tosend[0][2].shape[0]
            layer_evs = []
            # meters = []
            with torch.cuda.stream(self._h2d):
                for l in range(n_layers):
                    # t0 = torch.cuda.Event(enable_timing=True)
                    # t0.record(self._h2d)
                    torch.cuda.nvtx.range_push(f"promote.issue L{l}")
                    for _, _, kc, vc, k, v in tosend:
                        k[l].copy_(kc[l], non_blocking=True) 
                        v[l].copy_(vc[l], non_blocking=True)
                    torch.cuda.nvtx.range_pop()
                    ev_l = torch.cuda.Event()
                    ev_l.record(self._h2d)
                    layer_evs.append(ev_l)  # event of transferring each layer
                    # meters.append((ev_l))
            # self._tls.meters = meters
            last = layer_evs[-1]
            self._tls.layer_evs = layer_evs
                
            for idx, u, kc, vc, k, v in tosend:
                k.record_stream(self._h2d); v.record_stream(self._h2d)
                self._returning.append((last, kc, vc))
                self._ready[u] = last                       # demote 要等整份搬完
                self.promotions += 1
                ents[idx] = (k, v)
                old = self._gpu.get(u)
                if old is None or old[0].shape[1] < k.shape[1]:
                    if old is not None:
                        self._bytes -= self._nbytes(old)
                    self._gpu[u] = (k, v)
                    self._gpu.move_to_end(u)
                    self._bytes += self._nbytes((k, v))
    
    def gather(self, i, ents, cached_lens, like, dk, dv):   # 取代 load()，不碰 layer
        cur = torch.cuda.current_stream()
        assert cur == self._tls.plan_stream
        # a = torch.cuda.Event(enable_timing=True)
        # a.record(cur)
        for r in getattr(self._tls, "hit_evs", ()):
            cur.wait_event(r)
        evs = getattr(self._tls, "layer_evs", None)
        if evs is not None:
            cur.wait_event(evs[i])
            # b = torch.cuda.Event(enable_timing=True)
            # b.record(cur)
            # self._tls.stalls.append((i, a, b))
        k = [e[0][i, :c] for e, c in zip(ents, cached_lens) if c]
        v = [e[1][i, :c] for e, c in zip(ents, cached_lens) if c]
        return (torch.cat(k) if k else like.new_empty((0, dk)),
                torch.cat(v) if v else like.new_empty((0, dv)))

    def prepare(self, kv_out, user_ids, uih_lens, full_lens):          # 只做 stack，不放進字典
        offs = [0]
        for n in full_lens:
            offs.append(offs[-1] + n)
        pending = []
        for i, uid in enumerate(user_ids):
            if uih_lens[i] > self.length(uid):
                s, e = offs[i], offs[i] + uih_lens[i]
                ks = torch.stack([k[s:e] for k, _ in kv_out])
                vs = torch.stack([v[s:e] for _, v in kv_out])
                pending.append((uid, ks, vs))
                # print("KV cache shape", ks.shape, vs.shape)
        return pending

    def stash(self, pending, held):                         # held：讓用到的 entry 活到 finish()
        self._tls.pending, self._tls.held = pending, held

    def finish(self):                                       # 必須在 stream synchronize 之後呼叫
        for uid, k, v in getattr(self._tls, "pending", []):
            self.update(uid, k, v)
        self._tls.pending, self._tls.held = [], []
        # for l, (t0, ev) in enumerate(getattr(self._tls, "meters", [])):
        #     stall = next((a.elapsed_time(b) for i, a, b in self._tls.stalls if i == l), float("nan"))
        #     print(f"L{l} copy={t0.elapsed_time(ev):.2f}ms stall={stall:.2f}ms", flush=True)
    
    def stats(self):
        with self._lock:
            gpu_b = sum(self._nbytes(e) for e in self._gpu.values())
            cpu_b = sum(self._nbytes((e[0], e[1])) for e in self._cpu.values())
            return {
                "gpu_entries": len(self._gpu), "gpu_GB": gpu_b / 2**30,
                "cpu_entries": len(self._cpu), "cpu_GB": cpu_b / 2**30,
                "total_entries": len(self._gpu) + len(self._cpu),
                "total_GB": (gpu_b + cpu_b) / 2**30,
                "tracked_gpu_GB": self._bytes / 2**30,    # 應該和 gpu_GB 一致，不一致代表 _bytes 記帳有 bug
            }
            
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
        # LEN_HIST = {4864: 1, 4992: 5, 5120: 3, 5248: 5, 5376: 10, 5504: 20, 5632: 35, 5760: 51,
        #  5888: 97, 6016: 146, 6144: 236, 6272: 309, 6400: 368, 6528: 457, 6656: 401,
        #  6784: 423, 6912: 411, 7040: 315, 7168: 277, 7296: 237, 7424: 165, 7552: 127,
        #  7680: 83, 7808: 51, 7936: 26, 8064: 17, 8192: 8, 8320: 2, 8448: 2, 8576: 1, 8704: 1}
        LEN_HIST = {4864: 2, 4992: 10, 5120: 8, 5248: 6, 5376: 11, 5504: 23, 5632: 45, 5760: 82, 5888: 150,
         6016: 206, 6144: 299, 6272: 363, 6400: 439, 6528: 532, 6656: 480, 6784: 533, 6912: 496,
         7040: 404, 7168: 366, 7296: 321, 7424: 227, 7552: 158, 7680: 105, 7808: 70, 7936: 33, 
         8064: 17, 8192: 15, 8320: 4, 8448: 2, 8576: 1}
        # LEN_HIST = {4864: 2, 4992: 5, 5120: 7, 5248: 5, 5376: 9, 5504: 17, 5632: 35, 5760: 68, 5888: 135, 
        #     6016: 173, 6144: 272, 6272: 316, 6400: 381, 6528: 461, 6656: 419, 6784: 453, 6912: 429, 
        #     7040: 350, 7168: 321, 7296: 281, 7424: 194, 7552: 132, 7680: 84, 7808: 57, 7936: 29, 
        #     8064: 15, 8192: 11, 8320: 2, 8448: 2}
        esz = 2
        hist_bytes = sum(c * 2 * 5 * L * 512 * esz for L, c in LEN_HIST.items())
        print("hist_bytes:", hist_bytes)
        scale = (35 * 2**30) / hist_bytes
        self.kv_cache.prewarm_hist(layers=5, dk=512, dtype=torch.bfloat16, hist=LEN_HIST, scale=scale)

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
            self.kv_cache.stash(
                self.kv_cache.prepare(kv_out, user_ids, uih_lens, full_lens), [])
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
        for i, layer in enumerate(self._stu_layers):
            torch.cuda.nvtx.range_push(f"Gather.L{i}")
            try:
                k_cache, v_cache = self.kv_cache.gather(
                    i,
                    kv_entries,
                    cached_lens,
                    delta_x,
                    layer._num_heads * layer._attention_dim,
                    layer._num_heads * layer._hidden_dim
                )
            finally:
                torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push(f"Compute.L{i}")
            try:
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
            finally:
                torch.cuda.nvtx.range_pop()
                
        self.kv_cache.stash(self.kv_cache.prepare(kv_out, user_ids, uih_lens, full_lens), kv_entries)
        return delta_x

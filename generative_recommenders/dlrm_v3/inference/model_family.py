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

# pyre-strict
"""
model_family for dlrm_v3.
"""

import copy
import functools
import itertools
import logging
import nvtx
import os
import time
import uuid
import threading
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.multiprocessing as mp
import torchrec
from generative_recommenders.dlrm_v3.checkpoint import (
    load_nonsparse_checkpoint,
    load_sparse_checkpoint,
)
from generative_recommenders.dlrm_v3.configs import HASH_SIZE_1B
from generative_recommenders.dlrm_v3.datasets.dataset import Samples
from generative_recommenders.dlrm_v3.inference.inference_modules import (
    get_hstu_model,
    HSTUSparseInferenceModule,
    move_sparse_output_to_device,
    set_is_inference,
)
from generative_recommenders.dlrm_v3.utils import Profiler
from generative_recommenders.modules.dlrm_hstu import DlrmHSTUConfig, SequenceEmbedding
from pyre_extensions import none_throws
from torch import quantization as quant
from torchrec.distributed.quant_embedding import QuantEmbeddingCollection
from torchrec.modules.embedding_configs import EmbeddingConfig, QuantConfig
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor
from torchrec.sparse.tensor_dict import maybe_td_to_kjt
from torchrec.test_utils import get_free_port

logger: logging.Logger = logging.getLogger(__name__)
SKIP_KEYS = {"user_id", "dummy_query_time"}


class HSTUModelFamily:
    """
    High-level interface for the HSTU model family.

    Manages both sparse (embedding) and dense (transformer) components of the
    HSTU model, supporting distributed inference across multiple GPUs.

    Args:
        hstu_config: Configuration object for the HSTU model.
        table_config: Dictionary of embedding table configurations.
        output_trace: Whether to enable profiling trace output.
        sparse_quant: Whether to quantize sparse embeddings.
        compute_eval: Whether to compute evaluation metrics (includes labels).
    """

    def __init__(
        self,
        hstu_config: DlrmHSTUConfig,
        table_config: Dict[str, EmbeddingConfig],
        output_trace: bool = False,
        sparse_quant: bool = False,
        compute_eval: bool = False,
    ) -> None:
        self.hstu_config = hstu_config
        self.table_config = table_config
        self.sparse: ModelFamilySparseDist = ModelFamilySparseDist(
            hstu_config=hstu_config,
            table_config=table_config,
            quant=sparse_quant,
        )

        assert torch.cuda.is_available(), "CUDA is required for this benchmark."
        ngpus = torch.cuda.device_count()
        self.world_size = int(os.environ.get("WORLD_SIZE", str(ngpus)))
        logger.warning(f"Using {self.world_size} GPU(s)...")
        dense_model_family_clazz = (
            ModelFamilyDenseDist
            if self.world_size > 1
            else ModelFamilyDenseSingleWorker
        )
        self.dense: Union[ModelFamilyDenseDist, ModelFamilyDenseSingleWorker] = (
            dense_model_family_clazz(
                hstu_config=hstu_config,
                table_config=table_config,
                output_trace=output_trace,
                compute_eval=compute_eval,
            )
        )

    def version(self) -> str:
        """Return the PyTorch version string."""
        return torch.__version__

    def name(self) -> str:
        """Return the model family name identifier."""
        return "model-family-hstu"

    def load(self, model_path: str) -> None:
        """
        Load model checkpoints from disk.

        Args:
            model_path: Base path to the model checkpoint directory.
        """
        self.sparse.load(model_path=model_path)
        self.dense.load(model_path=model_path)
        if (
            isinstance(self.dense, ModelFamilyDenseSingleWorker)
            and not self.sparse.quant
            and "item_category_id" in self.sparse.table_config
            and self.dense.model._hstu_transducer
                ._input_preprocessor._additional_embedding_features
                == ["item_category_id"]
        ):
            self.precompute_category_mlp()
        if isinstance(self.dense, ModelFamilyDenseSingleWorker):
            preprocessor = (
                self.dense.model._hstu_transducer._input_preprocessor
            )

            if (
                preprocessor._action_weights == [1, 2, 4, 8, 16]
                and not preprocessor._action_encoder
                    ._watchtime_to_action_thresholds_and_weights
            ):
                self.precompute_action_mlp()

    def predict(
        self, samples: Optional[Samples]
    ) -> Optional[
        Tuple[
            torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], float, float
        ]
    ]:
        """
        Run inference on a batch of samples.

        Processes samples through sparse embeddings, then dense forward pass.

        Args:
            samples: Input samples containing features. If None, signals shutdown.

        Returns:
            Tuple of (predictions, labels, weights, sparse_time, dense_time) or None.
        """
        with torch.no_grad():
            if samples is None:
                self.dense.predict(None, None, 0, None, 0, None)
                return None
            
            kv = self.dense.get_kv_cache()
            # print(kv.hit, kv.tot, kv.cpu_hit, kv.demotions, kv.promotions, len(kv._cpu))
            # print(kv.stats())
            # print(dict(sorted(kv.len_hist.items())))
            kv_plan = None
            if kv is not None:
                uk = samples.uih_features_kjt
                user_ids = uk["user_id"].values().tolist()
                tok_key = next(k for k in uk.keys() if k not in SKIP_KEYS)
                uih_lens = [n + 1 for n in uk[tok_key].lengths().tolist()]     # +1 是 contextual token
                
                torch.cuda.nvtx.range_push("plan kv")
                try:
                    cached_lens, entries = kv.plan(user_ids, uih_lens)
                finally:
                    torch.cuda.nvtx.range_pop()
                
                torch.cuda.nvtx.range_push("trim sequence")
                try:
                    drop = [max(c - 1, 0) for c in cached_lens]                    # 要丟的 UIH item 數（contextual 不是 item）
                    if any(drop):
                        samples.uih_features_kjt = trim_uih_kjt(uk, drop, SKIP_KEYS)
                finally:
                    torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_push("create kv plan dict")
                try:
                    kv_plan = {"cached_lens": cached_lens, "entries": entries, "uih_lens":uih_lens}
                finally:
                    torch.cuda.nvtx.range_pop()
                
                # print("\n========== Batch Debug ==========")
                # print(f"uk_keys: {uk.keys()}")
                # print(f"tok_key: {tok_key}")
                # print(f"user_ids: {user_ids}")
                # print(f"uih_seq_lengths: {uih_lens}")
                # print(f"cached_lens: {cached_lens}")
    
            (
                seq_embeddings,
                payload_features,
                max_uih_len,
                uih_seq_lengths,
                max_num_candidates,
                num_candidates,
                dt_sparse,
                user_ids
            ) = self.sparse.predict(samples)
                        
            num_candidates_cpu = num_candidates.tolist()
            # uih_seq_lengths_cpu = uih_seq_lengths.tolist()
            # print(f"num_candidates: {num_candidates_cpu}")
            # print(f"uih_seq_lengths: {uih_seq_lengths_cpu}")
            # print("item_ids in seq_emb:", seq_embeddings['item_id'].lengths.tolist())
            # breakpoint()
                        
            # 4. Total sequence length per request
            # total_lens = [
            #     uih + candidate
            #     for uih, candidate in zip(uih_lens, candidate_lens)
            # ]
                        
            # print(f"total sequence lengths (UIH + candidates): {total_lens}")
                                             
            # 6. Other metadata
            # print(f"max_uih_len: {max_uih_len}")
            # print(f"max_num_candidates: {max_num_candidates}")
                        
            # if payload_features is not None:
            #     print("uih_offsets: ", payload_features['uih_offsets'])
            #     print("candidate_offsets: ", payload_features['candidate_offsets'])
                        
            # print("=================================\n")
            # breakpoint()

            torch.cuda.nvtx.range_push("dense predict")
            try:
                out = self.dense.predict(
                    seq_embeddings,
                    payload_features,
                    max_uih_len,
                    uih_seq_lengths,
                    max_num_candidates,
                    num_candidates,
                    user_ids,
                    kv_plan,
                    num_candidates_cpu
                )
                (  # pyre-ignore [23]
                    mt_target_preds,
                    mt_target_labels,
                    mt_target_weights,
                    dt_dense,
                ) = out
            finally:
                torch.cuda.nvtx.range_pop()
            # torch.cuda.nvtx.range_push("free_cpu_inputs")
            # try:
            #     del out, seq_embeddings, payload_features, uih_seq_lengths, num_candidates
            # finally:
            #     torch.cuda.nvtx.range_pop()
            return (
                mt_target_preds,
                mt_target_labels,
                mt_target_weights,
                dt_sparse,
                dt_dense,
            )

    @torch.no_grad()
    def precompute_category_mlp(self):
        category_table = (self.sparse.module
            ._hstu_model
            ._embedding_collection
            .embeddings["item_category_id"]
            .weight
        )
        preprocessor = (
            self.dense.model._hstu_transducer._input_preprocessor
        )
        # Copy to GPU once
        category_table_gpu = category_table.to(
            device=self.dense.device,
            dtype=torch.bfloat16,
        )

        # Precompute MLP output
        category_output_table = (
            preprocessor._additional_embedding_mlp(
                category_table_gpu
            )
        )

        # Store on GPU
        preprocessor.register_buffer(
            "_category_output_table",
            category_output_table,
            persistent=False,
        )
    @torch.no_grad()
    def precompute_action_mlp(self):

        preprocessor = (
            self.dense.model._hstu_transducer._input_preprocessor
        )

        action_encoder = preprocessor._action_encoder

        # All possible action bitmasks
        action_ids = torch.arange(
            32,
            dtype=torch.long,
            device=self.dense.device,
        )

        # [32, 5]
        exploded_actions = (
            torch.bitwise_and(
                action_ids.unsqueeze(-1),
                action_encoder._combined_action_weights.unsqueeze(0),
            ) > 0
        )

        # [32, 40]
        action_embeddings = (
            exploded_actions.unsqueeze(-1)
            * action_encoder._action_embedding_table.unsqueeze(0)
        ).flatten(1)

        # Append candidate action embedding
        action_embeddings = torch.cat(
            [
                action_embeddings,
                action_encoder._target_action_embedding_table,
            ],
            dim=0,
        )

        # Precompute MLP output
        action_output_table = (
            preprocessor._action_embedding_mlp(
                action_embeddings
            )
        )

        # Store on GPU
        preprocessor.register_buffer(
            "_action_output_table",
            action_output_table,
            persistent=False,
        )
    

def ec_patched_forward_wo_embedding_copy(
    ec_module: torchrec.EmbeddingCollection,
    features: KeyedJaggedTensor,  # can also take TensorDict as input
) -> Dict[str, JaggedTensor]:
    """
    Run the EmbeddingBagCollection forward pass. This method takes in a `KeyedJaggedTensor`
    and returns a `Dict[str, JaggedTensor]`, which is the result of the individual embeddings for each feature.

    Args:
        features (KeyedJaggedTensor): KJT of form [F X B X L].

    Returns:
        Dict[str, JaggedTensor]
    """
    features = maybe_td_to_kjt(features, None)
    feature_embeddings: Dict[str, JaggedTensor] = {}
    jt_dict: Dict[str, JaggedTensor] = features.to_dict()
    for i, emb_module in enumerate(ec_module.embeddings.values()):
        feature_names = ec_module._feature_names[i]
        embedding_names = ec_module._embedding_names_by_table[i]
        for j, embedding_name in enumerate(embedding_names):
            feature_name = feature_names[j]
            f = jt_dict[feature_name]
            indices = torch.clamp(f.values(), min=0, max=HASH_SIZE_1B - 1)
            lookup = emb_module(
                input=indices
            )  # remove the dtype cast at https://github.com/meta-pytorch/torchrec/blob/0a2cebd5472a7edc5072b3c912ad8aaa4179b9d9/torchrec/modules/embedding_modules.py#L486
            feature_embeddings[embedding_name] = JaggedTensor(
                values=lookup,
                lengths=f.lengths(),
                weights=f.values() if ec_module._need_indices else None,
            )
    return feature_embeddings

def trim_uih_kjt(kjt, drop, skip):
    # d = kjt.to_dict()
    # drop_t = torch.tensor(drop, dtype=torch.long)
    # vals_out, lens_out = [], []
    # for key in kjt.keys():
    #     vals, lens = d[key].values(), d[key].lengths()
    #     if key in skip:
    #         vals_out.append(vals); lens_out.append(lens); continue
    #     l = lens.long()
    #     starts = torch.cumsum(l, 0) - l
    #     pos = torch.arange(vals.numel()) - torch.repeat_interleave(starts, l)
    #     keep = pos >= torch.repeat_interleave(drop_t, l)         # 每個 sample 丟掉前 drop 個
    #     vals_out.append(vals[keep]); lens_out.append((l - drop_t).to(lens.dtype))
    B = len(drop)
    lens = kjt.lengths().view(-1, B)

    # All six UIH features share the same lengths
    old_lengths = lens[1]
    vals = kjt.values()
    # Exclude user_id and dummy_query_time
    x = vals[B:-B].view(6, -1)

    end = 0
    parts = []

    for length, d in zip(old_lengths.tolist(), drop):
        parts.append(
            x[:, end + d : end + length]
        )
        end += length

    trimmed_values = torch.cat(parts, dim=1)
    values = torch.cat([
        vals[:B],
        trimmed_values.flatten(),
        vals[-B:],
    ])
    new_lengths = lens.clone()
    new_lengths[1:-1] -= torch.tensor(
        drop,
        dtype=lens.dtype,
    )
    return KeyedJaggedTensor(
        keys=kjt.keys(),
        values=values,
        lengths=new_lengths.flatten(),
    )

class ModelFamilySparseDist:
    """
    Sparse Arch module manager.

    Handles loading and inference of sparse embedding lookups, optionally
    with quantization for memory efficiency.

    Args:
        hstu_config: HSTU model configuration.
        table_config: Embedding table configurations.
        quant: Whether to apply dynamic quantization to embeddings.
    """

    def __init__(
        self,
        hstu_config: DlrmHSTUConfig,
        table_config: Dict[str, EmbeddingConfig],
        quant: bool = False,
    ) -> None:
        super(ModelFamilySparseDist, self).__init__()
        self.hstu_config = hstu_config
        self.table_config = table_config
        self.module: Optional[torch.nn.Module] = None
        self.quant: bool = quant

    def load(self, model_path: str) -> None:
        """
        Load sparse model checkpoint and optionally apply quantization.

        Args:
            model_path: Path to the model checkpoint directory.
        """
        logger.warning(f"Loading sparse module from {model_path}")

        sparse_arch: HSTUSparseInferenceModule = HSTUSparseInferenceModule(
            table_config=self.table_config,
            hstu_config=self.hstu_config,
        )
        load_sparse_checkpoint(model=sparse_arch._hstu_model, path=model_path)
        sparse_arch.eval()
        if self.quant:
            self.module = quant.quantize_dynamic(
                sparse_arch,
                qconfig_spec={
                    torchrec.EmbeddingCollection: QuantConfig(
                        activation=quant.PlaceholderObserver.with_args(
                            dtype=torch.float
                        ),
                        weight=quant.PlaceholderObserver.with_args(dtype=torch.int8),
                    ),
                },
                mapping={
                    torchrec.EmbeddingCollection: QuantEmbeddingCollection,
                },
                inplace=False,
            )
        else:
            sparse_arch._hstu_model._embedding_collection.forward = (  # pyre-ignore[8]
                functools.partial(
                    ec_patched_forward_wo_embedding_copy,
                    sparse_arch._hstu_model._embedding_collection,
                )
            )
            self.module = sparse_arch
        logger.warning(f"sparse module is {self.module}")

    def predict(
        self, samples: Samples
    ) -> Tuple[
        Dict[str, SequenceEmbedding],
        Dict[str, torch.Tensor],
        int,
        torch.Tensor,
        int,
        torch.Tensor,
        float,
    ]:
        """
        Run sparse forward pass (embedding lookups).

        Args:
            samples: Input samples with feature tensors.

        Returns:
            Tuple of (seq_embeddings, payload_features, max_uih_len, uih_seq_lengths,
            max_num_candidates, num_candidates, elapsed_time).
        """
        with torch.profiler.record_function("sparse forward"):
            module: torch.nn.Module = none_throws(self.module)
            assert self.module is not None
            uih_features = samples.uih_features_kjt
            user_ids = uih_features["user_id"].values().tolist()
            candidates_features = samples.candidates_features_kjt
            t0: float = time.time()
            torch.cuda.nvtx.range_push("Embedding Lookup")
            try:
                (
                    seq_embeddings,
                    payload_features,
                    max_uih_len,
                    uih_seq_lengths,
                    max_num_candidates,
                    num_candidates,
                ) = module(
                    uih_features=uih_features,
                    candidates_features=candidates_features,
                )
                dt_sparse: float = time.time() - t0
            finally:
                torch.cuda.nvtx.range_pop()
                # logger.warning(f"[dtype] { {k: (str(v.embedding.dtype), v.embedding.numel() * v.embedding.element_size() // 2**20) for k, v in seq_embeddings.items()} }")
            return (
                seq_embeddings,
                payload_features,
                max_uih_len,
                uih_seq_lengths,
                max_num_candidates,
                num_candidates,
                dt_sparse,
                user_ids
            )


class ModelFamilyDenseDist:
    """
    Distributed dense module manager for multi-GPU inference.

    Spawns worker processes for each GPU to run dense forward passes in parallel,
    with samples distributed via inter-process queues.

    Args:
        hstu_config: HSTU model configuration.
        table_config: Embedding table configurations.
        output_trace: Whether to enable profiling traces.
        compute_eval: Whether to compute evaluation metrics.
    """

    def __init__(
        self,
        hstu_config: DlrmHSTUConfig,
        table_config: Dict[str, EmbeddingConfig],
        output_trace: bool = False,
        compute_eval: bool = False,
    ) -> None:
        super(ModelFamilyDenseDist, self).__init__()
        self.hstu_config = hstu_config
        self.table_config = table_config
        self.output_trace = output_trace
        self.compute_eval = compute_eval

        ngpus = torch.cuda.device_count()
        self.world_size = int(os.environ.get("WORLD_SIZE", str(ngpus)))
        self.rank = 0
        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = str(get_free_port())
        self.dist_backend = "nccl"

        ctx = mp.get_context("spawn")
        self.samples_q: List[mp.Queue] = [ctx.Queue() for _ in range(self.world_size)]
        self.result_q: List[mp.Queue] = [ctx.Queue() for _ in range(self.world_size)]

    def load(self, model_path: str) -> None:
        """
        Load dense model and spawn worker processes for distributed inference.

        Args:
            model_path: Path to the model checkpoint directory.
        """
        logger.warning(f"Loading dense module from {model_path}")

        ctx = mp.get_context("spawn")
        processes = []
        for rank in range(self.world_size):
            p = ctx.Process(
                target=self.distributed_setup,
                args=(
                    rank,
                    self.world_size,
                    model_path,
                ),
            )
            p.start()
            processes.append(p)

    def distributed_setup(self, rank: int, world_size: int, model_path: str) -> None:
        """
        Initialize and run a dense worker process.

        Each worker loads the model, processes samples from its queue, and
        returns results.

        Args:
            rank: Process rank (GPU index).
            world_size: Total number of worker processes.
            model_path: Path to model checkpoint.
        """
        nprocs_per_rank = 16
        start_core: int = nprocs_per_rank * rank
        cores: set[int] = set([start_core + i for i in range(nprocs_per_rank)])
        os.sched_setaffinity(0, cores)
        set_is_inference(is_inference=not self.compute_eval)
        model = get_hstu_model(
            table_config=self.table_config,
            hstu_config=self.hstu_config,
            table_device="cpu",
            max_hash_size=100,
            is_dense=True,
        ).to(torch.bfloat16)
        model.set_training_dtype(torch.bfloat16)
        device = torch.device(f"cuda:{rank}")
        torch.cuda.set_device(f"cuda:{rank}")
        load_nonsparse_checkpoint(
            model=model, device=device, optimizer=None, path=model_path
        )
        model = model.to(device)
        model.eval()
        profiler = Profiler(rank) if self.output_trace else None

        with torch.no_grad():
            while True:
                item = self.samples_q[rank].get()
                # If -1 is received terminate all subprocesses
                if item == -1:
                    break
                # if self.output_trace:
                #     assert profiler is not None
                #     profiler.step()
                with torch.profiler.record_function("get_item_from_queue"):
                    # Copy here to release data in the producer to avoid invalid cuda caching allocator release.
                    item = copy.deepcopy(item)
                    (
                        id,
                        seq_embeddings,
                        payload_features,
                        max_uih_len,
                        uih_seq_lengths,
                        max_num_candidates,
                        num_candidates,
                    ) = item
                    assert seq_embeddings is not None
                with torch.profiler.record_function("dense forward"):
                    (
                        _,
                        _,
                        _,
                        mt_target_preds,
                        mt_target_labels,
                        mt_target_weights,
                    ) = model.main_forward(
                        seq_embeddings=seq_embeddings,
                        payload_features=payload_features,
                        max_uih_len=max_uih_len,
                        uih_seq_lengths=uih_seq_lengths,
                        max_num_candidates=max_num_candidates,
                        num_candidates=num_candidates,
                    )
                    # mt_target_preds = torch.empty(1, 2048 * 20).to(device="cpu")
                    # mt_target_labels = None
                    # mt_target_weights = None
                    assert mt_target_preds is not None
                    mt_target_preds = mt_target_preds.detach().to(device="cpu")
                    if mt_target_labels is not None:
                        mt_target_labels = mt_target_labels.detach().to(device="cpu")
                    if mt_target_weights is not None:
                        mt_target_weights = mt_target_weights.detach().to(device="cpu")
                    self.result_q[rank].put(
                        (id, mt_target_preds, mt_target_labels, mt_target_weights)
                    )

    def capture_output(
        self, id: uuid.UUID, rank: int
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Retrieve inference results from a worker process.

        Args:
            id: Unique identifier for the request.
            rank: Worker rank to retrieve from.

        Returns:
            Tuple of (predictions, labels, weights).
        """
        while True:
            recv_id, preds, labels, weights = self.result_q[rank].get()
            assert recv_id == id
            return preds, labels, weights

    def get_rank(self) -> int:
        """
        Get the next worker rank for load balancing.

        Returns:
            Rank index, cycling through available workers.
        """
        rank = self.rank
        self.rank = (self.rank + 1) % self.world_size
        return rank

    def predict(
        self,
        seq_embeddings: Optional[Dict[str, SequenceEmbedding]],
        payload_features: Optional[Dict[str, torch.Tensor]],
        max_uih_len: int,
        uih_seq_lengths: Optional[torch.Tensor],
        max_num_candidates: int,
        num_candidates: Optional[torch.Tensor],
        user_ids:Optional[List[int]]
    ) -> Optional[
        Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], float]
    ]:
        """
        Run distributed dense forward pass.

        Dispatches work to a worker process and collects results.

        Args:
            seq_embeddings: Sequence embeddings from sparse module.
            payload_features: Additional feature tensors.
            max_uih_len: Maximum UIH sequence length.
            uih_seq_lengths: Per-sample UIH lengths.
            max_num_candidates: Maximum candidates per sample.
            num_candidates: Per-sample candidate counts.

        Returns:
            Tuple of (predictions, labels, weights, elapsed_time) or None if shutdown.
        """
        id = uuid.uuid4()
        # If none is received terminate all subprocesses
        if seq_embeddings is None:
            for rank in range(self.world_size):
                self.samples_q[rank].put(-1)
            return None
        rank = self.get_rank()
        device = torch.device(f"cuda:{rank}")
        assert (
            payload_features is not None
            and num_candidates is not None
            and uih_seq_lengths is not None
        )
        t0: float = time.time()
        torch.cuda.nvtx.range_push("dense.H2D")
        try:
            seq_embeddings, payload_features, uih_seq_lengths, num_candidates = (
                move_sparse_output_to_device(
                    seq_embeddings=seq_embeddings,
                    payload_features=payload_features,
                    uih_seq_lengths=uih_seq_lengths,
                    num_candidates=num_candidates,
                    device=device,
                )
            )
        finally:
            torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("dense.dispatch")
        try:
            self.samples_q[rank].put(
                (
                    id,
                    seq_embeddings,
                    payload_features,
                    max_uih_len,
                    uih_seq_lengths,
                    max_num_candidates,
                    num_candidates,
                )
            )
        finally:
            torch.cuda.nvtx.range_pop()
        torch.cuda.nvtx.range_push("wait dense result")
        try:
            (mt_target_preds, mt_target_labels, mt_target_weights) = self.capture_output(
                id, rank
            )
            dt_dense = time.time() - t0
        finally:
            torch.cuda.nvtx.range_pop()
        return (
            mt_target_preds,
            mt_target_labels,
            mt_target_weights,
            dt_dense,
        )


class ModelFamilyDenseSingleWorker:
    """
    Single-worker dense module manager for single-GPU inference.

    Simpler alternative to ModelFamilyDenseDist for single-GPU setups.

    Args:
        hstu_config: HSTU model configuration.
        table_config: Embedding table configurations.
        output_trace: Whether to enable profiling traces.
        compute_eval: Whether to compute evaluation metrics.
    """

    def __init__(
        self,
        hstu_config: DlrmHSTUConfig,
        table_config: Dict[str, EmbeddingConfig],
        output_trace: bool = False,
        compute_eval: bool = False,
    ) -> None:
        self.model: Optional[torch.nn.Module] = None
        self.hstu_config = hstu_config
        self.table_config = table_config
        self.output_trace = output_trace
        self.device: torch.device = torch.device("cuda:0")
        torch.cuda.set_device(self.device)
        self._h2d_tls = threading.local()
        self._d2h_tls = threading.local()
        # self.profiler: Optional[Profiler] = (
        #     Profiler(rank=0) if self.output_trace else None
        # )
        self.profiler = None
    def _dense_h2d(
        self,
        seq_embeddings,
        payload_features,
        uih_seq_lengths,
        num_candidates,
        device,
        kv_plan=None,
        num_candidates_cpu=None
    ):
        # dense H2D (embedding)
        kv = self.get_kv_cache()
        # Fallback to original implementation
        if kv is None or not kv._offload:
            return move_sparse_output_to_device(
                seq_embeddings,
                payload_features,
                uih_seq_lengths,
                num_candidates,
                device,
            )

        cur = torch.cuda.current_stream(device) # compute stream
        tls = self._h2d_tls
        
        # 1. Initialize per-worker buffers and event
        if not hasattr(tls, "buffers"):
            tls.buffers = {}
            tls.ready = torch.cuda.Event(enable_timing=False)
            
        elif not tls.ready.query():
            # Prevent overwriting an in-flight H2D source
            tls.ready.synchronize()
            
        # 2. Collect CPU tensors
        src = {
            "num": num_candidates,
            "uih": uih_seq_lengths,
        }

        for k, v in seq_embeddings.items():
            src["emb", k] = v.embedding
            src["len", k] = v.lengths

        for k, v in payload_features.items():
            src["payload", k] = v
        # 2.1 Prepare KV metadata before H2D
        if (kv_plan is not None and num_candidates_cpu is not None and any(kv_plan["cached_lens"])):
            with torch.cuda.nvtx.range("Prepare KV Metadata"):

                cached_lens = kv_plan["cached_lens"]
                uih_lens = kv_plan["uih_lens"]
                full_lens = [u + n for u, n in zip(uih_lens, num_candidates_cpu,)]
                delta_lens = [f - c for f, c in zip(full_lens, cached_lens,)]
                prime_offsets = [0, *itertools.accumulate(cached_lens),]
                delta_offsets = [0, *itertools.accumulate(delta_lens),]

                # Pack three tensors into one CPU tensor
                src["kv_metadata"] = torch.tensor(
                    prime_offsets
                    + delta_offsets
                    + uih_lens,
                    dtype=torch.int64,
                    device="cpu",
                )
        # 3. CPU pageable → CPU pinned
        pinned = {}

        with torch.cuda.nvtx.range("Dense H2D Staging"):
            for key, x in src.items():
                buf = tls.buffers.get(key)
                if (buf is None or buf.dtype != x.dtype or buf.numel() < x.numel()):
                    buf = torch.empty(
                        x.numel(),
                        dtype=x.dtype,
                        device="cpu",
                        pin_memory=True,
                    )
                    tls.buffers[key] = buf
                dst = buf[:x.numel()].view(x.shape)
                dst.copy_(x.detach())
                pinned[key] = dst

        # 4. Async H2D on compute stream
        with torch.cuda.nvtx.range("Dense H2D Issue"):
            gpu = {
                k: v.to(
                    device,
                    non_blocking=True,
                )
                for k, v in pinned.items()
            }
            tls.ready.record(cur)
        # 4.1 Unpack KV metadata on GPU
        if "kv_metadata" in gpu:
            B = len(kv_plan["cached_lens"])
            (
                kv_plan["prime_offsets_gpu"],
                kv_plan["delta_offsets_gpu"],
                kv_plan["kv_caching_lengths_gpu"],
            ) = torch.split(gpu["kv_metadata"],[B + 1, B + 1, B],)
        
        # 5. BF16 conversion on compute stream
        with torch.cuda.nvtx.range("Dense BF16 Cast"):
            embeddings = {
                k: SequenceEmbedding(
                    lengths=gpu["len", k],
                    embedding=gpu["emb", k].to(
                        torch.bfloat16
                    ),
                )
                for k in seq_embeddings
            }
        payload = {
            k: gpu["payload", k]
            for k in payload_features
        }
        return (
            embeddings,
            payload,
            gpu["uih"],
            gpu["num"],
        )    
    def _pin(
        self,
        name: str,
        src: torch.Tensor
    ) -> torch.Tensor:
        # this function alloc cpu host for its pinned memory buffer, where
        # D2H transfer(prediction result) will use this
        # KV Cache will not use the pinned memory buffer heres
        buf = getattr(self._d2h_tls, name, None)
        if buf is None or buf.numel() < src.numel() or buf.dtype != src.dtype:
            buf = torch.empty(
                src.numel(),
                dtype=src.dtype,
                device="cpu",
                pin_memory=True
            )
            setattr(self._d2h_tls, name, buf)
        # Reuse buffer for different batch sizes
        dst = buf[:src.numel()].view(src.shape)

        # Async D2H on current compute stream
        dst.copy_(
            src.detach(),
            non_blocking=True,
        )
        return dst
        
    def load(self, model_path: str) -> None:
        """
        Load dense model for single-GPU inference.

        Args:
            model_path: Path to the model checkpoint directory.
        """
        logger.warning(f"Loading dense module from {model_path}")
        self.model = (
            get_hstu_model(
                table_config=self.table_config,
                hstu_config=self.hstu_config,
                table_device="cpu",
                is_dense=True,
            )
            .to(self.device)
            .to(torch.bfloat16)
        )
        self.model.set_training_dtype(torch.bfloat16)
        load_nonsparse_checkpoint(
            model=self.model, device=self.device, optimizer=None, path=model_path
        )
        assert self.model is not None
        self.model.eval()

    def predict(
        self,
        seq_embeddings: Optional[Dict[str, SequenceEmbedding]],
        payload_features: Optional[Dict[str, torch.Tensor]],
        max_uih_len: int,
        uih_seq_lengths: Optional[torch.Tensor],
        max_num_candidates: int,
        num_candidates: Optional[torch.Tensor],
        user_ids: Optional[List[int]],
        kv_plan: Optional[Dict[str, Any]] = None,
        num_candidates_cpu: Optional[List[int]] = None,
    ) -> Optional[
        Tuple[
            torch.Tensor,
            Optional[torch.Tensor],
            Optional[torch.Tensor],
            float,
        ]
    ]:
        """
        Run dense forward pass on single GPU.

        Args:
            seq_embeddings: Sequence embeddings from sparse module.
            payload_features: Additional feature tensors.
            max_uih_len: Maximum UIH sequence length.
            uih_seq_lengths: Per-sample UIH lengths.
            max_num_candidates: Maximum candidates per sample.
            num_candidates: Per-sample candidate counts.

        Returns:
            Tuple of (predictions, labels, weights, elapsed_time).
        """
        # if self.output_trace:
        #     assert self.profiler is not None
        #     self.profiler.step()
        assert (
            payload_features is not None
            and uih_seq_lengths is not None
            and num_candidates is not None
            and seq_embeddings is not None
        )
        t0: float = time.time()
        with torch.profiler.record_function("dense forward"):
            torch.cuda.nvtx.range_push("dense H2D")
            try:
                seq_embeddings, payload_features, uih_seq_lengths, num_candidates = (
                    self._dense_h2d(
                        seq_embeddings=seq_embeddings,
                        payload_features=payload_features,
                        uih_seq_lengths=uih_seq_lengths,
                        num_candidates=num_candidates,
                        device=self.device,
                        kv_plan=kv_plan,
                        num_candidates_cpu=num_candidates_cpu
                    )
                )
            finally:
                torch.cuda.nvtx.range_pop()
            assert self.model is not None
            
            torch.cuda.nvtx.range_push("promotion")
            try:
                kv = self.get_kv_cache()
                if kv is not None:
                    kv.launch_promotes()
            finally:
                torch.cuda.nvtx.range_pop()
                
            torch.cuda.nvtx.range_push("dense forward")
            try:
                (
                    _,
                    _,
                    _,
                    mt_target_preds,
                    mt_target_labels,
                    mt_target_weights,
                ) = self.model.main_forward(  # pyre-ignore [29]
                    seq_embeddings=seq_embeddings,
                    payload_features=payload_features,
                    max_uih_len=max_uih_len,
                    uih_seq_lengths=uih_seq_lengths,
                    max_num_candidates=max_num_candidates,
                    num_candidates=num_candidates,
                    user_ids=user_ids,
                    kv_plan=kv_plan,
                    num_candidates_cpu=num_candidates_cpu
                )
            finally:
                torch.cuda.nvtx.range_pop()
                
            assert mt_target_preds is not None
            torch.cuda.nvtx.range_push("Wait GPU")
            try:
                torch.cuda.current_stream().synchronize()   # 只是把原本藏在 .to("cpu") 裡的等待拆出來
            finally:
                torch.cuda.nvtx.range_pop()
            self.model.finish_kv_cache()
            torch.cuda.nvtx.range_push("D2H Transfer")
            try:
                mt_target_preds = self._pin(
                    "preds_buffer",
                    mt_target_preds,
                )

                mt_target_labels = (
                    self._pin(
                        "labels_buffer",
                        mt_target_labels,
                    )
                    if mt_target_labels is not None
                    else None
                )

                mt_target_weights = (
                    self._pin(
                        "weights_buffer",
                        mt_target_weights,
                    )
                    if mt_target_weights is not None
                    else None
                )
                # mt_target_preds = mt_target_preds.detach().to(device="cpu")
                # if mt_target_labels is not None:
                #     mt_target_labels = mt_target_labels.detach().to(device="cpu")
                # if mt_target_weights is not None:
                #     mt_target_weights = mt_target_weights.detach().to(device="cpu")
            finally:
                torch.cuda.nvtx.range_pop()
            torch.cuda.nvtx.range_push("Wait Prediction D2H")
            try:
                torch.cuda.current_stream().synchronize()
            finally:
                torch.cuda.nvtx.range_pop()

            torch.cuda.nvtx.range_push("demotion evict")
            try:
                self.model._hstu_transducer._stu_module.kv_cache.evict()
            finally:
                torch.cuda.nvtx.range_pop()
            dt_dense: float = time.time() - t0
            return mt_target_preds, mt_target_labels, mt_target_weights, dt_dense
    def get_kv_cache(self):
        return self.model._hstu_transducer._stu_module.kv_cache


    
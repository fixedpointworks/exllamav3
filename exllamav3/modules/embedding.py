from __future__ import annotations
from typing_extensions import override
from functools import partial
import torch
from torch import nn
from ..model.config import Config
from ..util.tensor import to2
from ..util.device_copy import to_device
from ..ext import exllamav3_ext as ext
from . import Module
from .row_table import RowTable
from .quant.exl3_lib.ngram_codec import GROUP_DIM, mul1_codebook, dequant_rows
from ..tokenizer.mm_embedding import FIRST_MM_EMBEDDING_INDEX
from ..model.model_tp_alloc import TPAllocation

"""
Token embedding table. Three storage forms, all behind the same lookup:

    <key>.weight                   -> resident nn.Embedding (the default)
    <key>.weight, streamed         -> rows gathered from disk per forward (RowTable)
    <key>.trellis + <key>.signs    -> quantized table (see ngram_codec), held in RAM or streamed,
                                      decoded on the device
"""

DEDUP_MIN_TOKENS = 16

class TableEmbedding:
    """Stands in for nn.Embedding when the table is a RowTable"""

    def __init__(self, table: RowTable, hidden_size: int, device: torch.device, signs: torch.Tensor | None):
        self.table = table
        self.hidden_size = hidden_size
        self.device = device = torch.device(device)     # (TP ranks name their device by index)
        self.signs = signs
        if signs is not None:
            self.groups = signs.shape[0]
            self.K = (table.row_words // self.groups - 1) // 16
            assert table.row_words == self.groups * (1 + 16 * self.K) and self.groups * GROUP_DIM >= hidden_size
            self.codebook = mul1_codebook(device) if device.type != "cuda" else None

    def resolve(self, ids: torch.Tensor, pin) -> tuple:
        # Decode-sized lookups gather their rows as they come; chunks gather each row once
        if ids.numel() <= DEDUP_MIN_TOKENS and len(self.table.stores) == 1:
            return ids.view(-1), True
        uids, inverse = torch.unique(ids, return_inverse = True)
        pin.inverse[:ids.numel()] = inverse.view(-1)
        return uids, False

    def decode(self, rows: torch.Tensor, pin, U: int, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        if self.signs is None:
            if out_dtype == torch.float32:
                return rows.float()
            return rows if rows.dtype == torch.bfloat16 else rows.half()
        rings = rows.view(U * self.groups, -1)
        if rows.is_cuda:
            # fp32 straight from the kernel: exact dequant_rows values, and it skips the fp16
            # round trip plus a separate upcast pass
            dtype = torch.float32 if out_dtype == torch.float32 else torch.half
            out = torch.empty((U * self.groups, GROUP_DIM), dtype = dtype, device = rows.device)
            ext.ngram_dequant(rings, self.K, None, self.signs, out, True)
        else:
            out = dequant_rows(rings, self.K, self.codebook, signs = self.signs.repeat(U, 1))
            if out_dtype != torch.float32:
                out = out.half()
        out = out.view(U, -1)
        return out if out.shape[1] == self.hidden_size else out[:, :self.hidden_size]

    def forward(self, ids: torch.Tensor, synced: bool = False, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        shape = ids.shape
        ids = ids.to("cpu", torch.int64).contiguous()
        decode = partial(self.decode, out_dtype = out_dtype)
        out = self.table.lookup(ids, ids.numel(), self.resolve, decode, self.device, synced)
        return out.view(*shape, self.hidden_size)

    __call__ = forward


class Embedding(Module):

    def __init__(
        self,
        config: Config | None,
        key: str,
        vocab_size: int,
        hidden_size: int,
        out_dtype: torch.dtype | None = torch.float,
        qmap: str | None = None,
        normalize: bool = False,
        multiplier: float = 1.0,
        allow_table: bool = True,
    ):
        super().__init__(config, key, None)
        assert qmap is None, "No quant scheme for Embedding"

        self.key = key
        self.embedding = None
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.out_dtype = out_dtype
        self._pinned_staging = {}
        self._numel = vocab_size * hidden_size
        self.normalize = normalize
        self.multiplier = multiplier
        # False for tables whose weight is read directly (always a resident nn.Embedding)
        self.allow_table = allow_table
        self.compiled = None

        # A quantized table is decoded on the device, from ids that stay on the CPU
        quantized = allow_table and config is not None and config.stc.has_tensor(key + ".trellis")
        self.caps.update({
            "prefer_cpu": not quantized,
            "x_cpu": quantized,
        })

    @override
    def optimizer_targets(self):
        return []

    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        stc = self.config.stc
        table = RowTable.find(stc, self.key, "trellis") if self.allow_table else None
        infer_params = getattr(self.config, "infer_params", None)
        stream_from_disk = self.allow_table and infer_params is not None and infer_params.embed_stream_from_disk
        if table is not None:
            signs = stc.get_tensor(self.key + ".signs", device, no_defer = True)
            table.open(stc, stream_from_disk)
        elif stream_from_disk and stc.get_tensor_handle(self.key + ".weight", optional = True) is not None:
            signs = None
            table = RowTable.find(stc, self.key, "weight")
            table.open(stc, True)
        if table is not None:
            self.embedding = TableEmbedding(table, self.hidden_size, device, signs)
            return
        weight = stc.get_tensor(self.key + ".weight", self.device, float2half = True, allow_bf16 = True)
        self._numel = weight.numel()
        # Built around the loaded weight: constructing on the meta device and swapping the weight in
        # runs the default initializer there, and the first meta-device op in a process imports
        # a large part of torch's Python decomposition machinery
        self.embedding = nn.Embedding(*weight.shape, _weight = weight, _freeze = True)

    @override
    def unload(self):
        if isinstance(self.embedding, TableEmbedding):
            self.embedding.table.close()
        self.device = None
        self.embedding = None

    @override
    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        return x if isinstance(self.embedding, TableEmbedding) else super().prepare_for_device(x, params)

    @override
    def get_tensors(self):
        if isinstance(self.embedding, TableEmbedding):
            table = self.embedding.table
            assert not table.on_disk and self.embedding.signs is not None
            return {
                f"{self.key}.trellis": table.stores[0],
                f"{self.key}.signs": self.embedding.signs,
            }
        return {
            f"{self.key}.weight": self.embedding.weight.data.contiguous()
        }

    @override
    def get_compile_sizes(self, stc):
        if self.compiled is not None:
            return [v.numel() * v.element_size() for v in self.compiled.values()]
        return super().get_compile_sizes(stc)

    @override
    def get_compile_tensors(self, stc):
        return self.compiled if self.compiled is not None else super().get_compile_tensors(stc)

    def prefetch_tokens(self, ids: list[int]):
        """Tokens of a coming forward, known ahead of it: start reading their rows"""
        if isinstance(self.embedding, TableEmbedding):
            self.embedding.table.advise(ids)

    @override
    def weights_numel(self):
        return self._numel
        
    def _can_export_embedding(self, actual_dtype: torch.dtype, export_dtype: torch.dtype | None) -> bool:
        if self.normalize or self.multiplier != 1.0:
            return False
        return (
            export_dtype is None
            or export_dtype == actual_dtype
            or (export_dtype == torch.half and actual_dtype == torch.float)
        )

    @staticmethod
    def _copy_contiguous_span(
        dst: torch.Tensor,
        src: torch.Tensor,
        out_dev: torch.device,
        out_dtype: torch.dtype,
    ):
        if src.shape != dst.shape:
            raise RuntimeError(
                f"Indexed embedding shape mismatch: expected {tuple(dst.shape)}, got {tuple(src.shape)}"
            )
        if out_dev.type == "cuda":
            if src.device.type == "cuda" and src.device != out_dev:
                src = to_device(src, out_dev)
            if src.device == out_dev or src.dtype == out_dtype:
                dst.copy_(src, non_blocking = True)
            else:
                dst.copy_(src.to(out_dev, non_blocking = True).to(out_dtype))
        else:
            dst.copy_(src)

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor:

        # Ensure input IDs in params
        if "input_ids" not in params:
            params["input_ids"] = x

        # A drafting loop that already holds the rows for these ids (the sparse draft head hands back the
        # winning tokens' embeddings) skips the table lookup, and with it the host round trip of the ids
        draft_emb = params.get("draft_embedding")
        if draft_emb is not None and tuple(draft_emb.shape[:-1]) == tuple(x.shape):
            return to2(draft_emb, out_dtype, self.out_dtype)

        indexed_emb = params.get("indexed_embeddings")
        input_ids = x
        out_dtype = out_dtype or self.out_dtype or x.dtype

        # Indexed embedding masks
        if indexed_emb:
            standard_mask = input_ids < FIRST_MM_EMBEDDING_INDEX
            indexed_masks = [
                (input_ids >= e.first_index) & (input_ids < (e.first_index + e.mm_length))
                for e in indexed_emb
            ]
            indexed_act = [im.any() for im in indexed_masks]
            use_indexed_emb = any(indexed_act)

        # Mixed embeddings when needed
        if indexed_emb and use_indexed_emb:
            from ..architecture.qwen3_vl import get_hot_gpu_emb
            bsz, seq_len = input_ids.shape
            # Assemble combined_emb directly on GPU when hot visual embeddings or a downstream CUDA
            # module device is available (embed_tokens itself prefers CPU, so assembling on CPU would
            # force single-threaded CPU gather/scatter + fp32 H2D of all image tokens).
            out_dev = torch.device(self.device) if self.device is not None else torch.device("cpu")
            if out_dev.type == "cpu":
                for ie, act in zip(indexed_emb, indexed_act):
                    if act:
                        hot_entry = get_hot_gpu_emb(ie)
                        if hot_entry is not None:
                            out_dev = hot_entry[0].device
                            break
            if out_dev.type == "cpu":
                next_dev = params.get("_next_module_device")
                if next_dev is not None and next_dev.type == "cuda":
                    out_dev = next_dev
            combined_emb = torch.empty((bsz, seq_len, self.hidden_size), device = out_dev, dtype = out_dtype)

            # Prepare deepstack embedding tensors
            if any(ie.deepstack_embeddings is not None for ie in indexed_emb) and indexed_act:
                assert all(ie.deepstack_embeddings is not None for ie in indexed_emb)
                num_layers = len(indexed_emb[0].deepstack_embeddings)
                assert all(num_layers == len(ie.deepstack_embeddings) is not None for ie in indexed_emb)
                deepstack_emb = [torch.zeros_like(combined_emb) for _ in range(num_layers)]
            else:
                deepstack_emb = None

            # Insert standard embeddings
            if standard_mask.any():
                for i in range(bsz):
                    pos = standard_mask[i].nonzero(as_tuple = True)[0]
                    if pos.numel() == 0:
                        continue
                    standard_ids_row = input_ids[i].index_select(0, pos)
                    if isinstance(self.embedding, TableEmbedding):
                        standard_emb_row = self.embedding.forward(standard_ids_row, out_dtype = out_dtype)
                    else:
                        standard_emb_row = self.embedding(standard_ids_row)
                    if out_dev.type == "cuda":
                        combined_emb[i].index_copy_(
                            0, pos.to(out_dev, non_blocking = True),
                            standard_emb_row.to(out_dev, out_dtype, non_blocking = True),
                        )
                    else:
                        combined_emb[i].index_copy_(0, pos, standard_emb_row.to(out_dtype))

            # Only normalize standard embeddings
            if self.normalize:
                combined_emb *= combined_emb.shape[-1] ** 0.5

            # Also only scale standard embeddings
            if self.multiplier != 1.0:
                combined_emb *= self.multiplier

            # Insert indexed embeddings
            for im, ie, act in zip(indexed_masks, indexed_emb, indexed_act):
                if not act:
                    continue
                hot_entry = get_hot_gpu_emb(ie, out_dev) if out_dev.type == "cuda" else None
                if hot_entry is not None:
                    hot_gpu, hot_ev = hot_entry
                    cur_stream = torch.cuda.current_stream(out_dev)
                    if hot_ev is not None:
                        cur_stream.wait_event(hot_ev)
                    hot_gpu.record_stream(cur_stream)
                else:
                    hot_gpu = None
                    if hasattr(ie, "ensure_cpu_ready"):
                        ie.ensure_cpu_ready()
                cpu_ids = input_ids.device.type == "cpu"
                for i in range(bsz):
                    pos = im[i].nonzero(as_tuple = True)[0]
                    n_pos = pos.numel()
                    if n_pos == 0:
                        continue
                    indexed_ids_row = input_ids[i].index_select(0, pos) - ie.first_index
                    contiguous = False
                    if cpu_ids:
                        p0 = int(pos[0])
                        s0 = int(indexed_ids_row[0])
                        contiguous = (
                            int(pos[-1]) - p0 + 1 == n_pos
                            and int(indexed_ids_row[-1]) - s0 + 1 == n_pos
                            and (n_pos <= 1 or bool((indexed_ids_row[1:] - indexed_ids_row[:-1] == 1).all()))
                        )
                    if contiguous:
                        src = (hot_gpu if hot_gpu is not None else ie.embeddings)[s0 : s0 + n_pos]
                        self._copy_contiguous_span(combined_emb[i, p0 : p0 + n_pos], src, out_dev, out_dtype)
                        if ie.deepstack_embeddings is not None:
                            for layer, de in enumerate(ie.deepstack_embeddings):
                                self._copy_contiguous_span(
                                    deepstack_emb[layer][i, p0 : p0 + n_pos],
                                    de[s0 : s0 + n_pos],
                                    out_dev,
                                    out_dtype,
                                )
                    elif out_dev.type == "cuda":
                        pos_dev = pos.to(out_dev, non_blocking = True)
                        if hot_gpu is not None:
                            src = hot_gpu.index_select(0, indexed_ids_row.to(out_dev, non_blocking = True))
                            combined_emb[i].index_copy_(0, pos_dev, src if src.dtype == out_dtype else src.to(out_dtype))
                        else:
                            combined_emb[i].index_copy_(
                                0, pos_dev,
                                ie.embeddings[indexed_ids_row].to(out_dev, out_dtype, non_blocking = True),
                            )
                        if ie.deepstack_embeddings is not None:
                            for layer, de in enumerate(ie.deepstack_embeddings):
                                deepstack_emb[layer][i].index_copy_(0, pos_dev, de[indexed_ids_row].to(out_dev, out_dtype))
                    else:
                        combined_emb[i].index_copy_(0, pos, ie.embeddings[indexed_ids_row].to(out_dtype))
                        if ie.deepstack_embeddings is not None:
                            for layer, de in enumerate(ie.deepstack_embeddings):
                                deepstack_emb[layer][i].index_copy_(0, pos, de[indexed_ids_row].to(out_dtype))

            # Save deepstack embeddings to params
            if deepstack_emb is not None:
                params["deepstack_emb"] = deepstack_emb

            if params.get("export_input_embedding"):
                exp_dtype = params.get("export_input_embedding_dtype")
                if self._can_export_embedding(combined_emb.dtype, exp_dtype):
                    exported = (
                        combined_emb.to(exp_dtype)
                        if (exp_dtype is not None and combined_emb.dtype != exp_dtype)
                        else combined_emb.clone()
                    )
                    params["exported_input_embedding"] = (input_ids, exported)

            return combined_emb

        # No indexed embeddings, or none in current batch
        else:
            if isinstance(self.embedding, TableEmbedding):
                x = self.embedding.forward(x, bool(params.get("pinned_staging")), out_dtype)
            else:
                # Drafting loops hand over device-resident ids; a CPU-resident table gathers on the host
                w_dev = self.embedding.weight.device
                x = self.embedding.forward(x if x.device == w_dev else x.to(w_dev))
            if self.multiplier != 1.0:
                x *= self.multiplier
            x = to2(x, out_dtype, self.out_dtype)
            if self.normalize:
                x *= x.shape[-1] ** 0.5
            # When the embedding resides on the CPU, its output is uploaded to the first
            # device layer; staging it through a reused pinned buffer makes that upload
            # asynchronous. Only callers that guarantee a sync point between forward passes
            # (the generator's decode loop) may set the pinned_staging flag.
            if params.get("pinned_staging") and x.device.type == "cpu":
                key = (x.shape, x.dtype)
                buf = self._pinned_staging.get(key)
                if buf is None:
                    if len(self._pinned_staging) > 8:
                        self._pinned_staging.clear()
                    buf = torch.empty_like(x, pin_memory = True)
                    self._pinned_staging[key] = buf
                buf.copy_(x)
                x = buf
            if params.get("export_input_embedding"):
                exp_dtype = params.get("export_input_embedding_dtype")
                if self._can_export_embedding(x.dtype, exp_dtype):
                    next_dev = params.get("_next_module_device")
                    if x.device.type == "cpu" and next_dev is not None and next_dev.type == "cuda":
                        exported = x.to(next_dev, non_blocking = True)
                        if exp_dtype is not None and exported.dtype != exp_dtype:
                            exported = exported.to(exp_dtype)
                    else:
                        exported = (
                            x.to(exp_dtype)
                            if (exp_dtype is not None and x.dtype != exp_dtype)
                            else x.clone()
                        )
                    params["exported_input_embedding"] = (input_ids, exported)
            return x

    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        return []

    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        exported = {
            "cls": Embedding,
            "kwargs": {
                "key": self.key,
                "vocab_size": self.vocab_size,
                "hidden_size": self.hidden_size,
                "out_dtype": self.out_dtype,
                "normalize": self.normalize,
                "multiplier": self.multiplier,
                "allow_table": self.allow_table,
            },
            "device": self.device
        }
        if isinstance(self.embedding, TableEmbedding):
            # Every rank streams the table's rows from disk through its own handles
            signs = self.embedding.signs
            exported["table"] = self.embedding.table.export(self.config.stc)
            exported["signs"] = producer.send(signs) if signs is not None else None
        else:
            exported["embedding.weight"] = producer.send(self.embedding.weight)
        return exported

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = Embedding(
            config = None,
            **exported["kwargs"],
        )
        if "table" in exported:
            signs = exported["signs"]
            module.device = local_context["device"] if signs is not None else exported["device"]
            module.embedding = TableEmbedding(
                RowTable.from_export(exported["table"]), module.hidden_size, module.device,
                consumer.recv(signs, cuda = True) if signs is not None else None)
            return module
        module.device = exported["device"]
        emb = consumer.recv(exported["embedding.weight"], cuda = False)
        module.embedding = nn.Embedding(*emb.shape, _weight = emb, _freeze = True)
        return module
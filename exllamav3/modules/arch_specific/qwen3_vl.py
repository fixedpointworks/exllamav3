from __future__ import annotations
from collections import OrderedDict
import threading
import torch
from ...util.device_copy import to_device
from torch import nn
from ...model.config import Config
from ...modules import Module, Linear, LayerNorm
from ...util.tensor import to2
from typing_extensions import override
from ...model.model_tp_alloc import TPAllocation
import torch.nn.functional as F


# Strict VRAM cap on cached interpolated 2D position embeddings so varied crop sizes cannot
# accumulate gigabytes of resident GPU tensors across requests.
_POS_CACHE_MAX_BYTES = 128 * 1024 * 1024


class Qwen3VLPosEmbedding(Module):

    def __init__(
        self,
        config: Config,
        key: str,
        num_position_embeddings: int,
        hidden_size: int,
        spatial_merge_size: int,
        out_dtype: torch.dtype | None = None,
        qmap: str | None = None,
    ):
        super().__init__(config, key, None)
        self.module_name = "Qwen3VLPosEmbedding"
        self.qmap = qmap
        self.key = key

        self.num_position_embeddings = num_position_embeddings
        self.num_grid_per_side = num_position_embeddings ** 0.5
        self.spatial_merge_size = spatial_merge_size
        self.hidden_size = hidden_size
        self.out_dtype = out_dtype

        self.embedding = None
        self._pos_cache: OrderedDict[tuple, tuple[torch.Tensor, int, torch.cuda.Event | None]] = OrderedDict()
        self._pos_cache_bytes = 0
        self._pos_cache_gen = 0
        self._pos_cache_lock = threading.Lock()


    def fast_pos_embed_interpolate(self, grid_thw, embedding: nn.Embedding | None = None):
        emb = self.embedding if embedding is None else embedding
        grid_ts, grid_hs, grid_ws = grid_thw[:, 0], grid_thw[:, 1], grid_thw[:, 2]

        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]

        for t, h, w in zip(grid_ts, grid_hs, grid_ws):
            h_idxs = torch.linspace(0, self.num_grid_per_side - 1, h)
            w_idxs = torch.linspace(0, self.num_grid_per_side - 1, w)
            h_idxs_floor = h_idxs.int()
            w_idxs_floor = w_idxs.int()
            h_idxs_ceil = (h_idxs.int() + 1).clip(max = self.num_grid_per_side - 1)
            w_idxs_ceil = (w_idxs.int() + 1).clip(max = self.num_grid_per_side - 1)
            dh = h_idxs - h_idxs_floor
            dw = w_idxs - w_idxs_floor

            base_h = h_idxs_floor * self.num_grid_per_side
            base_h_ceil = h_idxs_ceil * self.num_grid_per_side

            indices = [
                (base_h[None].T + w_idxs_floor[None]).flatten(),
                (base_h[None].T + w_idxs_ceil[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_floor[None]).flatten(),
                (base_h_ceil[None].T + w_idxs_ceil[None]).flatten(),
            ]

            weights = [
                ((1 - dh)[None].T * (1 - dw)[None]).flatten(),
                ((1 - dh)[None].T * dw[None]).flatten(),
                (dh[None].T * (1 - dw)[None]).flatten(),
                (dh[None].T * dw[None]).flatten(),
            ]

            for i in range(4):
                idx_list[i].extend(indices[i].tolist())
                weight_list[i].extend(weights[i].tolist())

        dev = emb.weight.device
        dtype = emb.weight.dtype
        # Accumulate one bilinear corner at a time so peak GPU memory is 1x [N, H] instead of
        # 2x [4, N, H] (saves ~0.6-1.0 GiB on high-resolution images), keeping exact left-to-right sum order.
        patch_pos_embeds = None
        for i in range(4):
            idx_i = torch.tensor(idx_list[i], dtype = torch.long, device = dev)
            w_i = torch.tensor(weight_list[i], dtype = dtype, device = dev)
            term = emb(idx_i)
            term.mul_(w_i.unsqueeze(-1))
            if patch_pos_embeds is None:
                patch_pos_embeds = term
            else:
                patch_pos_embeds.add_(term)
            del idx_i, w_i, term

        patch_pos_embeds = patch_pos_embeds.split([h * w for h, w in zip(grid_hs, grid_ws)])

        patch_pos_embeds_permute = []
        merge_size = self.spatial_merge_size
        for pos_embed, t, h, w in zip(patch_pos_embeds, grid_ts, grid_hs, grid_ws):
            pos_embed = pos_embed.repeat(t, 1)
            pos_embed = (
                pos_embed.view(t, h // merge_size, merge_size, w // merge_size, merge_size, -1)
                .permute(0, 1, 3, 2, 4, 5)
                .flatten(0, 4)
            )
            patch_pos_embeds_permute.append(pos_embed)
        patch_pos_embeds = torch.cat(patch_pos_embeds_permute)
        return patch_pos_embeds


    @override
    def weights_numel(self):
        return self.num_position_embeddings * self.hidden_size


    def optimizer_targets(self):
        raise NotImplementedError()


    @override
    def load(self, device: torch.device, **kwargs):
        self.device = device
        weight = self.config.stc.get_tensor(self.key + ".weight", self.device, allow_bf16 = True)
        emb = nn.Embedding(
            self.num_position_embeddings,
            self.hidden_size,
            device = "meta"
        )
        emb.weight = nn.Parameter(weight, requires_grad = False)
        with self._pos_cache_lock:
            self._pos_cache_gen += 1
            self._pos_cache.clear()
            self._pos_cache_bytes = 0
            self.embedding = emb


    @override
    def unload(self):
        self.device = None
        with self._pos_cache_lock:
            self._pos_cache_gen += 1
            self._pos_cache.clear()
            self._pos_cache_bytes = 0
            self.embedding = None


    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ):
        grid_thw = params["grid_thw"]
        key = (tuple(grid_thw.flatten().tolist()), x.device)
        cur_stream = torch.cuda.current_stream(x.device) if x.device.type == "cuda" else None
        ready_ev = None
        with self._pos_cache_lock:
            gen = self._pos_cache_gen
            emb = self.embedding
            cached = self._pos_cache.get(key)
            if cached is not None:
                self._pos_cache.move_to_end(key)
                pos_emb, _, ready_ev = cached
            else:
                pos_emb = None
        if pos_emb is not None:
            if cur_stream is not None:
                if ready_ev is not None:
                    cur_stream.wait_event(ready_ev)
                pos_emb.record_stream(cur_stream)
        else:
            if emb is not None and emb.weight.device.type == "cuda":
                emb.weight.record_stream(torch.cuda.current_stream(emb.weight.device))
            pos_emb = to_device(self.fast_pos_embed_interpolate(grid_thw, embedding = emb), x.device)
            nbytes = pos_emb.numel() * pos_emb.element_size()
            if nbytes <= _POS_CACHE_MAX_BYTES:
                if cur_stream is not None:
                    ready_ev = torch.cuda.Event()
                    ready_ev.record(cur_stream)
                    pos_emb.record_stream(cur_stream)
                with self._pos_cache_lock:
                    if self._pos_cache_gen == gen and self.embedding is emb:
                        old = self._pos_cache.pop(key, None)
                        if old is not None:
                            self._pos_cache_bytes -= old[1]
                        while self._pos_cache and self._pos_cache_bytes + nbytes > _POS_CACHE_MAX_BYTES:
                            _, (_, sz, _) = self._pos_cache.popitem(last = False)
                            self._pos_cache_bytes -= sz
                        self._pos_cache[key] = (pos_emb, nbytes, ready_ev)
                        self._pos_cache_bytes += nbytes
        x += pos_emb
        return to2(x, out_dtype, self.out_dtype)


class DeepstackEmbed(Module):
    def __init__(
        self,
        config: Config | None,
        key: str,
        deepstack_index: int,
    ):
        super().__init__(config, key, None)
        self.deepstack_index = deepstack_index
        self.module_name = "DeepstackEmbed"

    @override
    def optimizer_targets(self):
        return []

    @override
    def get_tensors(self):
        return {}

    @override
    def forward(
        self,
        x: torch.Tensor,
        params: dict,
        out_dtype: torch.dtype | None = None
    ) -> torch.Tensor | None:

        emb = params.get("deepstack_emb")
        if emb is None:
            return x

        t = to_device(emb[self.deepstack_index], x.device)
        x += t

        return x

    def make_tp_allocation(self, options: dict) -> list[TPAllocation]:
        return []

    def tp_export(self, plan, producer):
        assert self.device is not None, "Cannot export module for TP before loading."
        return {
            "cls": DeepstackEmbed,
            "kwargs": {
                "key": self.key,
                "deepstack_index": self.deepstack_index,
            },
            "device": self.device
        }

    @staticmethod
    def tp_import(local_context, exported, plan):
        consumer = local_context["consumer"]
        module = DeepstackEmbed(
            config = None,
            **exported["kwargs"],
        )
        module.device = exported["device"]
        return module


class Qwen3VLVisionPatchMerger(Module):

    def __init__(
        self,
        config: Config,
        key: str,
        key_up: str,
        key_down: str,
        key_norm: str,
        hidden_size: int,
        merge_size: int,
        out_hidden_size: int,
        use_postshuffle_norm: bool = False,
        extract: int | None = None,
        out_dtype: torch.dtype | None = None,
        qmap: str | None = None,
    ):
        super().__init__(config, key, None)
        self.in_size = hidden_size * merge_size
        self.interm_size = hidden_size * merge_size
        self.out_size = out_hidden_size
        self.out_dtype = out_dtype
        self.use_postshuffle_norm = use_postshuffle_norm
        self.extract = extract

        self.up = Linear(
            config = config,
            key = f"{key}.{key_up}",
            in_features = self.in_size,
            out_features = self.interm_size,
            qmap = qmap + ".input",
            out_dtype = torch.half,
            pad_to = 1
        )
        self.down = Linear(
            config = config,
            key = f"{key}.{key_down}",
            in_features = self.interm_size,
            out_features = self.out_size,
            qmap = qmap + ".down",
            out_dtype = self.out_dtype,
            allow_input_padding = True,
            pad_to = 1
        )

        self.register_submodule(self.up)
        self.register_submodule(self.down)

        if key_norm:
            self.norm = LayerNorm(
                config = config,
                key = f"{key}.{key_norm}",
                layernorm_eps = 1e-6,
                out_dtype = torch.half,
            )
            self.register_submodule(self.norm)

    def optimizer_targets(self):
        raise NotImplementedError()

    @override
    def weights_numel(self):
        numel = self.up.weights_numel() + self.down.weights_numel()
        if self.norm: numel += self.norm.weights_numel()
        return numel

    @override
    def forward(
        self,
        x: torch.Tensor,
        params,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:

        bsz, seqlen, dim = x.shape
        y = x
        if self.use_postshuffle_norm:
            y = y.view(-1, self.in_size)
            y = self.norm.forward(y, params).to(torch.half)
        else:
            y = self.norm.forward(y, params).to(torch.half)
            y = y.view(-1, self.in_size)

        y = self.up.forward(y, params)
        y = F.gelu(y, approximate = "tanh")
        y = self.down.forward(y, params)
        y = y.view(bsz, -1, self.out_size)

        if self.extract is not None:
            if "deepstack" not in params:
                params["deepstack"] = []
            params["deepstack"].append(y.cpu())
            return x
        else:
            return y

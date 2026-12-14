from __future__ import annotations
from collections import OrderedDict
import threading
from typing_extensions import override
import numpy as np
import torch
from ..model.config import Config
from ..model.model import Model
from ..util.rope import RopeStyle, RopeSettings
from .mm_processing.common import convert_to_rgb
from .mm_processing.qwen2 import qwen2_smart_resize, qwen2_position_embedding_grid_2d
from ..util.file import read_dict,  no_default
from ..modules import (
    TransformerBlock,
    Attention,
    Conv,
    MLP,
    LayerNorm,
)
from ..modules.arch_specific.qwen3_vl import Qwen3VLPosEmbedding, Qwen3VLVisionPatchMerger
from .qwen3 import Qwen3Model
from ..tokenizer import Tokenizer, MMEmbedding
from types import SimpleNamespace
from PIL import Image
import os, json

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .qwen3_vl_moe import Qwen3VLMoeConfig


# Bounded GPU cache for freshly encoded visual embeddings so immediate prefill avoids D2H->H2D stalls
# while TabbyAPI's host LRU cache still owns CPU memory (strictly capped to prevent VRAM growth).
_HOT_GPU_EMB_MAX_BYTES = 64 * 1024 * 1024
_INV_FREQ_CACHE_MAX_BYTES = 32 * 1024 * 1024
_MAX_VISION_BATCH_IMAGES = 4
_MAX_VISION_BATCH_PATCHES = 16384
_hot_gpu_emb: OrderedDict[int, tuple[torch.Tensor, torch.cuda.Event | None, int]] = OrderedDict()
_hot_gpu_emb_bytes = 0
_hot_gpu_emb_lock = threading.Lock()


def _put_hot_gpu_emb(mme: MMEmbedding, gpu_tensor: torch.Tensor, ready_ev: torch.cuda.Event | None):
    global _hot_gpu_emb_bytes
    nbytes = gpu_tensor.numel() * gpu_tensor.element_size()
    if nbytes > _HOT_GPU_EMB_MAX_BYTES:
        return
    key = id(mme)
    with _hot_gpu_emb_lock:
        old = _hot_gpu_emb.pop(key, None)
        if old is not None:
            _hot_gpu_emb_bytes -= old[2]
        while _hot_gpu_emb and _hot_gpu_emb_bytes + nbytes > _HOT_GPU_EMB_MAX_BYTES:
            _, (_, _, sz) = _hot_gpu_emb.popitem(last = False)
            _hot_gpu_emb_bytes -= sz
        _hot_gpu_emb[key] = (gpu_tensor, ready_ev, nbytes)
        _hot_gpu_emb_bytes += nbytes
        mme._hot_gpu_key = key


def get_hot_gpu_emb(
    mme: MMEmbedding,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.cuda.Event | None] | None:
    key = getattr(mme, "_hot_gpu_key", None)
    if key is None:
        return None
    with _hot_gpu_emb_lock:
        entry = _hot_gpu_emb.get(key)
        if entry is None:
            return None
        t, ev, _ = entry
        if device is not None and t.device != device:
            return None
        _hot_gpu_emb.move_to_end(key)
        return t, ev


class Qwen3VLConfig(Config):
    arch_string = "Qwen3VLForConditionalGeneration"

    def __init__(
        self,
        directory: str,
        **kwargs,
    ):
        super().__init__(
            directory,
            {"text": Qwen3VLModel, "vision": Qwen3VLVisionModel},
            **kwargs
        )

        # Attention params
        self.head_dim = self.read_cfg(int, "text_config->head_dim", None)
        self.hidden_size = self.read_cfg(int, "text_config->hidden_size", no_default)
        self.num_q_heads = self.read_cfg(int, "text_config->num_attention_heads", no_default)
        self.num_kv_heads = self.read_cfg(int, "text_config->num_key_value_heads", self.num_q_heads)

        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_q_heads

        # MLP params
        self.assert_cfg(str, "text_config->hidden_act", "silu", True)
        self.intermediate_size = self.read_cfg(int, "text_config->intermediate_size", no_default)

        # Norms
        self.rms_norm_eps = self.read_cfg(float, "text_config->rms_norm_eps", no_default)

        # Layers
        self.num_hidden_layers = self.read_cfg(int, "text_config->num_hidden_layers", no_default)
        self.tie_word_embeddings = self.read_cfg(bool, "tie_word_embeddings", False)

        # RoPE
        self.rope_settings = self.read_rope_settings_default(
            RopeStyle.NEOX,
            default_rope_theta = 5000000,
            config_dict = self.read_cfg(dict, "text_config", no_default)
        )

        # Vision model settings
        read_vision_config = self.read_cfg(dict, "vision_config", no_default)
        self.vision = read_qwen3_vl_vision_config(read_vision_config)

        prep_path = os.path.join(self.directory, "preprocessor_config.json")
        with open(prep_path, encoding = "utf8") as f:
            read_prep_config = json.load(f)
        self.vision_pp = read_qwen3_vl_pp_config(read_prep_config)

        self.vision_start_token_id = self.read_cfg(int, "vision_start_token_id", 151652)
        self.vision_end_token_id = self.read_cfg(int, "vision_end_token_id", 151653)


def read_qwen3_vl_vision_config(config_dict: dict):
    # Only the Qwen3-VL towers have deepstack mergers; the later ones' transformers configs have no such key
    model_type = read_dict(config_dict, str, "model_type", no_default)
    v = SimpleNamespace(**{
        k: read_dict(config_dict, t, k, d)
        for k, t, d in [
            ("deepstack_visual_indexes", list, no_default if model_type.startswith("qwen3_vl") else []),
            ("depth", int, no_default),
            ("hidden_act", str, no_default),
            ("hidden_size", int, no_default),
            ("intermediate_size", int, no_default),
            ("num_heads", int, no_default),
            ("num_position_embeddings", int, no_default),
            ("out_hidden_size", int, no_default),
            ("patch_size", int, no_default),
            ("spatial_merge_size", int, no_default),
            ("temporal_patch_size", int, no_default),
            ("model_type", str, no_default),
        ]
    })
    v.num_channels = 3
    v.head_dim = v.hidden_size // v.num_heads
    v.rope_theta = 10000.0
    v.layernorm_eps = 1e-6
    model_types = [
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen3_5_vision",
        "qwen3_5_moe_vision",
        "qwen4_exp",
        "qwen4_exp_vision",
        "qwen4",
        "qwen4_vision",
        "qwen4_moe",
        "qwen4_moe_vision",
    ]
    assert v.model_type in model_types, \
        f"Expected vision_config->model_type to be one of {model_types}"
    return v


def read_qwen3_vl_pp_config(config_dict: dict):
    pp = SimpleNamespace(**{
        k: read_dict(config_dict, t, k, no_default)
        for k, t in [
            ("size", dict),
            ("patch_size", int),
            ("temporal_patch_size", int),
            ("merge_size", int),
            ("image_mean", list),
            ("image_std", list),
            ("image_processor_type", str),
        ]
    })
    pp.resample = 3
    pp.rescale_factor = 1 / 255
    pp.min_pixels = pp.size["shortest_edge"]  # Mislabeled in preprocessor_config
    pp.max_pixels = pp.size["longest_edge"]
    assert pp.image_processor_type in ("Qwen2VLImageProcessorFast", "Qwen2VLImageProcessor"), \
        "Expected image_processor_type to be 'Qwen2VLImageProcessorFast' or 'Qwen2VLImageProcessor'"
    return pp


class Qwen3VLModel(Qwen3Model):
    config_class = Qwen3VLConfig

    def __init__(
        self,
        config: Qwen3VLConfig,
        **kwargs
    ):
        super().__init__(config, key_prefix = "model.language_model", **kwargs)


class Qwen3VLVisionModel(Model):

    @staticmethod
    @override
    def get_additional_compiled_tensors(config: Qwen3VLConfig) -> dict:
        vlm_tensors = config.stc.list_tensors(prefix = "model.visual")
        return vlm_tensors

    def __init__(
        self,
        config: Qwen3VLConfig | Qwen3VLMoeConfig,
        key_prefix = "model.visual",
        **kwargs
    ):
        super().__init__(config, **kwargs)
        self.config = config
        self._inv_freq_cache_lock = threading.Lock()
        self._inv_freq_cache: OrderedDict[tuple, tuple[torch.Tensor, int, torch.cuda.Event | None]] = OrderedDict()
        self._inv_freq_cache_bytes = 0
        self._inv_freq_cache_gen = 0
        self.caps.update({
            "image_input": True,
            "default_vision_bits": 6,
            "mixed_size_image_batch": True,
        })
        v = self.config.vision

        self.modules += [
            Conv(
                config = config,
                key = f"{key_prefix}.patch_embed.proj",
                in_channels = v.num_channels,
                out_channels = v.hidden_size,
                kernel_size = (v.temporal_patch_size, v.patch_size, v.patch_size),
                flat = True,
                out_dtype = torch.float,
            ),
            Qwen3VLPosEmbedding(
                config = config,
                key = f"{key_prefix}.pos_embed",
                num_position_embeddings = v.num_position_embeddings,
                spatial_merge_size = v.spatial_merge_size,
                hidden_size = v.hidden_size,
                out_dtype = torch.float,
            ),
        ]

        for idx in range(v.depth):

            block = TransformerBlock(
                config = config,
                key = f"{key_prefix}.blocks.{idx}",
                layer_idx = idx,
                attn_norm = LayerNorm(
                    config = config,
                    key = f"{key_prefix}.blocks.{idx}.norm1",
                    layernorm_eps = v.layernorm_eps
                ),
                attn = Attention(
                    config = config,
                    key = f"{key_prefix}.blocks.{idx}.attn",
                    layer_idx = idx,
                    hidden_size = v.hidden_size,
                    head_dim = v.head_dim,
                    num_q_heads = v.num_heads,
                    num_kv_heads = v.num_heads,
                    rope_settings = RopeSettings(
                        head_dim = v.head_dim,
                        rope_style = RopeStyle.NEOX,
                    ),
                    key_fused_qkv = "qkv",
                    key_o = "proj",
                    qmap = "block.attn",
                ),
                mlp_norm = LayerNorm(
                    config = config,
                    key = f"{key_prefix}.blocks.{idx}.norm2",
                    layernorm_eps = v.layernorm_eps
                ),
                mlp = MLP(
                    config = config,
                    key = f"{key_prefix}.blocks.{idx}.mlp",
                    hidden_size = v.hidden_size,
                    intermediate_size = v.intermediate_size,
                    key_up = "linear_fc1",
                    key_down = "linear_fc2",
                    activation_fn = "gelu",
                    qmap = "block.mlp",
                ),
            )
            for lin in (
                block.attn.q_proj, block.attn.k_proj, block.attn.v_proj, block.attn.o_proj,
                *block.mlp.ups, *block.mlp.downs,
            ):
                if lin is not None:
                    lin.vision_w8a16 = True
            self.modules.append(block)

            if idx in v.deepstack_visual_indexes:
                merger_idx = v.deepstack_visual_indexes.index(idx)
                self.modules += [
                    Qwen3VLVisionPatchMerger(
                        config = config,
                        key = f"{key_prefix}.deepstack_merger_list.{merger_idx}",
                        key_norm = "norm",
                        key_up = "linear_fc1",
                        key_down = "linear_fc2",
                        hidden_size = v.hidden_size,
                        merge_size = v.spatial_merge_size ** 2,
                        out_hidden_size = v.out_hidden_size,
                        use_postshuffle_norm = True,
                        extract = merger_idx,
                        out_dtype = torch.float,
                        qmap = "block",
                    )
                ]

        self.modules += [
            Qwen3VLVisionPatchMerger(
                config = config,
                key = f"{key_prefix}.merger",
                key_norm = "norm",
                key_up = "linear_fc1",
                key_down = "linear_fc2",
                hidden_size = v.hidden_size,
                merge_size = v.spatial_merge_size ** 2,
                out_hidden_size = v.out_hidden_size,
                out_dtype = torch.float,
                qmap = "block",
            )
        ]


    def _vision_device(self) -> torch.device:
        dev = getattr(self.modules[0], "device", None) if self.modules else None
        return dev if dev is not None and dev.type == "cuda" else torch.device("cpu")


    def preprocess(
        self,
        images: Image | list[Image]
    ) -> (torch.Tensor, tuple):
        v = self.config.vision
        pp = self.config.vision_pp
        resample = Image.Resampling(pp.resample)
        image_mean, image_std = tuple(pp.image_mean), tuple(pp.image_std)

        # Make list and truncate to whole number of spatial patches
        if not isinstance(images, list):
            images = [images]
        else:
            g = pp.temporal_patch_size
            frames = len(images)
            if frames > 1:
                frames = frames // g * g
                images = images[:frames]

        # Convert to RGB and resize as necessary
        images = [convert_to_rgb(image) for image in images]

        old_size = images[0].size
        assert all(old_size == frame.size for frame in images), \
            "All frames in video must have same dimensions"

        new_size = qwen2_smart_resize(
            old_size,
            pp.patch_size * v.spatial_merge_size,
            pp.min_pixels,
            pp.max_pixels,
        )
        if old_size != new_size:
            images = [image.resize(new_size, resample = resample) for image in images]

        dev = self._vision_device()
        raw = torch.from_numpy(np.stack([np.asarray(image) for image in images]))
        if dev.type == "cuda":
            raw = raw.to(dev, non_blocking = True)
            norm_cache = getattr(self, "_norm_consts", None)
            if norm_cache is None or norm_cache[0] != dev:
                mean_t = torch.tensor(image_mean, dtype = torch.float32, device = dev)
                std_t = torch.tensor(image_std, dtype = torch.float32, device = dev)
                self._norm_consts = (dev, mean_t, std_t)
            _, mean_t, std_t = self._norm_consts
            patches = raw.float()
            patches.mul_(pp.rescale_factor).sub_(mean_t).div_(std_t)
        else:
            patches = raw.float()
            patches.mul_(pp.rescale_factor).sub_(patches.new_tensor(image_mean)).div_(patches.new_tensor(image_std))
        patches = patches.half().permute(0, 3, 1, 2)
        if patches.shape[0] == 1:
            patches = patches.expand(pp.temporal_patch_size, -1, -1, -1)
        channels = patches.shape[1]
        grid_t = patches.shape[0] // pp.temporal_patch_size
        grid_h = new_size[1] // pp.patch_size
        grid_w = new_size[0] // pp.patch_size
        patches = patches.reshape(
            grid_t,
            pp.temporal_patch_size,
            channels,
            grid_h // v.spatial_merge_size,
            v.spatial_merge_size,
            pp.patch_size,
            grid_w // v.spatial_merge_size,
            v.spatial_merge_size,
            pp.patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flatten_patches = patches.reshape(
            grid_t * grid_h * grid_w,
            channels * pp.temporal_patch_size * pp.patch_size ** 2
        )

        return flatten_patches, new_size, (grid_t, grid_h, grid_w)


    def default_load_shape_dtype(self, chunk_size):
        return (
            (
                1,
                11008,
                1536,
            ),
            torch.half
        )


    def default_load_params(self, max_chunk_size):
        return { "causal": False, "grid_thw": torch.tensor([[1, 86, 128]]) }


    @override
    def unload(self):
        super().unload()
        with self._inv_freq_cache_lock:
            self._inv_freq_cache_gen += 1
            self._inv_freq_cache.clear()
            self._inv_freq_cache_bytes = 0


    def _cached_inv_freq(self, grid_thw: tuple[int, int, int]) -> torch.Tensor:
        v = self.config.vision
        dev = self._vision_device()
        key = (grid_thw, dev)
        cur_stream = torch.cuda.current_stream(dev) if dev.type == "cuda" else None
        ready_ev = None
        with self._inv_freq_cache_lock:
            gen = self._inv_freq_cache_gen
            cached = self._inv_freq_cache.get(key)
            if cached is not None:
                self._inv_freq_cache.move_to_end(key)
                inv_freq, _, ready_ev = cached
            else:
                inv_freq = None
        if inv_freq is not None:
            if cur_stream is not None:
                if ready_ev is not None:
                    cur_stream.wait_event(ready_ev)
                inv_freq.record_stream(cur_stream)
            return inv_freq
        inv_freq = qwen2_position_embedding_grid_2d(grid_thw, v.head_dim, v.spatial_merge_size, v.rope_theta)
        if dev.type == "cuda":
            inv_freq = inv_freq.to(dev)
        nbytes = inv_freq.numel() * inv_freq.element_size()
        if nbytes <= _INV_FREQ_CACHE_MAX_BYTES:
            if cur_stream is not None:
                ready_ev = torch.cuda.Event()
                ready_ev.record(cur_stream)
                inv_freq.record_stream(cur_stream)
            with self._inv_freq_cache_lock:
                if self._inv_freq_cache_gen == gen:
                    old = self._inv_freq_cache.pop(key, None)
                    if old is not None:
                        self._inv_freq_cache_bytes -= old[1]
                    while self._inv_freq_cache and self._inv_freq_cache_bytes + nbytes > _INV_FREQ_CACHE_MAX_BYTES:
                        _, (_, sz, _) = self._inv_freq_cache.popitem(last = False)
                        self._inv_freq_cache_bytes -= sz
                    self._inv_freq_cache[key] = (inv_freq, nbytes, ready_ev)
                    self._inv_freq_cache_bytes += nbytes
        return inv_freq


    def _encode_same_grid_batch(
        self,
        images: list[Image],
        tensors: list[torch.Tensor],
        prep_sizes: list[tuple],
        grid_thw: tuple[int, int, int],
        text_alias: str | None = None,
    ) -> list[MMEmbedding]:
        v = self.config.vision
        image_tensor = torch.stack(tensors, dim = 0) if len(tensors) > 1 else tensors[0].unsqueeze(0)
        inv_freq = self._cached_inv_freq(grid_thw)
        if len(tensors) > 1:
            inv_freq = inv_freq.unsqueeze(0).expand(len(tensors), -1, -1).contiguous()
        params = {
            "causal": False,
            "grid_thw": torch.tensor([grid_thw], dtype = torch.int),
            "inv_freq": inv_freq
        }

        gpu_embedding = self.forward(
            image_tensor,
            params = params,
        )

        # Give every image its own independent GPU and pinned-CPU storage so LRU eviction and
        # host cache accounting never pin an entire batch's backing allocation.
        bsz = gpu_embedding.shape[0]
        num_emb_tokens = gpu_embedding.shape[1]
        is_cuda = gpu_embedding.device.type == "cuda"
        gpu_rows = [gpu_embedding[i].clone() if bsz > 1 else gpu_embedding[0] for i in range(bsz)]
        if is_cuda:
            cpu_rows = []
            for gr in gpu_rows:
                cr = torch.empty(gr.shape, dtype = gr.dtype, pin_memory = True)
                cr.copy_(gr, non_blocking = True)
                cpu_rows.append(cr)
            ready_ev = torch.cuda.Event()
            ready_ev.record(torch.cuda.current_stream(gpu_embedding.device))
        else:
            cpu_rows = gpu_rows
            ready_ev = None

        id_start = self.config.vision_start_token_id
        id_end = self.config.vision_end_token_id
        deepstack_list = params.get("deepstack")
        mmes = []
        for i in range(bsz):
            token_string = torch.tensor([[id_start] + [-1] * num_emb_tokens + [id_end]], dtype = torch.long)
            mme = MMEmbedding(
                embeddings = cpu_rows[i],
                text_alias = text_alias,
                token_string = token_string,
                deepstack_embeddings = (
                    [de[i].clone() if bsz > 1 else de[0] for de in deepstack_list]
                    if deepstack_list is not None
                    else None
                ),
                grid_thw = grid_thw,
                mrope_merge_size = v.spatial_merge_size
            )
            if ready_ev is not None:
                mme._cpu_ready_event = ready_ev
                _put_hot_gpu_emb(mme, gpu_rows[i], ready_ev)

            mme.metadata.update({
                "original_size": images[i].size,
                "preprocessed_size": prep_sizes[i],
                "model_architecture": self.config.architecture,
            })
            mmes.append(mme)
        return mmes


    def get_image_embeddings(
        self,
        tokenizer: Tokenizer,
        image: Image | list[Image],
        text_alias: str | None = None,
    ):
        if isinstance(image, list):
            assert text_alias is None, "Cannot apply single alias to list of images"
            if not image:
                return []
            # Group by target grid_thw first using cheap size math, then preprocess and encode
            # in VRAM-bounded chunks so large multi-image requests never spike GPU memory.
            v = self.config.vision
            pp = self.config.vision_pp
            groups: dict[tuple[int, int, int], list[tuple[int, Image]]] = {}
            for idx, img in enumerate(image):
                new_size = qwen2_smart_resize(
                    img.size,
                    pp.patch_size * v.spatial_merge_size,
                    pp.min_pixels,
                    pp.max_pixels,
                )
                grid_thw = (1, new_size[1] // pp.patch_size, new_size[0] // pp.patch_size)
                groups.setdefault(grid_thw, []).append((idx, img))
            out: list[MMEmbedding | None] = [None] * len(image)
            for grid_thw, items in groups.items():
                patches_per_img = max(1, grid_thw[0] * grid_thw[1] * grid_thw[2])
                max_batch = max(1, min(_MAX_VISION_BATCH_IMAGES, _MAX_VISION_BATCH_PATCHES // patches_per_img))
                for off in range(0, len(items), max_batch):
                    chunk = items[off:off + max_batch]
                    prepped = [self.preprocess(img) for _, img in chunk]
                    mmes = self._encode_same_grid_batch(
                        [img for _, img in chunk],
                        [p[0] for p in prepped],
                        [p[1] for p in prepped],
                        grid_thw,
                    )
                    for (idx, _), mme in zip(chunk, mmes):
                        out[idx] = mme
            return out

        image_tensor, prep_image_size, grid_thw = self.preprocess(image)
        return self._encode_same_grid_batch([image], [image_tensor], [prep_image_size], grid_thw, text_alias)[0]


    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        return input_ids
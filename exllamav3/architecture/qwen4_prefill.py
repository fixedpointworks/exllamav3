"""Replay recurring prefill shapes across runs of recurrent blocks. QSA stays eager."""

from collections import Counter
from itertools import groupby

import torch

from ..modules.gated_delta_net import GatedDeltaNet
from ..modules.hyperconnections import hc_flush
from ..util.tensor import get_for_device


# The full chunk owns the buffers. Bound additional graph executables for
# recurring lengths, which still have their own CUDA graph metadata.
_FULL_CHUNK = 4096
_MAX_SHAPES = 5


class Qwen4PrefillGraphs:
    def __init__(self, modules, pool, stream):
        self.pool = pool
        self.stream = stream
        self.graphs = {}
        self._pool_guard = None
        self.uses = Counter()
        self.spans = []
        self.mlps = []

        # The first four modules include embedding, expansion, the first block and PLE.
        def recurrent(i):
            return isinstance(getattr(modules[i][0], "attn", None), GatedDeltaNet)

        for capture, indices in groupby(range(4, len(modules)), recurrent):
            ids = list(indices)
            self.spans.append((ids[0], ids[-1] + 1, capture))
            if capture:
                self.mlps.extend(modules[i][0].mlp for i in ids)


    def run(self, forward, x, params, end):
        batch, rows = x.shape[:2]
        if (not self.spans or batch != 1 or not 256 <= rows <= _FULL_CHUNK or not params.get("recurrent_states")
                or params.get("recurrent_history") or params.get("export_state_layers")
                or "packed_prefill" in params or "backend" in params):
            return forward(x, params, 0, end, False)
        cached = self.graphs.get(rows)
        if cached is None:
            self.uses[rows] += 1
            if self.uses[rows] <= 2 or len(self.graphs) >= _MAX_SHAPES:
                return forward(x, params, 0, end, False)
            if rows < _FULL_CHUNK and (not self.graphs or torch.cuda.mem_get_info(self.stream.device)[0] < 1024**3):
                return forward(x, params, 0, end, False)
        if not self.graphs:
            # The shared pool needs room for one block's transient activations as
            # well as the stream stack. Leave smaller devices on the eager path.
            if (not all(m.can_plan_on_device(rows, rows * m.num_experts_per_tok) for m in self.mlps)
                    or torch.cuda.mem_get_info(self.stream.device)[0] < 1536 * 1024**2):
                self.spans.clear()
                return forward(x, params, 0, end, False)

        hidden = forward(x, params, 0, 4, False)
        hc_flush(params)
        if cached is not None:
            graphs, buffers = cached
            x = buffers[0]
        elif rows == _FULL_CHUNK:
            graphs, buffers = {}, None
            self.slots = {k: torch.empty_like(params[k], device = hidden.device)
                          for k in ("recurrent_slots", "recurrent_slots_scan")}
            x = torch.empty_like(hidden)
        else:
            # Use exact-length views. Padding would advance the recurrent state.
            _, (base, y, post, _) = self.graphs[_FULL_CHUNK]
            x = base[:, :rows]
            graphs, buffers = {}, (x, y[:rows], post[:rows], None)
        x.copy_(hidden)
        del hidden
        for k, buf in self.slots.items():
            buf.copy_(get_for_device(params, k, x.device))

        for a, b, capture in self.spans:
            if not capture:
                x = forward(x, params, a, b, False)
                continue
            # Keep the original fused residual update across both graph boundaries.
            # Flushing it separately changes rounding in the next mix.
            pending = params.pop("hc_pending", None)
            if pending is not None:
                buffers[1].copy_(pending[1])
                buffers[2].copy_(pending[2])
            if cached is None:
                graphs[a], buffers = self._capture(forward, x, params, a, b, buffers, pending is not None)
            graphs[a].replay()
            params["hc_pending"] = buffers
        # Publish the shape only once every span is ready for replay.
        if cached is None:
            self.graphs[rows] = graphs, buffers
            self._pool_guard = None
        return x


    def _capture(self, forward, hidden, params, a, b, buffers, has_pending):
        ctx = dict(params, **self.slots, dev_cache = {})
        if has_pending:
            ctx["hc_pending"] = buffers
        with torch.cuda.stream(self.stream):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool = self.pool, capture_error_mode = "thread_local")
            try:
                x = forward(hidden, ctx, a, b, False)
                assert x.data_ptr() == hidden.data_ptr()
                _, y, post, comb = ctx.pop("hc_pending")
                assert comb is None
                if buffers is None:
                    buffers = (hidden, torch.empty_like(y), torch.empty_like(post), None)
                buffers[1].copy_(y)
                buffers[2].copy_(post)
            finally:
                graph.capture_end()
                # An interrupted first capture can leave the shared pool without
                # an owner. PyTorch cannot reuse the pool once that happens.
                if not self.graphs:
                    self._pool_guard = graph
        return graph, buffers

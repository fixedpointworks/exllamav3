"""Replay full prefill chunks across runs of recurrent blocks. QSA stays eager."""

from itertools import groupby

import torch

from ..modules.gated_delta_net import GatedDeltaNet
from ..modules.hyperconnections import hc_flush
from ..util.tensor import get_for_device


class Qwen4PrefillGraphs:
    def __init__(self, modules, pool, stream):
        self.pool = pool
        self.stream = stream
        self.graphs = {}
        self.warmup = 0
        self.hidden = None
        self.pending = None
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
        if (not self.spans or x.shape[:2] != (1, 4096) or not params.get("recurrent_states")
                or params.get("recurrent_history") or params.get("export_state_layers")
                or "packed_prefill" in params or "backend" in params):
            return forward(x, params, 0, end, False)
        if self.warmup < 2:
            self.warmup += 1
            return forward(x, params, 0, end, False)
        if self.hidden is None:
            rows = x.shape[1]
            # The shared pool needs room for one block's transient activations as
            # well as the stream stack. Leave smaller devices on the eager path.
            if (not all(m.can_plan_on_device(rows, rows * m.num_experts_per_tok) for m in self.mlps)
                    or torch.cuda.mem_get_info(self.stream.device)[0] < 1536 * 1024**2):
                self.spans.clear()
                return forward(x, params, 0, end, False)

        hidden = forward(x, params, 0, 4, False)
        hc_flush(params)
        if self.hidden is None:
            self.hidden = torch.empty_like(hidden)
            self.slots = {k: torch.empty_like(params[k], device = hidden.device)
                          for k in ("recurrent_slots", "recurrent_slots_scan")}
        x = self.hidden.copy_(hidden)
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
                self.pending[1].copy_(pending[1])
                self.pending[2].copy_(pending[2])
            if a not in self.graphs:
                self.graphs[a] = self._capture(forward, params, a, b, pending is not None)
            self.graphs[a].replay()
            params["hc_pending"] = self.pending
        return x


    def _capture(self, forward, params, a, b, has_pending):
        ctx = dict(params, **self.slots, dev_cache = {})
        if has_pending:
            ctx["hc_pending"] = self.pending
        with torch.cuda.stream(self.stream):
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin(pool = self.pool, capture_error_mode = "thread_local")
            try:
                x = forward(self.hidden, ctx, a, b, False)
                assert x.data_ptr() == self.hidden.data_ptr()
                _, y, post, comb = ctx.pop("hc_pending")
                assert comb is None
                if self.pending is None:
                    self.pending = (self.hidden, torch.empty_like(y), torch.empty_like(post), None)
                self.pending[1].copy_(y)
                self.pending[2].copy_(post)
            finally:
                graph.capture_end()
        return graph

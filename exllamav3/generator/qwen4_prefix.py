"""One sub-page text checkpoint for packed Qwen4 MTP prefill."""

import os

import torch

from ..constants import PAGE_SIZE
from ..modules.gated_delta_net import GDNLayerState
from ..modules.ple import PLELayerState


def _views(generator, job, length):
    """The same live slices as QSA copy_page and GDN/PLE stash, without a host round trip."""
    page = job.sequences[0].allocated_pages[0].page_index
    for cache in (generator.cache, generator.draft_cache):
        for plane in cache.get_all_tensors():
            # Pooled keys have one row per complete QSA block.
            yield plane[page, :length * plane.shape[1] // PAGE_SIZE]

    state = job.recurrent_state.target
    for layer in generator.cache.get_all_recurrent_layers().values():
        if isinstance(layer, GDNLayerState):
            yield layer.recurrent_state[state.base_row()]
            yield layer.conv_state[state.slot, :, :layer.module.conv_kernel_size]
        else:
            assert isinstance(layer, PLELayerState)
            yield layer.conv_state[state.slot, :, :layer.win]
            yield layer.id_state[state.slot, :layer.ctx]


class Qwen4Prefix:
    def __init__(self, generator, job, length):
        seq = job.sequences[0]
        self.salt = seq.salt_hash
        self.ids = seq.sequence_ids.torch_slice(0, length).clone()
        self.carry = seq.mtp_carry_hidden.clone()
        self.buffers = [t.clone() for t in _views(generator, job, length)]

    def matches(self, job, end):
        seq = job.sequences[0]
        n = self.ids.shape[1]
        return end > n and seq.salt_hash == self.salt and torch.equal(seq.sequence_ids.torch_slice(0, n), self.ids)

    def restore(self, generator, job, results):
        n = self.ids.shape[1]
        seq = job.sequences[0]
        page = seq.allocated_pages[0]
        page.can_revert = False
        for dst, src in zip(_views(generator, job, n), self.buffers, strict = True):
            dst.copy_(src)
        for cache in (generator.cache, generator.draft_cache):
            cache.pages_rewritten(page.page_index)
        job.recurrent_state.target.position = n
        seq.mtp_carry_hidden = self.carry.clone()
        job.cached_tokens += n
        job.finish_prefill_chunk(0, n, False, results)


def _common_length(generator, candidates):
    # A separate forward to build a checkpoint costs more than a small group's duplicate work.
    if len(candidates) < 4:
        return 0
    sequences = [job.sequences[0] for job, _ in candidates]
    if any(seq.salt_hash != sequences[0].salt_hash for seq in sequences):
        return 0
    limit = min(PAGE_SIZE, min(end for _, end in candidates)) - 1
    ids = [seq.sequence_ids.torch_slice(0, limit)[0].tolist() for seq in sequences]
    block = generator.model.config.indexer_compress_ratio
    return len(os.path.commonprefix(ids)) // block * block


def reuse_prefix(generator, items, results):
    # Only branch into private, fresh pages. Leave at least one token for the normal
    # packed pass to produce each job's final hidden and auxiliary states.
    if any(job.embeddings or job.alt_rope_freqs is not None for job, *_ in items):
        return items
    candidates = [
        (job, end) for job, start, end, _ in items
        if start == 0 and end > PAGE_SIZE // 2 and job.sequences[0].allocated_pages[0].ref_count == 1
    ]
    snapshot = generator.pagetable.qwen4_prefix
    hits = [job for job, end in candidates if snapshot and snapshot.matches(job, end)]
    if not hits:
        n = _common_length(generator, candidates)
        if n < PAGE_SIZE // 2:
            return items
        first = candidates[0][0]
        generator._run_prefill_batch([(first, 0, n, False)], results)
        snapshot = generator.pagetable.qwen4_prefix = Qwen4Prefix(generator, first, n)
        hits = [job for job, _ in candidates[1:]]

    for job in hits:
        snapshot.restore(generator, job, results)
    return [(job, job.sequences[0].kv_position, end, rec_last) for job, _, end, rec_last in items]

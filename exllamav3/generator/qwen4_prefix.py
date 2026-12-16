"""Shared visual pages and a sub-page text checkpoint for Qwen4 MTP prefill."""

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

    yield from _state_views(generator, job)


def _state_views(generator, job):
    state = job.recurrent_state.target
    for layer in generator.cache.get_all_recurrent_layers().values():
        if isinstance(layer, GDNLayerState):
            yield layer.recurrent_state[state.base_row()]
            yield layer.conv_state[state.slot, :, :layer.module.conv_kernel_size]
        else:
            assert isinstance(layer, PLELayerState)
            yield layer.conv_state[state.slot, :, :layer.win]
            yield layer.id_state[state.slot, :layer.ctx]


def plan_visual_prefill(plans):
    """Keep peers sharing their first writable visual page out of unrelated batches."""
    buckets = {}
    for plan in plans:
        job, start, end, *_ = plan
        if start % PAGE_SIZE or job.alt_rope_freqs is None or len(job.embeddings) != 1:
            continue
        seq = job.sequences[0]
        if seq.mm_first_page is None:
            continue
        page = max(start // PAGE_SIZE, seq.mm_first_page)
        if page < min(end // PAGE_SIZE, seq.max_cached_pages):
            key = (start, id(job.embeddings[0]), id(seq.allocated_pages[page]))
            buckets.setdefault(key, []).append(plan)

    reserved = set()
    for peers in buckets.values():
        if len(peers) < 2:
            continue
        group, end = _visual_prefix(peers)
        if len(group) < 2:
            continue
        if group[0] is plans[0][0]:
            return group, end, plans
        reserved.update(id(job) for job in group)
    if reserved:
        plans = [plan for plan in plans if id(plan[0]) not in reserved]
    return [], 0, plans


def _visual_prefix(plans):
    lead, start, end, *_ = plans[0]
    seq = lead.sequences[0]
    group = [lead]
    limit = min(end // PAGE_SIZE, seq.max_cached_pages)
    for job, _, stop, *_ in plans[1:]:
        other = job.sequences[0]
        if other.salt_hash != seq.salt_hash:
            continue
        pages = min(limit, stop // PAGE_SIZE, other.max_cached_pages)
        for i in range(pages):
            if seq.allocated_pages[i] is not other.allocated_pages[i]:
                pages = i
                break
        n = pages * PAGE_SIZE
        if n <= start or pages <= seq.mm_first_page:
            continue
        if not torch.equal(seq.sequence_ids.torch_slice(0, n), other.sequence_ids.torch_slice(0, n)):
            continue
        if not torch.equal(lead.alt_rope_freqs[..., :n, :], job.alt_rope_freqs[..., :n, :]):
            continue
        limit = pages
        group.append(job)
    return group, limit * PAGE_SIZE


def branch_visual_prefix(generator, group, start, end, results):
    lead = group[0]
    generator._run_prefill_batch([(lead, start, end, True)], results)
    # KV is already shared by the page table. Only the recurrent slots and MTP carry are private.
    source = list(_state_views(generator, lead))
    for job in group[1:]:
        for dst, src in zip(_state_views(generator, job), source, strict = True):
            dst.copy_(src)
        job.recurrent_state.target.position = end
        job.sequences[0].mtp_carry_hidden = lead.sequences[0].mtp_carry_hidden.clone()
        job.time_first_prefill = job.time_first_prefill or lead.time_first_prefill
        job.cached_pages += (end - start) // PAGE_SIZE
        job.last_recurrent_checkpoint_pos = end
        job.finish_prefill_chunk(start, end, False, results)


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

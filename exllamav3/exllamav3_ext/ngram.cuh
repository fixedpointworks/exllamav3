#pragma once

#include <ATen/Tensor.h>

int64_t ngram_hash_cpu
(
    const at::Tensor& ids,
    int64_t seq_len,
    const at::Tensor& multipliers,
    const at::Tensor& offsets,
    const at::Tensor& sizes,
    int64_t heads_per_ngram,
    int64_t eos_token,
    at::Tensor uids,
    at::Tensor inverse,
    at::Tensor heads
);

void ngram_gather_cpu
(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,
    int64_t uid_base,
    at::Tensor out
);

int64_t ngram_gather_start_cpu
(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,
    int64_t uid_base,
    int64_t num_rows,
    at::Tensor out
);

void ngram_gather_wait_cpu
(
    int64_t handle
);

int64_t ngram_gather_multi_start_cpu
(
    const at::Tensor& shard_fds,
    const at::Tensor& shard_offsets,
    const at::Tensor& shard_rows,
    int64_t rows_per_shard,
    int64_t row_bytes,
    const at::Tensor& uids,
    at::Tensor out,
    int64_t cache_id
);

void ngram_cache_invalidate_cpu
(
    int64_t cache_id
);

void ngram_dequant
(
    const at::Tensor& packed,
    int64_t K,
    const c10::optional<at::Tensor>& heads,
    const c10::optional<at::Tensor>& aux,
    at::Tensor out,
    bool rotate
);

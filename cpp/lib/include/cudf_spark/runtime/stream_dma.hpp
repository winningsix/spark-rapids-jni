/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cuda_runtime_api.h>

namespace cudf_spark {

/// Owns a pair of non-blocking streams on the current device. Handles are
/// borrowed. Use high for short latency-sensitive work and normal for bulk
/// compute.
class StreamPriorityPool {
public:
  StreamPriorityPool();
  ~StreamPriorityPool();
  StreamPriorityPool(StreamPriorityPool const &) = delete;
  StreamPriorityPool &operator=(StreamPriorityPool const &) = delete;
  cudaStream_t high() const noexcept { return high_; }
  cudaStream_t normal() const noexcept { return normal_; }

private:
  cudaStream_t high_{};
  cudaStream_t normal_{};
};

/// Whether the linked runtime implementation will submit a single CUDA batch.
bool uses_batch_memcpy(cudaMemcpyKind direction, std::size_t count,
                       std::size_t num_rows) noexcept;

/**
 * Enqueue independent, non-overlapping host/device copies on a non-blocking
 * stream. Pass count entries in each array. The arrays may be reused on return.
 * Keep the underlying buffers alive until completion, including on partial
 * submission failure. num_rows refers to the entire table. Zero copies are a
 * no-op.
 */
cudaError_t batch_memcpy_async(void *const *dsts, void const *const *srcs,
                               std::size_t const *sizes, std::size_t count,
                               cudaMemcpyKind direction, std::size_t num_rows,
                               cudaStream_t stream) noexcept;

} // namespace cudf_spark

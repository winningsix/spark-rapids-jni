/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <cudf_spark/runtime/stream_dma.hpp>
#include <stdexcept>

namespace cudf_spark {
StreamPriorityPool::StreamPriorityPool() {
  auto check = [](cudaError_t status) {
    if (status != cudaSuccess) {
      throw std::runtime_error(cudaGetErrorString(status));
    }
  };
  int least, greatest;
  check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
  check(cudaStreamCreateWithPriority(&normal_, cudaStreamNonBlocking, 0));
  auto status =
      cudaStreamCreateWithPriority(&high_, cudaStreamNonBlocking, greatest);
  if (status != cudaSuccess) {
    cudaStreamDestroy(normal_);
    check(status);
  }
}

StreamPriorityPool::~StreamPriorityPool() {
  cudaStreamDestroy(high_);
  cudaStreamDestroy(normal_);
}

bool uses_batch_memcpy(cudaMemcpyKind direction, std::size_t count,
                       std::size_t num_rows) noexcept {
  return CUDART_VERSION >= 13000 && count >= 2 &&
         (direction == cudaMemcpyHostToDevice ||
          (direction == cudaMemcpyDeviceToHost &&
           (num_rows <= 16384 || num_rows >= 1048576)));
}

cudaError_t batch_memcpy_async(void *const *dsts, void const *const *srcs,
                               std::size_t const *sizes, std::size_t count,
                               cudaMemcpyKind direction, std::size_t num_rows,
                               cudaStream_t stream) noexcept {
  if (count == 0) {
    return cudaSuccess;
  }
  if (!dsts || !srcs || !sizes) {
    return cudaErrorInvalidValue;
  }
  if (direction != cudaMemcpyHostToDevice &&
      direction != cudaMemcpyDeviceToHost) {
    return cudaErrorInvalidMemcpyDirection;
  }
#if CUDART_VERSION >= 13000
  if (uses_batch_memcpy(direction, count, num_rows)) {
    cudaMemcpyAttributes attr{};
    attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    std::size_t first = 0;
    // Bound every cudaMemcpyBatchAsync submission (8 for <=16 KiB H2D lists, 32 for larger
    // multi-file / multi-range batches such as 76-file Parquet coalescing) and always leave at
    // least two segments in the final call so CUDA 13 never sees >64-segment descriptor rings
    // or a degenerate 1-segment tail batch.
    std::size_t const max_seg = *std::max_element(sizes, sizes + count);
    std::size_t const limit =
      (direction == cudaMemcpyHostToDevice && max_seg <= 16'384ULL) ? 8ULL : 32ULL;
    while (count > limit) {
      auto const n = (count == limit + 1ULL) ? (limit - 1ULL) : limit;
      auto status  = cudaMemcpyBatchAsync(dsts, srcs, sizes, n, &attr, &first, 1, stream);
      if (status != cudaSuccess) {
        return status;
      }
      count -= n;
      srcs += n;
      dsts += n;
      sizes += n;
    }
    return cudaMemcpyBatchAsync(dsts, srcs, sizes, count, &attr, &first, 1, stream);
  }
#else
  (void)num_rows;
#endif
  for (std::size_t i = 0; i < count; ++i) {
    auto status =
        cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], direction, stream);
    if (status != cudaSuccess) {
      return status;
    }
  }
  return cudaSuccess;
}
} // namespace cudf_spark

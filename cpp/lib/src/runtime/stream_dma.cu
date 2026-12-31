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
    // On CUDA 13.0, concurrent large lists of exclusively small H2D
    // transfers can fail at stream synchronization. Bound those submissions
    // and leave at least two segments for the last batch.
    constexpr std::size_t limit = 8;
    if (direction == cudaMemcpyHostToDevice && count > limit &&
        *std::max_element(sizes, sizes + count) <= 16384) {
      while (count > limit) {
        auto const n = count == limit + 1 ? limit - 1 : limit;
        auto status = cudaMemcpyBatchAsync(dsts, srcs, sizes, n, &attr, &first,
                                           1, stream);
        if (status != cudaSuccess) {
          return status;
        }
        count -= n;
        srcs += n;
        dsts += n;
        sizes += n;
      }
    }
    return cudaMemcpyBatchAsync(dsts, srcs, sizes, count, &attr, &first, 1,
                                stream);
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

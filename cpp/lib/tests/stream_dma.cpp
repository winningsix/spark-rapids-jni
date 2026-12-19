/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <cudf_spark/runtime/stream_dma.hpp>
#include <stdexcept>

namespace {
void require(bool ok) {
  if (!ok) {
    throw std::runtime_error("stream DMA check failed");
  }
}
void check(cudaError_t status) {
  if (status != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(status));
  }
}
} // namespace

int main() {
  using namespace cudf_spark;
  StreamPriorityPool pool;
  int least, greatest;
  check(cudaDeviceGetStreamPriorityRange(&least, &greatest));
  for (auto stream : {pool.normal(), pool.high()}) {
    int priority;
    unsigned flags;
    check(cudaStreamGetPriority(stream, &priority));
    check(cudaStreamGetFlags(stream, &flags));
    require(priority == (stream == pool.normal() ? 0 : greatest));
    require(flags == cudaStreamNonBlocking);
  }
  auto stream = pool.high();
  check(batch_memcpy_async(nullptr, nullptr, nullptr, 0, cudaMemcpyHostToDevice,
                           0, stream));
  unsigned char *host, *device;
  check(cudaMallocHost(reinterpret_cast<void **>(&host), 512));
  check(cudaMalloc(reinterpret_cast<void **>(&device), 256));
  void *dsts[]{device, device + 101};
  void const *srcs[]{host, host + 101};
  void *outputs[]{host + 256, host + 357};
  std::size_t sizes[]{101, 155};
  constexpr bool supported = CUDART_VERSION >= 13000;
  for (int rows : {16384, 16385, 65536, 1048575, 1048576}) {
    require(uses_batch_memcpy(cudaMemcpyHostToDevice, 2, rows) == supported);
    require(uses_batch_memcpy(cudaMemcpyDeviceToHost, 2, rows) ==
            (supported && (rows == 16384 || rows == 1048576)));
    require(!uses_batch_memcpy(cudaMemcpyHostToDevice, 1, rows));
    for (int i = 0; i < 256; ++i) {
      host[i] = static_cast<unsigned char>(i + rows);
    }
    std::fill_n(host + 256, 256, 0);
    check(batch_memcpy_async(dsts, srcs, sizes, 2, cudaMemcpyHostToDevice, rows,
                             stream));
    check(batch_memcpy_async(outputs, dsts, sizes, 2, cudaMemcpyDeviceToHost,
                             rows, stream));
    check(cudaStreamSynchronize(stream));
    require(std::equal(host, host + 256, host + 256));
  }
  // Exercise both a full group and a remainder of one in the small-copy path.
  void *pieces[90];
  void const *sources[90];
  std::size_t lengths[90];
  for (int i = 0; i < 90; ++i) {
    pieces[i] = device + 2 * i;
    sources[i] = host + 2 * i;
    lengths[i] = 2;
  }
  for (int n : {9, 90}) {
    check(cudaMemsetAsync(device, 0, 256, stream));
    check(batch_memcpy_async(pieces, sources, lengths, n,
                             cudaMemcpyHostToDevice, 16384, stream));
    check(cudaMemcpyAsync(host + 256, device, 2 * n, cudaMemcpyDeviceToHost,
                          stream));
    check(cudaStreamSynchronize(stream));
    require(std::equal(host, host + 2 * n, host + 256));
  }
  check(cudaFree(device));
  check(cudaFreeHost(host));
}

/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cudf_spark/dense_key_join.hpp>

#include "nvtx_ranges.hpp"

#include <cuda/std/bit>

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>

namespace cudf_spark {

namespace {

__global__ void bounds_kernel(dense_key_join join, dense_key_domain* domains)
{
  auto const key      = join.keys[blockIdx.y];
  uint64_t const uidx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool const live     = uidx < static_cast<uint64_t>(key.rows);
  auto const idx      = live ? static_cast<int>(uidx) : 0;
  int const value     = live ? key.domain[idx] : 0;
  int lo              = live ? value : INT_MAX;
  int hi              = live ? value : INT_MIN;
#if __CUDA_ARCH__ >= 800
  lo = __reduce_min_sync(0xffff'ffffU, lo);
  hi = __reduce_max_sync(0xffff'ffffU, hi);
#else
  for (int step = 16; step != 0; step /= 2) {
    lo = min(lo, __shfl_down_sync(0xffff'ffffU, lo, step));
    hi = max(hi, __shfl_down_sync(0xffff'ffffU, hi, step));
  }
#endif
  auto const gap =
    __any_sync(0xffff'ffffU, live && static_cast<int64_t>(key.domain[0]) + idx != value);
  auto& out = domains[blockIdx.y];
  if ((threadIdx.x % 32U) == 0U && live) {
    atomicMin(&out.minimum, lo);
    atomicMax(&out.maximum, hi);
    if (gap != 0) { atomicExch(&out.sparse, 1); }
  }
}

__global__ void initialize_domains_kernel(dense_key_domain* domains)
{
  domains[threadIdx.x] = {INT_MAX, INT_MIN, 0};
}

__global__ void build_lookup_kernel(dense_key_join::key key, int* duplicate)
{
  uint64_t const uidx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (uidx >= static_cast<uint64_t>(key.rows)) { return; }
  auto const idx     = static_cast<int>(uidx);
  int64_t const slot = static_cast<int64_t>(key.domain[idx]) - key.minimum;
  if (slot < 0 || slot >= key.extent) {
    atomicExch(duplicate, 1);
    return;
  }
  if (atomicCAS(key.lookup + slot, -1, idx) != -1) { atomicExch(duplicate, 1); }
}

__device__ int lookup_key_row(dense_key_join::key key, uint64_t row_idx)
{
  if (key.valid != nullptr &&
      (key.valid[row_idx >> 5ULL] & (1U << static_cast<uint32_t>(row_idx & 31ULL))) == 0U) {
    return -1;
  }
  int64_t const pos = static_cast<int64_t>(key.values[row_idx]) - key.minimum;
  if (pos < 0 || pos >= key.extent) { return -1; }
  int const mapped = key.lookup != nullptr ? key.lookup[pos] : static_cast<int>(pos);
  return (mapped >= 0 && mapped < key.rows) ? mapped : -1;
}

__global__ void map_rows_kernel(dense_key_join::key key,
                                int rows,
                                int* output,
                                uint32_t* misses)
{
  uint64_t const idx  = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  bool const in_range = idx < static_cast<uint64_t>(rows);
  int const row       = in_range ? lookup_key_row(key, idx) : -1;
  if (in_range) { output[idx] = row; }
  uint32_t const mask = __ballot_sync(0xffff'ffffU, in_range && row < 0);
  if (mask != 0U && (threadIdx.x % 32U) == 0U) {
    atomicAdd(misses, static_cast<uint32_t>(cuda::std::popcount(mask)));
  }
}

__global__ void probe_kernel(dense_key_join join, int rows, int const* duplicate, int* count)
{
  if (*duplicate != 0) { return; }
  uint64_t const idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int offsets[dense_key_join::max_keys]{};
  bool keep = idx < static_cast<uint64_t>(rows);
  for (int j = 0; j < join.key_count && keep; ++j) {
    offsets[j] = lookup_key_row(join.keys[j], idx);
    keep       = offsets[j] >= 0;
  }
  uint32_t const mask = __ballot_sync(0xffff'ffffU, keep);
  if (!keep) { return; }
  int const lane   = static_cast<int>(threadIdx.x & 31U);
  int const leader = __ffs(static_cast<int>(mask)) - 1;
  int const base   = (lane == leader) ? atomicAdd(count, cuda::std::popcount(mask)) : 0;
  int const out_row =
    __shfl_sync(mask, base, leader) + cuda::std::popcount(mask & ((1U << lane) - 1U));
  if (out_row < 0 || out_row >= rows) { return; }
  for (int j = 0; j < join.column_count; ++j) {
    int const dim_idx = join.dim[j];
    join.dst[j][out_row] =
      join.src[j][dim_idx < 0 ? static_cast<int>(idx) : offsets[dim_idx]];
  }
}

bool valid_extent(dense_key_join::key const& key) noexcept
{
  return key.rows > 0 && key.extent > 0 &&
         (key.lookup != nullptr ? key.extent <= dense_key_domain::max_span + 1
                                : key.extent == key.rows);
}

cudaError_t populate_lookup(dense_key_join::key const& key, int* invalid, cudaStream_t raw_stream)
{
  cudaError_t const status =
    cudaMemsetAsync(key.lookup, 0xff, static_cast<std::size_t>(key.extent) * sizeof(int), raw_stream);
  if (status != cudaSuccess) { return status; }
  build_lookup_kernel<<<(static_cast<unsigned>(key.rows) + 255U) / 256U, 256, 0, raw_stream>>>(
    key, invalid);
  return cudaGetLastError();
}

}  // namespace

cudaError_t inspect_domains(dense_key_join const& join,
                            dense_key_domain* domains,
                            cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  if (domains == nullptr || join.key_count <= 0 || join.key_count > dense_key_join::max_keys) {
    return cudaErrorInvalidValue;
  }
  int largest = 0;
  for (int j = 0; j < join.key_count; ++j) {
    if (join.keys[j].domain == nullptr || join.keys[j].rows <= 0) { return cudaErrorInvalidValue; }
    largest = std::max(largest, join.keys[j].rows);
  }
  cudaStream_t const raw_stream = stream.get();
  initialize_domains_kernel<<<1, static_cast<unsigned>(join.key_count), 0, raw_stream>>>(domains);
  if (cudaError_t const status = cudaGetLastError(); status != cudaSuccess) { return status; }
  bounds_kernel<<<dim3((static_cast<unsigned>(largest) + 255U) / 256U,
                       static_cast<unsigned>(join.key_count)),
                  256,
                  0,
                  raw_stream>>>(join, domains);
  return cudaGetLastError();
}

cudaError_t build_dense_index(dense_key_join::key key, int* invalid, cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  if (invalid == nullptr || key.domain == nullptr || key.lookup == nullptr || !valid_extent(key)) {
    return cudaErrorInvalidValue;
  }
  cudaStream_t const raw_stream = stream.get();
  cudaError_t const status      = cudaMemsetAsync(invalid, 0, sizeof(int), raw_stream);
  return status == cudaSuccess ? populate_lookup(key, invalid, raw_stream) : status;
}

cudaError_t lookup_dense_index(dense_key_join::key key,
                               int fact_rows,
                               int* output,
                               uint32_t* misses,
                               cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  if (misses == nullptr || fact_rows < 0 || !valid_extent(key) ||
      (fact_rows > 0 && (key.values == nullptr || output == nullptr))) {
    return cudaErrorInvalidValue;
  }
  cudaStream_t const raw_stream = stream.get();
  cudaError_t const status      = cudaMemsetAsync(misses, 0, sizeof(uint32_t), raw_stream);
  if (status != cudaSuccess || fact_rows == 0) { return status; }
  map_rows_kernel<<<(static_cast<unsigned>(fact_rows) + 255U) / 256U, 256, 0, raw_stream>>>(
    key, fact_rows, output, misses);
  return cudaGetLastError();
}

cudaError_t probe_domains(dense_key_join const& join,
                          int fact_rows,
                          int* result,
                          cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  if (result == nullptr || fact_rows < 0 || join.key_count <= 0 ||
      join.key_count > dense_key_join::max_keys || join.column_count <= 0 ||
      join.column_count > dense_key_join::max_columns) {
    return cudaErrorInvalidValue;
  }
  for (int j = 0; j < join.column_count; ++j) {
    if (join.dim[j] < -1 || join.dim[j] >= join.key_count || join.src[j] == nullptr ||
        join.dst[j] == nullptr) {
      return cudaErrorInvalidValue;
    }
  }
  cudaStream_t const raw_stream = stream.get();
  cudaError_t status            = cudaMemsetAsync(result, 0, 2 * sizeof(int), raw_stream);
  if (status != cudaSuccess || fact_rows == 0) { return status; }
  for (int j = 0; j < join.key_count; ++j) {
    auto const& key = join.keys[j];
    if (key.values == nullptr || key.domain == nullptr || !valid_extent(key)) {
      return cudaErrorInvalidValue;
    }
    if (key.lookup == nullptr) { continue; }
    status = populate_lookup(key, result, raw_stream);
    if (status != cudaSuccess) { return status; }
  }
  probe_kernel<<<(static_cast<unsigned>(fact_rows) + 255U) / 256U, 256, 0, raw_stream>>>(
    join, fact_rows, result, result + 1);
  return cudaGetLastError();
}

}  // namespace cudf_spark

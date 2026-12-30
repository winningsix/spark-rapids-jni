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

#include <cudf_spark/streaming_pre_agg.hpp>

#include "nvtx_ranges.hpp"

#include <cuda/std/bit>

#include <climits>
#include <cstdint>

namespace cudf_spark {

namespace {

__device__ bool is_valid_row(uint32_t const* mask, int row_idx)
{
  return mask == nullptr || (mask[row_idx / 32] & (1U << (row_idx % 32))) != 0U;
}

__device__ long long load_int_elem(uint8_t const* data, bool wide, int row_idx)
{
  return wide ? reinterpret_cast<long long const*>(data)[row_idx]
              : static_cast<long long>(reinterpret_cast<int const*>(data)[row_idx]);
}

__device__ bool keys_equal(partial_key key, int lhs_row, int rhs_row)
{
  bool const lhs_valid = is_valid_row(key.valid, lhs_row);
  bool const rhs_valid = is_valid_row(key.valid, rhs_row);
  if (!lhs_valid || !rhs_valid) { return lhs_valid == rhs_valid; }
  if (key.offsets == nullptr) {
    return load_int_elem(key.data, key.wide, lhs_row) == load_int_elem(key.data, key.wide, rhs_row);
  }
  int const left   = key.offsets[lhs_row];
  int const right  = key.offsets[rhs_row];
  int const length = key.offsets[lhs_row + 1] - left;
  if (length != key.offsets[rhs_row + 1] - right) { return false; }
  for (int k = 0; k < length; ++k) {
    if (key.data[left + k] != key.data[right + k]) { return false; }
  }
  return true;
}

__device__ long long initial_partial_value(partial_op op)
{
  switch (op) {
    case partial_op::maximum: return LLONG_MIN;
    case partial_op::minimum: return LLONG_MAX;
    case partial_op::sum:
    case partial_op::count:
    default: return 0LL;
  }
}

__global__ void initialize_slots_kernel(partial_batch batch, int* owners, partial_state* states)
{
  int const slot = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  owners[slot]   = -1;
  for (int j = 0; j < batch.value_count; ++j) {
    states[j * partial_batch::slots + slot] = {initial_partial_value(batch.values[j].op), 0};
  }
}

__global__ void aggregate_kernel(partial_batch batch,
                                 int rows,
                                 int* owners,
                                 partial_state* states,
                                 int* indices,
                                 int* counters)
{
  int const row_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  bool collision    = false;
  bool emit         = false;
  if (row_idx < rows) {
    auto const& key = batch.keys[batch.hash_key];
    uint64_t const hash =
      is_valid_row(key.valid, row_idx) ? static_cast<uint64_t>(load_int_elem(key.data, key.wide, row_idx))
                                       : 0ULL;
    int const slot  = static_cast<int>(hash % static_cast<uint64_t>(partial_batch::slots));
    int const prior = atomicCAS(owners + slot, -1, row_idx);
    if (prior != -1) {
      for (int j = 0; j < batch.key_count; ++j) {
        if (!keys_equal(batch.keys[j], row_idx, prior)) {
          collision = true;
          break;
        }
      }
    }
    emit = (prior == -1) || collision;
    for (int j = 0; j < batch.value_count; ++j) {
      auto const col     = batch.values[j];
      bool const present = is_valid_row(col.valid, row_idx);
      if (collision) {
        if (col.op == partial_op::count) {
          reinterpret_cast<long long*>(col.data)[row_idx] = present ? 1LL : 0LL;
        }
        continue;
      }
      if (!present) { continue; }
      auto& state      = states[j * partial_batch::slots + slot];
      long long const val =
        col.op == partial_op::count ? 1LL : load_int_elem(col.data, col.wide, row_idx);
      switch (col.op) {
        case partial_op::minimum: atomicMin(&state.value, val); break;
        case partial_op::maximum: atomicMax(&state.value, val); break;
        case partial_op::sum:
        case partial_op::count:
        default:
          atomicAdd(reinterpret_cast<unsigned long long*>(&state.value),
                    static_cast<unsigned long long>(val));
          break;
      }
      if (col.valid != nullptr) { atomicExch(&state.present, 1); }
    }
  }
  uint32_t const misses = __ballot_sync(0xffff'ffffU, collision);
  uint32_t const mask   = __ballot_sync(0xffff'ffffU, emit);
  if (!emit) { return; }
  int const lane  = static_cast<int>(threadIdx.x % 32U);
  int const first = __ffs(static_cast<int>(mask)) - 1;
  int base        = 0;
  if (lane == first) {
    base = atomicAdd(counters, cuda::std::popcount(mask));
    if (misses != 0U) { atomicAdd(counters + 1, cuda::std::popcount(misses)); }
  }
  indices[__shfl_sync(mask, base, first) + cuda::std::popcount(mask & ((1U << lane) - 1U))] =
    row_idx;
}

__global__ void finish_slots_kernel(partial_batch batch,
                                    int rows,
                                    int const* owners,
                                    partial_state const* states)
{
  int const slot    = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  int const rep_row = owners[slot];
  unsigned const mask_words = (static_cast<unsigned>(rows) + 31U) / 32U;
  for (int j = 0; j < batch.value_count; ++j) {
    auto const col = batch.values[j];
    if (col.valid != nullptr && col.op == partial_op::count) {
      for (unsigned word = static_cast<unsigned>(slot); word < mask_words;
           word += static_cast<unsigned>(partial_batch::slots)) {
        col.valid[word] = 0xffff'ffffU;
      }
    }
    if (rep_row < 0) { continue; }
    auto const state = states[j * partial_batch::slots + slot];
    if (col.valid != nullptr && col.op != partial_op::count) {
      if (state.present == 0) { continue; }
      atomicOr(col.valid + rep_row / 32, 1U << (rep_row % 32));
    }
    if (col.wide) {
      reinterpret_cast<long long*>(col.data)[rep_row] = state.value;
    } else {
      reinterpret_cast<int*>(col.data)[rep_row] = static_cast<int>(state.value);
    }
  }
}

}  // namespace

cudaError_t streaming_pre_aggregate(partial_batch const& batch,
                                    int rows,
                                    int* representatives,
                                    partial_state* states,
                                    int* indices,
                                    int* counters,
                                    cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  if (rows < 0 || counters == nullptr || batch.key_count <= 0 ||
      batch.key_count > partial_batch::capacity || batch.value_count <= 0 ||
      batch.value_count > partial_batch::capacity || batch.hash_key < 0 ||
      batch.hash_key >= batch.key_count || batch.keys[batch.hash_key].offsets != nullptr) {
    return cudaErrorInvalidValue;
  }
  if (rows > 0 && (representatives == nullptr || states == nullptr || indices == nullptr)) {
    return cudaErrorInvalidValue;
  }
  for (int j = 0; j < batch.key_count; ++j) {
    if (rows > 0 && batch.keys[j].data == nullptr && batch.keys[j].offsets == nullptr) {
      return cudaErrorInvalidValue;
    }
  }
  for (int j = 0; j < batch.value_count; ++j) {
    auto const col = batch.values[j];
    if ((rows > 0 && col.data == nullptr) || col.op < partial_op::minimum ||
        col.op > partial_op::count ||
        (!col.wide && (col.op == partial_op::count || col.op == partial_op::sum))) {
      return cudaErrorInvalidValue;
    }
  }

  cudaStream_t const raw_stream = stream.get();
  cudaError_t const status      = cudaMemsetAsync(counters, 0, 2 * sizeof(int), raw_stream);
  if (status != cudaSuccess || rows == 0) { return status; }

  initialize_slots_kernel<<<partial_batch::slots / 256, 256, 0, raw_stream>>>(
    batch, representatives, states);
  if (cudaError_t const error = cudaGetLastError(); error != cudaSuccess) { return error; }

  aggregate_kernel<<<(static_cast<unsigned>(rows) + 255U) / 256U, 256, 0, raw_stream>>>(
    batch, rows, representatives, states, indices, counters);
  if (cudaError_t const error = cudaGetLastError(); error != cudaSuccess) { return error; }

  finish_slots_kernel<<<partial_batch::slots / 256, 256, 0, raw_stream>>>(
    batch, rows, representatives, states);
  return cudaGetLastError();
}

}  // namespace cudf_spark

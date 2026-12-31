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

#include <cudf_spark/ops/partial_rank.hpp>

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/iterator>
#include <cuda/std/functional>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/equal.h>
#include <thrust/fill.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/transform_scan.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cudf_spark {

namespace {

struct Int64Bounds {
  int64_t low;
  int64_t high;
};

struct PartialRankKeys {
  void const* key_a;
  void const* key_b;
  void const* score_ptr;
  cudf::size_type offset_a;
  cudf::size_type offset_b;
  cudf::size_type offset_score;
  bool wide_a;
  bool wide_b;
  bool wide_score;
  bool ascending;
  bool reject_ties;
  uint32_t origin;

  __device__ int64_t get_a(int32_t row) const noexcept
  {
    auto const idx = row + offset_a;
    return wide_a ? static_cast<int64_t const*>(key_a)[idx]
                  : static_cast<int64_t>(static_cast<int32_t const*>(key_a)[idx]);
  }

  __device__ int64_t get_b(int32_t row) const noexcept
  {
    auto const idx = row + offset_b;
    return wide_b ? static_cast<int64_t const*>(key_b)[idx]
                  : static_cast<int64_t>(static_cast<int32_t const*>(key_b)[idx]);
  }

  __device__ int64_t get_score(int32_t row) const noexcept
  {
    auto const idx = row + offset_score;
    return wide_score ? static_cast<int64_t const*>(score_ptr)[idx]
                      : static_cast<int64_t>(static_cast<int32_t const*>(score_ptr)[idx]);
  }

  __device__ uint32_t hash(int32_t row) const noexcept
  {
    uint64_t h = static_cast<uint64_t>(get_a(row)) * 0x9E37'79B9'7F4A'7C15ULL +
                 static_cast<uint64_t>(get_b(row));
    h = (h ^ (h >> 30U)) * 0xBF58'476D'1CE4'E5B9ULL;
    h = (h ^ (h >> 27U)) * 0x94D0'49BB'1331'11EBULL;
    return static_cast<uint32_t>(h ^ (h >> 31U));
  }

  __device__ bool is_better(int32_t candidate, int32_t prior) const noexcept
  {
    int64_t const cand_score  = get_score(candidate);
    int64_t const prior_score = get_score(prior);
    if (cand_score == prior_score) { return candidate < prior; }
    return ascending ? (cand_score < prior_score) : (cand_score > prior_score);
  }
};

template <bool DirectIndex>
JNI_KERNEL void choose_partial_winners_kernel(PartialRankKeys keys,
                                              int32_t num_rows,
                                              uint32_t slot_mask,
                                              int32_t* slots,
                                              int32_t* failed_flag)
{
  int32_t const start_tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  int32_t const stride    = static_cast<int32_t>(gridDim.x * blockDim.x);

  for (int32_t row = start_tid; row < num_rows; row += stride) {
    uint32_t const base_slot =
      DirectIndex ? (static_cast<uint32_t>(keys.get_a(row)) - keys.origin) : keys.hash(row);
    constexpr uint32_t kMaxProbes = DirectIndex ? 1U : 64U;
    bool placed                   = false;

    for (uint32_t probe = 0; probe < kMaxProbes; ++probe) {
      int32_t* slot_ptr   = slots + ((base_slot + probe) & slot_mask);
      int32_t prior_index = atomicCAS(slot_ptr, -1, row);
      if (prior_index < 0) {
        placed = true;
        break;
      }
      if (keys.get_a(row) != keys.get_a(prior_index) ||
          keys.get_b(row) != keys.get_b(prior_index)) {
        continue;
      }
      placed = true;
      for (;;) {
        if (keys.reject_ties && keys.get_score(row) == keys.get_score(prior_index)) {
          atomicExch(failed_flag, 1);
          break;
        }
        if (!keys.is_better(row, prior_index)) { break; }
        int32_t const observed = atomicCAS(slot_ptr, prior_index, row);
        if (observed == prior_index) { break; }
        prior_index = observed;
      }
      break;
    }

    if (!placed) { atomicExch(failed_flag, 1); }
  }
}

struct DenseOrderKey {
  void const* values;
  cudf::bitmask_type const* mask;
  cudf::size_type offset;
  bool wide;
  bool ascending;
  bool null_before;

  __device__ int64_t value_at(int32_t row) const noexcept
  {
    auto const idx = row + offset;
    return wide ? static_cast<int64_t const*>(values)[idx]
                : static_cast<int64_t>(static_cast<int32_t const*>(values)[idx]);
  }

  __device__ bool is_valid(int32_t row) const noexcept
  {
    if (mask == nullptr) { return true; }
    auto const bit_idx = static_cast<uint32_t>(row + offset);
    return ((mask[bit_idx >> 5U] >> (bit_idx & 31U)) & 1U) != 0U;
  }
};

struct DenseOrdering {
  static constexpr int32_t kMaxKeys = 8;
  DenseOrderKey keys[kMaxKeys];
  int32_t count;

  __device__ bool is_better(int32_t candidate, int32_t current_best) const noexcept
  {
    for (int32_t k = 1; k < count; ++k) {
      auto const& key       = keys[k];
      bool const cand_valid = key.is_valid(candidate);
      bool const best_valid = key.is_valid(current_best);
      if (cand_valid != best_valid) { return cand_valid ? !key.null_before : key.null_before; }
      if (!cand_valid) { continue; }
      int64_t const lhs = key.value_at(candidate);
      int64_t const rhs = key.value_at(current_best);
      if (lhs != rhs) { return (lhs < rhs) == key.ascending; }
    }
    return candidate < current_best;
  }
};

JNI_KERNEL void select_dense_first_kernel(DenseOrdering ordering,
                                          int32_t num_rows,
                                          int64_t low_key,
                                          int64_t high_key,
                                          int32_t* slots)
{
  int32_t const start_tid = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  int32_t const stride    = static_cast<int32_t>(gridDim.x * blockDim.x);

  for (int32_t row = start_tid; row < num_rows; row += stride) {
    int64_t const key_val = ordering.keys[0].value_at(row);
    if (key_val < low_key || key_val > high_key) { continue; }
    int32_t* slot_ptr =
      slots + static_cast<std::ptrdiff_t>(static_cast<uint64_t>(key_val) - static_cast<uint64_t>(low_key));
    int32_t old_row = atomicCAS(slot_ptr, -1, row);
    while (old_row >= 0 && ordering.is_better(row, old_row)) {
      int32_t const observed = atomicCAS(slot_ptr, old_row, row);
      if (observed == old_row) { break; }
      old_row = observed;
    }
  }
}

struct SourceRangeTable {
  int32_t ends[32]{};
  int32_t skipped[32]{};

  __device__ int32_t find_source(int32_t row) const noexcept
  {
    int32_t src = 0;
    while (row >= ends[src]) {
      ++src;
    }
    return src;
  }
};

template <int32_t Lanes, typename Word>
__device__ void copy_striped_words(Word const* src,
                                   Word* dst,
                                   uint32_t word_count,
                                   uint32_t lane) noexcept
{
  if (word_count > static_cast<uint32_t>(4 * Lanes)) {
    for (uint32_t j = lane; j < word_count; j += static_cast<uint32_t>(Lanes)) {
      dst[j] = src[j];
    }
    return;
  }
  Word staged[4]{};
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    uint32_t const j = lane + static_cast<uint32_t>(k * Lanes);
    if (j < word_count) { staged[k] = src[j]; }
  }
#pragma unroll
  for (int32_t k = 0; k < 4; ++k) {
    uint32_t const j = lane + static_cast<uint32_t>(k * Lanes);
    if (j < word_count) { dst[j] = staged[k]; }
  }
}

constexpr int32_t kVarStringLanes = 8;

JNI_KERNEL void gather_variable_strings_kernel(int32_t const* winners,
                                               int32_t num_winners,
                                               int32_t const* in_offsets,
                                               char const* in_chars,
                                               int32_t const* out_offsets,
                                               char* out_chars)
{
  int32_t const row =
    static_cast<int32_t>(blockIdx.x * (blockDim.x / kVarStringLanes) + threadIdx.x / kVarStringLanes);
  if (row >= num_winners) { return; }
  int32_t const in_start  = in_offsets[winners[row]];
  int32_t const out_start = out_offsets[row];
  auto const length       = static_cast<uint32_t>(out_offsets[row + 1] - out_start);
  copy_striped_words<kVarStringLanes>(
    in_chars + in_start, out_chars + out_start, length, threadIdx.x % kVarStringLanes);
}

template <typename Word, int32_t Lanes>
JNI_KERNEL void gather_uniform_strings_kernel(int32_t const* winners,
                                              int32_t num_winners,
                                              int32_t byte_width,
                                              int32_t const* in_offsets,
                                              Word const* in_words,
                                              int32_t* out_offsets,
                                              Word* out_words,
                                              int32_t* failed_flag)
{
  int32_t const idx  = static_cast<int32_t>(blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes);
  if (idx >= num_winners) { return; }
  int32_t const lane = static_cast<int32_t>(threadIdx.x % Lanes);
  if (lane == 0) {
    out_offsets[idx] = idx * byte_width;
    if (idx == 0) { out_offsets[num_winners] = num_winners * byte_width; }
  }
  int32_t const src_row = winners[idx];
  if (in_offsets[src_row] != src_row * byte_width ||
      in_offsets[src_row + 1] != (src_row + 1) * byte_width) {
    if (lane == 0) { atomicExch(failed_flag, 1); }
    return;
  }
  int32_t const words = byte_width / static_cast<int32_t>(sizeof(Word));
  for (int32_t j = lane; j < words; j += Lanes) {
    out_words[static_cast<int64_t>(idx) * words + j] =
      in_words[static_cast<int64_t>(src_row) * words + j];
  }
}

JNI_KERNEL void build_singleton_list_offsets_kernel(int32_t const* winners,
                                                    int32_t num_winners,
                                                    int32_t const* in_offsets,
                                                    int32_t* out_offsets,
                                                    int32_t* failed_flag)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  bool invalid      = false;
  if (idx < num_winners) {
    int32_t const row = winners[idx];
    invalid           = (in_offsets[row] != row || in_offsets[row + 1] != row + 1);
    out_offsets[idx]  = idx;
  }
  if (__syncthreads_or(invalid) && threadIdx.x == 0) { atomicExch(failed_flag, 1); }
  if (idx == 0) { out_offsets[num_winners] = num_winners; }
}

bool is_singleton_list_candidate(cudf::column_view col) noexcept
{
  if (col.type().id() != cudf::type_id::LIST || col.has_nulls() || col.offset() != 0) {
    return false;
  }
  if (col.child(0).type().id() != cudf::type_id::INT32) { return false; }
  auto const child = col.child(1);
  if (child.size() != col.size() || child.offset() != 0 || child.has_nulls()) { return false; }
  if (child.type().id() != cudf::type_id::STRUCT) { return !cudf::is_nested(child.type()); }
  if (child.num_children() == 0) { return false; }
  for (cudf::size_type i = 0; i < child.num_children(); ++i) {
    auto const field = child.child(i);
    if (field.size() != col.size() || field.offset() != 0 || cudf::is_nested(field.type())) {
      return false;
    }
  }
  return true;
}

bool is_supported_int_key(cudf::column_view col) noexcept
{
  auto const id = col.type().id();
  return !col.has_nulls() && (id == cudf::type_id::INT32 || id == cudf::type_id::INT64);
}

std::unique_ptr<cudf::table> gather_flat_columns(cudf::table_view input,
                                                 cudf::column_view indices,
                                                 cuda::stream_ref stream,
                                                 cuda::mr::device_resource_ref mr)
{
  auto const scratch_mr = cudf::get_current_device_resource_ref();
  int32_t const n       = indices.size();
  if (n == 0 || indices.offset() != 0) {
    return cudf::gather(input, indices, cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
  }

  std::vector<int32_t> widths(static_cast<std::size_t>(input.num_columns()), 0);
  bool any_string_fastpath = false;
  for (cudf::size_type i = 0; i < input.num_columns(); ++i) {
    auto const col = input.column(i);
    if (col.type().id() != cudf::type_id::STRING || col.offset() != 0 || col.has_nulls() ||
        col.size() == 0 || col.child(0).type().id() != cudf::type_id::INT32) {
      continue;
    }
    int64_t const total_bytes = cudf::strings_column_view{col}.chars_size(stream);
    if (total_bytes > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) { continue; }
    int32_t const avg_width = static_cast<int32_t>(total_bytes / col.size());
    if (avg_width < 8 || avg_width > 1'024) { continue; }
    if (total_bytes % col.size() != 0) {
      if (total_bytes > static_cast<int64_t>(col.size()) * 64LL) { continue; }
      widths[static_cast<std::size_t>(i)] = -1;
    } else {
      widths[static_cast<std::size_t>(i)] = avg_width;
    }
    any_string_fastpath = true;
  }

  if (!any_string_fastpath) {
    return cudf::gather(input, indices, cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
  }

  rmm::device_uvector<int32_t> device_status(widths.size(), stream, scratch_mr);
  JNI_CUDA_TRY(
    cudaMemsetAsync(device_status.data(), 0, device_status.size() * sizeof(int32_t), stream.get()));

  std::vector<std::unique_ptr<cudf::column>> output_cols(widths.size());
  std::vector<std::unique_ptr<cudf::column>> var_offsets(widths.size());

  for (cudf::size_type i = 0; i < input.num_columns(); ++i) {
    auto const idx       = static_cast<std::size_t>(i);
    int32_t const width  = widths[idx];
    if (width == 0) { continue; }
    auto const col     = input.column(i);
    auto offsets_col   = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);

    if (width < 0) {
      int32_t const* src_off = col.child(0).data<int32_t>();
      int32_t* dst_off       = offsets_col->mutable_view().data<int32_t>();
      int32_t const* rows    = indices.data<int32_t>();
      JNI_CUDA_TRY(cudaMemsetAsync(dst_off, 0, sizeof(int32_t), stream.get()));
      thrust::transform_inclusive_scan(
        rmm::exec_policy_nosync(stream, scratch_mr),
        rows,
        rows + n,
        dst_off + 1,
        [src_off] __device__(int32_t row) -> int32_t { return src_off[row + 1] - src_off[row]; },
        cuda::std::plus<int32_t>{});
      JNI_CUDA_TRY(cudaMemcpyAsync(
        device_status.data() + idx, dst_off + n, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream.get()));
      var_offsets[idx] = std::move(offsets_col);
      continue;
    }

    auto chars_col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT8},
                                               n * width,
                                               cudf::mask_state::UNALLOCATED,
                                               stream,
                                               mr);
    char* chars_ptr = chars_col->mutable_view().data<char>();
    int32_t const grid = (n - 1) / (256 / 16) + 1;
    gather_uniform_strings_kernel<char, 16><<<grid, 256, 0, stream.get()>>>(
      indices.data<int32_t>(),
      n,
      width,
      col.child(0).data<int32_t>(),
      col.head<char>(),
      offsets_col->mutable_view().data<int32_t>(),
      chars_ptr,
      device_status.data() + idx);
    JNI_CHECK_CUDA(stream.get());
    auto chars_contents = chars_col->release();
    output_cols[idx]    = cudf::make_strings_column(
      n,
      std::move(offsets_col),
      std::move(*chars_contents.data).as_bytes<char>(),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr));
  }

  std::vector<int32_t> host_status(widths.size(), 0);
  JNI_CUDA_TRY(cudaMemcpyAsync(host_status.data(),
                               device_status.data(),
                               host_status.size() * sizeof(int32_t),
                               cudaMemcpyDeviceToHost,
                               stream.get()));
  stream.sync();

  std::vector<cudf::size_type> fallback_indices{};
  for (cudf::size_type i = 0; i < input.num_columns(); ++i) {
    auto const idx = static_cast<std::size_t>(i);
    if (var_offsets[idx]) {
      auto const col          = input.column(i);
      int32_t const char_cnt  = host_status[idx];
      auto chars_col          = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT8}, char_cnt, cudf::mask_state::UNALLOCATED, stream, mr);
      if (char_cnt > 0) {
        int32_t const grid = (n - 1) / (256 / kVarStringLanes) + 1;
        gather_variable_strings_kernel<<<grid, 256, 0, stream.get()>>>(
          indices.data<int32_t>(),
          n,
          col.child(0).data<int32_t>(),
          col.head<char>(),
          var_offsets[idx]->view().data<int32_t>(),
          chars_col->mutable_view().data<char>());
        JNI_CHECK_CUDA(stream.get());
      }
      auto chars_contents = chars_col->release();
      output_cols[idx]    = cudf::make_strings_column(
        n,
        std::move(var_offsets[idx]),
        std::move(*chars_contents.data).as_bytes<char>(),
        0,
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr));
    } else if (host_status[idx] != 0) {
      output_cols[idx].reset();
    }
    if (!output_cols[idx]) { fallback_indices.push_back(i); }
  }

  if (!fallback_indices.empty()) {
    auto gathered = cudf::gather(
                      input.select(fallback_indices),
                      indices,
                      cudf::out_of_bounds_policy::DONT_CHECK,
                      stream,
                      mr)
                      ->release();
    for (std::size_t j = 0; j < fallback_indices.size(); ++j) {
      output_cols[static_cast<std::size_t>(fallback_indices[j])] = std::move(gathered[j]);
    }
  }
  return std::make_unique<cudf::table>(std::move(output_cols));
}

}  // namespace

bool has_unique_cyclic_key(cudf::column_view key_col, cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  cudf::size_type const num_rows = key_col.size();
  if (num_rows < 2 || !is_supported_int_key(key_col)) { return false; }

  auto const policy = rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref());
  cuda::counting_iterator<int32_t> const first{0};
  cuda::counting_iterator<int32_t> const last{num_rows};

  if (key_col.type().id() == cudf::type_id::INT64) {
    int64_t const* data = key_col.data<int64_t>() + key_col.offset();
    auto const drops    = thrust::count_if(
      policy, first, last, [data, num_rows] __device__(int32_t idx) -> bool {
        return data[idx] >= data[idx + 1 == num_rows ? 0 : idx + 1];
      });
    return drops == 1;
  }

  int32_t const* data = key_col.data<int32_t>() + key_col.offset();
  auto const drops    = thrust::count_if(
    policy, first, last, [data, num_rows] __device__(int32_t idx) -> bool {
      return data[idx] >= data[idx + 1 == num_rows ? 0 : idx + 1];
    });
  return drops == 1;
}

std::unique_ptr<cudf::table> select_partial_rank_winners(cudf::table_view input,
                                                         PartialRankConfig const& config,
                                                         cuda::stream_ref stream,
                                                         cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  cudf::size_type const num_rows = input.num_rows();
  if (config.partition_key_indices.empty() || config.partition_key_indices.size() > 2) {
    return nullptr;
  }
  if (num_rows == 0) { return cudf::empty_like(input); }
  if (num_rows == 1) { return std::make_unique<cudf::table>(input, stream, mr); }
  if (num_rows > (1 << 26)) { return nullptr; }

  cudf::size_type const first_idx = config.partition_key_indices[0];
  cudf::size_type const second_idx =
    config.partition_key_indices.size() == 2 ? config.partition_key_indices[1] : first_idx;
  cudf::size_type const order_idx = config.order_key_index;

  for (cudf::size_type const col_idx : {first_idx, second_idx, order_idx}) {
    if (col_idx < 0 || col_idx >= input.num_columns() ||
        !is_supported_int_key(input.column(col_idx))) {
      return nullptr;
    }
  }

  auto const col_a     = input.column(first_idx);
  auto const col_b     = input.column(second_idx);
  auto const col_score = input.column(order_idx);

  PartialRankKeys keys{
    col_a.head(),
    col_b.head(),
    col_score.head(),
    col_a.offset(),
    col_b.offset(),
    col_score.offset(),
    col_a.type().id() == cudf::type_id::INT64,
    col_b.type().id() == cudf::type_id::INT64,
    col_score.type().id() == cudf::type_id::INT64,
    config.ascending,
    config.reject_ties,
    0U,
  };

  auto const scratch_mr = cudf::get_current_device_resource_ref();
  auto const policy     = rmm::exec_policy_nosync(stream, scratch_mr);

  bool use_direct = (num_rows > (1 << 24)) && config.is_merge_phase;
  uint32_t capacity =
    std::bit_ceil(use_direct ? static_cast<uint32_t>(num_rows + 1) / 2U
                             : static_cast<uint32_t>(num_rows) * 2U);

  if (first_idx == second_idx && num_rows >= (1 << 14)) {
    cuda::counting_iterator<int32_t> const begin_it{0};
    auto const bounds = thrust::transform_reduce(
      policy,
      begin_it,
      begin_it + num_rows,
      [keys] __device__(int32_t row) -> Int64Bounds {
        int64_t const val = keys.get_a(row);
        return Int64Bounds{val, val};
      },
      Int64Bounds{std::numeric_limits<int64_t>::max(), std::numeric_limits<int64_t>::min()},
      [] __host__ __device__(Int64Bounds lhs, Int64Bounds rhs) -> Int64Bounds {
        return Int64Bounds{lhs.low < rhs.low ? lhs.low : rhs.low,
                           lhs.high > rhs.high ? lhs.high : rhs.high};
      });
    uint64_t const span =
      static_cast<uint64_t>(bounds.high) - static_cast<uint64_t>(bounds.low);
    if (span < static_cast<uint64_t>(num_rows) * 4ULL && span < (1ULL << 25)) {
      keys.origin = static_cast<uint32_t>(bounds.low);
      use_direct  = true;
      capacity    = std::bit_ceil(static_cast<uint32_t>(span + 1ULL));
    }
  }

  rmm::device_uvector<int32_t> slots(capacity, stream, scratch_mr);
  JNI_CUDA_TRY(cudaMemsetAsync(slots.data(), 0xFF, capacity * sizeof(int32_t), stream.get()));
  rmm::device_uvector<int32_t> failed_flag(1, stream, scratch_mr);
  JNI_CUDA_TRY(cudaMemsetAsync(failed_flag.data(), 0, sizeof(int32_t), stream.get()));

  int32_t const blocks = std::min<int32_t>((num_rows + 255) / 256, 2'048);
  if (use_direct) {
    choose_partial_winners_kernel<true><<<blocks, 256, 0, stream.get()>>>(
      keys, num_rows, capacity - 1U, slots.data(), failed_flag.data());
  } else {
    choose_partial_winners_kernel<false><<<blocks, 256, 0, stream.get()>>>(
      keys, num_rows, capacity - 1U, slots.data(), failed_flag.data());
  }
  JNI_CHECK_CUDA(stream.get());

  int32_t host_failed = 0;
  JNI_CUDA_TRY(cudaMemcpyAsync(
    &host_failed, failed_flag.data(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  if (host_failed != 0) { return nullptr; }

  rmm::device_uvector<int32_t> winners(
    std::min<std::size_t>(capacity, static_cast<std::size_t>(num_rows)), stream, scratch_mr);
  auto const end_it = thrust::copy_if(
    policy, slots.begin(), slots.end(), winners.begin(), [] __device__(int32_t row) -> bool {
      return row >= 0;
    });
  auto const winner_count = static_cast<cudf::size_type>(end_it - winners.begin());
  cudf::column_view const gather_map{
    cudf::data_type{cudf::type_id::INT32}, winner_count, winners.data(), nullptr, 0};

  auto gathered =
    cudf::gather(input, gather_map, cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);
  if (!config.sort_output_by_partition || (use_direct && first_idx == second_idx)) {
    return gathered;
  }

  auto const part_view = gathered->view().select(config.partition_key_indices);
  return cudf::sort_by_key(gathered->view(), part_view, {}, {}, stream, mr);
}

std::unique_ptr<cudf::column> dense_rank_first_indices(
  std::vector<cudf::column_view> const& keys,
  std::vector<cudf::order> const& orders,
  std::vector<cudf::null_order> const& nulls,
  int64_t low_key,
  int64_t high_key,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  if (keys.empty() || keys.size() > static_cast<std::size_t>(DenseOrdering::kMaxKeys) ||
      orders.size() < keys.size() || nulls.size() < keys.size()) {
    return nullptr;
  }
  cudf::size_type const num_rows = keys.front().size();
  if (num_rows == 0) { return cudf::make_empty_column(cudf::type_id::INT32); }

  uint64_t const span = static_cast<uint64_t>(high_key) - static_cast<uint64_t>(low_key);
  if (low_key > high_key || span >= static_cast<uint64_t>(num_rows) * 4ULL ||
      span >= (1ULL << 26) || keys.front().has_nulls()) {
    return nullptr;
  }

  DenseOrdering ordering{};
  ordering.count = static_cast<int32_t>(keys.size());
  for (int32_t k = 0; k < ordering.count; ++k) {
    auto const col = keys[static_cast<std::size_t>(k)];
    auto const tid = col.type().id();
    if (tid != cudf::type_id::INT32 && tid != cudf::type_id::INT64) { return nullptr; }
    bool const asc = orders[static_cast<std::size_t>(k)] == cudf::order::ASCENDING;
    bool const nb  = nulls[static_cast<std::size_t>(k)] == cudf::null_order::BEFORE;
    ordering.keys[k] = DenseOrderKey{
      col.head(), col.null_mask(), col.offset(), tid == cudf::type_id::INT64, asc, nb};
  }

  auto const slot_count = static_cast<std::size_t>(span + 1ULL);
  auto const scratch_mr = cudf::get_current_device_resource_ref();
  rmm::device_uvector<int32_t> slots(slot_count, stream, scratch_mr);
  JNI_CUDA_TRY(cudaMemsetAsync(slots.data(), 0xFF, slot_count * sizeof(int32_t), stream.get()));

  int32_t const blocks = std::min<int32_t>((num_rows + 255) / 256, 2'048);
  select_dense_first_kernel<<<blocks, 256, 0, stream.get()>>>(
    ordering, num_rows, low_key, high_key, slots.data());
  JNI_CHECK_CUDA(stream.get());

  auto out_col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                           static_cast<cudf::size_type>(slot_count),
                                           cudf::mask_state::UNALLOCATED,
                                           stream,
                                           mr);
  int32_t* out_ptr = out_col->mutable_view().data<int32_t>();
  auto const end_it = thrust::copy_if(rmm::exec_policy_nosync(stream, scratch_mr),
                                      slots.begin(),
                                      slots.end(),
                                      out_ptr,
                                      [] __device__(int32_t idx) -> bool { return idx >= 0; });
  auto const compact_len = static_cast<cudf::size_type>(end_it - out_ptr);
  if (compact_len == static_cast<cudf::size_type>(slot_count)) { return out_col; }
  auto sliced = cudf::slice(out_col->view(), {0, compact_len}, stream);
  return std::make_unique<cudf::column>(sliced.front(), stream, mr);
}

uint32_t compact_rank_sources(cudf::mutable_column_view indices,
                              std::vector<std::size_t> const& source_row_counts,
                              cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!source_row_counts.empty() && source_row_counts.size() <= 32 &&
                indices.type().id() == cudf::type_id::INT32,
              "compact_rank_sources requires 1..32 sources and INT32 indices",
              std::invalid_argument);

  SourceRangeTable ranges{};
  int32_t cumulative = 0;
  for (std::size_t i = 0; i < source_row_counts.size(); ++i) {
    JNI_EXPECTS(
      source_row_counts[i] <=
        static_cast<std::size_t>(std::numeric_limits<int32_t>::max() - cumulative),
      "Cumulative source row count exceeds INT32_MAX",
      std::overflow_error);
    cumulative += static_cast<int32_t>(source_row_counts[i]);
    ranges.ends[i] = cumulative;
  }

  if (indices.size() == 0) { return 0U; }
  auto const policy    = rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref());
  int32_t* begin_ptr   = indices.data<int32_t>() + indices.offset();
  int32_t* end_ptr     = begin_ptr + indices.size();
  uint32_t const mask  = thrust::transform_reduce(
    policy,
    begin_ptr,
    end_ptr,
    [ranges] __device__(int32_t row) -> uint32_t { return 1U << ranges.find_source(row); },
    0U,
    cuda::std::bit_or<uint32_t>{});

  int32_t skipped = 0;
  for (std::size_t i = 0; i < source_row_counts.size(); ++i) {
    ranges.skipped[i] = skipped;
    if ((mask & (1U << i)) == 0U) { skipped += static_cast<int32_t>(source_row_counts[i]); }
  }
  if (skipped > 0) {
    thrust::transform(policy,
                      begin_ptr,
                      end_ptr,
                      begin_ptr,
                      [ranges] __device__(int32_t row) -> int32_t {
                        return row - ranges.skipped[ranges.find_source(row)];
                      });
  }
  return mask;
}

std::unique_ptr<cudf::table> gather_rank_winners(cudf::table_view input,
                                                 cudf::column_view indices,
                                                 int64_t& singleton_lists_fastpath_count,
                                                 cuda::stream_ref stream,
                                                 cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  cudf::size_type const n = indices.size();
  if (n < 4'096 || indices.offset() != 0 || n > input.num_rows()) {
    return gather_flat_columns(input, indices, stream, mr);
  }

  std::vector<cudf::size_type> list_cols{};
  std::vector<cudf::column_view> flat_views{};
  for (cudf::size_type i = 0; i < input.num_columns(); ++i) {
    if (is_singleton_list_candidate(input.column(i))) {
      list_cols.push_back(i);
    } else {
      flat_views.push_back(input.column(i));
    }
  }
  if (list_cols.empty()) { return gather_flat_columns(input, indices, stream, mr); }

  auto const scalar_count = static_cast<std::size_t>(flat_views.size());
  std::vector<std::unique_ptr<cudf::column>> list_offsets(
    static_cast<std::size_t>(input.num_columns()));
  rmm::device_uvector<int32_t> failed_flag(1, stream, cudf::get_current_device_resource_ref());
  JNI_CUDA_TRY(cudaMemsetAsync(failed_flag.data(), 0, sizeof(int32_t), stream.get()));

  for (cudf::size_type const col_idx : list_cols) {
    auto const col    = input.column(col_idx);
    auto offsets_col  = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT32}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);
    int32_t const grid = (n - 1) / 256 + 1;
    build_singleton_list_offsets_kernel<<<grid, 256, 0, stream.get()>>>(
      indices.data<int32_t>(),
      n,
      col.child(0).data<int32_t>(),
      offsets_col->mutable_view().data<int32_t>(),
      failed_flag.data());
    JNI_CHECK_CUDA(stream.get());
    list_offsets[static_cast<std::size_t>(col_idx)] = std::move(offsets_col);

    auto const child = col.child(1);
    if (child.type().id() == cudf::type_id::STRUCT) {
      flat_views.insert(flat_views.end(), child.child_begin(), child.child_end());
    } else {
      flat_views.push_back(child);
    }
  }

  int32_t host_list_failed = 0;
  JNI_CUDA_TRY(cudaMemcpyAsync(
    &host_list_failed, failed_flag.data(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  if (host_list_failed != 0) {
    list_offsets.clear();
    return gather_flat_columns(input, indices, stream, mr);
  }

  auto gathered_flat =
    gather_flat_columns(cudf::table_view{flat_views}, indices, stream, mr)->release();
  std::vector<std::unique_ptr<cudf::column>> final_cols{};
  final_cols.reserve(static_cast<std::size_t>(input.num_columns()));
  std::size_t scalar_pos = 0;
  std::size_t nested_pos = scalar_count;

  for (cudf::size_type i = 0; i < input.num_columns(); ++i) {
    auto& off_col = list_offsets[static_cast<std::size_t>(i)];
    if (!off_col) {
      final_cols.push_back(std::move(gathered_flat[scalar_pos++]));
      continue;
    }
    auto const child = input.column(i).child(1);
    std::unique_ptr<cudf::column> values_col{};
    if (child.type().id() == cudf::type_id::STRUCT) {
      std::vector<std::unique_ptr<cudf::column>> struct_fields{};
      struct_fields.reserve(static_cast<std::size_t>(child.num_children()));
      for (cudf::size_type f = 0; f < child.num_children(); ++f) {
        struct_fields.push_back(std::move(gathered_flat[nested_pos++]));
      }
      values_col = cudf::make_structs_column(
        n,
        std::move(struct_fields),
        0,
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
        stream,
        mr);
    } else {
      values_col = std::move(gathered_flat[nested_pos++]);
    }
    final_cols.push_back(cudf::make_lists_column(
      n,
      std::move(off_col),
      std::move(values_col),
      0,
      cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr)));
  }

  singleton_lists_fastpath_count += static_cast<int64_t>(list_cols.size());
  return std::make_unique<cudf::table>(std::move(final_cols));
}

}  // namespace cudf_spark

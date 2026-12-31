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

#pragma once

#include <cudf_spark/runtime/exec_context.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace cudf_spark {

/**
 * @brief Configuration for single-pass lock-free `ROW_NUMBER = 1` / `RANK = 1` winner selection.
 */
struct PartialRankConfig {
  std::vector<cudf::size_type> partition_key_indices{};
  cudf::size_type order_key_index{0};
  bool ascending{true};
  /// When `true` (final unambiguous `RANK = 1`), equal best scores on distinct rows abort to the
  /// full window path; when `false` (`ROW_NUMBER = 1` or map-side partial prune), ties break by
  /// earliest input row index.
  bool reject_ties{false};
  /// When `true`, restore ascending partition-key order on the selected winners.
  bool sort_output_by_partition{false};
  /// Hint that input comes from a merge of pre-pruned partial batches.
  bool is_merge_phase{false};
};

/**
 * @brief Check whether `key_col` (`INT64` or `INT32`, non-null) has at most one non-increasing
 * cyclic edge, proving strict uniqueness of `(key_col, ...)` within the batch without sorting.
 *
 * @param key_col Candidate partition key column view.
 * @param stream CUDA stream used for kernel execution.
 * @return `true` if `key_col` contains strictly unique values (up to one cyclic wrap-around).
 */
[[nodiscard]] bool has_unique_cyclic_key(cudf::column_view key_col,
                                         cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Select `rn = 1` winners per 1- or 2-column integer partition key in a single lock-free
 * `atomicCAS` pass (auto-selecting direct interval slots vs 64-probe open-addressing hash slots).
 *
 * Returns `nullptr` if input contains nulls on key/order columns, unsupported key types, hash probe
 * overflow, or an ambiguous tie when `config.reject_ties == true`, allowing callers to fall back
 * cleanly to a full sort-based window operator.
 *
 * @param input Input table view.
 * @param config Partition keys, order key, direction, and tie/ordering policy.
 * @param stream CUDA stream used for kernel launches and allocations.
 * @param mr Device memory resource used for the returned `cudf::table`.
 * @return Selected winner rows, or `nullptr` when fast-path preconditions decline.
 */
[[nodiscard]] std::unique_ptr<cudf::table> select_partial_rank_winners(
  cudf::table_view input,
  PartialRankConfig const& config,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Select winning source row indices for a bounded non-null integer first key in
 * `[low_key, high_key]` with up to 8 `INT32`/`INT64` tie-breaking order columns.
 *
 * Compacts unoccupied key slots in ascending first-key order; returns `nullptr` if `keys` is
 * outside `[low_key, high_key]` span bounds or contains unsupported types, signaling fallback to
 * `cudf::stable_sorted_order`.
 *
 * @param keys Partition key (`keys[0]`) followed by tie-breaking order keys (`keys[1..]`).
 * @param orders Sort direction for each column in `keys`.
 * @param nulls Null precedence for each column in `keys`.
 * @param low_key Inclusive minimum of `keys[0]`.
 * @param high_key Inclusive maximum of `keys[0]`.
 * @param stream CUDA stream used for kernel launches.
 * @param mr Device memory resource for the returned `INT32` index column.
 * @return Non-nullable `INT32` gather map of winning row indices, or `nullptr` on fallback.
 */
[[nodiscard]] std::unique_ptr<cudf::column> dense_rank_first_indices(
  std::vector<cudf::column_view> const& keys,
  std::vector<cudf::order> const& orders,
  std::vector<cudf::null_order> const& nulls,
  int64_t low_key,
  int64_t high_key,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Identify which concatenated input sources (`<= 32`) contain at least one winning index and
 * rewrite `indices` in-place to address the compacted concatenation of only active sources.
 *
 * @param indices Mutable `INT32` winning row indices into the full source concatenation.
 * @param source_row_counts Row count of each source batch (`1 .. 32` sources).
 * @param stream CUDA stream used for device reductions and transforms.
 * @return 32-bit bitmask where bit `i` is `1` iff source `i` contains at least one winner.
 * @throws std::overflow_error if cumulative `source_row_counts` exceeds `INT32_MAX`.
 */
[[nodiscard]] uint32_t compact_rank_sources(
  cudf::mutable_column_view indices,
  std::vector<std::size_t> const& source_row_counts,
  cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Gather winning payload rows selected by `indices`, accelerating fixed-stride and bounded
 * variable-width `STRING` columns as well as singleton `LIST` / `LIST<STRUCT>` columns.
 *
 * @param input Source payload table view.
 * @param indices Non-null `INT32` gather indices in `[0, input.num_rows())`.
 * @param singleton_lists_fastpath_count Incremented by the number of singleton `LIST` columns
 * gathered via the flat-child fast path.
 * @param stream CUDA stream used for kernel launches.
 * @param mr Device memory resource used for output table allocations.
 * @return Gathered `cudf::table` of winning rows.
 */
[[nodiscard]] std::unique_ptr<cudf::table> gather_rank_winners(
  cudf::table_view input,
  cudf::column_view indices,
  int64_t& singleton_lists_fastpath_count,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark

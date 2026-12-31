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

#include <cudf_spark/spill/cucascade_pool.hpp>

#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cudf_spark {

/**
 * @brief Supported equi-join semantics for out-of-core spill execution.
 */
enum class OutOfCoreJoinKind : uint8_t {
  INNER      = 0,
  LEFT_OUTER = 1,
  FULL_OUTER = 2,
  LEFT_SEMI  = 3,
  LEFT_ANTI  = 4,
};

/**
 * @brief Supported decomposable aggregate functions for out-of-core spill execution.
 */
enum class OutOfCoreAggKind : uint8_t {
  SUM         = 0,
  COUNT_VALID = 1,
  COUNT_ALL   = 2,
  MIN         = 3,
  MAX         = 4,
};

/**
 * @brief Specification of a single aggregate expression in `out_of_core_hash_aggregate` and
 * `out_of_core_rollup_cube`.
 */
struct OutOfCoreAggSpec {
  OutOfCoreAggKind kind{OutOfCoreAggKind::SUM};
  cudf::size_type input_col{0};
};

/**
 * @brief Grouping expansion mode for `out_of_core_rollup_cube`.
 */
enum class GroupingExpandMode : uint8_t {
  ROLLUP        = 0,  ///< `K + 1` prefix grouping sets `(k_0..k_{K-1}), ..., ()`
  CUBE          = 1,  ///< `2^K` power-set grouping combinations
  EXPLICIT_SETS = 2,  ///< Caller-supplied Spark `grouping_id` bitmasks
};

/**
 * @brief Distinct aggregate measure descriptor for 2-phase out-of-core multi-`DISTINCT`.
 */
struct DistinctMeasureSpec {
  OutOfCoreAggKind kind{OutOfCoreAggKind::COUNT_VALID};  ///< `COUNT_VALID` or `SUM`
  cudf::size_type input_col{0};
};

/**
 * @brief Supported cross-chunk ranking functions in `out_of_core_window_rank`.
 */
enum class OutOfCoreRankKind : uint8_t {
  ROW_NUMBER = 0,
  RANK       = 1,
  DENSE_RANK = 2,
};

/**
 * @brief Sort specification shared by `out_of_core_external_sort` and `out_of_core_window_rank`.
 */
struct OutOfCoreSortSpec {
  std::vector<cudf::size_type> key_indices{};
  std::vector<cudf::order> column_orders{};
  std::vector<cudf::null_order> null_precedence{};
  int64_t top_k_limit{-1};  ///< `< 0` means full sort; `>= 0` truncates early at `top_k_limit`
};

/**
 * @brief Window rank specification for stateful cross-chunk `RANK / DENSE_RANK / ROW_NUMBER`.
 */
struct OutOfCoreWindowRankSpec {
  std::vector<cudf::size_type> partition_key_indices{};
  std::vector<cudf::size_type> order_key_indices{};
  std::vector<cudf::order> column_orders{};
  std::vector<cudf::null_order> null_precedence{};
  std::vector<OutOfCoreRankKind> rank_ops{};
};

/**
 * @brief Execute an out-of-core Murmur3 hash-partitioned equi-join across `CuCascadeSpillPool`
 * (`VRAM -> Pinned Host -> Disk`), automatically engaging:
 *   - **Tile-Pair Streaming Nested Probe** when a skewed `INNER` / `LEFT_OUTER` bucket exceeds
 *     `chunk_budget_bytes`, and
 *   - **Streaming Hit-Elimination** when a skewed `LEFT_SEMI` / `LEFT_ANTI` bucket exceeds
 *     `chunk_budget_bytes` (monotonically shrinking left survivors with `0` duplicate emissions).
 *
 * Consumes ownership of all `left_batches` and `right_batches` from `scope`.
 *
 * @param scope Active RAII `SpillTaskScope`.
 * @param left_batches Left (probe) input batch handles.
 * @param right_batches Right (build) input batch handles.
 * @param left_key_indices Equi-join key column indices in the left schema.
 * @param right_key_indices Equi-join key column indices in the right schema.
 * @param join_kind Join semantics (`INNER`, `LEFT_OUTER`, `FULL_OUTER`, `LEFT_SEMI`, `LEFT_ANTI`).
 * @param compare_nulls SQL null equality (`UNEQUAL` for `=`, `EQUAL` for `<=>`).
 * @param chunk_budget_bytes Optional per-bucket byte ceiling (`0` uses `scope.target_chunk_bytes()`).
 * @param forced_num_partitions Optional override for Murmur3 bucket count (`0` auto-computes).
 * @return Vector of output `SpillBatchId` handles stored in `scope`.
 */
[[nodiscard]] std::vector<SpillBatchId> out_of_core_hash_join(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> left_batches,
  std::vector<SpillBatchId> right_batches,
  std::vector<cudf::size_type> const& left_key_indices,
  std::vector<cudf::size_type> const& right_key_indices,
  OutOfCoreJoinKind join_kind,
  cudf::null_equality compare_nulls = cudf::null_equality::UNEQUAL,
  std::size_t chunk_budget_bytes    = 0,
  int32_t forced_num_partitions     = 0);

/**
 * @brief Execute an out-of-core Murmur3 hash-partitioned `HashAggregate` (including `DISTINCT` when
 * `aggregates` is empty, and global ungrouped reductions when `group_key_indices` is empty).
 *
 * Consumes ownership of all `input_batches` from `scope`.
 *
 * @param scope Active RAII `SpillTaskScope`.
 * @param input_batches Input batch handles.
 * @param group_key_indices Grouping key column indices (empty for global reduction).
 * @param aggregates Decomposable aggregate specifications (empty for `SELECT DISTINCT`).
 * @param chunk_budget_bytes Optional per-bucket byte ceiling (`0` uses `scope.target_chunk_bytes()`).
 * @return Vector of output `SpillBatchId` handles (`[group_keys..., agg_outputs...]`).
 */
[[nodiscard]] std::vector<SpillBatchId> out_of_core_hash_aggregate(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> input_batches,
  std::vector<cudf::size_type> const& group_key_indices,
  std::vector<OutOfCoreAggSpec> const& aggregates,
  std::size_t chunk_budget_bytes = 0);

/**
 * @brief Execute Base-Key Pre-Aggregated `ROLLUP / CUBE` over spilled batches.
 *
 * Pre-aggregates raw input rows **once** at the finest base-key granularity
 * `(k_0, ..., k_{K-1})`, then derives all coarser `ROLLUP` (`K + 1`) or `CUBE` (`2^K`) grouping
 * sets from the compact base-key state without re-scanning raw fact batches, appending Spark's
 * `INT32` `grouping_id` column (`[k_0, ..., k_{K-1}, grouping_id, agg_0, ...]`).
 *
 * @param scope Active RAII `SpillTaskScope`.
 * @param input_batches Input batch handles (consumed).
 * @param base_key_indices Base grouping key column indices (`1 <= K <= 16`).
 * @param aggregates Associative aggregate specifications (`SUM`, `COUNT_VALID`, `COUNT_ALL`,
 * `MIN`, `MAX`).
 * @param mode `ROLLUP`, `CUBE`, or `EXPLICIT_SETS`.
 * @param explicit_grouping_ids Explicit Spark `grouping_id` masks when `mode == EXPLICIT_SETS`.
 * @param chunk_budget_bytes Optional byte ceiling (`0` uses `scope.target_chunk_bytes()`).
 * @return Vector of output `SpillBatchId` handles containing `[keys..., grouping_id, aggs...]`.
 */
[[nodiscard]] std::vector<SpillBatchId> out_of_core_rollup_cube(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> input_batches,
  std::vector<cudf::size_type> const& base_key_indices,
  std::vector<OutOfCoreAggSpec> const& aggregates,
  GroupingExpandMode mode                            = GroupingExpandMode::ROLLUP,
  std::vector<int32_t> const& explicit_grouping_ids  = {},
  std::size_t chunk_budget_bytes                     = 0);

/**
 * @brief Execute 2-Phase Out-of-Core Multi-`DISTINCT` aggregation (`COUNT(DISTINCT a)`,
 * `SUM(DISTINCT b)`, ..., optionally combined with regular non-distinct aggregates).
 *
 * Phase 1 deduplicates `(group_keys..., distinct_col_m)` out-of-core across Murmur3 spill buckets;
 * Phase 2 reduces per-group distinct values and aligns all measures onto `[group_keys...,
 * non_distinct_aggs..., distinct_aggs...]`.
 *
 * @param scope Active RAII `SpillTaskScope`.
 * @param input_batches Input batch handles (consumed).
 * @param group_key_indices Grouping key column indices (`>= 1`).
 * @param distinct_measures Distinct aggregate specifications (`>= 1`).
 * @param regular_aggregates Optional regular non-distinct aggregates evaluated in parallel.
 * @param chunk_budget_bytes Optional byte ceiling (`0` uses `scope.target_chunk_bytes()`).
 * @return Vector of output `SpillBatchId` handles.
 */
[[nodiscard]] std::vector<SpillBatchId> out_of_core_multi_distinct(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> input_batches,
  std::vector<cudf::size_type> const& group_key_indices,
  std::vector<DistinctMeasureSpec> const& distinct_measures,
  std::vector<OutOfCoreAggSpec> const& regular_aggregates = {},
  std::size_t chunk_budget_bytes                          = 0);

/**
 * @brief Execute Safe-Frontier (`cudf::upper_bound`) External Merge Sort with optional Top-K early
 * truncation and immediate tail spill disposal.
 *
 * @param scope Active RAII `SpillTaskScope`.
 * @param input_batches Input batch handles (consumed).
 * @param spec Sort keys, directions, null precedence, and optional `top_k_limit`.
 * @param chunk_budget_bytes Optional run-chunk byte ceiling (`0` uses `scope.target_chunk_bytes()`).
 * @return Ordered vector of sorted `SpillBatchId` chunks.
 */
[[nodiscard]] std::vector<SpillBatchId> out_of_core_external_sort(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> input_batches,
  OutOfCoreSortSpec const& spec,
  std::size_t chunk_budget_bytes = 0);

/**
 * @brief Execute Stateful Cross-Chunk `ROW_NUMBER / RANK / DENSE_RANK` over arbitrarily large
 * partitioned or unpartitioned spilled datasets.
 *
 * Sorts out-of-core by `(partition_keys..., order_keys...)` and carries the 1-row boundary peer
 * state + cumulative partition count across chunk cuts so peer groups straddling chunk boundaries
 * receive exact Spark `INT32` ranks.
 *
 * @param scope Active RAII `SpillTaskScope`.
 * @param input_batches Input batch handles (consumed).
 * @param spec Partition keys, order keys, sort directions, and requested rank operations.
 * @param chunk_budget_bytes Optional chunk byte ceiling (`0` uses `scope.target_chunk_bytes()`).
 * @return Ordered vector of `SpillBatchId` chunks (`[input_cols..., rank_cols...]`).
 */
[[nodiscard]] std::vector<SpillBatchId> out_of_core_window_rank(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> input_batches,
  OutOfCoreWindowRankSpec const& spec,
  std::size_t chunk_budget_bytes = 0);

/**
 * @brief Materialize and concatenate a sequence of `SpillBatchId` handles into one `cudf::table`.
 *
 * @param scope Active RAII `SpillTaskScope`.
 * @param batches Batch handles to consume and concatenate.
 * @return Concatenated `cudf::table` (or `nullptr` if `batches` is empty).
 */
[[nodiscard]] std::unique_ptr<cudf::table> concat_spilled_batches(
  SpillTaskScope& scope, std::vector<SpillBatchId> const& batches);

}  // namespace cudf_spark

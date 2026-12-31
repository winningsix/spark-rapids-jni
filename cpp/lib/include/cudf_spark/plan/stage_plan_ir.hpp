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

#include <cudf_spark/ops/nested_parquet_sink.hpp>
#include <cudf_spark/ops/partial_rank.hpp>
#include <cudf_spark/ops/push_concat_slab.hpp>
#include <cudf_spark/runtime/exec_context.hpp>
#include <cudf_spark/spill/cucascade_pool.hpp>
#include <cudf_spark/spill/out_of_core_ops.hpp>

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace cudf_spark {

/**
 * @brief Node kinds supported in the unified Stage Subgraph Plan DAG IR.
 */
enum class StagePlanNodeKind : uint8_t {
  TABLE_INPUT              = 0,
  PARQUET_SCAN             = 1,
  SUBSTRAIT_FILTER         = 2,
  SUBSTRAIT_PROJECT        = 3,
  HASH_JOIN                = 4,
  AGGREGATE                = 5,
  ROLLUP_EXPAND            = 6,
  WINDOW_RANK              = 7,
  PARTIAL_RANK_MERGE       = 8,
  DENSE_RANK               = 9,
  EXTERNAL_SORT            = 10,
  PUSH_CONCAT_SHUFFLE_SINK = 11,
  NESTED_PARQUET_SINK      = 12,
};

/**
 * @brief Physical join engine selected by `StagePlanExecutor` for a `HASH_JOIN` node.
 */
enum class JoinEngineChoice : uint8_t {
  NONE                   = 0,
  DENSE_KEY_LUT          = 1,
  CUCO_HASH              = 2,
  OUT_OF_CORE_CUCASCADE  = 3,
};

/**
 * @brief Physical aggregation engine selected by `StagePlanExecutor` for an `AGGREGATE` node.
 */
enum class AggEngineChoice : uint8_t {
  NONE                   = 0,
  STREAMING_PRE_AGG      = 1,
  IN_CORE_HASH           = 2,
  OUT_OF_CORE_CUCASCADE  = 3,
};

/**
 * @brief Lightweight scalar expression node used when `substrait_bytes` is empty.
 */
struct StageScalarExpr {
  enum class Kind : uint8_t {
    COL_REF      = 0,
    LITERAL_I64  = 1,
    LITERAL_F64  = 2,
    LITERAL_STR  = 3,
    ADD          = 4,
    SUB          = 5,
    MUL          = 6,
    EQ           = 7,
    NE           = 8,
    LT           = 9,
    LE           = 10,
    GT           = 11,
    GE           = 12,
    AND          = 13,
    OR           = 14,
    IS_NOT_NULL  = 15,
    CAST         = 16,
  };

  Kind kind{Kind::COL_REF};
  cudf::size_type col_index{0};
  int64_t i64_val{0};
  double f64_val{0.0};
  std::string str_val{};
  cudf::type_id target_type{cudf::type_id::INT64};
  std::vector<StageScalarExpr> children{};

  [[nodiscard]] static StageScalarExpr col(cudf::size_type idx)
  {
    StageScalarExpr e{};
    e.kind      = Kind::COL_REF;
    e.col_index = idx;
    return e;
  }

  [[nodiscard]] static StageScalarExpr lit_i64(int64_t v,
                                               cudf::type_id tid = cudf::type_id::INT64)
  {
    StageScalarExpr e{};
    e.kind        = Kind::LITERAL_I64;
    e.i64_val     = v;
    e.target_type = tid;
    return e;
  }

  [[nodiscard]] static StageScalarExpr lit_f64(double v)
  {
    StageScalarExpr e{};
    e.kind        = Kind::LITERAL_F64;
    e.f64_val     = v;
    e.target_type = cudf::type_id::FLOAT64;
    return e;
  }

  [[nodiscard]] static StageScalarExpr lit_str(std::string s)
  {
    StageScalarExpr e{};
    e.kind        = Kind::LITERAL_STR;
    e.str_val     = std::move(s);
    e.target_type = cudf::type_id::STRING;
    return e;
  }

  [[nodiscard]] static StageScalarExpr binary(Kind op, StageScalarExpr lhs, StageScalarExpr rhs)
  {
    StageScalarExpr e{};
    e.kind     = op;
    e.children = {std::move(lhs), std::move(rhs)};
    return e;
  }

  [[nodiscard]] static StageScalarExpr is_not_null(StageScalarExpr arg)
  {
    StageScalarExpr e{};
    e.kind     = Kind::IS_NOT_NULL;
    e.children = {std::move(arg)};
    return e;
  }

  [[nodiscard]] static StageScalarExpr cast_to(StageScalarExpr arg, cudf::type_id tid)
  {
    StageScalarExpr e{};
    e.kind        = Kind::CAST;
    e.target_type = tid;
    e.children    = {std::move(arg)};
    return e;
  }
};

struct StagePlanNode;
using StagePlanNodePtr = std::shared_ptr<StagePlanNode>;

/**
 * @brief Node in a unified Stage Subgraph Plan DAG executable identically from pure C++ (`0-JNI`)
 * and Java/Scala (`NativeStageExecutor`).
 */
struct StagePlanNode {
  StagePlanNodeKind kind{StagePlanNodeKind::TABLE_INPUT};
  std::vector<StagePlanNodePtr> inputs{};

  // TABLE_INPUT
  int32_t input_slot{0};

  // PARQUET_SCAN
  std::vector<std::string> parquet_paths{};
  std::vector<std::string> scan_columns{};

  // SUBSTRAIT_FILTER / SUBSTRAIT_PROJECT
  std::vector<uint8_t> substrait_bytes{};
  StageScalarExpr filter_expr{};
  std::vector<StageScalarExpr> project_exprs{};

  // HASH_JOIN
  OutOfCoreJoinKind join_kind{OutOfCoreJoinKind::INNER};
  std::vector<cudf::size_type> left_keys{};
  std::vector<cudf::size_type> right_keys{};
  bool null_safe_equal{false};
  bool allow_dense_lut{true};
  bool force_out_of_core{false};

  // AGGREGATE / ROLLUP_EXPAND
  std::vector<cudf::size_type> group_keys{};
  std::vector<OutOfCoreAggSpec> aggregates{};
  std::vector<DistinctMeasureSpec> distinct_measures{};
  GroupingExpandMode expand_mode{GroupingExpandMode::ROLLUP};
  std::vector<int32_t> explicit_grouping_ids{};
  bool enable_streaming_pre_agg{true};

  // WINDOW_RANK / PARTIAL_RANK_MERGE / DENSE_RANK / EXTERNAL_SORT
  std::vector<cudf::size_type> order_keys{};
  std::vector<cudf::order> column_orders{};
  std::vector<cudf::null_order> null_precedence{};
  std::vector<OutOfCoreRankKind> rank_ops{};
  int64_t top_k_limit{-1};
  int64_t dense_low_key{0};
  int64_t dense_high_key{-1};
  bool reject_ties{false};
  bool sort_winners{true};

  // PUSH_CONCAT_SHUFFLE_SINK
  int32_t shuffle_partitions{4};
  std::size_t target_slab_bytes{kDefaultPushConcatSlabBytes};

  // NESTED_PARQUET_SINK
  std::string sink_path{};
  NestedSinkOptions sink_options{};
};

/**
 * @brief Per-execution telemetry recorded by `StagePlanExecutor`.
 */
struct StageExecutionMetrics {
  uint64_t rows_in{0};
  uint64_t rows_out{0};
  uint64_t elapsed_us{0};
  JoinEngineChoice last_join_engine{JoinEngineChoice::NONE};
  AggEngineChoice last_agg_engine{AggEngineChoice::NONE};
  uint32_t dense_lut_hits{0};
  uint32_t cuco_join_hits{0};
  uint32_t out_of_core_join_hits{0};
  uint32_t streaming_pre_agg_hits{0};
  uint32_t out_of_core_agg_hits{0};
  uint32_t partial_rank_fastpath_hits{0};
  uint32_t dense_rank_fastpath_hits{0};
};

/**
 * @brief Output bundle returned by `StagePlanExecutor::execute`.
 */
struct StageExecutionResult {
  std::unique_ptr<cudf::table> output_table{};
  /// Populated when the root node is `PUSH_CONCAT_SHUFFLE_SINK` (indexed by partition ID).
  std::vector<std::vector<PushConcatSlab>> shuffle_partition_slabs{};
  /// Populated when the root node is `NESTED_PARQUET_SINK` with an empty `sink_path`.
  std::vector<uint8_t> sink_bytes{};
  NestedSinkStats nested_sink_stats{};
  StageExecutionMetrics metrics{};
};

/**
 * @brief Serialize a `StagePlanNode` DAG into a compact binary wire representation (`"CSPL"` v1).
 */
[[nodiscard]] std::vector<uint8_t> serialize_stage_plan_binary(StagePlanNode const& root);

/**
 * @brief Deserialize a `"CSPL"` v1 binary wire buffer back into a `StagePlanNode` DAG.
 */
[[nodiscard]] StagePlanNodePtr deserialize_stage_plan_binary(std::span<uint8_t const> bytes);

/**
 * @brief Serialize a `StagePlanNode` DAG into a self-contained JSON string.
 */
[[nodiscard]] std::string serialize_stage_plan_json(StagePlanNode const& root);

/**
 * @brief Parse a JSON stage plan string back into a `StagePlanNode` DAG.
 */
[[nodiscard]] StagePlanNodePtr parse_stage_plan_json(std::string_view json);

/**
 * @brief Unified Stage Subgraph Executor shared identically by `0-JNI` native daemons and
 * `NativeStageExecutor` JNI callers.
 */
class StagePlanExecutor {
 public:
  /**
   * @brief Execute a `StagePlanNode` DAG over `inputs`, optionally backed by `spill_pool` for
   * 3-tier out-of-core execution.
   *
   * @param root Root node of the Stage Subgraph Plan DAG.
   * @param inputs Positional input `cudf::table_view`s referenced by `TABLE_INPUT` nodes.
   * @param ctx Execution stream, allocator, and telemetry context.
   * @param spill_pool Optional `CuCascadeSpillPool` enabling 3-tier out-of-core execution.
   * @param in_core_budget_bytes Byte threshold above which operators spill to `spill_pool`
   * (`0` uses `spill_pool->gpu_high_bytes()` when `spill_pool != nullptr`, else unlimited).
   * @return `StageExecutionResult` containing the output table or sink artifacts plus metrics.
   */
  [[nodiscard]] static StageExecutionResult execute(
    StagePlanNode const& root,
    std::span<cudf::table_view const> inputs,
    ExecContext& ctx,
    CuCascadeSpillPool* spill_pool   = nullptr,
    std::size_t in_core_budget_bytes = 0);

  /**
   * @brief Execute a binary-encoded `"CSPL"` Stage Subgraph Plan.
   */
  [[nodiscard]] static StageExecutionResult execute_binary(
    std::span<uint8_t const> plan_bytes,
    std::span<cudf::table_view const> inputs,
    ExecContext& ctx,
    CuCascadeSpillPool* spill_pool   = nullptr,
    std::size_t in_core_budget_bytes = 0);

  /**
   * @brief Execute a JSON-encoded Stage Subgraph Plan.
   */
  [[nodiscard]] static StageExecutionResult execute_json(
    std::string_view plan_json,
    std::span<cudf::table_view const> inputs,
    ExecContext& ctx,
    CuCascadeSpillPool* spill_pool   = nullptr,
    std::size_t in_core_budget_bytes = 0);
};

}  // namespace cudf_spark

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

#include <cudf_spark/spill/out_of_core_ops.hpp>

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/groupby.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/reduction.hpp>
#include <cudf/replace.hpp>
#include <cudf/rolling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/search.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cudf_spark {

namespace {

constexpr uint32_t kMurmur3PartitionSeed = 9'137U;

std::size_t sum_batch_bytes(SpillTaskScope const& scope,
                            std::vector<SpillBatchId> const& batches) noexcept
{
  std::size_t total = 0;
  for (SpillBatchId const id : batches) {
    total += scope.batch_bytes(id);
  }
  return total;
}

std::size_t resolve_budget(SpillTaskScope const& scope, std::size_t chunk_budget_bytes) noexcept
{
  return chunk_budget_bytes > 0 ? chunk_budget_bytes : scope.target_chunk_bytes();
}

void append_chunked(SpillTaskScope& scope,
                    std::vector<SpillBatchId>& dst,
                    std::unique_ptr<cudf::table> table,
                    std::size_t budget)
{
  if (!table) { return; }
  auto ids = scope.put_chunked(std::move(table), budget);
  dst.insert(dst.end(), ids.begin(), ids.end());
}

int32_t read_device_int32(cudf::column_view col, cudf::size_type index, cuda::stream_ref stream)
{
  int32_t value = 0;
  JNI_CUDA_TRY(cudaMemcpyAsync(
    &value, col.data<int32_t>() + col.offset() + index, sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return value;
}

struct PreparedJoinKeys {
  std::vector<std::unique_ptr<cudf::column>> owned_casts{};
  std::vector<cudf::column_view> views{};

  [[nodiscard]] cudf::table_view table() const { return cudf::table_view{views}; }
};

PreparedJoinKeys build_normalized_keys(cudf::table_view source,
                                       std::vector<cudf::size_type> const& key_indices,
                                       bool widen_int32_to_int64,
                                       ExecContext& ctx)
{
  PreparedJoinKeys out{};
  out.views.reserve(key_indices.size());
  for (cudf::size_type const idx : key_indices) {
    JNI_EXPECTS(
      idx >= 0 && idx < source.num_columns(), "Key column index out of bounds", std::invalid_argument);
    auto col = source.column(idx);
    if (widen_int32_to_int64 && col.type().id() == cudf::type_id::INT32) {
      out.owned_casts.push_back(
        cudf::cast(col, cudf::data_type{cudf::type_id::INT64}, ctx.stream, ctx.mr));
      out.views.push_back(out.owned_casts.back()->view());
    } else {
      out.views.push_back(col);
    }
  }
  return out;
}

std::vector<std::vector<SpillBatchId>> hash_partition_batches(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> const& input_batches,
  std::vector<cudf::size_type> const& key_indices,
  int32_t num_partitions,
  std::size_t budget)
{
  auto& ctx = scope.context();
  std::vector<std::vector<SpillBatchId>> buckets(static_cast<std::size_t>(num_partitions));
  std::unique_ptr<cudf::table> empty_schema{};

  for (SpillBatchId const id : input_batches) {
    scope.trim_to_fit(std::min(scope.gpu_budget() / 2ULL, scope.batch_bytes(id) * 3ULL));
    auto tbl = scope.take(id);
    if (!empty_schema) { empty_schema = cudf::empty_like(tbl->view()); }
    if (tbl->num_rows() == 0) { continue; }

    auto keys = build_normalized_keys(tbl->view(), key_indices, true, ctx);
    auto [partitioned, offsets] = cudf::hash_partition(tbl->view(),
                                                       keys.table(),
                                                       num_partitions,
                                                       cudf::hash_id::HASH_MURMUR3,
                                                       kMurmur3PartitionSeed,
                                                       ctx.stream,
                                                       ctx.mr);
    keys.owned_casts.clear();
    tbl.reset();
    offsets.push_back(partitioned->num_rows());

    for (int32_t b = 0; b < num_partitions; ++b) {
      auto const start = offsets[static_cast<std::size_t>(b)];
      auto const end   = offsets[static_cast<std::size_t>(b + 1)];
      if (start == end) { continue; }
      auto part_slice = cudf::slice(partitioned->view(), {start, end}, ctx.stream);
      auto owned      = std::make_unique<cudf::table>(part_slice.front(), ctx.stream, ctx.mr);
      append_chunked(
        scope, buckets[static_cast<std::size_t>(b)], std::move(owned), budget);
    }
  }

  if (empty_schema) {
    for (auto& bucket : buckets) {
      if (bucket.empty()) { bucket.push_back(scope.put(cudf::empty_like(empty_schema->view()))); }
    }
  }
  return buckets;
}

std::unique_ptr<cudf::table> materialize_pair_join(
  cudf::table_view left,
  cudf::table_view right,
  cuda::device_buffer<cudf::size_type> const& left_idx,
  cuda::device_buffer<cudf::size_type> const& right_idx,
  cudf::out_of_bounds_policy left_policy,
  cudf::out_of_bounds_policy right_policy,
  ExecContext& ctx)
{
  JNI_EXPECTS(
    left_idx.size() <= static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()),
    "Single-table join output exceeds 32-bit cuDF row limit",
    std::overflow_error);
  auto const count = static_cast<cudf::size_type>(left_idx.size());
  cudf::column_view const left_map{
    cudf::data_type{cudf::type_id::INT32}, count, left_idx.data(), nullptr, 0};
  cudf::column_view const right_map{
    cudf::data_type{cudf::type_id::INT32}, count, right_idx.data(), nullptr, 0};

  auto left_out  = cudf::gather(left, left_map, left_policy, ctx.stream, ctx.mr)->release();
  auto right_out = cudf::gather(right, right_map, right_policy, ctx.stream, ctx.mr)->release();
  left_out.insert(left_out.end(),
                  std::make_move_iterator(right_out.begin()),
                  std::make_move_iterator(right_out.end()));
  return std::make_unique<cudf::table>(std::move(left_out));
}

std::size_t estimate_row_width_bytes(cudf::table_view tv) noexcept
{
  std::size_t width = 0ULL;
  for (cudf::size_type c = 0; c < tv.num_columns(); ++c) {
    auto const col = tv.column(c);
    if (cudf::is_fixed_width(col.type())) {
      width += cudf::size_of(col.type());
    } else {
      width += 32ULL;
    }
  }
  return std::max<std::size_t>(8ULL, width);
}

void append_pair_join_tiled(SpillTaskScope& scope,
                            std::vector<SpillBatchId>& dst,
                            cudf::table_view left,
                            cudf::table_view right,
                            cuda::device_buffer<cudf::size_type> const& left_idx,
                            cuda::device_buffer<cudf::size_type> const& right_idx,
                            cudf::out_of_bounds_policy left_policy,
                            cudf::out_of_bounds_policy right_policy,
                            std::size_t budget)
{
  auto& ctx               = scope.context();
  std::size_t const total = left_idx.size();
  if (total == 0ULL) {
    auto l_empty = cudf::empty_like(left)->release();
    auto r_empty = cudf::empty_like(right)->release();
    l_empty.insert(
      l_empty.end(), std::make_move_iterator(r_empty.begin()), std::make_move_iterator(r_empty.end()));
    dst.push_back(scope.put(std::make_unique<cudf::table>(std::move(l_empty))));
    return;
  }

  std::size_t const row_width = estimate_row_width_bytes(left) + estimate_row_width_bytes(right);
  std::size_t const tile_cap =
    std::clamp<std::size_t>(budget / row_width, 1'024ULL, 4'194'304ULL);

  for (std::size_t offset = 0ULL; offset < total; offset += tile_cap) {
    scope.trim_to_fit(std::min<std::size_t>(scope.gpu_budget() / 2ULL, budget));
    auto const tile_cnt =
      static_cast<cudf::size_type>(std::min<std::size_t>(tile_cap, total - offset));
    cudf::column_view const left_map{
      cudf::data_type{cudf::type_id::INT32}, tile_cnt, left_idx.data() + offset, nullptr, 0};
    cudf::column_view const right_map{
      cudf::data_type{cudf::type_id::INT32}, tile_cnt, right_idx.data() + offset, nullptr, 0};

    auto left_out  = cudf::gather(left, left_map, left_policy, ctx.stream, ctx.mr)->release();
    auto right_out = cudf::gather(right, right_map, right_policy, ctx.stream, ctx.mr)->release();
    left_out.insert(left_out.end(),
                    std::make_move_iterator(right_out.begin()),
                    std::make_move_iterator(right_out.end()));
    append_chunked(scope, dst, std::make_unique<cudf::table>(std::move(left_out)), budget);
  }
}

std::unique_ptr<cudf::table> execute_in_core_join(
  cudf::table_view left,
  cudf::table_view right,
  std::vector<cudf::size_type> const& left_key_indices,
  std::vector<cudf::size_type> const& right_key_indices,
  OutOfCoreJoinKind join_kind,
  cudf::null_equality compare_nulls,
  ExecContext& ctx);

void execute_in_core_join_into_scope(SpillTaskScope& scope,
                                     std::vector<SpillBatchId>& dst,
                                     cudf::table_view left,
                                     cudf::table_view right,
                                     std::vector<cudf::size_type> const& left_key_indices,
                                     std::vector<cudf::size_type> const& right_key_indices,
                                     OutOfCoreJoinKind join_kind,
                                     cudf::null_equality compare_nulls,
                                     std::size_t budget)
{
  auto& ctx        = scope.context();
  bool const widen = std::invoke([left, right, &left_key_indices, &right_key_indices] {
    for (std::size_t i = 0; i < left_key_indices.size(); ++i) {
      if (left.column(left_key_indices[i]).type().id() !=
          right.column(right_key_indices[i]).type().id()) {
        return true;
      }
    }
    return false;
  });
  auto lkeys = build_normalized_keys(left, left_key_indices, widen, ctx);
  auto rkeys = build_normalized_keys(right, right_key_indices, widen, ctx);

  switch (join_kind) {
    case OutOfCoreJoinKind::INNER: {
      auto [l_idx, r_idx] =
        cudf::inner_join(lkeys.table(), rkeys.table(), compare_nulls, ctx.stream, ctx.mr);
      append_pair_join_tiled(scope,
                             dst,
                             left,
                             right,
                             *l_idx,
                             *r_idx,
                             cudf::out_of_bounds_policy::DONT_CHECK,
                             cudf::out_of_bounds_policy::DONT_CHECK,
                             budget);
      return;
    }
    case OutOfCoreJoinKind::LEFT_OUTER: {
      auto [l_idx, r_idx] =
        cudf::left_join(lkeys.table(), rkeys.table(), compare_nulls, ctx.stream, ctx.mr);
      append_pair_join_tiled(scope,
                             dst,
                             left,
                             right,
                             *l_idx,
                             *r_idx,
                             cudf::out_of_bounds_policy::DONT_CHECK,
                             cudf::out_of_bounds_policy::NULLIFY,
                             budget);
      return;
    }
    case OutOfCoreJoinKind::FULL_OUTER: {
      auto [l_idx, r_idx] =
        cudf::full_join(lkeys.table(), rkeys.table(), compare_nulls, ctx.stream, ctx.mr);
      append_pair_join_tiled(scope,
                             dst,
                             left,
                             right,
                             *l_idx,
                             *r_idx,
                             cudf::out_of_bounds_policy::NULLIFY,
                             cudf::out_of_bounds_policy::NULLIFY,
                             budget);
      return;
    }
    default:
      append_chunked(
        scope,
        dst,
        execute_in_core_join(
          left, right, left_key_indices, right_key_indices, join_kind, compare_nulls, ctx),
        budget);
      return;
  }
}

std::unique_ptr<cudf::table> execute_in_core_join(
  cudf::table_view left,
  cudf::table_view right,
  std::vector<cudf::size_type> const& left_key_indices,
  std::vector<cudf::size_type> const& right_key_indices,
  OutOfCoreJoinKind join_kind,
  cudf::null_equality compare_nulls,
  ExecContext& ctx)
{
  bool const widen = std::invoke([left, right, &left_key_indices, &right_key_indices] {
    for (std::size_t i = 0; i < left_key_indices.size(); ++i) {
      if (left.column(left_key_indices[i]).type().id() !=
          right.column(right_key_indices[i]).type().id()) {
        return true;
      }
    }
    return false;
  });
  auto lkeys = build_normalized_keys(left, left_key_indices, widen, ctx);
  auto rkeys = build_normalized_keys(right, right_key_indices, widen, ctx);

  switch (join_kind) {
    case OutOfCoreJoinKind::INNER: {
      auto [l_idx, r_idx] =
        cudf::inner_join(lkeys.table(), rkeys.table(), compare_nulls, ctx.stream, ctx.mr);
      return materialize_pair_join(left,
                                   right,
                                   *l_idx,
                                   *r_idx,
                                   cudf::out_of_bounds_policy::DONT_CHECK,
                                   cudf::out_of_bounds_policy::DONT_CHECK,
                                   ctx);
    }
    case OutOfCoreJoinKind::LEFT_OUTER: {
      auto [l_idx, r_idx] =
        cudf::left_join(lkeys.table(), rkeys.table(), compare_nulls, ctx.stream, ctx.mr);
      return materialize_pair_join(left,
                                   right,
                                   *l_idx,
                                   *r_idx,
                                   cudf::out_of_bounds_policy::DONT_CHECK,
                                   cudf::out_of_bounds_policy::NULLIFY,
                                   ctx);
    }
    case OutOfCoreJoinKind::FULL_OUTER: {
      auto [l_idx, r_idx] =
        cudf::full_join(lkeys.table(), rkeys.table(), compare_nulls, ctx.stream, ctx.mr);
      return materialize_pair_join(left,
                                   right,
                                   *l_idx,
                                   *r_idx,
                                   cudf::out_of_bounds_policy::NULLIFY,
                                   cudf::out_of_bounds_policy::NULLIFY,
                                   ctx);
    }
    case OutOfCoreJoinKind::LEFT_SEMI: {
      cudf::filtered_join filter{rkeys.table(), compare_nulls, ctx.stream, ctx.mr};
      auto idx = filter.semi_join(lkeys.table(), ctx.stream, ctx.mr);
      cudf::column_view const map{cudf::data_type{cudf::type_id::INT32},
                                  static_cast<cudf::size_type>(idx->size()),
                                  idx->data(),
                                  nullptr,
                                  0};
      return cudf::gather(left, map, cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, ctx.mr);
    }
    case OutOfCoreJoinKind::LEFT_ANTI: {
      cudf::filtered_join filter{rkeys.table(), compare_nulls, ctx.stream, ctx.mr};
      auto idx = filter.anti_join(lkeys.table(), ctx.stream, ctx.mr);
      cudf::column_view const map{cudf::data_type{cudf::type_id::INT32},
                                  static_cast<cudf::size_type>(idx->size()),
                                  idx->data(),
                                  nullptr,
                                  0};
      return cudf::gather(left, map, cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, ctx.mr);
    }
    default: JNI_FAIL("Unsupported OutOfCoreJoinKind");
  }
}

std::unique_ptr<cudf::column> make_all_null_column_like(cudf::column_view proto,
                                                        cudf::size_type rows,
                                                        ExecContext& ctx)
{
  auto empty = cudf::empty_like(proto);
  if (rows == 0) { return empty; }
  if (cudf::is_fixed_width(proto.type())) {
    auto col =
      cudf::make_fixed_width_column(proto.type(), rows, cudf::mask_state::ALL_NULL, ctx.stream, ctx.mr);
    std::size_t const bytes = static_cast<std::size_t>(rows) * cudf::size_of(proto.type());
    JNI_CUDA_TRY(cudaMemsetAsync(col->mutable_view().head(), 0, bytes, ctx.stream.get()));
    return col;
  }
  auto scalar = cudf::make_default_constructed_scalar(proto.type(), ctx.stream, ctx.mr);
  scalar->set_valid_async(false, ctx.stream);
  return cudf::make_column_from_scalar(*scalar, rows, ctx.stream, ctx.mr);
}

std::unique_ptr<cudf::table> execute_local_aggregate(
  cudf::table_view input,
  std::vector<cudf::size_type> const& group_keys,
  std::vector<OutOfCoreAggSpec> const& aggs,
  bool is_merge_phase,
  ExecContext& ctx)
{
  if (aggs.empty()) {
    std::vector<cudf::size_type> distinct_keys(group_keys.size());
    std::iota(distinct_keys.begin(), distinct_keys.end(), 0);
    return cudf::distinct(input.select(group_keys),
                          distinct_keys,
                          cudf::duplicate_keep_option::KEEP_ANY,
                          cudf::null_equality::EQUAL,
                          cudf::nan_equality::ALL_EQUAL,
                          ctx.stream,
                          ctx.mr);
  }

  if (group_keys.empty()) {
    std::vector<std::unique_ptr<cudf::column>> cols{};
    cols.reserve(aggs.size());
    for (std::size_t i = 0; i < aggs.size(); ++i) {
      auto const& spec = aggs[i];
      auto const col   = input.column(is_merge_phase ? static_cast<cudf::size_type>(i)
                                                     : spec.input_col);
      if (!is_merge_phase &&
          (spec.kind == OutOfCoreAggKind::COUNT_ALL || spec.kind == OutOfCoreAggKind::COUNT_VALID)) {
        int64_t const cnt = spec.kind == OutOfCoreAggKind::COUNT_ALL
                              ? static_cast<int64_t>(col.size())
                              : static_cast<int64_t>(col.size() - col.null_count());
        cudf::numeric_scalar<int64_t> sc{cnt, true, ctx.stream, ctx.mr};
        cols.push_back(cudf::make_column_from_scalar(sc, 1, ctx.stream, ctx.mr));
        continue;
      }

      if (col.size() == 0 || col.null_count() == col.size()) {
        if (is_merge_phase &&
            (spec.kind == OutOfCoreAggKind::COUNT_ALL ||
             spec.kind == OutOfCoreAggKind::COUNT_VALID)) {
          cudf::numeric_scalar<int64_t> zero{0, true, ctx.stream, ctx.mr};
          cols.push_back(cudf::make_column_from_scalar(zero, 1, ctx.stream, ctx.mr));
        } else {
          auto out_type = (spec.kind == OutOfCoreAggKind::SUM &&
                           (col.type().id() == cudf::type_id::INT32 ||
                            col.type().id() == cudf::type_id::INT16 ||
                            col.type().id() == cudf::type_id::INT8))
                            ? cudf::data_type{cudf::type_id::INT64}
                            : col.type();
          auto null_sc  = cudf::make_default_constructed_scalar(out_type, ctx.stream, ctx.mr);
          null_sc->set_valid_async(false, ctx.stream);
          cols.push_back(cudf::make_column_from_scalar(*null_sc, 1, ctx.stream, ctx.mr));
        }
        continue;
      }

      std::unique_ptr<cudf::reduce_aggregation> red_agg{};
      cudf::data_type out_type = col.type();
      switch (spec.kind) {
        case OutOfCoreAggKind::COUNT_ALL:
        case OutOfCoreAggKind::COUNT_VALID:
        case OutOfCoreAggKind::SUM:
          red_agg  = cudf::make_sum_aggregation<cudf::reduce_aggregation>();
          out_type = (col.type().id() == cudf::type_id::FLOAT64 ||
                      col.type().id() == cudf::type_id::FLOAT32)
                       ? cudf::data_type{cudf::type_id::FLOAT64}
                       : cudf::data_type{cudf::type_id::INT64};
          break;
        case OutOfCoreAggKind::MIN:
          red_agg = cudf::make_min_aggregation<cudf::reduce_aggregation>();
          break;
        case OutOfCoreAggKind::MAX:
          red_agg = cudf::make_max_aggregation<cudf::reduce_aggregation>();
          break;
        default: JNI_FAIL("Unsupported global aggregate kind");
      }
      auto reduced = cudf::reduce(col, *red_agg, out_type, ctx.stream, ctx.mr);
      cols.push_back(cudf::make_column_from_scalar(*reduced, 1, ctx.stream, ctx.mr));
    }
    return std::make_unique<cudf::table>(std::move(cols));
  }

  cudf::table_view const keys_view = input.select(group_keys);
  cudf::groupby::groupby gb{keys_view, cudf::null_policy::INCLUDE};
  std::vector<cudf::groupby::aggregation_request> requests{};
  requests.reserve(aggs.size());
  for (std::size_t i = 0; i < aggs.size(); ++i) {
    auto const& spec = aggs[i];
    cudf::groupby::aggregation_request req{};
    req.values = input.column(is_merge_phase
                                ? static_cast<cudf::size_type>(group_keys.size() + i)
                                : spec.input_col);
    if (is_merge_phase &&
        (spec.kind == OutOfCoreAggKind::COUNT_ALL || spec.kind == OutOfCoreAggKind::COUNT_VALID)) {
      req.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
    } else {
      switch (spec.kind) {
        case OutOfCoreAggKind::SUM:
          req.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
          break;
        case OutOfCoreAggKind::COUNT_VALID:
          req.aggregations.push_back(
            cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::EXCLUDE));
          break;
        case OutOfCoreAggKind::COUNT_ALL:
          req.aggregations.push_back(
            cudf::make_count_aggregation<cudf::groupby_aggregation>(cudf::null_policy::INCLUDE));
          break;
        case OutOfCoreAggKind::MIN:
          req.aggregations.push_back(cudf::make_min_aggregation<cudf::groupby_aggregation>());
          break;
        case OutOfCoreAggKind::MAX:
          req.aggregations.push_back(cudf::make_max_aggregation<cudf::groupby_aggregation>());
          break;
        default: JNI_FAIL("Unsupported grouped aggregate kind");
      }
    }
    requests.push_back(std::move(req));
  }

  auto [grouped_keys, results] = gb.aggregate(requests, ctx.stream, ctx.mr);
  auto out_cols                = grouped_keys->release();
  for (std::size_t i = 0; i < results.size(); ++i) {
    auto col = std::move(results[i].results.front());
    if (!is_merge_phase &&
        (aggs[i].kind == OutOfCoreAggKind::COUNT_ALL ||
         aggs[i].kind == OutOfCoreAggKind::COUNT_VALID) &&
        col->type().id() != cudf::type_id::INT64) {
      col = cudf::cast(col->view(), cudf::data_type{cudf::type_id::INT64}, ctx.stream, ctx.mr);
    }
    out_cols.push_back(std::move(col));
  }
  return std::make_unique<cudf::table>(std::move(out_cols));
}

}  // namespace

std::unique_ptr<cudf::table> concat_spilled_batches(SpillTaskScope& scope,
                                                    std::vector<SpillBatchId> const& batches)
{
  SRJ_FUNC_RANGE();
  if (batches.empty()) { return nullptr; }
  if (batches.size() == 1) { return scope.take(batches.front()); }
  auto& ctx = scope.context();
  scope.trim_to_fit(std::min(scope.gpu_budget() / 2ULL, sum_batch_bytes(scope, batches) * 2ULL));
  std::vector<std::unique_ptr<cudf::table>> owned{};
  std::vector<cudf::table_view> views{};
  owned.reserve(batches.size());
  views.reserve(batches.size());
  uint64_t total_rows = 0ULL;
  for (SpillBatchId const id : batches) {
    owned.push_back(scope.take(id));
    views.push_back(owned.back()->view());
    total_rows += static_cast<uint64_t>(views.back().num_rows());
    JNI_EXPECTS(total_rows <= static_cast<uint64_t>(std::numeric_limits<cudf::size_type>::max()),
                "Concatenated spilled batches exceed 32-bit cuDF row limit",
                std::overflow_error);
  }
  return cudf::concatenate(views, ctx.stream, ctx.mr);
}

std::vector<SpillBatchId> out_of_core_hash_join(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> left_batches,
  std::vector<SpillBatchId> right_batches,
  std::vector<cudf::size_type> const& left_key_indices,
  std::vector<cudf::size_type> const& right_key_indices,
  OutOfCoreJoinKind join_kind,
  cudf::null_equality compare_nulls,
  std::size_t chunk_budget_bytes,
  int32_t forced_num_partitions)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!left_key_indices.empty() && left_key_indices.size() == right_key_indices.size(),
              "Left and right join key index lists must be non-empty and equal in length",
              std::invalid_argument);
  if (left_batches.empty() || right_batches.empty()) {
    for (SpillBatchId const id : left_batches) { scope.discard(id); }
    for (SpillBatchId const id : right_batches) { scope.discard(id); }
    return {};
  }

  auto& ctx                = scope.context();
  std::size_t const budget = resolve_budget(scope, chunk_budget_bytes);
  std::size_t const total  = sum_batch_bytes(scope, left_batches) + sum_batch_bytes(scope, right_batches);

  if (total <= budget && forced_num_partitions <= 1) {
    auto left_tbl  = concat_spilled_batches(scope, left_batches);
    auto right_tbl = concat_spilled_batches(scope, right_batches);
    std::vector<SpillBatchId> out{};
    execute_in_core_join_into_scope(
      scope,
      out,
      left_tbl->view(),
      right_tbl->view(),
      left_key_indices,
      right_key_indices,
      join_kind,
      compare_nulls,
      budget);
    return out;
  }

  int32_t const num_parts =
    forced_num_partitions > 1
      ? forced_num_partitions
      : static_cast<int32_t>(std::clamp<std::size_t>((total * 2ULL + budget - 1ULL) / budget, 2ULL, 128ULL));

  auto left_bins  = hash_partition_batches(scope, left_batches, left_key_indices, num_parts, budget);
  auto right_bins = hash_partition_batches(scope, right_batches, right_key_indices, num_parts, budget);

  std::vector<SpillBatchId> out{};
  for (int32_t b = 0; b < num_parts; ++b) {
    auto& l_parts            = left_bins[static_cast<std::size_t>(b)];
    auto& r_parts            = right_bins[static_cast<std::size_t>(b)];
    std::size_t const b_size = sum_batch_bytes(scope, l_parts) + sum_batch_bytes(scope, r_parts);
    scope.trim_to_fit(std::min(scope.gpu_budget() / 2ULL, b_size * 3ULL));

    if (b_size > budget &&
        (join_kind == OutOfCoreJoinKind::LEFT_SEMI || join_kind == OutOfCoreJoinKind::LEFT_ANTI)) {
      // Streaming Hit-Elimination Skewed LEFT SEMI & LEFT ANTI Join:
      // Monotonically shrink `survivors` across right tiles so each semi hit emits at most once.
      for (std::size_t j = 0; j < l_parts.size(); ++j) {
        auto survivors = scope.take(l_parts[j]);
        for (std::size_t k = 0; k < r_parts.size(); ++k) {
          if (survivors->num_rows() == 0) {
            if (j + 1 == l_parts.size()) { scope.discard(r_parts[k]); }
            continue;
          }
          scope.trim_to_fit(budget * 2ULL);
          auto right_tile = scope.take(r_parts[k]);
          if (right_tile->num_rows() > 0) {
            bool const widen =
              survivors->view().column(left_key_indices[0]).type().id() !=
              right_tile->view().column(right_key_indices[0]).type().id();
            auto lkeys = build_normalized_keys(survivors->view(), left_key_indices, widen, ctx);
            auto rkeys = build_normalized_keys(right_tile->view(), right_key_indices, widen, ctx);
            cudf::filtered_join filter{rkeys.table(), compare_nulls, ctx.stream, ctx.mr};

            if (join_kind == OutOfCoreJoinKind::LEFT_SEMI) {
              auto semi_idx = filter.semi_join(lkeys.table(), ctx.stream, ctx.mr);
              if (semi_idx->size() > 0) {
                cudf::column_view const semi_map{cudf::data_type{cudf::type_id::INT32},
                                                 static_cast<cudf::size_type>(semi_idx->size()),
                                                 semi_idx->data(),
                                                 nullptr,
                                                 0};
                append_chunked(
                  scope,
                  out,
                  cudf::gather(
                    survivors->view(), semi_map, cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, ctx.mr),
                  budget);
              }
            }

            auto anti_idx = filter.anti_join(lkeys.table(), ctx.stream, ctx.mr);
            cudf::column_view const anti_map{cudf::data_type{cudf::type_id::INT32},
                                             static_cast<cudf::size_type>(anti_idx->size()),
                                             anti_idx->data(),
                                             nullptr,
                                             0};
            survivors = cudf::gather(
              survivors->view(), anti_map, cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, ctx.mr);
          }
          if (j + 1 < l_parts.size()) { r_parts[k] = scope.put(std::move(right_tile)); }
        }
        if (join_kind == OutOfCoreJoinKind::LEFT_ANTI && survivors->num_rows() > 0) {
          append_chunked(scope, out, std::move(survivors), budget);
        }
      }
    } else if (b_size > budget &&
               (join_kind == OutOfCoreJoinKind::INNER || join_kind == OutOfCoreJoinKind::LEFT_OUTER)) {
      // Tile-Pair Streaming Nested Probe for oversized skewed buckets:
      // Every (left_tile, right_tile) pair is disjoint for INNER matches; for LEFT_OUTER,
      // unmatched probe survivors are tracked via hit-elimination and padded with NULL right cols.
      std::unique_ptr<cudf::table> right_proto{};
      for (std::size_t j = 0; j < l_parts.size(); ++j) {
        auto left_tile = scope.take(l_parts[j]);
        std::unique_ptr<cudf::table> unmatched{};
        if (join_kind == OutOfCoreJoinKind::LEFT_OUTER) {
          unmatched = std::make_unique<cudf::table>(left_tile->view(), ctx.stream, ctx.mr);
        }
        for (std::size_t k = 0; k < r_parts.size(); ++k) {
          scope.trim_to_fit(budget * 2ULL);
          auto right_tile = scope.take(r_parts[k]);
          if (!right_proto) { right_proto = cudf::empty_like(right_tile->view()); }
          if (left_tile->num_rows() > 0 && right_tile->num_rows() > 0) {
            execute_in_core_join_into_scope(scope,
                                            out,
                                            left_tile->view(),
                                            right_tile->view(),
                                            left_key_indices,
                                            right_key_indices,
                                            OutOfCoreJoinKind::INNER,
                                            compare_nulls,
                                            budget);
            if (unmatched && unmatched->num_rows() > 0) {
              unmatched = execute_in_core_join(unmatched->view(),
                                               right_tile->view(),
                                               left_key_indices,
                                               right_key_indices,
                                               OutOfCoreJoinKind::LEFT_ANTI,
                                               compare_nulls,
                                               ctx);
            }
          }
          if (j + 1 < l_parts.size()) { r_parts[k] = scope.put(std::move(right_tile)); }
        }
        if (unmatched && unmatched->num_rows() > 0 && right_proto) {
          cudf::size_type const u_rows = unmatched->num_rows();
          auto cols                    = unmatched->release();
          for (cudf::size_type c = 0; c < right_proto->num_columns(); ++c) {
            cols.push_back(make_all_null_column_like(right_proto->view().column(c), u_rows, ctx));
          }
          append_chunked(scope, out, std::make_unique<cudf::table>(std::move(cols)), budget);
        }
      }
    } else {
      auto left_tbl  = concat_spilled_batches(scope, l_parts);
      auto right_tbl = concat_spilled_batches(scope, r_parts);
      execute_in_core_join_into_scope(
        scope,
        out,
        left_tbl->view(),
        right_tbl->view(),
        left_key_indices,
        right_key_indices,
        join_kind,
        compare_nulls,
        budget);
    }
  }
  return out;
}

std::vector<SpillBatchId> out_of_core_hash_aggregate(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> input_batches,
  std::vector<cudf::size_type> const& group_key_indices,
  std::vector<OutOfCoreAggSpec> const& aggregates,
  std::size_t chunk_budget_bytes)
{
  SRJ_FUNC_RANGE();
  if (input_batches.empty()) { return {}; }
  auto& ctx                = scope.context();
  std::size_t const budget = resolve_budget(scope, chunk_budget_bytes);

  // Phase 1: Streaming per-chunk local partial pre-aggregation before Murmur3 repartitioning!
  std::vector<SpillBatchId> partials{};
  for (SpillBatchId const id : input_batches) {
    scope.trim_to_fit(std::min(scope.gpu_budget() / 2ULL, scope.batch_bytes(id) * 3ULL));
    auto chunk   = scope.take(id);
    auto partial = execute_local_aggregate(chunk->view(), group_key_indices, aggregates, false, ctx);
    chunk.reset();
    append_chunked(scope, partials, std::move(partial), budget);
  }

  std::vector<cudf::size_type> merge_keys(group_key_indices.size());
  std::iota(merge_keys.begin(), merge_keys.end(), 0);

  if (group_key_indices.empty() || sum_batch_bytes(scope, partials) <= budget) {
    auto combined = concat_spilled_batches(scope, partials);
    std::vector<SpillBatchId> out{};
    append_chunked(
      scope, out, execute_local_aggregate(combined->view(), merge_keys, aggregates, true, ctx), budget);
    return out;
  }

  std::size_t const part_bytes = sum_batch_bytes(scope, partials);
  auto const num_parts         = static_cast<int32_t>(
    std::clamp<std::size_t>((part_bytes * 2ULL + budget - 1ULL) / budget, 2ULL, 128ULL));
  auto buckets = hash_partition_batches(scope, partials, merge_keys, num_parts, budget);

  std::vector<SpillBatchId> out{};
  for (auto const& bucket : buckets) {
    auto merged = concat_spilled_batches(scope, bucket);
    if (merged->num_rows() == 0) { continue; }
    append_chunked(
      scope, out, execute_local_aggregate(merged->view(), merge_keys, aggregates, true, ctx), budget);
  }
  return out;
}

std::vector<SpillBatchId> out_of_core_rollup_cube(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> input_batches,
  std::vector<cudf::size_type> const& base_key_indices,
  std::vector<OutOfCoreAggSpec> const& aggregates,
  GroupingExpandMode mode,
  std::vector<int32_t> const& explicit_grouping_ids,
  std::size_t chunk_budget_bytes)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!base_key_indices.empty() && base_key_indices.size() <= 16,
              "base_key_indices must contain between 1 and 16 grouping columns",
              std::invalid_argument);
  if (input_batches.empty()) { return {}; }

  auto& ctx                = scope.context();
  std::size_t const budget = resolve_budget(scope, chunk_budget_bytes);
  auto const num_keys      = static_cast<int32_t>(base_key_indices.size());

  // Step 1: Pre-aggregate raw input ONCE at base-key granularity `(k_0, ..., k_{K-1})`.
  auto base_batches =
    out_of_core_hash_aggregate(scope, std::move(input_batches), base_key_indices, aggregates, budget);
  if (base_batches.empty()) { return {}; }

  std::vector<int32_t> grouping_ids{};
  if (mode == GroupingExpandMode::EXPLICIT_SETS) {
    JNI_EXPECTS(!explicit_grouping_ids.empty(),
                "explicit_grouping_ids must be non-empty for EXPLICIT_SETS",
                std::invalid_argument);
    grouping_ids = explicit_grouping_ids;
  } else if (mode == GroupingExpandMode::ROLLUP) {
    grouping_ids.reserve(static_cast<std::size_t>(num_keys + 1));
    for (int32_t nulled_suffix = 0; nulled_suffix <= num_keys; ++nulled_suffix) {
      int32_t const gid = nulled_suffix == 0 ? 0 : ((1 << nulled_suffix) - 1);
      grouping_ids.push_back(gid);
    }
  } else {
    int32_t const total_masks = 1 << num_keys;
    grouping_ids.reserve(static_cast<std::size_t>(total_masks));
    for (int32_t gid = 0; gid < total_masks; ++gid) {
      grouping_ids.push_back(gid);
    }
  }

  std::vector<OutOfCoreAggSpec> merge_aggs{};
  merge_aggs.reserve(aggregates.size());
  for (std::size_t i = 0; i < aggregates.size(); ++i) {
    OutOfCoreAggKind const mkind = (aggregates[i].kind == OutOfCoreAggKind::COUNT_ALL ||
                                    aggregates[i].kind == OutOfCoreAggKind::COUNT_VALID)
                                     ? OutOfCoreAggKind::SUM
                                     : aggregates[i].kind;
    merge_aggs.push_back(OutOfCoreAggSpec{mkind, static_cast<cudf::size_type>(num_keys + i)});
  }

  std::vector<SpillBatchId> all_outputs{};
  for (std::size_t g_idx = 0; g_idx < grouping_ids.size(); ++g_idx) {
    int32_t const gid     = grouping_ids[g_idx];
    bool const is_last    = (g_idx + 1 == grouping_ids.size());

    if (gid == 0) {
      for (SpillBatchId const bid : base_batches) {
        auto tbl = is_last ? scope.take(bid) : scope.clone_to_gpu(bid);
        cudf::size_type const rows = tbl->num_rows();
        auto cols                  = tbl->release();
        cudf::numeric_scalar<int32_t> gid_sc{0, true, ctx.stream, ctx.mr};
        auto gid_col = cudf::make_column_from_scalar(gid_sc, rows, ctx.stream, ctx.mr);
        cols.insert(cols.begin() + num_keys, std::move(gid_col));
        append_chunked(scope, all_outputs, std::make_unique<cudf::table>(std::move(cols)), budget);
      }
      continue;
    }

    // Active keys for this grouping set (bit `num_keys - 1 - k` == 1 means column `k` is rolled up).
    std::vector<cudf::size_type> active_keys{};
    for (int32_t k = 0; k < num_keys; ++k) {
      bool const rolled_up = ((gid >> (num_keys - 1 - k)) & 1) != 0;
      if (!rolled_up) { active_keys.push_back(k); }
    }

    std::unique_ptr<cudf::table> key_proto{};
    std::vector<SpillBatchId> set_inputs{};
    for (SpillBatchId const bid : base_batches) {
      auto copy = is_last ? scope.take(bid) : scope.clone_to_gpu(bid);
      if (!key_proto) { key_proto = cudf::empty_like(copy->view()); }
      set_inputs.push_back(scope.put(std::move(copy)));
    }

    auto reduced_batches =
      out_of_core_hash_aggregate(scope, std::move(set_inputs), active_keys, merge_aggs, budget);

    for (SpillBatchId const rid : reduced_batches) {
      auto red_tbl               = scope.take(rid);
      cudf::size_type const rows = red_tbl->num_rows();
      auto red_cols              = red_tbl->release();

      std::vector<std::unique_ptr<cudf::column>> final_cols{};
      final_cols.reserve(static_cast<std::size_t>(num_keys) + 1ULL + aggregates.size());
      std::size_t active_pos = 0;
      for (int32_t k = 0; k < num_keys; ++k) {
        bool const rolled_up = ((gid >> (num_keys - 1 - k)) & 1) != 0;
        if (rolled_up) {
          final_cols.push_back(make_all_null_column_like(key_proto->view().column(k), rows, ctx));
        } else {
          final_cols.push_back(std::move(red_cols[active_pos++]));
        }
      }
      cudf::numeric_scalar<int32_t> gid_sc{gid, true, ctx.stream, ctx.mr};
      final_cols.push_back(cudf::make_column_from_scalar(gid_sc, rows, ctx.stream, ctx.mr));
      for (std::size_t a = 0; a < aggregates.size(); ++a) {
        final_cols.push_back(std::move(red_cols[active_keys.size() + a]));
      }
      append_chunked(scope, all_outputs, std::make_unique<cudf::table>(std::move(final_cols)), budget);
    }
  }

  return all_outputs;
}

std::vector<SpillBatchId> out_of_core_multi_distinct(
  SpillTaskScope& scope,
  std::vector<SpillBatchId> input_batches,
  std::vector<cudf::size_type> const& group_key_indices,
  std::vector<DistinctMeasureSpec> const& distinct_measures,
  std::vector<OutOfCoreAggSpec> const& regular_aggregates,
  std::size_t chunk_budget_bytes)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!group_key_indices.empty() && !distinct_measures.empty(),
              "group_key_indices and distinct_measures must be non-empty",
              std::invalid_argument);
  if (input_batches.empty()) { return {}; }

  auto& ctx                = scope.context();
  std::size_t const budget = resolve_budget(scope, chunk_budget_bytes);
  auto const num_keys      = static_cast<cudf::size_type>(group_key_indices.size());

  // Compute all distinct group keys (+ any non-distinct regular aggregates) as the anchor spine.
  std::vector<SpillBatchId> spine_inputs{};
  for (SpillBatchId const id : input_batches) {
    spine_inputs.push_back(scope.put(scope.clone_to_gpu(id)));
  }
  auto spine_batches = out_of_core_hash_aggregate(
    scope, std::move(spine_inputs), group_key_indices, regular_aggregates, budget);

  std::vector<cudf::size_type> spine_key_cols(static_cast<std::size_t>(num_keys));
  std::iota(spine_key_cols.begin(), spine_key_cols.end(), 0);

  for (std::size_t m = 0; m < distinct_measures.size(); ++m) {
    auto const& dspec = distinct_measures[m];
    bool const last_m = (m + 1 == distinct_measures.size());

    // Phase 1: Project `(group_keys..., distinct_col_m)`, drop NULL distinct values, and deduplicate
    // `(group_keys..., distinct_col_m)` out-of-core across Murmur3 spill buckets.
    std::vector<SpillBatchId> projected_non_null{};
    for (SpillBatchId const id : input_batches) {
      auto chunk = last_m ? scope.take(id) : scope.clone_to_gpu(id);
      std::vector<cudf::size_type> sel = group_key_indices;
      sel.push_back(dspec.input_col);
      auto sub        = chunk->view().select(sel);
      auto valid_mask = cudf::is_valid(sub.column(num_keys), ctx.stream, ctx.mr);
      auto filtered   = cudf::apply_retention_mask(sub, valid_mask->view(), ctx.stream, ctx.mr);
      chunk.reset();
      if (filtered->num_rows() > 0) {
        append_chunked(scope, projected_non_null, std::move(filtered), budget);
      }
    }

    std::vector<cudf::size_type> composite_keys(static_cast<std::size_t>(num_keys + 1));
    std::iota(composite_keys.begin(), composite_keys.end(), 0);

    std::vector<SpillBatchId> deduped =
      projected_non_null.empty()
        ? std::vector<SpillBatchId>{}
        : out_of_core_hash_aggregate(scope, std::move(projected_non_null), composite_keys, {}, budget);

    // Phase 2: Aggregate deduplicated `(group_keys..., val)` by `group_keys` and LEFT JOIN onto spine.
    if (deduped.empty()) {
      for (SpillBatchId& sid : spine_batches) {
        auto stbl                  = scope.take(sid);
        cudf::size_type const rows = stbl->num_rows();
        auto cols                  = stbl->release();
        if (dspec.kind == OutOfCoreAggKind::COUNT_VALID) {
          cudf::numeric_scalar<int64_t> zero{0, true, ctx.stream, ctx.mr};
          cols.push_back(cudf::make_column_from_scalar(zero, rows, ctx.stream, ctx.mr));
        } else {
          cudf::numeric_scalar<int64_t> null_sc{0, false, ctx.stream, ctx.mr};
          cols.push_back(cudf::make_column_from_scalar(null_sc, rows, ctx.stream, ctx.mr));
        }
        sid = scope.put(std::make_unique<cudf::table>(std::move(cols)));
      }
      continue;
    }

    std::vector<OutOfCoreAggSpec> phase2_agg{OutOfCoreAggSpec{dspec.kind, num_keys}};
    auto per_group =
      out_of_core_hash_aggregate(scope, std::move(deduped), spine_key_cols, phase2_agg, budget);

    // Strip duplicate right-side key columns after null-safe LEFT_OUTER join onto `spine_batches`.
    auto joined = out_of_core_hash_join(scope,
                                        std::move(spine_batches),
                                        std::move(per_group),
                                        spine_key_cols,
                                        spine_key_cols,
                                        OutOfCoreJoinKind::LEFT_OUTER,
                                        cudf::null_equality::EQUAL,
                                        budget);
    spine_batches.clear();
    for (SpillBatchId const jid : joined) {
      auto jtbl                     = scope.take(jid);
      auto jcols                    = jtbl->release();
      auto const measure_col_idx    = jcols.size() - 1ULL;
      auto const right_keys_begin   = measure_col_idx - static_cast<std::size_t>(num_keys);
      auto measure_col              = std::move(jcols[measure_col_idx]);
      if (dspec.kind == OutOfCoreAggKind::COUNT_VALID && measure_col->has_nulls()) {
        cudf::numeric_scalar<int64_t> zero{0, true, ctx.stream, ctx.mr};
        measure_col = cudf::replace_nulls(measure_col->view(), zero, ctx.stream, ctx.mr);
      }
      jcols.resize(right_keys_begin);
      jcols.push_back(std::move(measure_col));
      append_chunked(scope, spine_batches, std::make_unique<cudf::table>(std::move(jcols)), budget);
    }
  }

  return spine_batches;
}

std::vector<SpillBatchId> out_of_core_external_sort(SpillTaskScope& scope,
                                                    std::vector<SpillBatchId> input_batches,
                                                    OutOfCoreSortSpec const& spec,
                                                    std::size_t chunk_budget_bytes)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!spec.key_indices.empty(),
              "OutOfCoreSortSpec::key_indices must be non-empty",
              std::invalid_argument);
  if (input_batches.empty()) { return {}; }

  auto& ctx                = scope.context();
  std::size_t const budget = resolve_budget(scope, chunk_budget_bytes);

  std::vector<cudf::order> orders = spec.column_orders;
  if (orders.size() < spec.key_indices.size()) {
    orders.resize(spec.key_indices.size(), cudf::order::ASCENDING);
  }
  std::vector<cudf::null_order> nulls = spec.null_precedence;
  if (nulls.size() < spec.key_indices.size()) {
    nulls.resize(spec.key_indices.size(), cudf::null_order::BEFORE);
  }

  if (spec.top_k_limit == 0) {
    auto first = scope.take(input_batches.front());
    for (std::size_t i = 1; i < input_batches.size(); ++i) { scope.discard(input_batches[i]); }
    return {scope.put(cudf::empty_like(first->view()))};
  }

  // Phase 1: Sort each incoming chunk into an initial sorted run (truncating locally at top_k_limit).
  std::vector<std::vector<SpillBatchId>> runs{};
  std::unique_ptr<cudf::table> empty_proto{};
  for (SpillBatchId const id : input_batches) {
    scope.trim_to_fit(std::min(scope.gpu_budget() / 2ULL, scope.batch_bytes(id) * 4ULL));
    auto tbl = scope.take(id);
    if (tbl->num_rows() == 0) {
      if (!empty_proto) { empty_proto = std::move(tbl); }
      continue;
    }
    auto sorted = cudf::stable_sort_by_key(
      tbl->view(), tbl->view().select(spec.key_indices), orders, nulls, ctx.stream, ctx.mr);
    tbl.reset();
    if (spec.top_k_limit > 0 && sorted->num_rows() > spec.top_k_limit) {
      auto cut = cudf::slice(
        sorted->view(), {0, static_cast<cudf::size_type>(spec.top_k_limit)}, ctx.stream);
      sorted = std::make_unique<cudf::table>(cut.front(), ctx.stream, ctx.mr);
    }
    runs.emplace_back();
    append_chunked(scope, runs.back(), std::move(sorted), budget);
  }

  if (runs.empty()) {
    return empty_proto ? std::vector<SpillBatchId>{scope.put(std::move(empty_proto))}
                       : std::vector<SpillBatchId>{};
  }

  auto const upper_cut = [&orders, &nulls, &ctx](cudf::table_view haystack,
                                                 cudf::table_view other) -> cudf::size_type {
    auto const last_slice =
      cudf::slice(other, {other.num_rows() - 1, other.num_rows()}, ctx.stream).front();
    auto bound = cudf::upper_bound(haystack, last_slice, orders, nulls, ctx.stream, ctx.mr);
    return read_device_int32(bound->view(), 0, ctx.stream);
  };

  // Phase 2: Pairwise Safe-Frontier (`cudf::upper_bound`) external merge passes with Top-K early stop.
  while (runs.size() > 1) {
    std::vector<std::vector<SpillBatchId>> next_runs{};
    for (std::size_t i = 0; i < runs.size(); i += 2) {
      if (i + 1 == runs.size()) {
        next_runs.push_back(std::move(runs[i]));
        break;
      }
      auto& merged_run         = next_runs.emplace_back();
      auto const& left_run     = runs[i];
      auto const& right_run    = runs[i + 1];
      std::size_t l_pos        = 0;
      std::size_t r_pos        = 0;
      std::unique_ptr<cudf::table> left_cur{};
      std::unique_ptr<cudf::table> right_cur{};
      int64_t remaining =
        spec.top_k_limit < 0 ? std::numeric_limits<int64_t>::max() : spec.top_k_limit;

      while (remaining > 0 &&
             (left_cur || l_pos < left_run.size() || right_cur || r_pos < right_run.size())) {
        scope.trim_to_fit(budget * 3ULL);
        if (!left_cur && l_pos < left_run.size()) { left_cur = scope.take(left_run[l_pos++]); }
        if (!right_cur && r_pos < right_run.size()) { right_cur = scope.take(right_run[r_pos++]); }

        std::unique_ptr<cudf::table> head{};
        if (!left_cur || !right_cur) {
          head = std::move(left_cur ? left_cur : right_cur);
        } else {
          auto const l_keys      = left_cur->view().select(spec.key_indices);
          auto const r_keys      = right_cur->view().select(spec.key_indices);
          cudf::size_type const x = upper_cut(l_keys, r_keys);
          cudf::size_type const y = upper_cut(r_keys, l_keys);
          JNI_EXPECTS(x == left_cur->num_rows() || y == right_cur->num_rows(),
                      "Safe-frontier invariant violated on unsorted run");

          auto const l_prefix = cudf::slice(left_cur->view(), {0, x}, ctx.stream).front();
          auto const r_prefix = cudf::slice(right_cur->view(), {0, y}, ctx.stream).front();
          auto combined       = cudf::concatenate(
            std::vector<cudf::table_view>{l_prefix, r_prefix}, ctx.stream, ctx.mr);

          left_cur = (x == left_cur->num_rows())
                       ? nullptr
                       : std::make_unique<cudf::table>(
                           cudf::slice(left_cur->view(), {x, left_cur->num_rows()}, ctx.stream).front(),
                           ctx.stream,
                           ctx.mr);
          right_cur =
            (y == right_cur->num_rows())
              ? nullptr
              : std::make_unique<cudf::table>(
                  cudf::slice(right_cur->view(), {y, right_cur->num_rows()}, ctx.stream).front(),
                  ctx.stream,
                  ctx.mr);

          head = cudf::stable_sort_by_key(combined->view(),
                                          combined->view().select(spec.key_indices),
                                          orders,
                                          nulls,
                                          ctx.stream,
                                          ctx.mr);
        }

        if (static_cast<int64_t>(head->num_rows()) > remaining) {
          auto trunc = cudf::slice(
            head->view(), {0, static_cast<cudf::size_type>(remaining)}, ctx.stream);
          head = std::make_unique<cudf::table>(trunc.front(), ctx.stream, ctx.mr);
        }
        remaining -= head->num_rows();
        append_chunked(scope, merged_run, std::move(head), budget);
      }

      // Immediately release unconsumed tail runs (including Disk reservations) on Top-K truncation.
      while (l_pos < left_run.size()) { scope.discard(left_run[l_pos++]); }
      while (r_pos < right_run.size()) { scope.discard(right_run[r_pos++]); }
    }
    runs = std::move(next_runs);
  }

  return std::move(runs.front());
}

std::vector<SpillBatchId> out_of_core_window_rank(SpillTaskScope& scope,
                                                  std::vector<SpillBatchId> input_batches,
                                                  OutOfCoreWindowRankSpec const& spec,
                                                  std::size_t chunk_budget_bytes)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!spec.rank_ops.empty(),
              "OutOfCoreWindowRankSpec::rank_ops must be non-empty",
              std::invalid_argument);
  JNI_EXPECTS(!spec.order_key_indices.empty(),
              "OutOfCoreWindowRankSpec::order_key_indices must be non-empty",
              std::invalid_argument);
  if (input_batches.empty()) { return {}; }

  auto& ctx                = scope.context();
  std::size_t const budget = resolve_budget(scope, chunk_budget_bytes);

  // Build composite sort specification `(partition_keys..., order_keys...)`.
  OutOfCoreSortSpec sort_spec{};
  std::size_t const num_part = spec.partition_key_indices.size();
  sort_spec.key_indices      = spec.partition_key_indices;
  sort_spec.key_indices.insert(
    sort_spec.key_indices.end(), spec.order_key_indices.begin(), spec.order_key_indices.end());

  sort_spec.column_orders.assign(num_part, cudf::order::ASCENDING);
  for (std::size_t i = 0; i < spec.order_key_indices.size(); ++i) {
    sort_spec.column_orders.push_back(
      i < spec.column_orders.size() ? spec.column_orders[i] : cudf::order::ASCENDING);
  }
  sort_spec.null_precedence.assign(num_part, cudf::null_order::BEFORE);
  for (std::size_t i = 0; i < spec.order_key_indices.size(); ++i) {
    sort_spec.null_precedence.push_back(
      i < spec.null_precedence.size() ? spec.null_precedence[i] : cudf::null_order::BEFORE);
  }

  auto sorted_chunks = out_of_core_external_sort(scope, std::move(input_batches), sort_spec, budget);

  std::vector<SpillBatchId> out{};
  std::unique_ptr<cudf::table> prev_row{};
  std::vector<int32_t> last_rank_val(spec.rank_ops.size(), 0);
  int64_t seen_in_partition = 0;

  std::vector<cudf::order> const part_orders(num_part, cudf::order::ASCENDING);
  std::vector<cudf::null_order> const part_nulls(num_part, cudf::null_order::BEFORE);

  for (SpillBatchId const chunk_id : sorted_chunks) {
    scope.trim_to_fit(budget * 3ULL);
    auto tbl = scope.take(chunk_id);
    if (tbl->num_rows() == 0) {
      auto cols = tbl->release();
      for (std::size_t i = 0; i < spec.rank_ops.size(); ++i) {
        cols.push_back(cudf::make_empty_column(cudf::type_id::INT32));
      }
      out.push_back(scope.put(std::make_unique<cudf::table>(std::move(cols))));
      continue;
    }

    cudf::size_type const begin_offset = prev_row ? 1 : 0;
    if (prev_row) {
      tbl = cudf::concatenate(
        std::vector<cudf::table_view>{prev_row->view(), tbl->view()}, ctx.stream, ctx.mr);
    }
    cudf::size_type const n     = tbl->num_rows();
    cudf::size_type first_end   = n;
    cudf::size_type last_begin  = 0;

    if (num_part > 0) {
      auto const pview = tbl->view().select(spec.partition_key_indices);
      auto const row0  = cudf::slice(pview, {0, 1}, ctx.stream).front();
      auto const rown  = cudf::slice(pview, {n - 1, n}, ctx.stream).front();
      first_end        = read_device_int32(
        cudf::upper_bound(pview, row0, part_orders, part_nulls, ctx.stream, ctx.mr)->view(),
        0,
        ctx.stream);
      last_begin = read_device_int32(
        cudf::lower_bound(pview, rown, part_orders, part_nulls, ctx.stream, ctx.mr)->view(),
        0,
        ctx.stream);
    }

    if (seen_in_partition + (first_end - begin_offset) >
        static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      throw std::overflow_error("Window rank exceeds INT32_MAX");
    }

    prev_row = std::make_unique<cudf::table>(
      cudf::slice(tbl->view(), {n - 1, n}, ctx.stream).front(), ctx.stream, ctx.mr);

    // Build order column view (single column directly, or struct over multi-column order keys).
    std::unique_ptr<cudf::column> owned_order_struct{};
    cudf::column_view order_col_view{};
    if (spec.order_key_indices.size() == 1) {
      order_col_view = tbl->view().column(spec.order_key_indices.front());
    } else {
      std::vector<std::unique_ptr<cudf::column>> struct_children{};
      struct_children.reserve(spec.order_key_indices.size());
      for (cudf::size_type const oidx : spec.order_key_indices) {
        struct_children.push_back(
          std::make_unique<cudf::column>(tbl->view().column(oidx), ctx.stream, ctx.mr));
      }
      owned_order_struct = cudf::make_structs_column(
        n,
        std::move(struct_children),
        0,
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, ctx.stream, ctx.mr),
        ctx.stream,
        ctx.mr);
      order_col_view = owned_order_struct->view();
    }

    std::unique_ptr<cudf::column> dummy_part_col{};
    if (num_part == 0) {
      cudf::numeric_scalar<int32_t> zero_part{0, true, ctx.stream, ctx.mr};
      dummy_part_col = cudf::make_column_from_scalar(zero_part, n, ctx.stream, ctx.mr);
    }
    cudf::table_view const group_view =
      num_part > 0 ? tbl->view().select(spec.partition_key_indices)
                   : cudf::table_view{{dummy_part_col->view()}};
    std::vector<cudf::order> const eff_part_orders =
      num_part > 0 ? part_orders : std::vector<cudf::order>{cudf::order::ASCENDING};
    std::vector<cudf::null_order> const eff_part_nulls =
      num_part > 0 ? part_nulls : std::vector<cudf::null_order>{cudf::null_order::BEFORE};

    std::vector<std::unique_ptr<cudf::column>> rank_cols{};
    rank_cols.reserve(spec.rank_ops.size());
    for (std::size_t i = 0; i < spec.rank_ops.size(); ++i) {
      cudf::rank_method method = cudf::rank_method::FIRST;
      if (spec.rank_ops[i] == OutOfCoreRankKind::RANK) {
        method = cudf::rank_method::MIN;
      } else if (spec.rank_ops[i] == OutOfCoreRankKind::DENSE_RANK) {
        method = cudf::rank_method::DENSE;
      }

      cudf::order const col_ord =
        (spec.order_key_indices.size() == 1 && !spec.column_orders.empty())
          ? spec.column_orders.front()
          : cudf::order::ASCENDING;
      cudf::null_order const col_null =
        (spec.order_key_indices.size() == 1 && !spec.null_precedence.empty())
          ? spec.null_precedence.front()
          : cudf::null_order::BEFORE;

      auto r_col = std::invoke([&]() -> std::unique_ptr<cudf::column> {
        cudf::groupby::groupby gb{
          group_view, cudf::null_policy::INCLUDE, cudf::sorted::YES, eff_part_orders, eff_part_nulls};
        cudf::groupby::scan_request req{};
        req.values = order_col_view;
        req.aggregations.push_back(cudf::make_rank_aggregation<cudf::groupby_scan_aggregation>(
          method, col_ord, cudf::null_policy::INCLUDE, col_null));
        auto [unused_keys, scan_res] =
          gb.scan(std::span<cudf::groupby::scan_request const>{&req, 1}, ctx.stream, ctx.mr);
        (void)unused_keys;
        return std::move(scan_res.front().results.front());
      });
      if (r_col->type().id() != cudf::type_id::INT32) {
        r_col = cudf::cast(r_col->view(), cudf::data_type{cudf::type_id::INT32}, ctx.stream, ctx.mr);
      }
      r_col->set_null_mask(
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, ctx.stream, ctx.mr), 0);

      if (begin_offset > 0 && first_end > 1) {
        auto prefix_view = cudf::slice(r_col->view(), {0, first_end}, ctx.stream).front();
        int32_t const delta = spec.rank_ops[i] == OutOfCoreRankKind::DENSE_RANK
                                ? (last_rank_val[i] - 1)
                                : static_cast<int32_t>(seen_in_partition - 1);
        cudf::numeric_scalar<int32_t> delta_sc{delta, true, ctx.stream, ctx.mr};
        auto adjusted = cudf::binary_operation(prefix_view,
                                               delta_sc,
                                               cudf::binary_operator::ADD,
                                               cudf::data_type{cudf::type_id::INT32},
                                               ctx.stream,
                                               ctx.mr);
        if (spec.rank_ops[i] == OutOfCoreRankKind::RANK) {
          cudf::numeric_scalar<int32_t> one_sc{1, true, ctx.stream, ctx.mr};
          cudf::numeric_scalar<int32_t> tie_sc{last_rank_val[i], true, ctx.stream, ctx.mr};
          auto ties = cudf::binary_operation(prefix_view,
                                             one_sc,
                                             cudf::binary_operator::EQUAL,
                                             cudf::data_type{cudf::type_id::BOOL8},
                                             ctx.stream,
                                             ctx.mr);
          adjusted = cudf::copy_if_else(tie_sc, adjusted->view(), ties->view(), ctx.stream, ctx.mr);
        }
        adjusted->set_null_mask(
          cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, ctx.stream, ctx.mr), 0);
        if (first_end < n) {
          auto suffix_view = cudf::slice(r_col->view(), {first_end, n}, ctx.stream).front();
          adjusted         = cudf::concatenate(
            std::vector<cudf::column_view>{adjusted->view(), suffix_view}, ctx.stream, ctx.mr);
        }
        r_col = std::move(adjusted);
      }

      last_rank_val[i] = read_device_int32(r_col->view(), n - 1, ctx.stream);
      rank_cols.push_back(std::move(r_col));
    }

    seen_in_partition =
      last_begin > 0 ? static_cast<int64_t>(n - last_begin)
                     : seen_in_partition + static_cast<int64_t>(n - begin_offset);

    owned_order_struct.reset();
    auto cols = tbl->release();
    for (auto& rc : rank_cols) { cols.push_back(std::move(rc)); }
    auto full_tbl = std::make_unique<cudf::table>(std::move(cols));
    auto emitted  = std::make_unique<cudf::table>(
      cudf::slice(full_tbl->view(), {begin_offset, n}, ctx.stream).front(), ctx.stream, ctx.mr);
    append_chunked(scope, out, std::move(emitted), budget);
  }

  return out;
}

}  // namespace cudf_spark

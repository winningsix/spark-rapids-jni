/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/column_wrapper.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cudf_spark/ops/subgraph_executor.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
#include <tuple>

namespace {
using namespace cudf_spark;
using namespace cudf_spark::ops;

TEST(PartialStageTest, WorkspaceLayout)
{
  ScratchEstimator estimate;
  PartialStage stage{PartialOp::PRE_EXPAND, {0, 1}, 2, 5};
  EXPECT_EQ(estimate(stage, 0).min_scratch_bytes, 0);
  auto const agg = estimate(stage, 1000);
  EXPECT_EQ(agg.min_scratch_bytes, 64 + 16 * 16);
  EXPECT_EQ(agg.min_scratch_bytes, agg.optimal_scratch_bytes);
  stage.op          = PartialOp::WINDOW_TOP_K;
  stage.k           = 100;
  auto const window = estimate(stage, 1000);
  EXPECT_EQ(window.min_scratch_bytes, agg.min_scratch_bytes + 4000);
  EXPECT_EQ(window.estimated_output_bytes, 2000);
  for (auto k : {-1, 0, 101}) {
    stage.k = k;
    EXPECT_THROW((void)estimate(stage, 1000), std::invalid_argument);
  }
  stage.k = 1;
  stage.keys.clear();
  EXPECT_THROW((void)estimate(stage, 0), std::invalid_argument);
}

template <typename T>
ColumnHandle column(cudf::test::fixed_width_column_wrapper<T>&& data)
{
  LogicalType type{sizeof(T) == 4 ? LogicalKind::INT32 : LogicalKind::INT64};
  return ColumnHandle::from_owned_column(type, data.release());
}

template <typename T>
std::vector<T> download(T const* data, std::size_t n, ExecContext& ctx)
{
  std::vector<T> values(n);
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(values.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream.get()));
  ctx.stream.sync();
  return values;
}

template <typename T>
std::vector<T> values(BatchView const& batch, int col, ExecContext& ctx)
{
  return download(batch.columns()[col].flat_view().data<T>(), batch.num_rows(), ctx);
}

std::vector<int> selection(BatchView const& batch, ExecContext& ctx)
{
  auto ids = download(batch.selection().indices.data(), batch.num_rows(), ctx);
  std::sort(ids.begin(), ids.end());
  return ids;
}

struct Hook : MemoryReservationHook {
  std::size_t outstanding{};
  bool deny{};
  int releases{};
  std::size_t reserve(MemoryEstimate const& est, cuda::stream_ref) override
  {
    EXPECT_EQ(outstanding, 0);
    outstanding = est.min_scratch_bytes - deny;
    return outstanding;
  }
  void release(std::size_t bytes, cuda::stream_ref) noexcept override
  {
    EXPECT_EQ(outstanding, bytes);
    outstanding = 0;
    ++releases;
  }
};

TEST(PartialStageTest, NullTuplesAndNullSums)
{
  ExecContext ctx;
  BatchView input{6,
                  {column<int>({{2, 9, 2, 2, 0, 2}, {1, 0, 1, 1, 0, 1}}),
                   column<int>({1, 1, 2, 1, 1, 2}),
                   column<int64_t>({{5, 33, 2, -7, 3, 4}, {1, 0, 1, 1, 0, 0}})}};
  auto result = execute_partial(input, {PartialOp::PRE_EXPAND, {0, 1}, 2, 3}, ctx);
  ASSERT_EQ(result.num_rows(), 3);
  auto key    = values<int>(result, 0, ctx);
  auto key2   = values<int>(result, 1, ctx);
  auto sums   = values<int64_t>(result, 2, ctx);
  auto counts = values<int64_t>(result, 3, ctx);
  auto mask   = [&](int j) {
    auto view = result.columns()[j].flat_view();
    EXPECT_EQ(view.null_count(), 1);
    return download(view.null_mask(), 1, ctx)[0];
  };
  auto valid = mask(0);
  EXPECT_EQ(mask(2), valid);
  EXPECT_EQ(std::popcount(valid & 7u), 2);
  for (int i = 0; i < 3; ++i) {
    if ((valid >> i) & 1u) {
      EXPECT_EQ(key[i], 2);
      EXPECT_EQ(sums[i], key2[i] == 1 ? -2 : 2);
      EXPECT_EQ(counts[i], key2[i] == 1 ? 2 : 1);
    } else {
      EXPECT_EQ(key2[i], 1);
      EXPECT_EQ(counts[i], 0);
    }
  }
}

TEST(PartialStageTest, WindowTiesNullsAndComposition)
{
  ExecTelemetry telemetry;
  Hook hook;
  ExecContext ctx;
  ctx.telemetry        = &telemetry;
  ctx.reservation_hook = &hook;
  BatchView input{
    8,
    {column<int>({1, 1, 1, 1, 2, 2, 2, 3}),
     column<int64_t>({{9L, 9L, 9L, 10L, 0L, INT64_MIN, 0L, 1L}, {1, 1, 1, 1, 0, 1, 0, 1}})}};
  std::array plan{PartialStage{PartialOp::WINDOW_TOP_K, {0}, 1, 3, 2},
                  PartialStage{PartialOp::PRE_JOIN, {0}, 1, 3}};
  auto selected = execute_partial(input, plan[0], ctx);
  EXPECT_EQ(selection(selected, ctx), (std::vector<int>{0, 3, 4, 5, 7}));
  auto result = SubgraphExecutor{}.execute(input, plan, ctx);
  auto keys   = values<int>(result, 0, ctx);
  auto sums   = values<int64_t>(result, 1, ctx);
  auto counts = values<int64_t>(result, 2, ctx);
  ASSERT_EQ(keys.size(), 3);
  for (int i = 0; i < 3; ++i) {
    EXPECT_EQ(sums[i], keys[i] == 1 ? 19 : keys[i] == 2 ? INT64_MIN : 1);
    EXPECT_EQ(counts[i], keys[i] == 1 ? 2 : 1);
  }
  EXPECT_EQ(hook.releases, 3);
  EXPECT_EQ(telemetry.rows_in, 21);
  EXPECT_EQ(telemetry.rows_out, 13);
  EXPECT_EQ(telemetry.peak_reserved_bytes, ScratchEstimator{}(plan[0], 8).min_scratch_bytes);
  auto ids    = column<int>({2, 1, 2, 0, 7});
  auto subset = input.with_selection({{ids.flat_view().data<int>(), 5}, {}});
  EXPECT_EQ(selection(execute_partial(subset, plan[0], ctx), ctx), (std::vector<int>{1, 2, 7}));
}

TEST(PartialStageTest, ErrorsReleaseReservation)
{
  Hook hook;
  ExecContext ctx;
  ctx.reservation_hook = &hook;
  BatchView batch{3, {column<int>({1, 2, 3}), column<int64_t>({1, 2, 3})}};
  PartialStage stage{PartialOp::PRE_JOIN, {0}, 1, 1};
  EXPECT_THROW((void)execute_partial(batch, stage, ctx), std::overflow_error);
  hook.deny = true;
  EXPECT_THROW((void)execute_partial(batch, stage, ctx), std::bad_alloc);
  stage.value = 0;
  EXPECT_THROW((void)execute_partial(batch, stage, ctx), std::invalid_argument);
  EXPECT_EQ(hook.releases, 2);
  EXPECT_EQ(hook.outstanding, 0);
}

TEST(PartialStageTest, EmptyAndMeasuredScratch)
{
  ExecContext ctx;
  BatchView empty{0, {column<int>({}), column<int64_t>({})}};
  PartialStage stage{PartialOp::PRE_JOIN, {0}, 1, 1};
  EXPECT_EQ(execute_partial(empty, stage, ctx).num_columns(), 3);
  std::vector<int> keys(4096, 7);
  std::vector<int64_t> scores(4096, 42);
  BatchView input{
    4096,
    {column<int>(cudf::test::fixed_width_column_wrapper<int>(keys.begin(), keys.end())),
     column<int64_t>(
       cudf::test::fixed_width_column_wrapper<int64_t>(scores.begin(), scores.end()))}};
  rmm::mr::statistics_resource_adaptor stats{ctx.mr};
  ctx.mr = stats;
  for (auto const& op : {stage, PartialStage{PartialOp::WINDOW_TOP_K, {0}, 1, 1, 100}}) {
    stats.push_counters();
    {
      auto output = execute_partial(input, op, ctx);
      auto bytes  = stats.get_bytes_counter();
      EXPECT_EQ(bytes.peak - bytes.value, ScratchEstimator{}(op, 4096).min_scratch_bytes);
      if (op.k) {
        auto ids = selection(output, ctx);
        ASSERT_EQ(ids.size(), 100);
        for (int i = 0; i < 100; ++i) {
          EXPECT_EQ(ids[i], i);
        }
      }
    }
    EXPECT_EQ(stats.pop_counters().first.value, 0);
  }
}

TEST(PartialStageTest, DenseAndSparseKeys)
{
  ExecContext ctx;
  BatchView input{5,
                  {column<int>({0, 1, 0, 1, 0}),
                   column<int>({0, 1, 1, 1, 0}),
                   column<int64_t>({3, 1, 7, 5, -6})}};
  auto groups = execute_partial(input, {PartialOp::PRE_EXPAND, {0, 1}, 2, 3}, ctx);
  auto sums   = values<int64_t>(groups, 2, ctx);
  std::sort(sums.begin(), sums.end());
  EXPECT_EQ(sums, (std::vector<int64_t>{-3, 6, 7}));
  PartialStage top{PartialOp::WINDOW_TOP_K, {0}, 2, 2, 1};
  EXPECT_EQ(selection(execute_partial(input, top, ctx), ctx), (std::vector<int>{2, 3}));

  BatchView sparse{5,
                   {column<int>({INT32_MIN, 1, INT32_MIN, 1, INT32_MAX}),
                    column<int64_t>({INT64_MAX, 1L, 1L, 2L, 0L})}};
  auto result = execute_partial(sparse, {PartialOp::PRE_JOIN, {0}, 1, 3}, ctx);
  auto totals = values<int64_t>(result, 1, ctx);
  std::sort(totals.begin(), totals.end());
  EXPECT_EQ(totals, (std::vector<int64_t>{INT64_MIN, 0, 3}));
  auto bad_ids = column<int>({5, -1});
  auto invalid = sparse.with_selection({{bad_ids.flat_view().data<int>(), 2}, {}});
  EXPECT_THROW((void)execute_partial(invalid, {PartialOp::PRE_JOIN, {0}, 1, 3}, ctx),
               std::out_of_range);
}

TEST(PartialStageTest, SlicedNullableColumns)
{
  ExecContext ctx;
  auto keys   = column<int>({{9, 1, 1, 1, 1, 2, 2}, {1, 1, 0, 1, 0, 1, 1}});
  auto scores = column<int64_t>({{0, 4, 3, 9, 2, 8, 0}, {1, 1, 1, 0, 1, 1, 1}});
  auto slice  = [](ColumnHandle const& handle) {
    auto view = cudf::slice(handle.flat_view(), {1, 6}).front();
    return ColumnHandle::from_flat(handle.logical_type(), view, {}, handle.lifetime_owner());
  };
  BatchView input{5, {slice(keys), slice(scores)}};
  auto result = execute_partial(input, {PartialOp::WINDOW_TOP_K, {0}, 1, 3, 1}, ctx);
  EXPECT_EQ(selection(result, ctx), (std::vector<int>{0, 1, 4}));
}

// Opt-in benchmark. Run AGG_WINDOW --gtest_also_run_disabled_tests
// --gtest_filter=PartialBenchmark.* on a dedicated device.
struct BenchmarkMemory {
  rmm::mr::pool_memory_resource pool{cudf::get_current_device_resource_ref(), 1ULL << 30};
  rmm::mr::statistics_resource_adaptor stats{pool};
  cuda::mr::any_device_resource previous = rmm::mr::set_current_device_resource(stats);

  ~BenchmarkMemory() { rmm::mr::set_current_device_resource(std::move(previous)); }
};

struct Measurement {
  double ms;
  int64_t peak;
};

template <typename Function>
Measurement measure(BenchmarkMemory& memory, ExecContext& ctx, Function run)
{
  using clock = std::chrono::steady_clock;
  std::vector<double> times;
  int64_t peak = 0;
  for (int rep = -3; rep < 11; ++rep) {
    ctx.stream.sync();
    memory.stats.push_counters();
    auto start = clock::now();
    {
      auto output = run();
      ctx.stream.sync();
      auto stop = clock::now();
      if (rep >= 0) {
        times.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
      }
    }
    auto bytes = memory.stats.pop_counters().first;
    EXPECT_EQ(bytes.value, 0);
    if (rep >= 0) { peak = std::max(peak, bytes.peak); }
  }
  std::sort(times.begin(), times.end());
  return {times[times.size() / 2], peak};
}

void gate(char const* name, Measurement base, Measurement partial, double minimum = 2.0)
{
  auto speedup   = base.ms / partial.ms;
  auto reduction = 1.0 - double(partial.peak) / base.peak;
  std::cout << name << " cuDF " << base.ms << " ms " << base.peak << " bytes, partial "
            << partial.ms << " ms " << partial.peak << " bytes, " << speedup << "x, "
            << 100 * reduction << "% lower peak" << std::endl;
  EXPECT_GE(speedup, minimum);
  EXPECT_GE(reduction, 0.40);
}

template <typename T>
ColumnHandle upload(std::vector<T> const& data)
{
  return column<T>(cudf::test::fixed_width_column_wrapper<T>(data.begin(), data.end()));
}

auto reference_groups(BatchView const& input, PartialStage const& stage)
{
  std::vector<cudf::column_view> keys;
  for (auto key : stage.keys) {
    keys.push_back(input.columns()[key].flat_view());
  }
  cudf::groupby::groupby groups(cudf::table_view{keys}, cudf::null_policy::INCLUDE);
  cudf::groupby::aggregation_request request{input.columns()[stage.value].flat_view(), {}};
  request.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  request.aggregations.push_back(cudf::make_count_aggregation<cudf::groupby_aggregation>());
  return groups.aggregate({&request, 1});
}

// The generated partition keys are nonnegative and non-null. A row belongs to
// the first k of its partition iff the key k places earlier differs from it.
auto reference_window(BatchView const& input, PartialStage const& stage)
{
  auto keys       = input.columns()[stage.keys.front()].flat_view();
  auto scores     = input.columns()[stage.value].flat_view();
  auto order      = cudf::stable_sorted_order(cudf::table_view{{keys, scores}},
                                              {cudf::order::ASCENDING, cudf::order::DESCENDING});
  auto sorted     = cudf::gather(cudf::table_view{{keys}}, order->view());
  auto partitions = sorted->view().column(0);
  auto prior      = cudf::shift(partitions, stage.k, cudf::numeric_scalar<int>{-1});
  auto keep       = cudf::binary_operation(partitions,
                                     prior->view(),
                                     cudf::binary_operator::NOT_EQUAL,
                                     cudf::data_type{cudf::type_id::BOOL8});
  return cudf::apply_retention_mask(cudf::table_view{{order->view()}}, keep->view());
}

template <typename Count>
auto canonical(cudf::table_view keys,
               cudf::column_view sum,
               cudf::column_view count,
               ExecContext& ctx)
{
  auto n       = keys.num_rows();
  auto primary = download(keys.column(0).data<int>(), n, ctx);
  auto secondary =
    keys.num_columns() == 2 ? download(keys.column(1).data<int>(), n, ctx) : std::vector<int>(n, 0);
  auto sums   = download(sum.data<int64_t>(), n, ctx);
  auto counts = download(count.data<Count>(), n, ctx);
  std::vector<std::tuple<int, int, int64_t, int64_t>> result;
  for (int i = 0; i < n; ++i) {
    result.emplace_back(primary[i], secondary[i], sums[i], counts[i]);
  }
  std::sort(result.begin(), result.end());
  return result;
}

TEST(PartialBenchmark, DISABLED_TenMillion)
{
  BenchmarkMemory memory;
  ExecContext ctx;
  constexpr int n = 10'000'000;
  std::mt19937 random(5708);
  std::vector<int> keys(n), suffix(n);
  std::vector<int64_t> scores(n);
  for (int i = 0; i < n; ++i) {
    keys[i]   = random() % 4096;
    suffix[i] = random() % 8;
    scores[i] = int(random() % 2'000'001) - 1'000'000;
  }
  BatchView input{n, {upload(keys), upload(suffix), upload(scores)}};
  for (auto const& stage : {PartialStage{PartialOp::PRE_EXPAND, {0, 1}, 2, 32768},
                            PartialStage{PartialOp::PRE_JOIN, {0}, 2, 4096}}) {
    auto baseline = [&] { return reference_groups(input, stage); };
    auto partial  = [&] { return execute_partial(input, stage, ctx); };
    {
      auto [groups, results] = baseline();
      auto const& columns    = results[0].results;
      auto expected = canonical<int>(groups->view(), columns[0]->view(), columns[1]->view(), ctx);
      auto actual   = partial();
      std::vector<cudf::column_view> out;
      for (auto const& handle : actual.columns()) {
        out.push_back(handle.flat_view());
      }
      auto count = out.back();
      out.pop_back();
      auto sum = out.back();
      out.pop_back();
      ASSERT_EQ(canonical<int64_t>(cudf::table_view{out}, sum, count, ctx), expected);
    }
    auto base = measure(memory, ctx, baseline);
    gate(stage.op == PartialOp::PRE_EXPAND ? "pre-expand" : "pre-join",
         base,
         measure(memory, ctx, partial));
  }
  PartialStage stage{PartialOp::WINDOW_TOP_K, {0}, 2, 4096, 100};
  auto baseline = [&] { return reference_window(input, stage); };
  auto partial  = [&] { return execute_partial(input, stage, ctx); };
  {
    auto result   = baseline();
    auto expected = download(result->view().column(0).data<int>(), result->num_rows(), ctx);
    std::sort(expected.begin(), expected.end());
    ASSERT_EQ(selection(partial(), ctx), expected);
  }
  auto base = measure(memory, ctx, baseline);
  gate("window k=100", base, measure(memory, ctx, partial), 4.0);
}
}  // namespace

// SPDX-License-Identifier: Apache-2.0
#include <cudf/copying.hpp>
#include <cudf/join/hash_join.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cudf_spark/ops/join_chain_executor.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <numeric>

namespace {
using namespace cudf_spark;

// Avoid leaving the process-wide pinned allocation cache live at sanitizer shutdown.
class JoinChain : public ::testing::Test {
 protected:
  static void SetUpTestSuite()
  {
    if (!std::getenv("JOIN_CHAIN_PERF")) cudf::config_default_pinned_memory_resource({0});
  }
};

TEST_F(JoinChain, SelectionContract)
{
  ExecContext ctx;
  rmm::device_uvector<int32_t> keys(4, ctx.stream, ctx.mr);
  LogicalType type;
  type.kind = LogicalKind::INT32;
  auto column =
    ColumnHandle::from_flat(type, {type.to_physical_cudf_type(), 4, keys.data(), nullptr, 0});
  BatchView batch{4, {column}};
  EXPECT_EQ(batch.num_rows(), 4);
  JoinStep step{0, 0, batch.with_selection({{keys.data(), 2}}), 0};
  EXPECT_EQ(step.build.num_rows(), 2);
  EXPECT_EQ(step.build.physical_base_rows(), 4);
}
using Row = cudf::size_type;

template <typename T>
auto upload(std::vector<T> const& values)
{
  ExecContext ctx;
  auto out = std::make_shared<rmm::device_uvector<T>>(values.size(), ctx.stream, ctx.mr);
  if (!values.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(out->data(),
                                  values.data(),
                                  values.size() * sizeof(T),
                                  cudaMemcpyHostToDevice,
                                  ctx.stream.get()));
    ctx.stream.sync();
  }
  return out;
}

template <typename T = Row>
ColumnHandle column(std::vector<T> const& values,
                    cudf::bitmask_type const* mask = nullptr,
                    Row nulls                      = 0,
                    Row offset                     = 0)
{
  auto owner = upload(values);
  LogicalType type;
  type.kind = sizeof(T) == 4 ? LogicalKind::INT32 : LogicalKind::INT64;
  return ColumnHandle::from_flat(type,
                                 {type.to_physical_cudf_type(),
                                  static_cast<Row>(values.size()) - offset,
                                  owner->data(),
                                  mask,
                                  nulls,
                                  offset},
                                 {},
                                 owner);
}

SelectionVector selected(std::vector<Row> const& ids)
{
  auto owner = upload(ids);
  return {{owner->data(), owner->size()}, owner};
}

template <typename T>
std::vector<T> download(T const* ptr, size_t n)
{
  std::vector<T> host(n);
  if (n) {
    auto stream = cudf::get_default_stream();
    CUDF_CUDA_TRY(
      cudaMemcpyAsync(host.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
  }
  return host;
}

template <typename T>
std::vector<T> download(rmm::device_uvector<T> const& vec)
{
  return download(vec.data(), vec.size());
}

TEST_F(JoinChain, SelectedFanoutThenJoinThroughBuild)
{
  // Offset 1, physical row 2 is null. Both sides have repeated selection IDs.
  auto mask = upload<uint32_t>({0xfffffff7u});
  BatchView probe{4, {column({9, 2, 1, 2, 3}, mask->data(), 1, 1)}, selected({2, 0, 0, 1})};
  BatchView first{4, {column({2, 2, 1, 2}), column({5, 6, 7, 8})}, selected({1, 0, 1, 2})};
  BatchView second{3, {column({6, 5, 7}), column({61, 51, 71})}, selected({1, 0})};
  std::array steps{JoinStep{0, 0, first, 0}, JoinStep{1, 1, second, 0}};
  JoinChainExecutor executor;
  auto maps = executor.execute(probe, steps);
  ASSERT_EQ(maps.size(), 3);
  ASSERT_EQ(maps[0].size(), 6);
  auto a     = download(maps[0]);
  auto b     = download(maps[1]);
  auto c     = download(maps[2]);
  auto table = executor.materialize(probe, steps, maps);
  ASSERT_EQ(table->num_columns(), 5);
  auto payload = download(table->view().column(4).data<Row>(), 6);
  EXPECT_EQ(std::count(b.begin(), b.end(), 1), 4);
  for (size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i], 0);
    EXPECT_EQ(c[i], 1 - b[i]);
    EXPECT_EQ(payload[i], b[i] ? 61 : 51);
  }
}

TEST_F(JoinChain, EmptyAndIdentity)
{
  JoinChainExecutor executor;
  BatchView probe{2, {column<int64_t>({INT64_MIN, INT64_MAX})}, selected({1, 0})};
  auto identity = executor.execute(probe, {});
  EXPECT_EQ(download(identity.front()), (std::vector<Row>{1, 0}));
  BatchView empty{0, {column<int64_t>({})}};
  std::array steps{JoinStep{0, 0, empty, 0}, JoinStep{1, 0, probe, 0}};
  auto maps = executor.execute(probe, steps);
  EXPECT_EQ(executor.materialize(probe, steps, maps)->num_rows(), 0);
  EXPECT_FALSE(build_side_filter_stats(empty, 0).min_key);
  steps[0].build = probe;
  steps[1].build = probe;
  EXPECT_EQ(executor.execute(probe, steps).front().size(), 2);
}

TEST_F(JoinChain, RejectsInvalidInputs)
{
  JoinChainExecutor executor;
  BatchView b{1, {column({0})}};
  std::array steps{JoinStep{1, 0, b, 0}};
  EXPECT_THROW((void)executor.execute(b, steps), std::out_of_range);
  steps[0].probe_table = 0;
  steps[0].build       = b.with_selection(selected({1}));
  EXPECT_THROW((void)executor.execute(b, steps), std::out_of_range);
  steps[0].build = BatchView{1, {column<int64_t>({1})}};
  EXPECT_THROW((void)executor.execute(b, steps), std::invalid_argument);
  EXPECT_THROW(build_side_filter_stats(b, 0, 0), std::invalid_argument);
}

TEST_F(JoinChain, SparkV1GoldenBytes)
{
  auto mask = upload<uint32_t>({0xffffffbfu});
  BatchView b{7,
              {column<int64_t>({0, -1, INT64_MIN, INT64_MAX, 42, 17, 99}, mask->data(), 1)},
              selected({6, 4, 3, 2, 1, 0, 0})};
  auto stats = build_side_filter_stats(b, 0, 3, 3);
  EXPECT_EQ(stats.min_key, INT64_MIN);
  EXPECT_EQ(stats.max_key, INT64_MAX);
  EXPECT_EQ(stats.small_in_values, (std::vector<int64_t>{INT64_MIN, -1, 0, 42, INT64_MAX}));
  // Independently calculated with Murmur3 on little-endian signed 64-bit inputs.
  std::vector<uint8_t> expected{0, 0,  0,   1, 0,  0, 0,  3, 0, 0,   0, 3, 0, 2, 0, 0, 1, 2,
                                4, 16, 128, 0, 80, 0, 16, 0, 4, 128, 8, 0, 9, 0, 0, 0, 0, 2};
  EXPECT_EQ(download(stats.bloom.bytes), expected);
  auto nulls = b.with_selection(selected({6}));
  auto none  = build_side_filter_stats(nulls, 0);
  EXPECT_FALSE(none.min_key);
  EXPECT_FALSE(none.max_key);
  EXPECT_EQ(none.small_in_values, std::vector<int64_t>{});
  std::array steps{JoinStep{0, 0, nulls, 0}};
  EXPECT_EQ(JoinChainExecutor{}.execute(b, steps).front().size(), 0);
}

TEST_F(JoinChain, SmallSetThreshold)
{
  std::vector<Row> data(8192);
  for (size_t i = 0; i < data.size(); ++i)
    data[i] = static_cast<Row>(i % 64) - 32;
  auto stats = build_side_filter_stats({8192, {column(data)}}, 0);
  ASSERT_TRUE(stats.small_in_values);
  EXPECT_EQ(stats.small_in_values->size(), 64);
  EXPECT_EQ(stats.min_key, -32);
  EXPECT_EQ(stats.max_key, 31);
  data.front() = 32;
  auto many    = build_side_filter_stats({8192, {column(data)}}, 0);
  EXPECT_FALSE(many.small_in_values);
  EXPECT_EQ(many.max_key, 32);
}

TEST_F(JoinChain, NonDefaultStreamAndResource)
{
  auto stream   = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto resource = rmm::mr::statistics_resource_adaptor{cudf::get_current_device_resource_ref()};
  ExecTelemetry telemetry;
  ExecContext ctx{stream, resource, nullptr, &telemetry};
  BatchView fact{3, {column({1, 2, 3})}};
  BatchView build{2, {column({2, 3})}};
  std::array steps{JoinStep{0, 0, build, 0}, JoinStep{1, 0, build, 0}};
  {
    JoinChainExecutor executor;
    auto maps   = executor.execute(fact, steps, ctx);
    auto result = executor.materialize(fact, steps, maps, ctx);
    auto stats  = build_side_filter_stats(build, 0, 32, 3, ctx);
    stream.sync();
    EXPECT_EQ(stats.min_key, 2);
    EXPECT_EQ(result->num_rows(), 2);
    EXPECT_GT(resource.get_bytes_counter().value, 0);
    EXPECT_EQ(telemetry.rows_in, 3);
    EXPECT_EQ(telemetry.rows_out, 2);
    EXPECT_EQ(telemetry.deferred_gathers_saved, 1);
  }
  stream.sync();
  EXPECT_EQ(resource.get_bytes_counter().value, 0);
}

// Opt in with JOIN_CHAIN_PERF=1 ctest -R JOIN_CHAIN -V on a dedicated GPU.
// The same resource counts inputs, join workspace and output in both runs.
// Peak measures live device allocations, excluding unused pool capacity.
struct MeasuredResource {
  rmm::mr::statistics_resource_adaptor stats{rmm::mr::cuda_async_memory_resource{}};
  cuda::mr::any_resource<cuda::mr::device_accessible> previous =
    rmm::mr::set_current_device_resource(stats);
  ~MeasuredResource() { rmm::mr::set_current_device_resource(std::move(previous)); }
};

constexpr Row rows       = 10'000'000;
constexpr Row width      = 24;
constexpr Row dimensions = 4;
constexpr Row domain     = 65536;

// Each foreign key is a different deterministic permutation of the low 16 bits.
Row fact_value(Row row, Row col)
{
  if (col < dimensions) {
    constexpr uint32_t multiplier[] = {49999, 31237, 10007, 64781};
    return (multiplier[col] * row + col * 977u) % domain;
  }
  return row + (col - dimensions) * rows;
}

BatchView fact_batch()
{
  std::vector<Row> data(rows);
  std::vector<ColumnHandle> columns;
  for (Row col = 0; col < width; ++col) {
    for (Row i = 0; i < rows; ++i)
      data[i] = fact_value(i, col);
    columns.push_back(column(data));
  }
  return {rows, std::move(columns)};
}

std::vector<JoinStep> star(std::array<Row, dimensions> sizes)
{
  std::vector<JoinStep> steps;
  for (Row i = 0; i < dimensions; ++i) {
    std::vector<Row> data(sizes[i]);
    std::iota(data.begin(), data.end(), 0);
    auto key = column(data);
    std::iota(data.begin(), data.end(), (i + 1) * domain);
    steps.push_back({0, i, {sizes[i], {key, column(data)}}, 0});
  }
  return steps;
}

// Eager reference: rebuild the right hash index at each step and gather the
// entire surviving left table and the right payload immediately.
std::unique_ptr<cudf::table> eager(BatchView const& fact, std::span<JoinStep const> steps)
{
  auto current = fact;
  std::unique_ptr<cudf::table> result;
  for (auto const& step : steps) {
    auto left  = current.columns()[step.probe_key].flat_view();
    auto right = step.build.columns()[step.build_key].flat_view();
    cudf::hash_join index(cudf::table_view{{right}}, cudf::null_equality::UNEQUAL);
    auto [a, b] = index.inner_join(cudf::table_view{{left}});
    // Keep the baseline independent of the executor and borrow either cuDF
    // row-map storage type without adding a device copy to the measurement.
    std::vector<std::unique_ptr<cudf::column>> columns;
    auto append = [&](BatchView const& batch, auto const& map) {
      std::vector<cudf::column_view> views;
      for (auto const& column : batch.columns()) views.push_back(column.flat_view());
      auto gathered = cudf::gather(
        cudf::table_view{views}, cudf::column_view{cudf::device_span<Row const>{map.data(), map.size()}},
        cudf::out_of_bounds_policy::DONT_CHECK);
      for (auto& column : gathered->release()) columns.push_back(std::move(column));
    };
    append(current, *a);
    append(step.build, *b);
    result = std::make_unique<cudf::table>(std::move(columns));
    std::vector<ColumnHandle> next;
    LogicalType type;
    type.kind = LogicalKind::INT32;
    for (auto const& view : result->view())
      next.push_back(ColumnHandle::from_flat(type, view));
    current = BatchView{result->num_rows(), std::move(next)};
  }
  return result;
}

// Check the full multiset, even when the two GPU plans produce different orders.
void check_result(cudf::table_view table, std::span<JoinStep const> steps)
{
  ASSERT_EQ(table.num_columns(), width + 2 * dimensions);
  auto ids = download(table.column(dimensions).data<Row>(), table.num_rows());
  std::vector<bool> seen(rows);
  for (auto id : ids) {
    if (id < 0 || id >= rows || seen[id]) FAIL() << "Bad or duplicate fact ID " << id;
    seen[id] = true;
  }
  for (Row i = 0; i < rows; ++i) {
    bool keep = true;
    for (auto const& s : steps)
      keep &= fact_value(i, s.probe_key) < s.build.num_rows();
    if (seen[i] != keep) FAIL() << "Incorrect membership for fact ID " << i;
  }
  for (Row c = 0; c < table.num_columns(); ++c) {
    auto data = download(table.column(c).data<Row>(), ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      Row dim      = (c - width) / 2;
      Row expected = c < width ? fact_value(ids[i], c)
                               : fact_value(ids[i], dim) + (c % 2 ? (dim + 1) * domain : 0);
      if (data[i] != expected) FAIL() << "Mismatch at row " << i << " column " << c;
    }
  }
}

double median(std::vector<double> times)
{
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

template <typename F>
double elapsed_ms(F run)
{
  using Clock = std::chrono::steady_clock;
  auto stream = cudf::get_default_stream();
  stream.sync();
  auto start                   = Clock::now();
  [[maybe_unused]] auto output = run();
  stream.sync();
  return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

TEST_F(JoinChain, TenMillionParityAndPerformance)
{
  if (!std::getenv("JOIN_CHAIN_PERF")) GTEST_SKIP() << "Set JOIN_CHAIN_PERF=1 for GPU benchmark";
  MeasuredResource resource;
  auto fact = fact_batch();
  JoinChainExecutor executor;
  {
    // Separately verify a nonselective 10M-output chain, including every payload.
    auto full = star({domain, domain, domain, domain});
    std::vector<Row> permutation(rows);
    std::iota(permutation.rbegin(), permutation.rend(), 0);
    auto reversed = fact.with_selection(selected(permutation));
    permutation.resize(domain);
    std::iota(permutation.rbegin(), permutation.rend(), 0);
    for (auto& step : full)
      step.build = step.build.with_selection(selected(permutation));
    auto maps = executor.execute(reversed, full);
    ASSERT_EQ(maps.front().size(), rows);
    ASSERT_NO_FATAL_FAILURE(check_result(executor.materialize(reversed, full, maps)->view(), full));
  }

  auto steps    = star({domain, 61440, 57344, 4096});
  auto baseline = [&] { return eager(fact, steps); };
  auto deferred = [&] {
    auto maps = executor.execute(fact, steps);
    return executor.materialize(fact, steps, maps);
  };
  auto stats = [&] { return build_side_filter_stats(steps.front().build, 0); };
  {
    auto summary = stats();
    ASSERT_EQ(summary.min_key, 0);
    ASSERT_EQ(summary.max_key, domain - 1);
    ASSERT_FALSE(summary.small_in_values);
  }
  ASSERT_NO_FATAL_FAILURE(check_result(baseline()->view(), steps));
  Row output_rows;
  {
    auto result = deferred();
    output_rows = result->num_rows();
    ASSERT_NO_FATAL_FAILURE(check_result(result->view(), steps));
  }

  auto& mr          = resource.stats;
  auto inputs       = mr.get_bytes_counter().value;
  auto measure_peak = [&](auto run) {
    mr.push_counters();
    elapsed_ms(run);
    auto bytes = mr.pop_counters().first;
    EXPECT_EQ(bytes.value, 0);
    return inputs + bytes.peak;
  };
  auto eager_peak    = measure_peak(baseline);
  auto deferred_peak = measure_peak(deferred);
  std::vector<double> a, b, s;
  for (int i = 0; i < 9; ++i) {
    if (i % 2) b.push_back(elapsed_ms(deferred));
    a.push_back(elapsed_ms(baseline));
    if (!(i % 2)) b.push_back(elapsed_ms(deferred));
  }
  for (int i = 0; i < 101; ++i)
    s.push_back(elapsed_ms(stats));
  double speedup = median(a) / median(b);
  double saved   = 1.0 - static_cast<double>(deferred_peak) / eager_peak;
  std::cout << "rows=" << rows << " output_rows=" << output_rows << " eager_ms=" << median(a)
            << " deferred_ms=" << median(b) << " speedup=" << speedup << " inputs_bytes=" << inputs
            << " eager_peak_bytes=" << eager_peak << " deferred_peak_bytes=" << deferred_peak
            << " saved_pct=" << saved * 100 << " stats_rows=" << domain << " stats_ms=" << median(s)
            << std::endl;
  EXPECT_GE(speedup, 2.0);
  EXPECT_GE(saved, 0.4);
  EXPECT_LT(median(s), 0.1);
}
}  // namespace

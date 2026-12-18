/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <chrono>
#include <cmath>
#include <cudf_spark/ops/agg_window.hpp>
#include <cudf_spark/ops/join_chain.hpp>
#include <cudf_spark/ops/subgraph_executor.hpp>
#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <map>
#include <numeric>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <set>
namespace cudf_spark::ops {
namespace {
struct Stateful : cudf::test::BaseFixture {
  using ints = cudf::test::fixed_width_column_wrapper<int>;
  ExecContext c;
  ColumnHandle col(cudf::column_view v) { return ColumnHandle::from_flat({}, v); }
  std::vector<int> host(SelectionVector const& v)
  {
    std::vector<int> h(v.indices.size());
    CUDF_CUDA_TRY(cudaMemcpyAsync(h.data(), v.indices.data(), v.indices.size_bytes(),
                                  cudaMemcpyDeviceToHost, c.stream.get()));
    c.stream.sync();
    return h;
  }
};
TEST_F(Stateful, CompositeKeys)
{
  using decimal = cudf::test::fixed_point_column_wrapper<__int128_t>;
  __int128_t large = __int128_t(1) << 80;
  decimal amounts({large, large, large, large, large + 1, large, large}, numeric::scale_type{-3});
  cudf::test::strings_column_wrapper names({"a", "a", "b", "b", "b", "b", "a"},
                                           {1, 1, 1, 1, 1, 0, 0});
  cudf::test::fixed_width_column_wrapper<double> values{
      -0., 0., std::nan("1"), -std::nan("2"), std::nan("3"), 1., 1.};
  ints scores{5, 6, 8, 3, 9, 1, 7};
  BatchView b(7, {col(amounts), col(names), col(values), col(scores)});
  JoinStep join{0, {0, 1, 2}, b, {0, 1, 2}};
  auto result = JoinChain::run(b, {&join, 1}, c);
  EXPECT_EQ(result.count, 9);
  EXPECT_EQ(result.filters[0].element(0, c.stream).non_nulls, 5);
  auto left = host(result.selection(0)), right = host(result.selection(1));
  for (size_t j = 0; j < left.size(); ++j) EXPECT_EQ(left[j] / 2, right[j] / 2);
  int keys[]{0, 1, 2};
  auto fk = AggWindow::pre_join(b, keys, 3, c);
  ASSERT_EQ(fk.count, 4);
  std::multiset<int64_t> totals;
  for (int j = 0; j < fk.count; ++j) {
    auto row = fk.rows.element(j, c.stream);
    totals.insert(row.sum);
    EXPECT_EQ(row.null_mask, row.representative >= 5 ? 2 : 0);
  }
  EXPECT_EQ(totals, (std::multiset<int64_t>{8, 9, 11, 11}));
  auto roll = AggWindow::rollup(b, keys, 3, c);
  ASSERT_EQ(roll.count, 16);
  std::map<int, int> sums;
  for (int j = 0; j < roll.count; ++j) {
    auto row = roll.rows.element(j, c.stream);
    sums[row.grouping_id] += row.sum;
  }
  EXPECT_EQ(sums, (std::map<int, int>{{0, 39}, {1, 39}, {3, 39}, {7, 39}}));
  auto top = host(AggWindow::top_k(b, keys, 3, 1, c).selection());
  std::sort(top.begin(), top.end());
  EXPECT_EQ(top, (std::vector<int>{1, 2, 4, 6}));
  JoinStep invalid{0, {0, 1}, b, {1, 0}};
  EXPECT_THROW(JoinChain::run(b, {&invalid, 1}, c), cudf::logic_error);
}
TEST_F(Stateful, FilterStats)
{
  ints k({-7, 0, 9, 9, 100}, {1, 1, 1, 1, 0});
  auto stats = build_filter_stats({5, {col(k)}}, 0, c).element(0, c.stream);
  EXPECT_EQ(stats.minimum, -7);
  EXPECT_EQ(stats.maximum, 9);
  EXPECT_EQ(stats.non_nulls, 4);
  EXPECT_EQ(stats.overflow, 0);
  std::set<int> small;
  for (auto v : stats.small_in_values)
    if (v != UINT64_MAX) small.insert(int(v));
  EXPECT_EQ(small, (std::set<int>{-7, 0, 9}));
  // Spark 3.5.5 BloomFilter.create(45000L,262144L), putLong(-7), putLong(0),
  // putLong(9), writeTo. Compare every byte after the 12-byte V1 header.
  std::map<int, int> expected{{651, 8},     {3085, 8},    {7612, 64}, {8938, 32},
                              {15532, 128}, {16296, 128}, {16669, 4}, {22786, 1},
                              {23809, 16},  {24385, 128}, {29522, 8}, {32102, 2}};
  auto bytes = reinterpret_cast<uint8_t const*>(stats.bloom.bits);
  for (size_t i = 0; i < sizeof(stats.bloom); ++i)
    ASSERT_EQ(bytes[i], expected.count(i) ? expected.at(i) : 0);
}
TEST_F(Stateful, LargeFilterStats)
{
  std::vector<int> keys(262147);
  for (size_t i = 0; i < keys.size(); ++i) keys[i] = int(i % 31) - 15;
  keys.back() = 1000;
  ints large(keys.begin(), keys.end());
  ints small(keys.begin(), keys.begin() + 31);
  auto actual = build_filter_stats({int(keys.size()), {col(large)}}, 0, c).element(0, c.stream);
  EXPECT_EQ(actual.minimum, -15);
  EXPECT_EQ(actual.maximum, 1000);
  EXPECT_EQ(actual.non_nulls, int(keys.size()));
  EXPECT_EQ(actual.overflow, 0);
  std::set<int> distinct;
  for (auto value : actual.small_in_values) distinct.insert(int(value));
  EXPECT_EQ(distinct.size(), 32u);
  EXPECT_EQ(*distinct.rbegin(), 1000);
  auto reference = build_filter_stats({31, {col(small)}}, 0, c).element(0, c.stream);
  ints extra{1000};
  auto last = build_filter_stats({1, {col(extra)}}, 0, c).element(0, c.stream);
  for (int i = 0; i < SparkBloomFilter::words; ++i)
    ASSERT_EQ(actual.bloom.bits[i], reference.bloom.bits[i] | last.bloom.bits[i]);
}

TEST_F(Stateful, DeferredChain)
{
  ints a({1, 2, 1, 3}, {1, 1, 1, 0}), b{1, 1, 2, 3}, next{5, 7, 6, 7}, d{7, 5, 7};
  ints selected{2, 1, 3};
  BatchView first(4, {col(a)}, {{cudf::column_view(selected).data<int>(), 3}, {}});
  JoinStep stages[] = {{0, 0, {4, {col(b), col(next)}}, 0}, {1, 1, {3, {col(d)}}, 0}};
  auto result = JoinChain::run(first, stages, c);
  ASSERT_EQ(result.count, 3);
  auto x = host(result.selection(0)), y = host(result.selection(1)), z = host(result.selection(2));
  std::multiset<std::array<int, 3>> actual;
  for (int i = 0; i < 3; ++i) actual.insert({x[i], y[i], z[i]});
  EXPECT_EQ(actual, (std::multiset<std::array<int, 3>>{{2, 0, 1}, {2, 1, 0}, {2, 1, 2}}));
  EXPECT_EQ(result.filters.at(1).element(0, c.stream).maximum, 7);
}
TEST_F(Stateful, Partials)
{
  ints a{1, 1, 1, 2, 2, 2}, b{1, 1, 2, 3, 3, 3}, v({4, -1, 6, 8, 4, 1}, {1, 1, 1, 0, 1, 1});
  BatchView input(6, {col(a), col(b), col(v)});
  auto fk = AggWindow::pre_join(input, 0, 2, c);
  ASSERT_EQ(fk.count, 2);
  for (int i = 0; i < fk.count; ++i) {
    auto s = fk.rows.element(i, c.stream);
    EXPECT_EQ(s.sum, s.first == 1 ? 9 : 5);
    EXPECT_EQ(s.non_nulls, s.first == 1 ? 3 : 2);
  }
  auto roll = AggWindow::rollup(input, 0, 1, 2, c);
  ASSERT_EQ(roll.count, 9);
  std::map<int, int> totals;
  for (int i = 0; i < roll.count; ++i) {
    auto s = roll.rows.element(i, c.stream);
    totals[s.grouping_id] += s.sum;
  }
  EXPECT_EQ(totals, (std::map<int, int>{{0, 14}, {1, 14}, {3, 14}}));
  auto top = AggWindow::top_k(input, 0, 2, 2, c);
  auto winners = host(top.selection());
  std::sort(winners.begin(), winners.end());
  EXPECT_EQ(winners, (std::vector<int>{0, 2, 4, 5}));
}
TEST_F(Stateful, WindowOracle)
{
  constexpr int n = 10003;
  std::vector<int> keys(n), scores(n), ids(n);
  std::map<int, std::vector<int>> reference;
  for (int i = 0; i < n; ++i) {
    keys[i] = i % 53;
    scores[i] = (i % 31) - 15;
    ids[i] = n - i - 1;
  }
  for (auto i : ids) reference[keys[i]].push_back(i);
  std::vector<int> expected;
  for (auto& [key, rows] : reference) {
    std::stable_sort(rows.begin(), rows.end(), [&](int x, int y) { return scores[x] > scores[y]; });
    expected.insert(expected.end(), rows.begin(), rows.begin() + 3);
  }
  ints a(keys.begin(), keys.end()), b(scores.begin(), scores.end()), r(ids.begin(), ids.end());
  auto result = AggWindow::top_k({n, {col(a), col(b)}, {{cudf::column_view(r).data<int>(), n}, {}}},
                                 0, 1, 3, c);
  auto actual = host(result.selection());
  std::sort(actual.begin(), actual.end());
  std::sort(expected.begin(), expected.end());
  EXPECT_EQ(actual, expected);
}
struct Hook : MemoryReservationHook {
  size_t limit = 64, held = 0;
  size_t reserve(MemoryEstimate const& plan, cuda::stream_ref) override
  {
    return held = std::min(limit, plan.min_scratch_bytes);
  }
  void release(size_t bytes, cuda::stream_ref) noexcept override { held -= bytes; }
};
TEST_F(Stateful, Scratch)
{
  Hook hook;
  ExecContext c;
  c.reservation_hook = &hook;
  std::byte* base = nullptr;
  SubgraphNode stages[] = {{41, 3,
                            [&](auto bytes, ExecContext&) {
                              base = bytes.data();
                              EXPECT_EQ(bytes.size(), 41u);
                            }},
                           {64, 5, [&](auto bytes, ExecContext&) {
                              EXPECT_EQ(bytes.data(), base);
                              EXPECT_EQ(bytes.size(), 64u);
                            }}};
  auto plan = SubgraphExecutor::estimate(stages);
  EXPECT_EQ(plan.min_scratch_bytes, 64u);
  EXPECT_EQ(plan.estimated_output_bytes, 8u);
  SubgraphExecutor::execute(stages, c);
  EXPECT_EQ(hook.held, 0u);
  hook.limit = 63;
  EXPECT_THROW(SubgraphExecutor::execute(stages, c), cudf::logic_error);
  EXPECT_EQ(hook.held, 0u);
  EXPECT_EQ(JoinChain::estimate(8, 3).min_scratch_bytes, 64u);
  EXPECT_EQ(AggWindow::window_estimate(3, 2).min_scratch_bytes, 124u);
}

TEST_F(Stateful, DISABLED_StatsLatency)
{
  rmm::mr::cuda_async_memory_resource pool;
  ExecContext c;
  c.mr = pool;
  for (int n : {100000, 1000000}) {
    std::vector<int> values(n);
    std::iota(values.begin(), values.end(), -123);
    ints keys(values.begin(), values.end());
    BatchView batch(n, {col(keys)});
    std::vector<double> samples;
    for (int trial = 0; trial < 55; ++trial) {
      c.stream.sync();
      auto start = std::chrono::steady_clock::now();
      auto stats = build_filter_stats(batch, 0, c);
      c.stream.sync();
      if (trial >= 4)
        samples.push_back(
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start)
                .count());
      if (trial == 0) {
        auto result = stats.element(0, c.stream);
        EXPECT_EQ(result.non_nulls, n);
        EXPECT_EQ(result.maximum, n - 124);
        EXPECT_EQ(result.overflow, 1);
      }
    }
    std::sort(samples.begin(), samples.end());
    std::cout << "Build stats rows " << n << " median us " << samples[25] << " p95 us "
              << samples[48] << std::endl;
  }
}
} // namespace
} // namespace cudf_spark::ops

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

#include <cudf_spark/conditionals.hpp>
#include <cudf_spark/exception_with_row_index.hpp>

#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>

#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numeric>
#include <string_view>
#include <vector>

namespace {
using namespace cudf_spark::conditionals;
template <typename T>
using Column = cudf::test::fixed_width_column_wrapper<T>;

TEST(Conditionals, InputViews) {
  Column<int32_t> values{1, 2};
  cudf::numeric_scalar<int32_t> scalar{42};
  cudf::test::strings_column_wrapper strings{"abc", ""};
  EXPECT_EQ(Input(values).size, 2);
  EXPECT_EQ(Input(strings).type().id(), cudf::type_id::STRING);
  EXPECT_THROW(Input(scalar, -1), std::invalid_argument);
#if __has_include(<cudf_spark/data/batch_view.hpp>)
  auto flat = cudf_spark::ColumnHandle::from_flat({cudf_spark::LogicalKind::INT32}, values);
  EXPECT_EQ(input(flat).size, 2);
  auto shared     = std::make_shared<cudf::numeric_scalar<int32_t>>(42);
  auto constant   = cudf_spark::ColumnHandle::from_constant(flat.logical_type(), shared, 2);
  auto dictionary = cudf_spark::ColumnHandle::from_dictionary(
      flat.logical_type(), values, std::make_shared<cudf_spark::ColumnHandle>(flat));
  EXPECT_EQ(input(constant).scalar, shared.get());
  EXPECT_EQ(input(dictionary).indices.size(), 2);
  auto str =
      cudf_spark::ColumnHandle::from_flat({cudf_spark::LogicalKind::STRING, true, true}, strings);
  EXPECT_EQ(input(str).type().id(), cudf::type_id::STRING);
  cudf_spark::ExecContext ctx;
  ctx.default_eval_mode = cudf_spark::EvalMode::ANSI;
  EXPECT_EQ(options(ctx, {}, 2).mode, Mode::ANSI);
  EXPECT_THROW(options(ctx, {nullptr, 2, false}, 2), std::invalid_argument);
#endif
}

void expect(cudf::column_view actual, cudf::column_view expected) {
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(actual, expected);
}

template <typename T>
void check_float() {
  constexpr auto nan = std::numeric_limits<T>::quiet_NaN();
  constexpr auto inf = std::numeric_limits<T>::infinity();
  Column<T> a{{nan, nan, inf, -T{0}, -inf, T{2}, T{1}}, {1, 1, 1, 1, 1, 0, 0}};
  Column<T> b{{-nan, inf, nan, T{0}, -inf, T{1}, T{2}}, {1, 1, 1, 1, 1, 0, 1}};
  Input x(a), y(b);
  expect(*is_nan(x), Column<bool>{1, 1, 0, 0, 0, 0, 0});
  expect(*compare(x, y, Predicate::EQUAL_NULL_SAFE), Column<bool>{1, 0, 0, 1, 1, 1, 0});
  expect(*compare(x, y, Predicate::EQUAL),
         Column<bool>{{1, 0, 0, 1, 1, 0, 0}, {1, 1, 1, 1, 1, 0, 0}});
  expect(*compare(x, y, Predicate::GREATER),
         Column<bool>{{0, 1, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 0, 0}});
  cudf::numeric_scalar<T> null_value{0, false}, match{nan};
  expect(*in_list(x, std::array{Input(null_value, 7), Input(match, 7)}),
         Column<bool>{{1, 1, 0, 0, 0, 0, 0}, {1, 1, 0, 0, 0, 0, 0}});
  expect(*in_list(x, {}), Column<bool>{0, 0, 0, 0, 0, 0, 0});
}

TEST(Conditionals, SparkOrdering) {
  check_float<float>();
  check_float<double>();
}

template <typename T>
void check_shift() {
  using U             = std::conditional_t<sizeof(T) == 8, int64_t, int32_t>;
  constexpr int width = 8 * sizeof(U);
  Column<T> values{{-1, 1, -2, 7, -1}, {1, 1, 1, 1, 0}};
  Column<int32_t> distances{{-1, width, width + 1, 3, 1}, {1, 1, 1, 0, 1}};
  Input x(values), y(distances);
  expect(*shift(x, y, Shift::LEFT, {nullptr, Mode::ANSI}),
         Column<U>{{std::numeric_limits<U>::min(), U{1}, U{-4}, U{0}, U{0}}, {1, 1, 1, 0, 0}});
  expect(*shift(x, y, Shift::RIGHT), Column<U>{{-1, 1, -1, 0, 0}, {1, 1, 1, 0, 0}});
  expect(*shift(x, y, Shift::UNSIGNED_RIGHT),
         Column<U>{{U{1}, U{1}, std::numeric_limits<U>::max(), U{0}, U{0}}, {1, 1, 1, 0, 0}});
}

TEST(Conditionals, MaskedShifts) {
  check_shift<int8_t>();
  check_shift<int16_t>();
  check_shift<int32_t>();
  check_shift<int64_t>();
}

template <typename Decimal>
void check_decimal() {
  using Rep = typename Decimal::rep;
  using Dec = cudf::test::fixed_point_column_wrapper<Rep>;
  numeric::scale_type scale{-3};
  auto const max = std::numeric_limits<Rep>::max();
  Dec d{{-1, max, 2}, {true, true, false}, scale};
  cudf::fixed_point_scalar<Decimal> scalar(0, scale);
  Input a(d), b(scalar, 3);
  expect(*compare(a, b, Predicate::LESS), Column<bool>{{1, 0, 0}, {1, 1, 0}});
  expect(*coalesce(std::array{a, b}), Dec{{-1, max, 0}, scale});
  Dec bad{{1, 1, 1}, numeric::scale_type{-4}};
  EXPECT_THROW(compare(a, Input(bad), Predicate::EQUAL), std::invalid_argument);
}

TEST(Conditionals, DecimalWidthsAndScale) {
  check_decimal<numeric::decimal32>();
  check_decimal<numeric::decimal64>();
  check_decimal<numeric::decimal128>();
}

TEST(Conditionals, SlicedDictionary) {
  Column<int32_t> source{{3, 1, 4, 1, 5}, {1, 1, 0, 1, 1}};
  auto encoded = cudf::dictionary::encode(source);
  Input x(cudf::slice(*encoded, {1, 5}).front());
  Input y(cudf::slice(source, {1, 5}).front());
  expect(*compare(x, y, Predicate::EQUAL_NULL_SAFE), Column<bool>{1, 1, 1, 1});
  expect(*coalesce(std::array{x}), y.values);
  Column<int32_t> keys{{100, 8, 7}, {1, 0, 1}};
  Column<int32_t> ids{0, 1, 0, -1, 2};
  Input z(cudf::slice(ids, {1, 5}).front(), cudf::slice(keys, {1, 3}).front());
  expect(*coalesce(std::array{z}, {nullptr, Mode::TRY}),
         Column<int32_t>{{7, 0, 0, 0}, {1, 0, 0, 0}});
  try {
    coalesce(std::array{z}, {nullptr, Mode::ANSI});
    FAIL();
  } catch (cudf_spark_jni::exception_with_row_index const& e) { EXPECT_EQ(e.get_row_index(), 2); }
}

TEST(Conditionals, StringsAndNullPredicate) {
  using Strings = cudf::test::strings_column_wrapper;
  Strings s{{"skip", "", "雪", "hi", "x"}, {1, 1, 1, 1, 0}};
  Input a(cudf::slice(s, {1, 5}).front());
  cudf::string_scalar other("else");
  Input b(other, 4);
  Column<bool> test{{1, 1, 1, 1}, {1, 1, 0, 1}};
  expect(*if_then(Input(test), a, b), Strings{{"", "雪", "else", ""}, {1, 1, 1, 0}});
  expect(*compare(a, b, Predicate::GREATER), Column<bool>{{0, 1, 1, 0}, {1, 1, 1, 0}});
  expect(*coalesce(std::array{a, b}), Strings{"", "雪", "hi", "else"});
}

TEST(Conditionals, LazyErrors) {
  Column<int32_t> a{{1, 2, 3, 4, 5}, {1, 1, 0, 1, 1}}, b{6, 7, 8, 9, 10};
  Column<bool> test{0, 1, 1, 0, 0};
  Column<uint32_t> active{0b11110}, errors{0b10111};
  auto mask = [](cudf::column_view v) { return v.data<uint32_t>(); };
  Input x(a), y(b), p(test);
  y.errors = mask(errors);
  Options opts{mask(active), Mode::ANSI};
  try {
    if_then(p, x, y, opts);
    FAIL();
  } catch (cudf_spark_jni::exception_with_row_index const& e) { EXPECT_EQ(e.get_row_index(), 4); }
  expect(*case_when(std::array{p}, std::array{x}, opts),
         Column<int32_t>{{0, 2, 0, 0, 0}, {0, 1, 0, 0, 0}});
  expect(*in_list(x, std::array{x, y}, opts), Column<bool>{{0, 1, 0, 1, 1}, {0, 1, 0, 1, 1}});
  opts.mode = Mode::TRY;
  expect(*if_then(p, x, y, opts), Column<int32_t>{{0, 2, 0, 9, 0}, {0, 1, 0, 1, 0}});
  opts.mode = Mode::LEGACY;
  expect(*if_then(p, x, y, opts), Column<int32_t>{{0, 2, 0, 9, 10}, {0, 1, 0, 1, 1}});
  opts.mode = Mode::ANSI;
  expect(*coalesce(std::array{Input(b), y}, opts),
         Column<int32_t>{{0, 7, 8, 9, 10}, {0, 1, 1, 1, 1}});
}

TEST(Conditionals, EmptyAndValidation) {
  Column<int32_t> empty{}, one{1};
  EXPECT_EQ(coalesce(std::array{Input(empty)})->size(), 0);
  EXPECT_THROW(coalesce({}), std::invalid_argument);
  EXPECT_THROW(case_when({}, {}), std::invalid_argument);
  EXPECT_THROW(is_nan(Input(one)), std::invalid_argument);
  EXPECT_THROW(compare(Input(one), Input(empty), Predicate::EQUAL), std::invalid_argument);
}

TEST(Conditionals, DenseSlicedFirstMatch) {
  Column<bool> first{0, 1, 0, 0}, second{1, 1, 0};
  Column<int64_t> a{0, 1, 2, 3}, b{4, 5, 6}, c{7, 8, 9};
  auto p      = Input(cudf::slice(first, {1, 4}).front());
  auto x      = Input(cudf::slice(a, {1, 4}).front());
  auto result = case_when(std::array{p, Input(second)}, std::array{x, Input(b), Input(c)});
  EXPECT_FALSE(result->nullable());
  expect(*result, Column<int64_t>{1, 5, 9});
}

constexpr int rows = 10'000'000;

uint32_t mix(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

// Run with CUDF_SPARK_BENCHMARK=1 on an otherwise idle GPU. Both paths use
// the same inputs and CUDA pool. Count live output and scratch bytes, excluding
// preallocated inputs and unused capacity retained by the pool.
TEST(Conditionals, CaseWhenBenchmark) {
  auto const setting = std::getenv("CUDF_SPARK_BENCHMARK");
  if (!setting || std::string_view(setting) != "1") { GTEST_SKIP() << "Opt-in performance gate"; }
  constexpr int branches = 16;
  std::vector<std::unique_ptr<cudf::column>> storage;
  std::vector<Input> tests, values;
  std::vector<int8_t> flags(rows);
  std::vector<int64_t> data(rows);
  for (int j = 0; j <= branches; ++j) {
    if (j < branches) {
      for (int i = 0; i < rows; ++i) { flags[i] = (mix(i + j * rows) & 3) == 0; }
      storage.push_back(Column<bool>(flags.begin(), flags.end()).release());
      tests.emplace_back(storage.back()->view());
    }
    std::iota(data.begin(), data.end(), int64_t{j} * rows);
    storage.push_back(Column<int64_t>(data.begin(), data.end()).release());
    values.emplace_back(storage.back()->view());
  }
  ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
  rmm::cuda_stream stream;
  rmm::mr::statistics_resource_adaptor stats{rmm::mr::cuda_async_memory_resource{}};
  Options opts{nullptr, Mode::LEGACY, stream, stats};
  auto fused    = [&] { return case_when(tests, values, opts); };
  auto stitched = [&] {
    std::unique_ptr<cudf::column> output;
    auto rhs = values.back().values;
    for (int j = branches - 1; j >= 0; --j) {
      output = cudf::copy_if_else(values[j].values, rhs, tests[j].values, opts.stream,
                                  cudf::memory_resources{stats, stats});
      rhs    = output->view();
    }
    return output;
  };
  {
    auto a = fused();
    auto b = stitched();
    opts.stream.sync();
    expect(*a, *b);
  }

  cudaEvent_t start{}, stop{};
  ASSERT_EQ(cudaEventCreate(&start), cudaSuccess);
  ASSERT_EQ(cudaEventCreate(&stop), cudaSuccess);
  auto measure = [&](auto& fn, auto& samples, int64_t& peak) {
    stats.push_counters();
    ASSERT_EQ(cudaEventRecord(start, opts.stream.get()), cudaSuccess);
    auto result = fn();
    ASSERT_EQ(cudaEventRecord(stop, opts.stream.get()), cudaSuccess);
    ASSERT_EQ(cudaEventSynchronize(stop), cudaSuccess);
    float ms{};
    ASSERT_EQ(cudaEventElapsedTime(&ms, start, stop), cudaSuccess);
    samples.push_back(ms);
    result.reset();
    auto const bytes = stats.pop_counters().first;
    EXPECT_EQ(bytes.value, 0);
    peak = std::max(peak, bytes.peak);
  };
  std::vector<float> fast, base;
  int64_t fused_peak{}, base_peak{};
  for (int i = 0; i < 21; ++i) {
    if (i % 2) { measure(stitched, base, base_peak); }
    measure(fused, fast, fused_peak);
    if (!(i % 2)) { measure(stitched, base, base_peak); }
  }
  ASSERT_EQ(cudaEventDestroy(start), cudaSuccess);
  ASSERT_EQ(cudaEventDestroy(stop), cudaSuccess);
  auto median = [](auto& samples) {
    std::sort(samples.begin(), samples.end());
    return samples.at(samples.size() / 2);
  };
  auto const a = median(fast);
  auto const b = median(base);
  std::cout << "rows=" << rows << " branches=" << branches << " fused_ms=" << a
            << " stitched_ms=" << b << " speedup=" << b / a << " fused_bytes=" << fused_peak
            << " stitched_bytes=" << base_peak << std::endl;
  EXPECT_GE(b / a, 4.9);
  EXPECT_GT(fused_peak, 0);
  EXPECT_LT(fused_peak, base_peak);
}
// Check physical data (including zero fill under nulls), validity and the
// stored null count against a scalar CPU oracle at every logical row.
template <typename T, typename Oracle>
void verify(cudf::column_view actual, Oracle oracle) {
  ASSERT_EQ(actual.size(), rows);
  ASSERT_EQ(cudf::size_of(actual.type()), sizeof(T));
  ASSERT_TRUE(actual.nullable());
  std::vector<T> data(rows);
  std::vector<uint32_t> mask(rows / 32);
  ASSERT_EQ(cudaMemcpy(data.data(), actual.head(), rows * sizeof(T), cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(mask.data(), actual.null_mask(), mask.size() * sizeof(uint32_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  int nulls = 0;
  for (int i = 0; i < rows; ++i) {
    auto [value, valid] = oracle(i);
    nulls += !valid;
    bool const bit = (mask[i / 32] >> (i % 32)) & 1;
    if (bit != valid || data[i] != (valid ? static_cast<T>(value) : T{})) {
      FAIL() << "Mismatch at row " << i << " valid=" << bit << " expected=" << valid
             << " value=" << +data[i] << " expected=" << +value;
    }
  }
  EXPECT_EQ(nulls, actual.null_count());
}

TEST(Conditionals, AdversarialParity10M) {
  constexpr int offset = 13;
  constexpr int count  = rows + offset;
  constexpr double inf = std::numeric_limits<double>::infinity();
  constexpr double nan = std::numeric_limits<double>::quiet_NaN();
  constexpr double lookup[]{-inf,
                            inf,
                            0.,
                            -0.,
                            nan,
                            -nan,
                            1.,
                            -1.,
                            1.e-300,
                            1.e300,
                            std::bit_cast<double>(uint64_t{0x7ff8000000005678})};
  std::vector<double> x(count), y(count);
  std::vector<int32_t> ids(count), distances(count);
  std::vector<int8_t> xv(count), yv(count);
  std::vector<uint32_t> active(rows / 32), errors(rows / 32);
  for (int i = 0; i < count; ++i) {
    auto const h = mix(i);
    x[i]         = lookup[h % std::size(lookup)];
    y[i]         = lookup[(h >> 8) % std::size(lookup)];
    ids[i]       = h % 5;
    distances[i] = std::bit_cast<int32_t>(mix(h));
    xv[i]        = i % 17 != 0;
    yv[i]        = i % 13 != 0;
    if (i < rows) {
      if (i % 7 && (h & 31)) { active[i / 32] |= 1u << (i % 32); }
      if (i % 7919 == 0 || i == rows - 1) { errors[i / 32] |= 1u << (i % 32); }
    }
  }
  auto enabled = [&](int i) { return bool(active[i / 32] & (1u << (i % 32))); };
  auto failed  = [&](int i) { return bool(errors[i / 32] & (1u << (i % 32))); };
  auto equal   = [](double a, double b) { return (std::isnan(a) && std::isnan(b)) || a == b; };
  Column<uint32_t> act(active.begin(), active.end()), err(errors.begin(), errors.end());
  Options opts{cudf::column_view(act).data<uint32_t>(), Mode::TRY};
  Column<double> a(x.begin(), x.end(), xv.begin()), b(y.begin(), y.end(), yv.begin());
  auto slice = [](cudf::column_view col) { return cudf::slice(col, {offset, count}).front(); };
  Input left(slice(a)), right(slice(b));
  auto result = compare(left, right, Predicate::EQUAL_NULL_SAFE, opts);
  verify<uint8_t>(*result, [&](int i) {
    int j = i + offset;
    return std::pair{xv[j] == yv[j] && (!xv[j] || equal(x[j], y[j])), enabled(i)};
  });
  cudf::numeric_scalar<double> constant{nan};
  auto member = in_list(left, std::array{right, Input(constant, rows)}, opts);
  verify<uint8_t>(*member, [&](int i) {
    int j      = i + offset;
    bool match = std::isnan(x[j]) || (yv[j] && equal(x[j], y[j]));
    return std::pair{match, enabled(i) && xv[j] && (match || yv[j])};
  });

  constexpr int64_t keys[]{INT64_MIN, INT64_MAX, -1, 0, 123456789};
  Column<int64_t> key_col(std::begin(keys), std::end(keys));
  Column<int32_t> index_col(ids.begin(), ids.end(), xv.begin());
  Column<int32_t> dist_col(distances.begin(), distances.end(), yv.begin());
  Input dict(slice(index_col), key_col);
  auto shifted = shift(dict, Input(slice(dist_col)), Shift::UNSIGNED_RIGHT, opts);
  auto bits    = [&](int j) { return uint64_t(keys[ids[j]]) >> (uint32_t(distances[j]) % 64); };
  verify<uint64_t>(*shifted, [&](int i) {
    int j = i + offset;
    return std::pair{bits(j), enabled(i) && xv[j] && yv[j]};
  });

  auto fallback = coalesce(std::array{Input(*shifted), dict}, opts);
  verify<uint64_t>(*fallback, [&](int i) {
    int j = i + offset;
    return std::pair{yv[j] ? bits(j) : uint64_t(keys[ids[j]]), enabled(i) && xv[j]};
  });
  dict.errors = cudf::column_view(err).data<uint32_t>();
  auto pred   = is_nan(right, opts);
  std::array tests{Input(*member), Input(*pred)};
  std::array values{Input(*shifted), dict, Input(*fallback)};
  auto selected = case_when(tests, values, opts);
  int first     = rows;
  verify<uint64_t>(*selected, [&](int i) {
    int j             = i + offset;
    bool const match  = xv[j] && (std::isnan(x[j]) || (yv[j] && equal(x[j], y[j])));
    bool const second = yv[j] && std::isnan(y[j]);
    bool valid        = enabled(i) && xv[j];
    if (match) { return std::pair{bits(j), valid && yv[j]}; }
    if (second) {
      if (enabled(i) && failed(i)) { first = std::min(first, i); }
      return std::pair{uint64_t(keys[ids[j]]), valid && !failed(i)};
    }
    return std::pair{yv[j] ? bits(j) : uint64_t(keys[ids[j]]), valid};
  });
  ASSERT_LT(first, rows);
  opts.mode = Mode::ANSI;
  try {
    case_when(tests, values, opts);
    FAIL() << "Expected a selected child failure";
  } catch (cudf_spark_jni::exception_with_row_index const& e) {
    EXPECT_EQ(first, e.get_row_index());
    std::cout << "rows=" << rows << " first_active_error=" << first << std::endl;
  }
}
}  // namespace

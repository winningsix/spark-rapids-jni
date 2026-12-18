// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

#include <cudf_spark/arithmetic.hpp>
#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/round_float.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf_test/column_utilities.hpp>
#include <rmm/device_scalar.hpp>
#include <limits>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>

namespace {
using namespace cudf_spark;
struct ArithmeticTest : cudf::test::BaseFixture {};

TEST_F(ArithmeticTest, DecimalStorage)
{
  LogicalType type{LogicalKind::DECIMAL};
  type.scale = -3;
  for (auto [precision, id] :
       {std::pair{9, cudf::type_id::DECIMAL32}, std::pair{18, cudf::type_id::DECIMAL64},
        std::pair{38, cudf::type_id::DECIMAL128}}) {
    type.precision = precision;
    auto storage = type.to_physical_cudf_type();
    EXPECT_EQ(storage.id(), id);
    EXPECT_EQ(storage.scale(), 3);
  }
}

using Op = ArithmeticOp;
using Kind = LogicalKind;
template <class T>
using Col = cudf::test::fixed_width_column_wrapper<T>;
template <class T>
using Dec = cudf::test::fixed_point_column_wrapper<T>;
using Scale = numeric::scale_type;
using I = __int128_t;
LogicalType decimal(int p, int s)
{
  LogicalType t{Kind::DECIMAL};
  t.precision = p;
  t.scale = s;
  return t;
}
ExecContext context(EvalMode mode)
{
  ExecContext ctx;
  ctx.default_eval_mode = mode;
  return ctx;
}
template <class F>
void expect_row(int row, F fn)
{
  try {
    fn();
    FAIL() << "Expected row error";
  } catch (exception_with_row_index const& e) {
    EXPECT_EQ(row, e.get_row_index());
  }
}
template <class T>
void integral_cases(Kind kind)
{
  LogicalType t{kind};
  auto min = std::numeric_limits<T>::min();
  auto max = std::numeric_limits<T>::max();
  Col<T> x({min, max, T(25), T(-35), T(0)});
  auto a = ColumnHandle::from_flat(t, x);
  auto b = ColumnHandle::from_constant(t, std::make_shared<cudf::numeric_scalar<T>>(1), a.size());
  auto tr = context(EvalMode::TRY);
  auto ansi = context(EvalMode::ANSI);
  expect_row(1, [&] { arithmetic(Op::ADD, a, b, t, ansi); });
  expect_row(0, [&] { arithmetic(Op::NEGATE, a, t, 0, ansi); });
  expect_row(0, [&] { arithmetic(Op::SUBTRACT, a, b, t, ansi); });
  Col<T> expected({static_cast<T>(min + 1), min, T(26), T(-34), T(1)});
  auto add = arithmetic(Op::ADD, a, b, t);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(add.flat_view(), expected);
  auto abs = arithmetic(Op::ABS, a, t, 0, tr);
  EXPECT_EQ(1, abs.flat_view().null_count());
  auto round = arithmetic(Op::BROUND, a, t, -1, tr);
  Col<T> ties({20, -40});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(cudf::slice(round.flat_view(), {2, 4})[0], ties);
  auto zero = arithmetic(Op::ROUND, a, t, INT_MIN, ansi);
  Col<T> zeros({0, 0, 0, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(zero.flat_view(), zeros);
}

TEST_F(ArithmeticTest, SignedBoundaries)
{
  integral_cases<int8_t>(Kind::INT8);
  integral_cases<int16_t>(Kind::INT16);
  integral_cases<int32_t>(Kind::INT32);
  integral_cases<int64_t>(Kind::INT64);
  Col<int64_t> vals({int64_t(5000000000000000000LL), INT64_MAX, INT64_MIN});
  LogicalType t{Kind::INT64};
  auto a = ColumnHandle::from_flat(t, vals);
  auto ansi = context(EvalMode::ANSI);
  expect_row(1, [&] { arithmetic(Op::BROUND, a, t, -19, ansi); });
  expect_row(0, [&] { arithmetic(Op::ROUND, a, t, -19, ansi); });
  auto b = ColumnHandle::from_constant(t, std::make_shared<cudf::numeric_scalar<int64_t>>(-1), 3);
  expect_row(2, [&] { arithmetic(Op::INTEGER_DIVIDE, a, b, t, ansi); });
  Col<int32_t> large({INT32_MAX});
  expect_row(0, [&] { cudf_spark_jni::round(large, -7, cudf::rounding_method::HALF_UP, true); });
}

TEST_F(ArithmeticTest, SliceDictionaryConstantAndActiveMask)
{
  LogicalType t{Kind::INT32};
  Col<int32_t> input({0, INT_MAX, INT_MAX, -12, INT_MAX, 4, INT_MAX, 0}, {1, 1, 0, 1, 1, 1, 1, 1});
  auto dict = cudf::dictionary::encode(input);
  auto view = cudf::slice(dict->view(), {1, 7})[0];
  auto a = ColumnHandle::from_flat(t, view);
  auto two = ColumnHandle::from_constant(t, std::make_shared<cudf::numeric_scalar<int32_t>>(2), 6);
  cudf::bitmask_type word = 0x3e;
  rmm::device_scalar<cudf::bitmask_type> bits(word, cudf::get_default_stream());
  ActiveRowMask mask{bits.data(), 6, false};
  auto ansi = context(EvalMode::ANSI);
  expect_row(3, [&] { arithmetic(Op::MULTIPLY, two, a, t, ansi, mask); });
  Col<int32_t> expected({0, 0, -24, 0, 8, 0}, {0, 0, 1, 0, 1, 0});
  auto r = arithmetic(Op::MULTIPLY, a, two, t, context(EvalMode::TRY), mask);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(r.flat_view(), expected);

  Col<int32_t> values({0, INT_MAX, -12, 4});
  Col<int32_t> indices({1, 0, 0, 1, 0, 2, 0}, {1, 1, 0, 1, 1, 1, 1});
  auto keys = ColumnHandle::from_flat(t, cudf::slice(values, {1, 4})[0]);
  auto h = ColumnHandle::from_dictionary(t, cudf::slice(indices, {1, 7})[0],
                                         std::make_shared<ColumnHandle>(keys));
  auto result = arithmetic(Op::MULTIPLY, h, two, t, context(EvalMode::TRY), mask);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(result.flat_view(), expected);
  auto null =
      ColumnHandle::from_constant(t, std::make_shared<cudf::numeric_scalar<int32_t>>(2, false), 6);
  EXPECT_EQ(6, arithmetic(Op::DIVIDE, h, null, {Kind::FLOAT64}, ansi).flat_view().null_count());
  EXPECT_THROW(arithmetic(Op::ADD, h, two, t, ansi, {nullptr, 6, false}), std::invalid_argument);
  EXPECT_THROW(arithmetic(Op::ABS, ColumnHandle::from_flat({Kind::STRING}, values), t),
               std::invalid_argument);
}

TEST_F(ArithmeticTest, FusedLegacyAndPartialWarp)
{
  LogicalType t{Kind::INT8};
  Col<int8_t> values({127, -128, 63, -63, 4, 5});
  auto x = ColumnHandle::from_flat(t, values);
  auto scalar = [&](int8_t v) {
    return ColumnHandle::from_constant(t, std::make_shared<cudf::numeric_scalar<int8_t>>(v), 6);
  };
  auto r = multiply_add_round(x, scalar(2), scalar(5), Op::ROUND, -1);
  Col<int8_t> expected({0, 10, 126, -120, 10, 20});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(r.flat_view(), expected);
  Col<int8_t> empty;
  auto h = ColumnHandle::from_flat(t, empty);
  EXPECT_EQ(0, arithmetic(Op::ADD, h, h, t).size());
}

TEST_F(ArithmeticTest, FloatingRounding)
{
  LogicalType t{Kind::FLOAT64};
  Col<double> exact({0x1p52, -0x1p52, 0x1p53});
  auto unchanged = arithmetic(Op::ROUND, ColumnHandle::from_flat(t, exact), t, 0);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(unchanged.flat_view(), exact);
  Col<double> values(
      {1.005, 2.675, -2.675, 1.125, -1.125, double(INFINITY), -double(INFINITY), double(NAN)});
  auto a = ColumnHandle::from_flat(t, values);
  Col<double> up(
      {1.01, 2.68, -2.68, 1.13, -1.13, double(INFINITY), -double(INFINITY), double(NAN)});
  Col<double> even(
      {1., 2.68, -2.68, 1.12, -1.12, double(INFINITY), -double(INFINITY), double(NAN)});
  auto u = arithmetic(Op::ROUND, a, t, 2);
  auto e = arithmetic(Op::BROUND, a, t, 2);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(u.flat_view(), up);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(e.flat_view(), even);
  LogicalType f{Kind::FLOAT32};
  Col<float> x({-5.5f, 1.5f, 2.5f}), y({2.f, 0.f, 2.f});
  auto h = ColumnHandle::from_flat(f, x), k = ColumnHandle::from_flat(f, y);
  expect_row(1, [&] { arithmetic(Op::DIVIDE, h, k, f, context(EvalMode::ANSI)); });
  auto p = arithmetic(Op::PMOD, h, k, f);
  Col<float> mod({0.5f, 0.f, 0.5f}, {1, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(p.flat_view(), mod);
}

TEST_F(ArithmeticTest, MakeAndUnscale)
{
  LogicalType l{Kind::INT64};
  Dec<I> wide({I(INT64_MIN), I(INT64_MAX), I(INT64_MAX) + 1, I(INT64_MIN) - 1}, Scale{-2});
  auto w = ColumnHandle::from_flat(decimal(38, 2), wide);
  expect_row(2, [&] { arithmetic(Op::UNSCALED_VALUE, w, l, 0, context(EvalMode::ANSI)); });
  auto checked = arithmetic(Op::UNSCALED_VALUE, w, l, 0, context(EvalMode::TRY));
  Col<int64_t> limits({INT64_MIN, INT64_MAX, int64_t(0), int64_t(0)}, {1, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(checked.flat_view(), limits);
  Col<int64_t> longs({-999, 1000, -1000, 0, 1}, {1, 1, 1, 1, 0});
  auto h = ColumnHandle::from_flat(l, longs);
  auto t = decimal(3, 2);
  expect_row(1, [&] { arithmetic(Op::MAKE_DECIMAL, h, t, 0, context(EvalMode::ANSI)); });
  auto d = arithmetic(Op::MAKE_DECIMAL, h, t);
  auto u = arithmetic(Op::UNSCALED_VALUE, d, l);
  Col<int64_t> expected({-999, 0, 0, 0, 0}, {1, 0, 0, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(u.flat_view(), expected);
  for (int p : {18, 38}) {
    auto r = arithmetic(Op::MAKE_DECIMAL, h, decimal(p, -3));
    auto restored = arithmetic(Op::UNSCALED_VALUE, r, l);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(restored.flat_view(), longs);
  }
}

TEST_F(ArithmeticTest, DecimalScaleGap)
{
  I power = 1;
  for (int i = 0; i < 38; ++i) power *= 10;
  Dec<I> x({power - 1, 1, -1, 0}, Scale{38});
  Dec<I> y({-1, -1, 1, power - 1}, Scale{-38});
  auto fine = decimal(38, 38);
  auto f = ColumnHandle::from_flat(fine, y);
  auto square = arithmetic(Op::MULTIPLY, f, f, fine);
  Dec<I> squares({0, 0, 0, power - 2}, Scale{-38});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(square.flat_view(), squares);
  auto coarse = decimal(38, -38);
  auto a = ColumnHandle::from_flat(coarse, x), b = ColumnHandle::from_flat(decimal(38, 38), y);
  Dec<I> expected({power - 1, 1, -1, 0}, Scale{38});
  auto sum = arithmetic(Op::ADD, a, b, coarse);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(sum.flat_view(), expected);
  auto legacy = cudf::jni::add_decimal128(x, y, 38);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(legacy->get_column(1), expected);
  auto diff = arithmetic(Op::SUBTRACT, a, b, decimal(38, 0));
  EXPECT_EQ(3, diff.flat_view().null_count());
  auto prod = arithmetic(Op::MULTIPLY, a, b, decimal(38, 0));
  Dec<I> products({1 - power, -1, -1, 0}, Scale{0});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(prod.flat_view(), products);
  auto ratio = arithmetic(Op::DIVIDE, b, a, decimal(38, 38));
  EXPECT_EQ(1, ratio.flat_view().null_count());
  auto quotient = arithmetic(Op::DIVIDE, a, b, decimal(38, 38));
  EXPECT_EQ(3, quotient.flat_view().null_count());
}

TEST_F(ArithmeticTest, DecimalRoundingAndDivision)
{
  Dec<int64_t> x({125, -135, 155, -155}, Scale{-2});
  Dec<int32_t> y({2, 2, 0, 2}, Scale{0});
  auto a = ColumnHandle::from_flat(decimal(18, 2), x);
  auto b = ColumnHandle::from_flat(decimal(9, 0), y);
  Dec<int32_t> expected({12, -14, 16, -16}, Scale{-1});
  auto r = arithmetic(Op::BROUND, a, decimal(9, 1), 1);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(r.flat_view(), expected);
  auto q = arithmetic(Op::DIVIDE, a, b, decimal(9, 2));
  Dec<int32_t> answers({63, -68, 0, -78}, {1, 1, 0, 1}, Scale{-2});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(q.flat_view(), answers);
  expect_row(2,
             [&] { arithmetic(Op::INTEGER_DIVIDE, a, b, {Kind::INT64}, context(EvalMode::ANSI)); });
  auto rem = arithmetic(Op::REMAINDER, a, b, decimal(9, 2));
  Dec<int32_t> mod({125, -135, 0, -155}, {1, 1, 0, 1}, Scale{-2});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(rem.flat_view(), mod);
}

using Mask = cudf::bitmask_type;

template <class T>
void check_bytes(ColumnHandle const& h, std::vector<T> const& expected,
                 std::vector<Mask> const& bits, int nulls)
{
  auto v = h.flat_view();
  ASSERT_EQ(v.size(), static_cast<int>(expected.size()));
  ASSERT_EQ(v.null_count(), nulls);
  std::vector<T> actual(v.size());
  std::vector<Mask> valid(bits.size());
  ASSERT_EQ(cudaSuccess,
            cudaMemcpy(actual.data(), v.head(), actual.size() * sizeof(T), cudaMemcpyDeviceToHost));
  ASSERT_EQ(cudaSuccess, cudaMemcpy(valid.data(), v.null_mask(), valid.size() * sizeof(Mask),
                                    cudaMemcpyDeviceToHost));
  auto diff = std::mismatch(expected.begin(), expected.end(), actual.begin());
  ASSERT_TRUE(diff.first == expected.end())
      << "First data mismatch at row " << diff.first - expected.begin();
  auto mask_diff = std::mismatch(bits.begin(), bits.end(), valid.begin());
  ASSERT_TRUE(mask_diff.first == bits.end())
      << "First differing mask word " << mask_diff.first - bits.begin();
}

// The performance assertion is opt-in for a dedicated GPU. The same data
// and byte-for-byte checks also run in regular CTest and under memcheck.
TEST_F(ArithmeticTest, TenMillionFusedParity)
{
  constexpr int n = 10000000;
  constexpr int offset = 13;
  std::vector<int32_t> data(n + offset), expected(n);
  std::vector<uint8_t> valid(data.size(), 1);
  std::vector<Mask> active(n / 32), bits(n / 32);
  int nulls = 0, first_error = n;
  uint32_t seed = 314159;
  for (int i = 0; i < n; ++i) {
    seed = seed * 1664525u + 1013904223u;
    int32_t x = int32_t(seed % 1400000001u) - 700000000;
    // Include overflow of each of the three stages and both signs of ties.
    switch (i % 127) {
      case 0:
        x = INT_MAX;
        break;
      case 1:
        x = INT_MIN;
        break;
      case 2:
        x = 715827882;
        break;
      case 3:
        x = 715827880;
        break;
      case 4:
        x = -7;
        break;
      case 5:
        x = 3;
        break;
    }
    data[i + offset] = x;
    bool live = i % 19 != 0 && i != 2;
    valid[i + offset] = (i % 23 != 1);
    if (live)
      active[i / 32] |= 1u << (i % 32);
    int64_t product = int64_t(x) * 3;
    int64_t sum = product + 6;
    // CPU reference uses exact quotient/remainder, with a signed correction.
    int64_t tens = sum / 10;
    int64_t remainder = std::abs(sum % 10);
    if (remainder > 5 || (remainder == 5 && tens % 2 != 0))
      tens += sum < 0 ? -1 : 1;
    auto fits = [](int64_t v) { return INT_MIN <= v && v <= INT_MAX; };
    bool ok = fits(product) && fits(sum) && fits(tens * 10);
    if (live && valid[i + offset] && !ok)
      first_error = std::min(i, first_error);
    if (live && valid[i + offset] && ok) {
      expected[i] = static_cast<int32_t>(tens * 10);
      bits[i / 32] |= 1u << (i % 32);
    } else
      ++nulls;
  }
  Col<int32_t> x(data.begin(), data.end(), valid.begin());
  Col<Mask> active_col(active.begin(), active.end());
  ActiveRowMask mask{cudf::column_view(active_col).data<Mask>(), n, false};
  LogicalType t{Kind::INT32};
  auto a = ColumnHandle::from_flat(t, cudf::slice(x, {offset, n + offset})[0]);
  auto b = ColumnHandle::from_constant(t, std::make_shared<cudf::numeric_scalar<int32_t>>(3), n);
  auto c = ColumnHandle::from_constant(t, std::make_shared<cudf::numeric_scalar<int32_t>>(6), n);
  auto fused = [&](ExecContext const& ctx) {
    return multiply_add_round(a, b, c, Op::BROUND, -1, ctx, mask);
  };
  auto staged = [&](ExecContext const& ctx) {
    auto p = arithmetic(Op::MULTIPLY, a, b, t, ctx, mask);
    auto s = arithmetic(Op::ADD, p, c, t, ctx);
    p = {};
    return arithmetic(Op::BROUND, s, t, -1, ctx);
  };
  auto ctx = context(EvalMode::TRY);
  check_bytes(fused(ctx), expected, bits, nulls);
  check_bytes(staged(ctx), expected, bits, nulls);
  ASSERT_LT(first_error, n);
  expect_row(first_error, [&] { fused(context(EvalMode::ANSI)); });
  std::cout << "INT32 rows=" << n << " nulls=" << nulls << " first_error=" << first_error << '\n';
  if (!std::getenv("CUDF_SPARK_ARITH_BENCH"))
    return;

  auto peak = [&](auto fn) {
    auto resource = rmm::mr::statistics_resource_adaptor{mr()};
    auto measured = ctx;
    measured.mr = resource;
    auto result = fn(measured);
    measured.stream.sync();
    return resource.get_bytes_counter().peak;
  };
  auto fused_bytes = peak(fused), staged_bytes = peak(staged);
  cudaEvent_t start, stop;
  ASSERT_EQ(cudaSuccess, cudaEventCreate(&start));
  ASSERT_EQ(cudaSuccess, cudaEventCreate(&stop));
  auto time_ms = [&](auto fn) {
    CUDF_CUDA_TRY(cudaEventRecord(start, ctx.stream.get()));
    auto result = fn(ctx);
    CUDF_CUDA_TRY(cudaEventRecord(stop, ctx.stream.get()));
    CUDF_CUDA_TRY(cudaEventSynchronize(stop));
    float elapsed;
    CUDF_CUDA_TRY(cudaEventElapsedTime(&elapsed, start, stop));
    return elapsed;
  };
  std::vector<float> one, three;
  for (int i = -6; i < 31; ++i) {
    float f, s;
    if (i % 2) {
      f = time_ms(fused);
      s = time_ms(staged);
    } else {
      s = time_ms(staged);
      f = time_ms(fused);
    }
    if (i >= 0) {
      one.push_back(f);
      three.push_back(s);
    }
  }
  ASSERT_EQ(cudaSuccess, cudaEventDestroy(start));
  ASSERT_EQ(cudaSuccess, cudaEventDestroy(stop));
  std::sort(one.begin(), one.end());
  std::sort(three.begin(), three.end());
  auto speedup = three[15] / one[15];
  std::cout << "Median CUDA event ms fused=" << one[15] << " staged=" << three[15]
            << " speedup=" << speedup << " peak allocated bytes fused=" << fused_bytes
            << " staged=" << staged_bytes << '\n';
  EXPECT_LT(fused_bytes, staged_bytes);
  EXPECT_GE(speedup, 2.5);
}

// x * 10 - 0.5. Even when x fits 38 digits, exact alignment of the
// operands at Spark scale 38 may require 77 digits. At this tie, HALF_UP
// chooses the lower integer for x <= 0 and the upper one for x > 0.
TEST_F(ArithmeticTest, TenMillionDecimalScaleGap)
{
  constexpr int n = 10000000;
  I limit = 1;
  for (int i = 0; i < 38; ++i) limit *= 10;
  std::vector<I> data(n), expected(n);
  std::vector<Mask> active(n / 32), bits(n / 32);
  int first = n, nulls = 0;
  for (int i = 0; i < n; ++i) {
    I x = (i % 2 ? 1 : -1) * (limit / 10 - 1 - i);
    if (i % 31 == 0)
      x = 0;
    if (i % 71 == 0)
      x = limit - 1;
    if (i % 89 == 0)
      x = 1 - limit;
    data[i] = x;
    bool live = (i % 13 != 0);
    bool fits = x > -limit / 10 && x < limit / 10;
    if (live)
      active[i / 32] |= 1u << (i % 32);
    if (live && !fits)
      first = std::min(first, i);
    if (live && fits) {
      expected[i] = x * 10 - (x <= 0);
      bits[i / 32] |= 1u << (i % 32);
    } else
      ++nulls;
  }
  Dec<I> input(data.begin(), data.end(), Scale{1});
  Col<Mask> active_col(active.begin(), active.end());
  ActiveRowMask mask{cudf::column_view(active_col).data<Mask>(), n, false};
  auto a = ColumnHandle::from_flat(decimal(38, -1), input);
  auto value =
      std::make_shared<cudf::fixed_point_scalar<numeric::decimal128>>(-limit / 2, Scale{-38});
  auto b = ColumnHandle::from_constant(decimal(38, 38), value, n);
  auto run = [&](EvalMode mode) {
    return arithmetic(Op::ADD, a, b, decimal(38, 0), context(mode), mask);
  };
  check_bytes(run(EvalMode::TRY), expected, bits, nulls);
  expect_row(first, [&] { run(EvalMode::ANSI); });
  std::cout << "DECIMAL128 rows=" << n << " nulls=" << nulls << " first_error=" << first << '\n';
}
}  // namespace

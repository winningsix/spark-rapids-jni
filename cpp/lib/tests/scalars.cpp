/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/copying.hpp>

#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/expr/scalars.hpp>

namespace {
using namespace cudf_spark;
using Kind    = LogicalKind;
using Strings = cudf::test::strings_column_wrapper;
template <class T>
using Values = cudf::test::fixed_width_column_wrapper<T>;
struct Scalars : cudf::test::BaseFixture {
  ExecContext ctx;
};
TEST_F(Scalars, Cast)
{
  Strings base{{"skip", "  +12 ", "-128", "127", "128", "2.5", "-", "9"}, {1, 1, 1, 1, 1, 1, 1, 0}};
  auto input = ColumnHandle::from_flat({Kind::STRING}, cudf::slice(base, {1, 8})[0]);
  Values<int8_t> expected{{12, -128, 127, 0, 2, 0, 0}, {1, 1, 1, 0, 1, 0, 0}};
  auto legacy = cast_integer(input, {Kind::INT8}, ctx);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(legacy.flat_view(), expected);
  ctx.default_eval_mode = EvalMode::TRY;
  Values<int8_t> strict{{12, -128, 127, 0, 0, 0, 0}, {1, 1, 1, 0, 0, 0, 0}};
  auto attempt = cast_integer(input, {Kind::INT8}, ctx);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(attempt.flat_view(), strict);
  ctx.default_eval_mode = EvalMode::ANSI;
  try {
    cast_integer(input, {Kind::INT8}, ctx);
    FAIL();
  } catch (cudf_spark_jni::exception_with_row_index const& ex) {
    EXPECT_EQ(ex.get_row_index(), 3);
  }
}
TEST_F(Scalars, Decimal)
{
  Values<int64_t> base{{7, 1234, -4, 123456, 99}, {1, 1, 1, 1, 0}};
  auto input = ColumnHandle::from_flat({Kind::INT64}, cudf::slice(base, {1, 5})[0]);
  for (uint8_t precision : {5, 15, 38}) {
    LogicalType t{Kind::DECIMAL, true, false, precision, 2};
    auto dec = make_decimal(input, t, ctx);
    EXPECT_EQ(dec.flat_view().null_count(), precision == 5 ? 2 : 1);
    auto sum = decimal_binary(DecimalOp::ADD, dec, dec, {Kind::DECIMAL, true, false, 5, 2}, ctx);
    cudf::test::fixed_point_column_wrapper<int> expected(
      {2468, -8, 0, 0}, {true, true, false, false}, numeric::scale_type{-2});
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(sum.flat_view(), expected);
  }
}
TEST_F(Scalars, Strings)
{
  Strings text{{"skip", "ab", "a_", "ac", "z"}, {1, 1, 1, 0, 1}};
  auto input = ColumnHandle::from_flat({Kind::STRING}, cudf::slice(text, {1, 5})[0]);
  auto suffix =
    ColumnHandle::from_constant({Kind::STRING}, std::make_shared<cudf::string_scalar>("!"), 4);
  ColumnHandle cols[]{input, suffix};
  auto cat = concat(cols, ctx);
  Strings expected{{"ab!", "a_!", "", "z!"}, {1, 1, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(cat.flat_view(), expected);
  auto match = like(input, "a\\_", ctx);
  Values<bool> hits{{0, 1, 0, 0}, {1, 1, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(match.flat_view(), hits);
  EXPECT_THROW(like(input, "a\\z", ctx), cudf::logic_error);
}
TEST_F(Scalars, TimeZone)
{
  SessionTimeZone zone("America/Los_Angeles");
  Values<cudf::timestamp_us> stamps{0LL, -1LL, 1710064799999999LL, 1710064800000000LL};
  auto input  = ColumnHandle::from_flat({Kind::TIMESTAMP_LTZ}, stamps);
  auto result = date_format(input, "yyyy-MM-dd HH:mm:ss.SSS", zone, ctx);
  Strings expected{"1969-12-31 16:00:00.000",
                   "1969-12-31 15:59:59.999",
                   "2024-03-10 01:59:59.999",
                   "2024-03-10 03:00:00.000"};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.flat_view(), expected);
  auto wall = ColumnHandle::from_flat({Kind::TIMESTAMP_NTZ}, stamps);
  auto days = to_date(wall, zone, ctx);
  Values<cudf::timestamp_D> dates{0, -1, 19792, 19792};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(days.flat_view(), dates);
}
}  // namespace

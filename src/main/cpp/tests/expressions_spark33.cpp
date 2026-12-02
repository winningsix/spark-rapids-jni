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

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/memory_resource_utilities.hpp>

#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/strings/convert/convert_fixed_point.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>

#include <cudf_spark/expressions.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

std::unique_ptr<cudf::column> make_dec128_from_strings(std::vector<std::string> const& vals,
                                                       std::vector<bool> const& valid,
                                                       int32_t spark_scale)
{
  cudf::test::strings_column_wrapper str_col(vals.begin(), vals.end(), valid.begin());
  return cudf::strings::to_fixed_point(
    cudf::strings_column_view{str_col},
    cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-spark_scale}});
}

std::unique_ptr<cudf::column> make_dec128_from_strings(std::vector<std::string> const& vals,
                                                       int32_t spark_scale)
{
  std::vector<bool> valid(vals.size(), true);
  return make_dec128_from_strings(vals, valid, spark_scale);
}

}  // namespace

struct Spark33MultiplyTests : public cudf::test::BaseFixture {};

TEST_F(Spark33MultiplyTests, IntegralModesAndNulls)
{
  auto const max_i32 = std::numeric_limits<int32_t>::max();
  cudf::test::fixed_width_column_wrapper<int32_t> left({0, 3, max_i32, max_i32}, {1, 1, 0, 1});
  cudf::test::fixed_width_column_wrapper<int32_t> right({5, 7, 2, 2}, {1, 1, 1, 1});

  // LEGACY wraps around on row 3 (row 2 has null left so stays null)
  auto legacy = cudf_spark::multiply(left, right, cudf_spark::eval_mode::LEGACY);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_legacy({0, 21, 0, -2}, {1, 1, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*legacy, expected_legacy);

  // TRY turns overflow at row 3 into null
  auto try_res = cudf_spark::multiply(left, right, cudf_spark::eval_mode::TRY);
  cudf::test::fixed_width_column_wrapper<int32_t> expected_try({0, 21, 0, 0}, {1, 1, 0, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*try_res, expected_try);

  // ANSI skips null row 2 and reports row 3
  try {
    (void)cudf_spark::multiply(left, right, cudf_spark::eval_mode::ANSI);
    FAIL() << "Expected exception_with_row_index";
  } catch (cudf_spark::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 3);
  }
}

TEST_F(Spark33MultiplyTests, ScalarOperandsAndNullScalar)
{
  auto const max_i64 = std::numeric_limits<int64_t>::max();
  cudf::test::fixed_width_column_wrapper<int64_t> col({0L, 4L, max_i64});
  auto two_scalar = cudf::make_numeric_scalar(cudf::data_type{cudf::type_id::INT64});
  static_cast<cudf::numeric_scalar<int64_t>*>(two_scalar.get())->set_value(2L);

  auto res_cs = cudf_spark::multiply(col, *two_scalar, cudf_spark::eval_mode::TRY);
  auto res_sc = cudf_spark::multiply(*two_scalar, col, cudf_spark::eval_mode::TRY);
  cudf::test::fixed_width_column_wrapper<int64_t> expected({0L, 8L, 0L}, {1, 1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res_cs, expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res_sc, expected);

  try {
    (void)cudf_spark::multiply(*two_scalar, col, cudf_spark::eval_mode::ANSI);
    FAIL() << "Expected exception_with_row_index";
  } catch (cudf_spark::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 2);
  }

  auto null_scalar = cudf::make_numeric_scalar(cudf::data_type{cudf::type_id::INT64});
  null_scalar->set_valid_async(false);
  auto null_res = cudf_spark::multiply(col, *null_scalar, cudf_spark::eval_mode::ANSI);
  EXPECT_EQ(null_res->null_count(), 3);
}

TEST_F(Spark33MultiplyTests, DecimalTypeInferenceSpark33)
{
  EXPECT_EQ(cudf_spark::compute_multiply_decimal_type({10, 2}, {8, 3}),
            (cudf_spark::decimal_type{19, 5}));
  // Precision > 38 with allowPrecisionLoss = true (Spark 3.3 default)
  EXPECT_EQ(cudf_spark::compute_multiply_decimal_type({38, 10}, {38, 10}, true),
            (cudf_spark::decimal_type{38, 6}));
  // Precision > 38 where integral part allows > 6 fractional digits: (20, 10) * (20, 10) -> p=41,
  // s=20, int=21 -> scale = max(38-21, 6) = 17
  EXPECT_EQ(cudf_spark::compute_multiply_decimal_type({20, 10}, {20, 10}, true),
            (cudf_spark::decimal_type{38, 17}));
  // allowPrecisionLoss = false
  EXPECT_EQ(cudf_spark::compute_multiply_decimal_type({20, 10}, {20, 10}, false),
            (cudf_spark::decimal_type{38, 20}));
}

TEST_F(Spark33MultiplyTests, DecimalSpark33InterimCastCompat)
{
  // Spark 3.3 behavior (SPARK-40129): interim cast to precision 38 before final scale rounding
  auto lhs = make_dec128_from_strings(
    {"-8533444864753048107770677711.1312637916", "3358377338823096511784947656.4650294583"}, 10);
  auto rhs = make_dec128_from_strings({"-12.0000000000", "-12.0000000000"}, 10);

  auto out_type = cudf_spark::compute_multiply_decimal_type({38, 10}, {38, 10}, true);
  EXPECT_EQ(out_type, (cudf_spark::decimal_type{38, 6}));

  // Default cast_interim_result = true matches Spark 3.3
  auto spark33_res = cudf_spark::multiply_decimal(*lhs, *rhs, out_type);
  auto expected_33 = make_dec128_from_strings(
    {"102401338377036577293248132533.575166", "-40300528065877158141419371877.580354"}, 6);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*spark33_res, *expected_33);

  // cast_interim_result = false gives exact single-rounding result on row 0
  auto exact_res = cudf_spark::multiply_decimal(
    *lhs, *rhs, out_type, cudf_spark::eval_mode::LEGACY, /*cast_interim_result=*/false);
  auto expected_exact_0 = make_dec128_from_strings({"102401338377036577293248132533.575165"}, 6);
  auto slice_0          = cudf::slice(exact_res->view(), {0, 1}).front();
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(slice_0, *expected_exact_0);
}

TEST_F(Spark33MultiplyTests, Decimal32And64PromotionNarrowingAndOverflow)
{
  // Decimal(5, 2) * Decimal(5, 2) -> Decimal(11, 4) (DECIMAL64)
  cudf::test::fixed_point_column_wrapper<int32_t> a(
    {12345, -200}, {true, true}, numeric::scale_type{-2});
  cudf::test::fixed_point_column_wrapper<int32_t> b(
    {100, 350}, {true, true}, numeric::scale_type{-2});

  auto out_type = cudf_spark::compute_multiply_decimal_type({5, 2}, {5, 2});
  EXPECT_EQ(out_type, (cudf_spark::decimal_type{11, 4}));

  auto res = cudf_spark::multiply_decimal(a, b, out_type);
  EXPECT_EQ(res->type().id(), cudf::type_id::DECIMAL64);
  EXPECT_EQ(res->type().scale(), -4);
  cudf::test::fixed_point_column_wrapper<int64_t> expected(
    {1234500L, -70000L}, {true, true}, numeric::scale_type{-4});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res, expected);

  // Narrow target precision overflow: output Decimal(6, 4) cannot hold 123.4500 (7 digits)
  cudf_spark::decimal_type narrow_type{6, 4};
  auto res_legacy = cudf_spark::multiply_decimal(a, b, narrow_type, cudf_spark::eval_mode::LEGACY);
  EXPECT_EQ(res_legacy->type().id(), cudf::type_id::DECIMAL32);
  cudf::test::fixed_point_column_wrapper<int32_t> expected_narrow(
    {0, -70000}, {false, true}, numeric::scale_type{-4});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*res_legacy, expected_narrow);

  try {
    (void)cudf_spark::multiply_decimal(a, b, narrow_type, cudf_spark::eval_mode::ANSI);
    FAIL() << "Expected exception_with_row_index";
  } catch (cudf_spark::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 0);
  }

  // Full 256-bit > 10^38 overflow in LEGACY vs ANSI
  auto big_a =
    make_dec128_from_strings({"1.0000000000", "577694938495380589068894346.7625198736"}, 10);
  auto big_b =
    make_dec128_from_strings({"2.0000000000", "-1258508260891400005608241690.1564700995"}, 10);
  auto big_legacy =
    cudf_spark::multiply_decimal(*big_a, *big_b, {38, 6}, cudf_spark::eval_mode::LEGACY);
  auto expected_big = make_dec128_from_strings({"2.000000", "0.000000"}, {true, false}, 6);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*big_legacy, *expected_big);

  try {
    (void)cudf_spark::multiply_decimal(*big_a, *big_b, {38, 6}, cudf_spark::eval_mode::ANSI);
    FAIL() << "Expected exception_with_row_index on row 1";
  } catch (cudf_spark::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 1);
  }
}

TEST_F(Spark33MultiplyTests, DecimalScalarAndStreamMemoryResource)
{
  cudf::test::fixed_point_column_wrapper<int64_t> col({150L, 250L}, numeric::scale_type{-2});
  cudf::fixed_point_scalar<numeric::decimal64> scl(200L, numeric::scale_type{-2}, true);

  auto stream       = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto output_mr    = rmm::mr::statistics_resource_adaptor{mr()};
  auto temporary_mr = rmm::mr::statistics_resource_adaptor{mr()};
  cudf::get_default_stream().sync();

  std::unique_ptr<cudf::column> out;
  {
    auto scoped = cudf::test::scoped_current_device_resource{temporary_mr};
    out         = cudf_spark::multiply_decimal(
      col, scl, {19, 4}, cudf_spark::eval_mode::ANSI, true, stream, output_mr);
    stream.sync();
  }
  EXPECT_GT(output_mr.get_bytes_counter().value, 0);
  EXPECT_EQ(temporary_mr.get_bytes_counter().value, 0);

  auto expected = make_dec128_from_strings({"3.0000", "5.0000"}, 4);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*out, *expected);
  out.reset();
  stream.sync();
  EXPECT_EQ(output_mr.get_bytes_counter().value, 0);
}

struct Spark33RoundTests : public cudf::test::BaseFixture {};

TEST_F(Spark33RoundTests, IntegralRoundAndBRoundModes)
{
  // Byte: 125 at scale -1 overflows HALF_UP (-> 130 > 127), but rounds to 120 in HALF_EVEN (bround)
  cudf::test::fixed_width_column_wrapper<int8_t> bytes({10, 125, -50}, {1, 1, 1});

  try {
    (void)cudf_spark::round(bytes, -1, cudf::rounding_method::HALF_UP, cudf_spark::eval_mode::ANSI);
    FAIL() << "Expected exception_with_row_index at row 1";
  } catch (cudf_spark::exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 1);
  }

  auto bround_ok = cudf_spark::bround(bytes, -1, cudf_spark::eval_mode::ANSI);
  cudf::test::fixed_width_column_wrapper<int8_t> expected_bround({10, 120, -50}, {1, 1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*bround_ok, expected_bround);

  // TRY mode turns overflowing integral rows into null
  auto try_round =
    cudf_spark::round(bytes, -1, cudf::rounding_method::HALF_UP, cudf_spark::eval_mode::TRY);
  cudf::test::fixed_width_column_wrapper<int8_t> expected_try({10, 0, -50}, {1, 0, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*try_round, expected_try);

  // Int64 scale -19 in TRY mode
  cudf::test::fixed_width_column_wrapper<int64_t> longs({100L, 5000000000000000001L});
  auto try_long =
    cudf_spark::round(longs, -19, cudf::rounding_method::HALF_UP, cudf_spark::eval_mode::TRY);
  cudf::test::fixed_width_column_wrapper<int64_t> expected_long({0L, 0L}, {1, 0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*try_long, expected_long);
}

TEST_F(Spark33RoundTests, FloatingPointSpecialAndExtremeScales)
{
  auto const inf = std::numeric_limits<float>::infinity();
  auto const nan = std::numeric_limits<float>::quiet_NaN();
  cudf::test::fixed_width_column_wrapper<float> floats({1.25f, 2.5f, inf, -inf, nan},
                                                       {1, 1, 1, 1, 1});

  auto r0      = cudf_spark::bround(floats, 0);
  auto host_r0 = cudf::test::to_host<float>(*r0).first;
  EXPECT_FLOAT_EQ(host_r0[0], 1.0f);
  EXPECT_FLOAT_EQ(host_r0[1], 2.0f);
  EXPECT_TRUE(std::isinf(host_r0[2]) && host_r0[2] > 0);
  EXPECT_TRUE(std::isinf(host_r0[3]) && host_r0[3] < 0);
  EXPECT_TRUE(std::isnan(host_r0[4]));

  // Extreme positive scale (> 38 for float) preserves finite values instead of producing NaN
  auto r_large_pos = cudf_spark::round(floats, 50);
  auto host_pos    = cudf::test::to_host<float>(*r_large_pos).first;
  EXPECT_FLOAT_EQ(host_pos[0], 1.25f);
  EXPECT_FLOAT_EQ(host_pos[1], 2.5f);
  EXPECT_TRUE(std::isinf(host_pos[2]));
  EXPECT_TRUE(std::isnan(host_pos[4]));

  // Extreme negative scale (< -38 for float) rounds finite values to 0 and preserves Inf/NaN
  auto r_large_neg = cudf_spark::round(floats, -50);
  auto host_neg    = cudf::test::to_host<float>(*r_large_neg).first;
  EXPECT_FLOAT_EQ(host_neg[0], 0.0f);
  EXPECT_FLOAT_EQ(host_neg[1], 0.0f);
  EXPECT_TRUE(std::isinf(host_neg[2]));
  EXPECT_TRUE(std::isnan(host_neg[4]));
}

TEST_F(Spark33RoundTests, Spark33RoundDecimalTypeAndExecution)
{
  // Type inference checks matching Spark 3.3 RoundBase
  EXPECT_EQ(cudf_spark::compute_round_decimal_type({5, 2}, 1), (cudf_spark::decimal_type{5, 1}));
  EXPECT_EQ(cudf_spark::compute_round_decimal_type({5, 2}, 5), (cudf_spark::decimal_type{6, 2}));
  EXPECT_EQ(cudf_spark::compute_round_decimal_type({5, 2}, -1), (cudf_spark::decimal_type{4, 0}));
  EXPECT_EQ(cudf_spark::compute_round_decimal_type({9, 0}, -1), (cudf_spark::decimal_type{10, 0}));
  EXPECT_EQ(cudf_spark::compute_round_decimal_type({18, 0}, -1), (cudf_spark::decimal_type{19, 0}));
  EXPECT_EQ(cudf_spark::compute_round_decimal_type({38, 0}, -1), (cudf_spark::decimal_type{38, 0}));

  // Storage promotion: Decimal(9, 0) [999999999] rounded at -1 -> Decimal(10, 0) (DECIMAL64)
  // [1000000000]
  cudf::test::fixed_point_column_wrapper<int32_t> d9({999999999, 124}, numeric::scale_type{0});
  auto r_d9 = cudf_spark::round_decimal(d9, 9, -1);
  EXPECT_EQ(r_d9->type().id(), cudf::type_id::DECIMAL64);
  EXPECT_EQ(r_d9->type().scale(), 0);
  cudf::test::fixed_point_column_wrapper<int64_t> expected_d9({1000000000L, 120L},
                                                              numeric::scale_type{0});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*r_d9, expected_d9);

  // bround_decimal HALF_EVEN on Decimal(4, 2): 1.25 -> 1.2, 1.35 -> 1.4
  cudf::test::fixed_point_column_wrapper<int32_t> d4({125, 135}, numeric::scale_type{-2});
  auto br_d4 = cudf_spark::bround_decimal(d4, 4, 1);
  cudf::test::fixed_point_column_wrapper<int32_t> expected_br({12, 14}, numeric::scale_type{-1});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*br_d4, expected_br);

  // Precision-38 overflow at negative decimal_places sets overflowing row to NULL (Spark RoundBase)
  auto d38 = make_dec128_from_strings(
    {"99999999999999999999999999999999999999", "12345678901234567890123456789012345674"}, 0);
  auto r_d38 = cudf_spark::round_decimal(*d38, 38, -1);
  auto expected_d38 =
    make_dec128_from_strings({"0", "12345678901234567890123456789012345670"}, {false, true}, 0);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*r_d38, *expected_d38);
}

TEST_F(Spark33RoundTests, RejectsUnsupportedBooleanInput)
{
  cudf::test::fixed_width_column_wrapper<bool> bools({true, false});
  EXPECT_THROW((void)cudf_spark::round(bools, 0), cudf::data_type_error);
}

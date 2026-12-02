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

#include "decimal_utils.hpp"
#include "multiply.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>

#include <cudf_spark/expressions/multiply.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace cudf_spark {

cudf::data_type to_cudf_data_type(decimal_type type)
{
  CUDF_EXPECTS(type.precision >= 1 && type.precision <= 38,
               "Spark decimal precision must be in [1, 38]",
               std::invalid_argument);
  CUDF_EXPECTS(type.scale >= -38 && type.scale <= 38,
               "Spark decimal scale must be in [-38, 38]",
               std::invalid_argument);
  CUDF_EXPECTS(type.scale <= type.precision,
               "Spark decimal scale must not exceed precision",
               std::invalid_argument);

  auto const cudf_scale = numeric::scale_type{-type.scale};
  if (type.precision <= 9) { return cudf::data_type{cudf::type_id::DECIMAL32, cudf_scale}; }
  if (type.precision <= 18) { return cudf::data_type{cudf::type_id::DECIMAL64, cudf_scale}; }
  return cudf::data_type{cudf::type_id::DECIMAL128, cudf_scale};
}

namespace expressions {

namespace {

constexpr int32_t max_decimal_precision      = 38;
constexpr int32_t min_adjusted_decimal_scale = 6;

void validate_eval_mode(eval_mode mode)
{
  CUDF_EXPECTS(mode == eval_mode::LEGACY || mode == eval_mode::ANSI || mode == eval_mode::TRY,
               "Invalid eval_mode",
               std::invalid_argument);
}

__int128_t pow10_128(int32_t exp)
{
  __int128_t val = 1;
  for (int32_t i = 0; i < exp; ++i) {
    val *= 10;
  }
  return val;
}

struct decimal128_overflow_fn {
  cudf::column_device_view product;
  bool const* overflow_38;
  bool check_narrow_bound;
  __int128_t exclusive_bound;

  __device__ bool operator()(cudf::size_type idx) const
  {
    if (product.is_null(idx)) { return false; }
    if (overflow_38[idx]) { return true; }
    if (!check_narrow_bound) { return false; }
    auto const val     = product.element<__int128_t>(idx);
    auto const abs_val = val < 0 ? -val : val;
    return abs_val >= exclusive_bound;
  }
};

struct decimal128_validity_fn {
  decimal128_overflow_fn overflow_fn;

  __device__ bool operator()(cudf::size_type idx) const
  {
    if (overflow_fn.product.is_null(idx)) { return false; }
    return !overflow_fn(idx);
  }
};

std::unique_ptr<cudf::column> finalize_decimal_product(std::unique_ptr<cudf::table> raw_table,
                                                       decimal_type output_type,
                                                       cudf::data_type target_dtype,
                                                       eval_mode mode,
                                                       cuda::stream_ref stream,
                                                       rmm::device_async_resource_ref mr)
{
  auto const temp_mr   = cudf::get_current_device_resource_ref();
  auto cols            = raw_table->release();
  auto overflows_col   = std::move(cols[0]);
  auto product_col     = std::move(cols[1]);
  auto const num_rows  = product_col->size();
  auto const d_product = cudf::column_device_view::create(product_col->view(), stream, temp_mr);

  bool const check_narrow = output_type.precision < max_decimal_precision;
  __int128_t const bound  = check_narrow ? pow10_128(output_type.precision) : 0;
  auto const overflow_checker =
    decimal128_overflow_fn{*d_product, overflows_col->view().data<bool>(), check_narrow, bound};

  auto const begin  = thrust::make_counting_iterator<cudf::size_type>(0);
  auto const end    = begin + num_rows;
  auto const policy = rmm::exec_policy_nosync(stream, temp_mr);

  if (mode == eval_mode::ANSI) {
    auto const first_overflow = thrust::find_if(policy, begin, end, overflow_checker);
    if (first_overflow != end) { throw exception_with_row_index(*first_overflow); }
  } else {
    auto const first_overflow = thrust::find_if(policy, begin, end, overflow_checker);
    if (first_overflow != end) {
      rmm::device_uvector<bool> validity(num_rows, stream, temp_mr);
      thrust::tabulate(
        policy, validity.begin(), validity.end(), decimal128_validity_fn{overflow_checker});
      auto [null_mask, null_count] =
        cudf::bools_to_mask(cudf::device_span<bool const>(validity), stream, mr);
      if (null_count > 0) {
        product_col->set_null_mask(std::move(*null_mask.release()), null_count);
      }
    }
  }

  if (target_dtype.id() != cudf::type_id::DECIMAL128) {
    return cudf::cast(product_col->view(), target_dtype, stream, mr);
  }
  return product_col;
}

}  // namespace

std::unique_ptr<cudf::column> multiply(cudf::column_view const& left,
                                       cudf::column_view const& right,
                                       eval_mode mode,
                                       cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  validate_eval_mode(mode);
  return spark_rapids_jni::multiply(
    left, right, mode == eval_mode::ANSI, mode == eval_mode::TRY, stream, mr);
}

std::unique_ptr<cudf::column> multiply(cudf::column_view const& left,
                                       cudf::scalar const& right,
                                       eval_mode mode,
                                       cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  validate_eval_mode(mode);
  return spark_rapids_jni::multiply(
    left, right, mode == eval_mode::ANSI, mode == eval_mode::TRY, stream, mr);
}

std::unique_ptr<cudf::column> multiply(cudf::scalar const& left,
                                       cudf::column_view const& right,
                                       eval_mode mode,
                                       cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  validate_eval_mode(mode);
  return spark_rapids_jni::multiply(
    left, right, mode == eval_mode::ANSI, mode == eval_mode::TRY, stream, mr);
}

decimal_type compute_multiply_decimal_type(decimal_type left_type,
                                           decimal_type right_type,
                                           bool allow_precision_loss)
{
  CUDF_EXPECTS(left_type.precision >= 1 && left_type.precision <= max_decimal_precision &&
                 right_type.precision >= 1 && right_type.precision <= max_decimal_precision,
               "Input decimal precision must be in [1, 38]",
               std::invalid_argument);
  CUDF_EXPECTS(
    left_type.scale >= -max_decimal_precision && left_type.scale <= left_type.precision &&
      right_type.scale >= -max_decimal_precision && right_type.scale <= right_type.precision,
    "Invalid input decimal scale",
    std::invalid_argument);

  int32_t const result_scale     = left_type.scale + right_type.scale;
  int32_t const result_precision = left_type.precision + right_type.precision + 1;

  if (!allow_precision_loss) {
    return decimal_type{std::min(result_precision, max_decimal_precision),
                        std::min(result_scale, max_decimal_precision)};
  }

  if (result_precision <= max_decimal_precision) {
    return decimal_type{result_precision, result_scale};
  }
  if (result_scale < 0) {
    return decimal_type{max_decimal_precision, std::max(result_scale, -max_decimal_precision)};
  }

  int32_t const int_digits     = result_precision - result_scale;
  int32_t const min_scale      = std::min(result_scale, min_adjusted_decimal_scale);
  int32_t const adjusted_scale = std::max(max_decimal_precision - int_digits, min_scale);
  return decimal_type{max_decimal_precision, adjusted_scale};
}

std::unique_ptr<cudf::column> multiply_decimal(cudf::column_view const& left,
                                               cudf::column_view const& right,
                                               decimal_type output_type,
                                               eval_mode mode,
                                               bool cast_interim_result,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  validate_eval_mode(mode);
  CUDF_EXPECTS(cudf::is_fixed_point(left.type()) && cudf::is_fixed_point(right.type()),
               "multiply_decimal requires fixed-point inputs",
               cudf::data_type_error);
  CUDF_EXPECTS(left.size() == right.size(), "Input columns must have the same size");

  auto const target_dtype = to_cudf_data_type(output_type);
  if (left.is_empty()) { return cudf::make_empty_column(target_dtype); }

  auto const temp_mr = cudf::get_current_device_resource_ref();
  std::unique_ptr<cudf::column> left_cast;
  std::unique_ptr<cudf::column> right_cast;

  if (left.type().id() != cudf::type_id::DECIMAL128) {
    left_cast = cudf::cast(
      left, cudf::data_type{cudf::type_id::DECIMAL128, left.type().scale()}, stream, temp_mr);
  }
  if (right.type().id() != cudf::type_id::DECIMAL128) {
    right_cast = cudf::cast(
      right, cudf::data_type{cudf::type_id::DECIMAL128, right.type().scale()}, stream, temp_mr);
  }

  cudf::column_view const left_128  = left_cast ? left_cast->view() : left;
  cudf::column_view const right_128 = right_cast ? right_cast->view() : right;

  auto const out_mr = (target_dtype.id() == cudf::type_id::DECIMAL128) ? mr : temp_mr;
  auto raw_table    = cudf::jni::multiply_decimal128(
    left_128, right_128, -output_type.scale, cast_interim_result, stream, out_mr);

  return finalize_decimal_product(
    std::move(raw_table), output_type, target_dtype, mode, stream, mr);
}

std::unique_ptr<cudf::column> multiply_decimal(cudf::column_view const& left,
                                               cudf::scalar const& right,
                                               decimal_type output_type,
                                               eval_mode mode,
                                               bool cast_interim_result,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  validate_eval_mode(mode);
  CUDF_EXPECTS(cudf::is_fixed_point(left.type()) && cudf::is_fixed_point(right.type()),
               "multiply_decimal requires fixed-point inputs",
               cudf::data_type_error);

  auto const target_dtype = to_cudf_data_type(output_type);
  if (left.is_empty()) { return cudf::make_empty_column(target_dtype); }
  if (!right.is_valid(stream)) {
    return cudf::make_fixed_point_column(
      target_dtype, left.size(), cudf::mask_state::ALL_NULL, stream, mr);
  }

  auto right_col = cudf::make_column_from_scalar(
    right, left.size(), stream, cudf::get_current_device_resource_ref());
  return multiply_decimal(
    left, right_col->view(), output_type, mode, cast_interim_result, stream, mr);
}

std::unique_ptr<cudf::column> multiply_decimal(cudf::scalar const& left,
                                               cudf::column_view const& right,
                                               decimal_type output_type,
                                               eval_mode mode,
                                               bool cast_interim_result,
                                               cuda::stream_ref stream,
                                               rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  validate_eval_mode(mode);
  CUDF_EXPECTS(cudf::is_fixed_point(left.type()) && cudf::is_fixed_point(right.type()),
               "multiply_decimal requires fixed-point inputs",
               cudf::data_type_error);

  auto const target_dtype = to_cudf_data_type(output_type);
  if (right.is_empty()) { return cudf::make_empty_column(target_dtype); }
  if (!left.is_valid(stream)) {
    return cudf::make_fixed_point_column(
      target_dtype, right.size(), cudf::mask_state::ALL_NULL, stream, mr);
  }

  auto left_col = cudf::make_column_from_scalar(
    left, right.size(), stream, cudf::get_current_device_resource_ref());
  return multiply_decimal(
    left_col->view(), right, output_type, mode, cast_interim_result, stream, mr);
}

}  // namespace expressions
}  // namespace cudf_spark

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

#include "nvtx_ranges.hpp"
#include "round_float.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/std/cmath>
#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>
#include <thrust/uninitialized_fill.h>

#include <cudf_spark/expressions/round.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace cudf_spark::expressions {

namespace {

constexpr int32_t max_decimal_precision = 38;

void validate_eval_mode(eval_mode mode)
{
  CUDF_EXPECTS(mode == eval_mode::LEGACY || mode == eval_mode::ANSI || mode == eval_mode::TRY,
               "Invalid eval_mode",
               std::invalid_argument);
}

void validate_rounding_method(cudf::rounding_method method)
{
  CUDF_EXPECTS(
    method == cudf::rounding_method::HALF_UP || method == cudf::rounding_method::HALF_EVEN,
    "Unsupported rounding method",
    std::invalid_argument);
}

bool is_spark_signed_integral(cudf::data_type type)
{
  return type.id() == cudf::type_id::INT8 || type.id() == cudf::type_id::INT16 ||
         type.id() == cudf::type_id::INT32 || type.id() == cudf::type_id::INT64;
}

template <typename T>
std::pair<int64_t, int64_t> compute_safe_integral_range(int32_t decimal_places,
                                                        cudf::rounding_method method)
{
  int64_t const max_val = static_cast<int64_t>(std::numeric_limits<T>::max());
  int64_t const min_val = static_cast<int64_t>(std::numeric_limits<T>::min());

  constexpr size_t type_bytes  = sizeof(T);
  constexpr int32_t safe_scale = (type_bytes == 1)   ? -2
                                 : (type_bytes == 2) ? -4
                                 : (type_bytes == 4) ? -8
                                                     : -20;
  if (decimal_places <= safe_scale) { return {min_val, max_val}; }

  bool const half_up = (method == cudf::rounding_method::HALF_UP);
  if (decimal_places == -19 && sizeof(T) == 8) {
    return half_up ? std::make_pair(-4999999999999999999LL, 4999999999999999999LL)
                   : std::make_pair(-5000000000000000000LL, 5000000000000000000LL);
  }

  int64_t divisor = 1;
  for (int32_t i = 0; i < -decimal_places; ++i) {
    divisor *= 10;
  }

  int64_t const half     = divisor / 2;
  int64_t const max_quot = max_val / divisor;
  int64_t const min_quot = min_val / divisor;
  int64_t const base_pos = max_quot * divisor;
  int64_t const base_neg = min_quot * divisor;

  int32_t const even_pos = (!half_up && max_quot % 2 == 0) ? 1 : 0;
  int32_t const even_neg = (!half_up && (-min_quot) % 2 == 0) ? 1 : 0;

  int64_t const max_safe =
    (base_pos <= max_val - half - even_pos) ? base_pos + half - 1 + even_pos : max_val;
  int64_t const min_safe =
    (base_neg >= min_val + half - 1 + even_neg) ? base_neg - half + 1 - even_neg : min_val;

  return {min_safe, max_safe};
}

template <typename T>
std::unique_ptr<cudf::column> try_round_integral(cudf::column_view const& input,
                                                 int32_t decimal_places,
                                                 cudf::rounding_method method,
                                                 cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref mr)
{
  auto const temp_mr               = cudf::get_current_device_resource_ref();
  auto const [min_safe, max_safe]  = compute_safe_integral_range<T>(decimal_places, method);
  constexpr int32_t max_pow10_safe = (sizeof(T) == 1)   ? -2
                                     : (sizeof(T) == 2) ? -4
                                     : (sizeof(T) == 4) ? -9
                                                        : -18;

  std::unique_ptr<cudf::column> result;
  if (decimal_places < max_pow10_safe) {
    result = cudf::make_fixed_width_column(input.type(),
                                           input.size(),
                                           cudf::copy_bitmask(input, stream, mr),
                                           input.null_count(),
                                           stream,
                                           mr);
    thrust::uninitialized_fill(rmm::exec_policy_nosync(stream, temp_mr),
                               result->mutable_view().begin<T>(),
                               result->mutable_view().end<T>(),
                               T{0});
  } else {
    result = spark_rapids_jni::round(input, decimal_places, method, false, stream, mr);
  }

  if (min_safe == static_cast<int64_t>(std::numeric_limits<T>::min()) &&
      max_safe == static_cast<int64_t>(std::numeric_limits<T>::max())) {
    return result;
  }

  auto const d_input = cudf::column_device_view::create(input, stream, temp_mr);
  auto const policy  = rmm::exec_policy_nosync(stream, temp_mr);
  rmm::device_uvector<bool> validity(input.size(), stream, temp_mr);
  thrust::tabulate(policy,
                   validity.begin(),
                   validity.end(),
                   [in = *d_input, min_safe, max_safe] __device__(cudf::size_type idx) -> bool {
                     if (in.is_null(idx)) { return false; }
                     auto const val = static_cast<int64_t>(in.element<T>(idx));
                     return val >= min_safe && val <= max_safe;
                   });

  auto [null_mask, null_count] =
    cudf::bools_to_mask(cudf::device_span<bool const>(validity), stream, mr);
  if (null_count > 0) { result->set_null_mask(std::move(*null_mask.release()), null_count); }
  return result;
}

struct try_round_integral_dispatcher {
  template <typename T>
  std::unique_ptr<cudf::column> operator()(cudf::column_view const& input,
                                           int32_t decimal_places,
                                           cudf::rounding_method method,
                                           cuda::stream_ref stream,
                                           rmm::device_async_resource_ref mr) const
  {
    if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t> ||
                  std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>) {
      return try_round_integral<T>(input, decimal_places, method, stream, mr);
    } else {
      CUDF_FAIL("Unsupported integral type for round", cudf::data_type_error);
    }
  }
};

template <typename T>
std::unique_ptr<cudf::column> round_float_underflow_to_zero(cudf::column_view const& input,
                                                            cuda::stream_ref stream,
                                                            rmm::device_async_resource_ref mr)
{
  auto result = cudf::make_fixed_width_column(input.type(),
                                              input.size(),
                                              cudf::copy_bitmask(input, stream, mr),
                                              input.null_count(),
                                              stream,
                                              mr);
  thrust::transform(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                    input.begin<T>(),
                    input.end<T>(),
                    result->mutable_view().begin<T>(),
                    [] __device__(T x) -> T { return cuda::std::isfinite(x) ? T{0} : x; });
  return result;
}

__int128_t pow10_128(int32_t exp)
{
  __int128_t val = 1;
  for (int32_t i = 0; i < exp; ++i) {
    val *= 10;
  }
  return val;
}

int type_bit_width_rank(cudf::type_id id)
{
  switch (id) {
    case cudf::type_id::DECIMAL32: return 1;
    case cudf::type_id::DECIMAL64: return 2;
    case cudf::type_id::DECIMAL128: return 3;
    default: return 0;
  }
}

}  // namespace

std::unique_ptr<cudf::column> round(cudf::column_view const& input,
                                    int32_t decimal_places,
                                    cudf::rounding_method method,
                                    eval_mode mode,
                                    cuda::stream_ref stream,
                                    rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  validate_eval_mode(mode);
  validate_rounding_method(method);

  auto const type = input.type();
  CUDF_EXPECTS(
    is_spark_signed_integral(type) || cudf::is_floating_point(type) || cudf::is_fixed_point(type),
    "Unsupported input data type for Spark round",
    cudf::data_type_error);

  if (cudf::is_floating_point(type)) {
    if (input.is_empty()) { return cudf::make_empty_column(type); }
    int32_t const max_exp10 = (type.id() == cudf::type_id::FLOAT32) ? 38 : 308;
    if (decimal_places > max_exp10) { return std::make_unique<cudf::column>(input, stream, mr); }
    if (decimal_places < -max_exp10) {
      return (type.id() == cudf::type_id::FLOAT32)
               ? round_float_underflow_to_zero<float>(input, stream, mr)
               : round_float_underflow_to_zero<double>(input, stream, mr);
    }
    return spark_rapids_jni::round(input, decimal_places, method, false, stream, mr);
  }

  if (is_spark_signed_integral(type)) {
    if (mode == eval_mode::TRY && decimal_places < 0 && !input.is_empty()) {
      return cudf::type_dispatcher(
        type, try_round_integral_dispatcher{}, input, decimal_places, method, stream, mr);
    }
    return spark_rapids_jni::round(
      input, decimal_places, method, mode == eval_mode::ANSI, stream, mr);
  }

  return spark_rapids_jni::round(input, decimal_places, method, false, stream, mr);
}

std::unique_ptr<cudf::column> bround(cudf::column_view const& input,
                                     int32_t decimal_places,
                                     eval_mode mode,
                                     cuda::stream_ref stream,
                                     rmm::device_async_resource_ref mr)
{
  return round(input, decimal_places, cudf::rounding_method::HALF_EVEN, mode, stream, mr);
}

decimal_type compute_round_decimal_type(decimal_type input_type, int32_t decimal_places)
{
  CUDF_EXPECTS(input_type.precision >= 1 && input_type.precision <= max_decimal_precision,
               "Input decimal precision must be in [1, 38]",
               std::invalid_argument);
  CUDF_EXPECTS(
    input_type.scale >= -max_decimal_precision && input_type.scale <= input_type.precision,
    "Invalid input decimal scale",
    std::invalid_argument);

  int64_t const integral_digits =
    static_cast<int64_t>(input_type.precision) - static_cast<int64_t>(input_type.scale) + 1;

  if (decimal_places < 0) {
    int64_t const neg_places = -static_cast<int64_t>(decimal_places);
    int64_t const new_prec   = std::max(integral_digits, neg_places + 1);
    return decimal_type{
      static_cast<int32_t>(std::clamp<int64_t>(new_prec, 1, max_decimal_precision)), 0};
  }

  int32_t const new_scale = std::min(input_type.scale, decimal_places);
  int64_t const new_prec  = integral_digits + static_cast<int64_t>(new_scale);
  return decimal_type{static_cast<int32_t>(std::clamp<int64_t>(new_prec, 1, max_decimal_precision)),
                      new_scale};
}

std::unique_ptr<cudf::column> round_decimal(cudf::column_view const& input,
                                            int32_t input_precision,
                                            int32_t decimal_places,
                                            cudf::rounding_method method,
                                            cuda::stream_ref stream,
                                            rmm::device_async_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  validate_rounding_method(method);
  CUDF_EXPECTS(cudf::is_fixed_point(input.type()),
               "round_decimal requires a fixed-point input column",
               cudf::data_type_error);

  int32_t const input_scale = -input.type().scale();
  auto const out_dec_type =
    compute_round_decimal_type({input_precision, input_scale}, decimal_places);
  auto const target_dtype = to_cudf_data_type(out_dec_type);

  if (input.is_empty()) { return cudf::make_empty_column(target_dtype); }

  auto const temp_mr = cudf::get_current_device_resource_ref();

  if (decimal_places >= 0) {
    std::unique_ptr<cudf::column> widened;
    if (type_bit_width_rank(target_dtype.id()) > type_bit_width_rank(input.type().id())) {
      auto const widen_mr = (out_dec_type.scale == input_scale) ? mr : temp_mr;
      widened             = cudf::cast(
        input, cudf::data_type{target_dtype.id(), input.type().scale()}, stream, widen_mr);
      if (out_dec_type.scale == input_scale) { return widened; }
    }
    cudf::column_view const src = widened ? widened->view() : input;
    auto rounded                = spark_rapids_jni::round(src,
                                           out_dec_type.scale,
                                           method,
                                           false,
                                           stream,
                                           (target_dtype.id() == src.type().id()) ? mr : temp_mr);
    if (rounded->type() != target_dtype) {
      return cudf::cast(rounded->view(), target_dtype, stream, mr);
    }
    return rounded;
  }

  // decimal_places < 0: Spark output type is Decimal(out_p, 0)
  int64_t const k = -static_cast<int64_t>(decimal_places);
  if (k - static_cast<int64_t>(input_scale) > 39) {
    auto zero_col = cudf::make_fixed_point_column(
      target_dtype, input.size(), cudf::mask_state::UNALLOCATED, stream, mr);
    if (input.has_nulls()) {
      zero_col->set_null_mask(cudf::copy_bitmask(input, stream, mr), input.null_count());
    }
    cudf::type_dispatcher(target_dtype, [&]<typename T>() {
      if constexpr (cudf::is_fixed_point<T>()) {
        using Rep = cudf::device_storage_type_t<T>;
        thrust::uninitialized_fill(rmm::exec_policy_nosync(stream, temp_mr),
                                   zero_col->mutable_view().begin<Rep>(),
                                   zero_col->mutable_view().end<Rep>(),
                                   Rep{0});
      }
    });
    return zero_col;
  }

  std::unique_ptr<cudf::column> input_128;
  if (input.type().id() != cudf::type_id::DECIMAL128) {
    input_128 = cudf::cast(
      input, cudf::data_type{cudf::type_id::DECIMAL128, input.type().scale()}, stream, temp_mr);
  }
  cudf::column_view const src_128 = input_128 ? input_128->view() : input;

  auto rounded_128 =
    spark_rapids_jni::round(src_128, decimal_places, method, false, stream, temp_mr);

  // Check if rescaling from scale k (= -decimal_places) to scale 0 overflows precision 38
  __int128_t const max_unscaled_bound =
    (k <= max_decimal_precision) ? pow10_128(static_cast<int32_t>(max_decimal_precision - k))
                                 : __int128_t{1};
  auto const d_rounded = cudf::column_device_view::create(rounded_128->view(), stream, temp_mr);
  auto const policy    = rmm::exec_policy_nosync(stream, temp_mr);
  auto const begin     = thrust::make_counting_iterator<cudf::size_type>(0);
  auto const end       = begin + rounded_128->size();

  auto const overflow_pred = [d_col = *d_rounded,
                              max_unscaled_bound] __device__(cudf::size_type idx) -> bool {
    if (d_col.is_null(idx)) { return false; }
    auto const val     = d_col.element<__int128_t>(idx);
    auto const abs_val = val < 0 ? -val : val;
    return abs_val >= max_unscaled_bound;
  };

  if (thrust::find_if(policy, begin, end, overflow_pred) != end) {
    rmm::device_uvector<bool> validity(rounded_128->size(), stream, temp_mr);
    auto* d_data = rounded_128->mutable_view().data<__int128_t>();
    thrust::for_each(
      policy,
      begin,
      end,
      [d_col = *d_rounded, d_data, valid = validity.data(), max_unscaled_bound] __device__(
        cudf::size_type idx) {
        if (d_col.is_null(idx)) {
          valid[idx] = false;
          return;
        }
        auto const val     = d_data[idx];
        auto const abs_val = val < 0 ? -val : val;
        if (abs_val >= max_unscaled_bound) {
          valid[idx]  = false;
          d_data[idx] = 0;
        } else {
          valid[idx] = true;
        }
      });
    auto [null_mask, null_count] =
      cudf::bools_to_mask(cudf::device_span<bool const>(validity), stream, temp_mr);
    if (null_count > 0) { rounded_128->set_null_mask(std::move(*null_mask.release()), null_count); }
  }

  return cudf::cast(rounded_128->view(), target_dtype, stream, mr);
}

std::unique_ptr<cudf::column> bround_decimal(cudf::column_view const& input,
                                             int32_t input_precision,
                                             int32_t decimal_places,
                                             cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  return round_decimal(
    input, input_precision, decimal_places, cudf::rounding_method::HALF_EVEN, stream, mr);
}

}  // namespace cudf_spark::expressions

/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "definitions.hpp"
#include "row.cuh"
#include "utilities.hpp"

#include <cudf/column/column_device_view.cuh>
#include <cudf/column/column_factories.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cuda/std/utility>
#include <cudf/transform.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/memory_resource>
#include <cuda/std/concepts>
#include <cuda/std/limits>
#include <cuda/std/type_traits>
#include <cuda/stream>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

#include <cudf_spark/exception_with_row_index_utilities.hpp>
#include <cudf_spark/multiply.hpp>

namespace cudf_spark_jni {

namespace {

void check_multiply_inputs(cudf::data_type left_type,
                           cudf::data_type right_type,
                           cudf::size_type left_size,
                           cudf::size_type right_size,
                           bool is_ansi_mode,
                           bool is_try_mode)
{
  JNI_EXPECTS(left_type == right_type, "Input columns must have the same data type");
  JNI_EXPECTS(is_basic_spark_numeric(left_type), "Unsupported data type for multiplication.");
  JNI_EXPECTS(left_size == right_size, "Input columns must have the same size");
  JNI_EXPECTS(!(is_ansi_mode && is_try_mode),
              "Cannot enable both ANSI mode and TRY mode at the same time");
}

template <typename T>
__device__ T product(T x, T y, bool check_overflow, bool& valid)
{
  if constexpr (cuda::std::is_floating_point_v<T>) {
    valid = true;
    return x * y;
  } else {
    auto const mode = check_overflow ? cudf_spark::EvalMode::TRY : cudf_spark::EvalMode::LEGACY;
    auto const r = cudf_spark::row::integer(cudf_spark::ArithmeticOp::MULTIPLY, x, y, mode, 0);
    valid = r.valid;
    return r.value;
  }
}

/**
 * @brief Functor to perform multiplication on two accessors,
 * accessor is type of `column_accessor` or `numeric_scalar_accessor`
 */
template <typename T, typename LEFT_ACCESSOR, typename RIGHT_ACCESSOR>
struct multiply_fn {
  LEFT_ACCESSOR left_accessor;
  RIGHT_ACCESSOR right_accessor;
  bool check_overflow;
  T* results;
  bool* validity;

  __device__ void operator()(int row_idx) const
  {
    auto const [left_value, left_valid]   = left_accessor[row_idx];
    auto const [right_value, right_valid] = right_accessor[row_idx];
    if (!left_valid || !right_valid) {
      validity[row_idx] = false;
      return;
    }

    results[row_idx] = product<T>(left_value, right_value, check_overflow, validity[row_idx]);
  }
};

/**
 * @brief Functor for multiplication when both inputs are valid
 * and no overflow check is needed.
 */
template <typename T, typename LEFT_ACCESSOR, typename RIGHT_ACCESSOR>
struct multiply_no_validity_fn {
  LEFT_ACCESSOR left_accessor;
  RIGHT_ACCESSOR right_accessor;
  T* results;

  __device__ void operator()(int row_idx) const
  {
    [[maybe_unused]] auto const [left_value, left_valid]   = left_accessor[row_idx];
    [[maybe_unused]] auto const [right_value, right_valid] = right_accessor[row_idx];
    bool valid;
    results[row_idx] = product<T>(left_value, right_value, false, valid);
  }
};

template <typename T, typename LEFT_ACCESSOR, typename RIGHT_ACCESSOR>
std::unique_ptr<cudf::column> multiply_impl(cudf::data_type type,
                                            cudf::size_type num_rows,
                                            LEFT_ACCESSOR left_accessor,
                                            RIGHT_ACCESSOR right_accessor,
                                            bool check_overflow,
                                            bool both_inputs_valid,
                                            cuda::stream_ref stream,
                                            cuda::mr::device_resource_ref mr)
{
  auto result =
    cudf::make_numeric_column(type, num_rows, cudf::mask_state::UNALLOCATED, stream, mr);

  // Scenario A: Both inputs are valid and no overflow check is needed
  // No need to allocate validity vector, result has no nulls
  if (both_inputs_valid && !check_overflow) {
    thrust::for_each_n(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                       thrust::make_counting_iterator(0),
                       num_rows,
                       multiply_no_validity_fn<T, LEFT_ACCESSOR, RIGHT_ACCESSOR>{
                         left_accessor, right_accessor, result->mutable_view().begin<T>()});
    return result;
  }

  // Scenario B and other cases: Need validity vector
  // For Scenario B (both_inputs_valid && check_overflow),
  // we still need validity vector to track overflow
  auto validity =
    rmm::device_uvector<bool>(num_rows, stream, cudf::get_current_device_resource_ref());

  // execute the multiplication
  thrust::for_each_n(
    rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
    thrust::make_counting_iterator(0),
    num_rows,
    multiply_fn<T, LEFT_ACCESSOR, RIGHT_ACCESSOR>{left_accessor,
                                                  right_accessor,
                                                  check_overflow,
                                                  result->mutable_view().begin<T>(),
                                                  validity.data()});

  // collect null mask and set
  auto [null_mask, null_count] =
    cudf::bools_to_mask(cudf::device_span<bool const>(validity), stream, mr);
  if (null_count > 0) { result->set_null_mask(std::move(*null_mask), null_count); }

  return result;
}

template <typename T>
struct scalar_accessor {
  explicit scalar_accessor(cudf::scalar const& scalar)
    : value(static_cast<cudf::numeric_scalar<T> const&>(scalar).data()),
      valid(scalar.validity_data())
  {
  }

  __device__ cuda::std::pair<T, bool> operator[](int) const {
    return {*valid ? *value : T{}, *valid};
  }

  T const* value;
  bool const* valid;
};

/**
 * @brief Operator for multiply(cv, cv).
 */
struct dispatch_multiply {
  // left operand can be either a column_view or a scalar
  cudf::column_view const* left_cv;
  cudf::scalar const* left_scalar;

  // right operand can be either a column_view or a scalar
  cudf::column_view const* right_cv;
  cudf::scalar const* right_scalar;

  template <typename T>
    requires(is_basic_spark_numeric<T>())
  std::unique_ptr<cudf::column> operator()(cudf::data_type type,
                                           cudf::size_type num_rows,
                                           bool check_overflow,
                                           cuda::stream_ref stream,
                                           cuda::mr::device_resource_ref mr) const
  {
    if (left_cv != nullptr && right_cv != nullptr) {
      auto const left_cdv =
        cudf::column_device_view::create(*left_cv, stream, cudf::get_current_device_resource_ref());
      auto const right_cdv = cudf::column_device_view::create(
        *right_cv, stream, cudf::get_current_device_resource_ref());
      if (left_cv->has_nulls()) {
        auto const left_accessor = left_cdv->pair_begin<T, true>();
        if (right_cv->has_nulls()) {
          auto const right_accessor = right_cdv->pair_begin<T, true>();
          return multiply_impl<T, decltype(left_accessor), decltype(right_accessor)>(
            type, num_rows, left_accessor, right_accessor, check_overflow, false, stream, mr);
        } else {
          auto const right_accessor = right_cdv->pair_begin<T, false>();
          return multiply_impl<T, decltype(left_accessor), decltype(right_accessor)>(
            type, num_rows, left_accessor, right_accessor, check_overflow, false, stream, mr);
        }
      } else {
        auto const left_accessor = left_cdv->pair_begin<T, false>();
        if (right_cv->has_nulls()) {
          auto const right_accessor = right_cdv->pair_begin<T, true>();
          return multiply_impl<T, decltype(left_accessor), decltype(right_accessor)>(
            type, num_rows, left_accessor, right_accessor, check_overflow, false, stream, mr);
        } else {
          auto const right_accessor = right_cdv->pair_begin<T, false>();
          return multiply_impl<T, decltype(left_accessor), decltype(right_accessor)>(
            type, num_rows, left_accessor, right_accessor, check_overflow, true, stream, mr);
        }
      }
    } else if (left_cv != nullptr && right_scalar != nullptr) {
      auto const right_accessor = scalar_accessor<T>(*right_scalar);
      auto const left_cdv =
        cudf::column_device_view::create(*left_cv, stream, cudf::get_current_device_resource_ref());
      bool const both_valid =
        !check_overflow && !left_cv->has_nulls() && right_scalar->is_valid(stream);
      if (left_cv->has_nulls()) {
        auto const left_accessor = left_cdv->pair_begin<T, true>();
        return multiply_impl<T, decltype(left_accessor), decltype(right_accessor)>(
          type, num_rows, left_accessor, right_accessor, check_overflow, false, stream, mr);
      } else {
        auto const left_accessor = left_cdv->pair_begin<T, false>();
        return multiply_impl<T, decltype(left_accessor), decltype(right_accessor)>(
          type, num_rows, left_accessor, right_accessor, check_overflow, both_valid, stream, mr);
      }
    } else if (left_scalar != nullptr && right_cv != nullptr) {
      auto const left_accessor = scalar_accessor<T>(*left_scalar);
      auto const right_cdv     = cudf::column_device_view::create(
        *right_cv, stream, cudf::get_current_device_resource_ref());
      bool const both_valid =
        !check_overflow && !right_cv->has_nulls() && left_scalar->is_valid(stream);
      if (right_cv->has_nulls()) {
        auto const right_accessor = right_cdv->pair_begin<T, true>();
        return multiply_impl<T, decltype(left_accessor), decltype(right_accessor)>(
          type, num_rows, left_accessor, right_accessor, check_overflow, false, stream, mr);
      } else {
        auto const right_accessor = right_cdv->pair_begin<T, false>();
        return multiply_impl<T, decltype(left_accessor), decltype(right_accessor)>(
          type, num_rows, left_accessor, right_accessor, check_overflow, both_valid, stream, mr);
      }
    } else {
      JNI_FAIL("Unsupported combination of inputs for multiplication.");
    }
  }

  template <typename T>
    requires(!is_basic_spark_numeric<T>())
  std::unique_ptr<cudf::column> operator()(cudf::data_type type,
                                           cudf::size_type num_rows,
                                           bool check_overflow,
                                           cuda::stream_ref stream,
                                           cuda::mr::device_resource_ref mr) const
  {
    JNI_FAIL("Unsupported type when multiply.");
  }
};

}  // anonymous namespace

std::unique_ptr<cudf::column> multiply(cudf::column_view const& left_cv,
                                       cudf::column_view const& right_cv,
                                       bool is_ansi_mode,
                                       bool is_try_mode,
                                       cuda::stream_ref stream,
                                       cuda::mr::device_resource_ref mr)
{
  check_multiply_inputs(
    left_cv.type(), right_cv.type(), left_cv.size(), right_cv.size(), is_ansi_mode, is_try_mode);
  auto result = cudf::type_dispatcher(left_cv.type(),
                                      dispatch_multiply{&left_cv, nullptr, &right_cv, nullptr},
                                      left_cv.type(),
                                      left_cv.size(),
                                      is_ansi_mode || is_try_mode,
                                      stream,
                                      mr);
  // check for overflow if ANSI mode is enabled
  if (is_ansi_mode) {
    // throw an error if any row has an overflow if ANSI mode is enabled
    cudf_spark_jni::throw_row_error_if_any(left_cv, right_cv, result->view(), stream);
  }
  return result;
}

std::unique_ptr<cudf::column> multiply(cudf::column_view const& left_cv,
                                       cudf::scalar const& right_scalar,
                                       bool is_ansi_mode,
                                       bool is_try_mode,
                                       cuda::stream_ref stream,
                                       cuda::mr::device_resource_ref mr)
{
  check_multiply_inputs(
    left_cv.type(), right_scalar.type(), left_cv.size(), left_cv.size(), is_ansi_mode, is_try_mode);
  auto result = cudf::type_dispatcher(left_cv.type(),
                                      dispatch_multiply{&left_cv, nullptr, nullptr, &right_scalar},
                                      left_cv.type(),
                                      left_cv.size(),
                                      is_ansi_mode || is_try_mode,
                                      stream,
                                      mr);
  // check for overflow if ANSI mode is enabled
  if (is_ansi_mode) {
    // throw an error if any row has an overflow if ANSI mode is enabled
    cudf_spark_jni::throw_row_error_if_any(left_cv, right_scalar, result->view(), stream);
  }
  return result;
}

std::unique_ptr<cudf::column> multiply(cudf::scalar const& left_scalar,
                                       cudf::column_view const& right_cv,
                                       bool is_ansi_mode,
                                       bool is_try_mode,
                                       cuda::stream_ref stream,
                                       cuda::mr::device_resource_ref mr)
{
  check_multiply_inputs(left_scalar.type(),
                        right_cv.type(),
                        right_cv.size(),
                        right_cv.size(),
                        is_ansi_mode,
                        is_try_mode);
  auto result = cudf::type_dispatcher(left_scalar.type(),
                                      dispatch_multiply{nullptr, &left_scalar, &right_cv, nullptr},
                                      right_cv.type(),
                                      right_cv.size(),
                                      is_ansi_mode || is_try_mode,
                                      stream,
                                      mr);
  // check for overflow if ANSI mode is enabled
  if (is_ansi_mode) {
    // throw an error if any row has an overflow if ANSI mode is enabled
    cudf_spark_jni::throw_row_error_if_any(left_scalar, right_cv, result->view(), stream);
  }
  return result;
}

}  // namespace cudf_spark_jni

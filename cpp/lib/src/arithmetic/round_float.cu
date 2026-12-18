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
#include "nvtx_ranges.hpp"
#include "row.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/type_dispatcher.hpp>
#include <cudf_spark/round_float.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

namespace cudf_spark_jni {
namespace {
struct round_dispatch {
  template <class T>
  void operator()(cudf::column_view input, cudf::mutable_column_view output, int places,
                  cudf_spark::ArithmeticOp op, int* error, cuda::stream_ref stream) const
  {
    using namespace cudf_spark;
    if constexpr (cuda::std::is_floating_point_v<T> ||
                  (cuda::std::is_integral_v<T> && cuda::std::is_signed_v<T>)) {
      auto src = input.data<T>();
      auto dst = output.data<T>();
      auto mask = input.null_mask();
      auto offset = input.offset();
      thrust::for_each_n(rmm::exec_policy_nosync(stream, cudf::get_current_device_resource_ref()),
                         thrust::make_counting_iterator(0), input.size(),
                         [src, dst, mask, offset, places, op, error] __device__(int i) {
                           auto bit = offset + i;
                           if (mask && !(mask[bit / 32] & (1u << (bit % 32)))) {
                             dst[i] = 0;
                             return;
                           }
                           if constexpr (cuda::std::is_floating_point_v<T>) {
                             dst[i] = row::round_float(src[i], places, op == ArithmeticOp::BROUND);
                           } else {
                             auto r =
                                 row::integer(op, src[i], T{},
                                              error ? EvalMode::ANSI : EvalMode::LEGACY, places);
                             if (!r.valid)
                               atomicMin(error, i);
                             dst[i] = r.value;
                           }
                         });
    } else {
      JNI_FAIL("Unsupported rounding input");
    }
  }
};
}  // namespace

std::unique_ptr<cudf::column> round(cudf::column_view const& input, int32_t places,
                                    cudf::rounding_method method, bool ansi,
                                    cuda::stream_ref stream, cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(
      method == cudf::rounding_method::HALF_UP || method == cudf::rounding_method::HALF_EVEN,
      "Unsupported rounding method");
  if (cudf::is_fixed_point(input.type())) {
    return cudf::round_decimal(input, places, method, stream, mr);
  }
  auto result = cudf::make_fixed_width_column(input.type(), input.size(),
                                              cudf::copy_bitmask(input, stream, mr),
                                              input.null_count(), stream, mr);
  auto op = method == cudf::rounding_method::HALF_UP ? cudf_spark::ArithmeticOp::ROUND
                                                     : cudf_spark::ArithmeticOp::BROUND;
  auto n = input.size();
  if (!n)
    return result;
  if (ansi && places < 0 && cudf::is_integral(input.type())) {
    rmm::device_scalar<int> first(n, stream, mr);
    cudf::type_dispatcher(input.type(), round_dispatch{}, input, result->mutable_view(), places, op,
                          first.data(), stream);
    auto row = first.value(stream);
    if (row < n)
      throw exception_with_row_index(row);
  } else {
    cudf::type_dispatcher(input.type(), round_dispatch{}, input, result->mutable_view(), places, op,
                          nullptr, stream);
  }
  return result;
}

std::unique_ptr<cudf::column> round(cudf::column_view const& input, int32_t places,
                                    cudf::rounding_method method, cuda::stream_ref stream,
                                    cuda::mr::device_resource_ref mr)
{
  return cudf_spark_jni::round(input, places, method, false, stream, mr);
}
}  // namespace cudf_spark_jni

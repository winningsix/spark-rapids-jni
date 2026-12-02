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

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/round.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <cudf_spark/exception.hpp>
#include <cudf_spark/types.hpp>

#include <cstdint>
#include <memory>

namespace cudf_spark::expressions {

[[nodiscard]] std::unique_ptr<cudf::column> round(
  cudf::column_view const& input,
  int32_t decimal_places            = 0,
  cudf::rounding_method method      = cudf::rounding_method::HALF_UP,
  eval_mode mode                    = eval_mode::LEGACY,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> bround(
  cudf::column_view const& input,
  int32_t decimal_places            = 0,
  eval_mode mode                    = eval_mode::LEGACY,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] decimal_type compute_round_decimal_type(decimal_type input_type,
                                                      int32_t decimal_places);

[[nodiscard]] std::unique_ptr<cudf::column> round_decimal(
  cudf::column_view const& input,
  int32_t input_precision,
  int32_t decimal_places            = 0,
  cudf::rounding_method method      = cudf::rounding_method::HALF_UP,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> bround_decimal(
  cudf::column_view const& input,
  int32_t input_precision,
  int32_t decimal_places            = 0,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark::expressions

namespace cudf_spark {

using expressions::bround;
using expressions::bround_decimal;
using expressions::compute_round_decimal_type;
using expressions::round;
using expressions::round_decimal;

}  // namespace cudf_spark

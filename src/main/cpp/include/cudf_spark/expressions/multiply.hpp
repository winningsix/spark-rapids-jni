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
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>

#include <cudf_spark/exception.hpp>
#include <cudf_spark/types.hpp>

#include <memory>

namespace cudf_spark::expressions {

[[nodiscard]] std::unique_ptr<cudf::column> multiply(
  cudf::column_view const& left,
  cudf::column_view const& right,
  eval_mode mode                    = eval_mode::LEGACY,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> multiply(
  cudf::column_view const& left,
  cudf::scalar const& right,
  eval_mode mode                    = eval_mode::LEGACY,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> multiply(
  cudf::scalar const& left,
  cudf::column_view const& right,
  eval_mode mode                    = eval_mode::LEGACY,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] decimal_type compute_multiply_decimal_type(decimal_type left_type,
                                                         decimal_type right_type,
                                                         bool allow_precision_loss = true);

[[nodiscard]] std::unique_ptr<cudf::column> multiply_decimal(
  cudf::column_view const& left,
  cudf::column_view const& right,
  decimal_type output_type,
  eval_mode mode                    = eval_mode::LEGACY,
  bool cast_interim_result          = true,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> multiply_decimal(
  cudf::column_view const& left,
  cudf::scalar const& right,
  decimal_type output_type,
  eval_mode mode                    = eval_mode::LEGACY,
  bool cast_interim_result          = true,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

[[nodiscard]] std::unique_ptr<cudf::column> multiply_decimal(
  cudf::scalar const& left,
  cudf::column_view const& right,
  decimal_type output_type,
  eval_mode mode                    = eval_mode::LEGACY,
  bool cast_interim_result          = true,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  rmm::device_async_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark::expressions

namespace cudf_spark {

using expressions::compute_multiply_decimal_type;
using expressions::multiply;
using expressions::multiply_decimal;

}  // namespace cudf_spark

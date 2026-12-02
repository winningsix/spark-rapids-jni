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

#include <cudf/round.hpp>
#include <cudf/types.hpp>

#include <cstdint>

namespace cudf_spark {

enum class eval_mode : int32_t {
  LEGACY = 0,
  ANSI   = 1,
  TRY    = 2,
};

using rounding_mode = cudf::rounding_method;

struct decimal_type {
  int32_t precision;
  int32_t scale;

  constexpr bool operator==(decimal_type const&) const = default;
};

[[nodiscard]] cudf::data_type to_cudf_data_type(decimal_type type);

}  // namespace cudf_spark

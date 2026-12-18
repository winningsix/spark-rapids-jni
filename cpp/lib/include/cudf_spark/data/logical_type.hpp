/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf/types.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace cudf_spark {

enum class EvalMode : uint8_t {
  LEGACY = 0,
  ANSI   = 1,
  TRY    = 2,
};

enum class LogicalKind : uint8_t {
  NULL_TYPE = 0,
  BOOLEAN,
  INT8,
  INT16,
  INT32,
  INT64,
  FLOAT32,
  FLOAT64,
  DECIMAL,
  DATE32,
  TIMESTAMP_LTZ,
  TIMESTAMP_NTZ,
  YEAR_MONTH_INTERVAL,
  DAY_TIME_INTERVAL,
  STRING,
  BINARY,
  ARRAY,
  MAP,
  STRUCT,
};

struct LogicalType {
  LogicalKind kind{LogicalKind::NULL_TYPE};
  bool nullable{true};
  bool prefer_string_view{false};
  uint8_t precision{0};
  int8_t scale{0};
  uint16_t tz_id{0};
  std::vector<LogicalType> children{};
  std::vector<std::string> field_names{};

  [[nodiscard]] cudf::data_type to_physical_cudf_type() const noexcept
  {
    switch (kind) {
      case LogicalKind::BOOLEAN: return cudf::data_type{cudf::type_id::BOOL8};
      case LogicalKind::INT8: return cudf::data_type{cudf::type_id::INT8};
      case LogicalKind::INT16: return cudf::data_type{cudf::type_id::INT16};
      case LogicalKind::INT32:
      case LogicalKind::YEAR_MONTH_INTERVAL: return cudf::data_type{cudf::type_id::INT32};
      case LogicalKind::INT64:
      case LogicalKind::DAY_TIME_INTERVAL: return cudf::data_type{cudf::type_id::INT64};
      case LogicalKind::FLOAT32: return cudf::data_type{cudf::type_id::FLOAT32};
      case LogicalKind::FLOAT64: return cudf::data_type{cudf::type_id::FLOAT64};
      case LogicalKind::DECIMAL: {
        int32_t const cudf_scale = -static_cast<int32_t>(scale);
        if (precision <= 9) { return cudf::data_type{cudf::type_id::DECIMAL32, cudf_scale}; }
        if (precision <= 18) { return cudf::data_type{cudf::type_id::DECIMAL64, cudf_scale}; }
        return cudf::data_type{cudf::type_id::DECIMAL128, cudf_scale};
      }
      case LogicalKind::DATE32: return cudf::data_type{cudf::type_id::TIMESTAMP_DAYS};
      case LogicalKind::TIMESTAMP_LTZ:
      case LogicalKind::TIMESTAMP_NTZ: return cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS};
      case LogicalKind::STRING:
        return cudf::data_type{cudf::type_id::STRING};
      case LogicalKind::BINARY:
      case LogicalKind::ARRAY: return cudf::data_type{cudf::type_id::LIST};
      case LogicalKind::MAP:
      case LogicalKind::STRUCT: return cudf::data_type{cudf::type_id::STRUCT};
      case LogicalKind::NULL_TYPE: return cudf::data_type{cudf::type_id::EMPTY};
    }
    return cudf::data_type{cudf::type_id::EMPTY};
  }
};

}  // namespace cudf_spark

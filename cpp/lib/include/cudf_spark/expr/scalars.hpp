/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf_spark/data/column_handle.hpp>

#include <span>
#include <string_view>

namespace cudf_spark {
enum class DecimalOp { ADD, SUBTRACT, MULTIPLY, DIVIDE, REMAINDER };
// Interpret signed integer values as the unscaled representation.
// Optional physical row IDs control the minimum ANSI error index on compacted inputs.
ColumnHandle make_decimal(ColumnHandle const&,
                          LogicalType output,
                          ExecContext&,
                          cudf::device_span<int const> row_ids = {});
ColumnHandle decimal_binary(
  DecimalOp, ColumnHandle const&, ColumnHandle const&, LogicalType output, ExecContext&);
ColumnHandle cast_integer(ColumnHandle const& strings,
                          LogicalType output,
                          ExecContext&,
                          cudf::device_span<int const> row_ids = {});
ColumnHandle like(ColumnHandle const&,
                  std::string_view pattern,
                  ExecContext&,
                  std::string_view escape = "\\");
ColumnHandle concat(std::span<ColumnHandle const>, ExecContext&);

struct SessionTransition {
  int64_t utc_micros;
  int64_t offset_micros;
};
class SessionTimeZone {
 public:
  explicit SessionTimeZone(std::string_view name);
  [[nodiscard]] std::span<SessionTransition const> transitions() const { return entries_; }

 private:
  std::vector<SessionTransition> entries_;
};
// LTZ uses the supplied session zone. NTZ and dates retain their wall time.
ColumnHandle to_date(ColumnHandle const&, SessionTimeZone const&, ExecContext&);
ColumnHandle date_format(ColumnHandle const&,
                         std::string_view pattern,
                         SessionTimeZone const&,
                         ExecContext&);
}  // namespace cudf_spark

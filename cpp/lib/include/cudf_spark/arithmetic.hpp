// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf_spark/data/batch_view.hpp>
#include <cudf_spark/exception_with_row_index.hpp>

namespace cudf_spark {
using cudf_spark_jni::exception_with_row_index;

enum class ArithmeticOp {
  ADD,
  SUBTRACT,
  MULTIPLY,
  DIVIDE,
  INTEGER_DIVIDE,
  REMAINDER,
  PMOD,
  NEGATE,
  ABS,
  ROUND,
  BROUND,
  MAKE_DECIMAL,
  UNSCALED_VALUE
};

// Numeric operands may be flat (including native DICTIONARY32), constant,
// or dictionary encoded. Cast string views before arithmetic. Inputs must
// already have Spark's numeric coercions. Decimal scales use Spark's sign.
// INTEGER_DIVIDE and UNSCALED_VALUE produce INT64.
// Inactive rows are null. ANSI throws at the lowest active failing logical
// row (relative to the slice). TRY returns null on error. LEGACY wraps signed
// integers and nulls division by zero and decimal overflow.
ColumnHandle arithmetic(ArithmeticOp op, ColumnHandle const& lhs, ColumnHandle const& rhs,
                        LogicalType output, ExecContext const& ctx = {}, ActiveRowMask active = {});

// decimal_places is Spark's rounding scale for ROUND and BROUND. The decimal
// output scale can differ from the rounding scale (e.g. round to hundreds).
ColumnHandle arithmetic(ArithmeticOp op, ColumnHandle const& input, LogicalType output,
                        int32_t decimal_places = 0, ExecContext const& ctx = {},
                        ActiveRowMask active = {});
// Single-pass signed integer round(a * b + c, places). Each intermediate
// uses the input width and evaluation mode. op must be ROUND or BROUND.
ColumnHandle multiply_add_round(ColumnHandle const& a, ColumnHandle const& b, ColumnHandle const& c,
                                ArithmeticOp op, int places, ExecContext const& ctx = {},
                                ActiveRowMask active = {});
}  // namespace cudf_spark

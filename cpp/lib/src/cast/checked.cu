/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>

#include <rmm/device_scalar.hpp>

#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/expr/scalars.hpp>

namespace cudf_spark {
namespace {
using Kind = LogicalKind;
struct Source {
  void const* data;
  int const* offsets;
  unsigned const* mask;
  int start, width;
  bool const* overflow;
  int const* row_ids;
};
__device__ bool parse(char const* p, char const* end, bool legacy, __int128& x)
{
  while (p < end && (unsigned char)*p <= 32)
    ++p;
  while (end > p && (unsigned char)end[-1] <= 32)
    --end;
  bool negative = p < end && *p == '-';
  if (negative || (p < end && *p == '+')) ++p;
  bool digit = false, point = false;
  for (; p < end; ++p) {
    if (legacy && !point && *p == '.') {
      point = true;
      continue;
    }
    if (*p < '0' || *p > '9') return false;
    digit = true;
    if (!point) {
      x = x * 10 + (*p - '0');
      if (x > (__int128{1} << 63)) return false;
    }
  }
  if (negative) x = -x;
  return digit;
}
__global__ void narrow(Source input,
                       int rows,
                       int width,
                       __int128 limit,
                       bool legacy,
                       void* output,
                       unsigned* mask,
                       int* error)
{
  int i      = blockIdx.x * blockDim.x + threadIdx.x;
  int row    = i < rows ? i + input.start : 0;
  bool valid = i < rows && (!input.mask || ((input.mask[row / 32] >> (row % 32)) & 1));
  __int128 x = 0;
  if (valid) {
    bool ok = !input.overflow || !input.overflow[i];
    if (input.offsets) {
      auto p = static_cast<char const*>(input.data);
      ok     = p && parse(p + input.offsets[row], p + input.offsets[row + 1], legacy, x);
    } else if (ok) {
      switch (input.width) {
        case 1: x = static_cast<int8_t const*>(input.data)[row]; break;
        case 2: x = static_cast<int16_t const*>(input.data)[row]; break;
        case 4: x = static_cast<int32_t const*>(input.data)[row]; break;
        case 8: x = static_cast<int64_t const*>(input.data)[row]; break;
        default: x = static_cast<__int128 const*>(input.data)[row];
      }
    }
    valid = ok && x < limit && (input.offsets ? x >= -limit : x > -limit);
    if (!valid && error) atomicMin(error, input.row_ids ? input.row_ids[i] : i);
  }
  if (i < rows) {
    switch (width) {
      case 1: static_cast<int8_t*>(output)[i] = x; break;
      case 2: static_cast<int16_t*>(output)[i] = x; break;
      case 4: static_cast<int32_t*>(output)[i] = x; break;
      case 8: static_cast<int64_t*>(output)[i] = x; break;
      default: static_cast<__int128*>(output)[i] = x;
    }
  }
  auto bits = __ballot_sync(~0u, valid);
  if (i < rows && i % 32 == 0) mask[i / 32] = bits;
}
ColumnHandle checked(cudf::column_view input,
                     LogicalType output,
                     ExecContext& ctx,
                     bool const* overflow                 = nullptr,
                     cudf::device_span<int const> row_ids = {})
{
  auto type = output.to_physical_cudf_type();
  int n     = input.size();
  if (!n) return ColumnHandle::from_owned_column(output, cudf::make_empty_column(type));
  int width = cudf::size_of(type);
  CUDF_EXPECTS(row_ids.empty() || row_ids.size() == size_t(n), "Mismatched row IDs");
  Source s{input.head(),
           nullptr,
           input.null_mask(),
           input.offset(),
           0,
           overflow,
           row_ids.empty() ? nullptr : row_ids.data()};
  __int128 limit = 1;
  if (input.type().id() == cudf::type_id::STRING) {
    auto offsets = cudf::strings_column_view(input).offsets();
    CUDF_EXPECTS(offsets.type().id() == cudf::type_id::INT32, "Expected INT32 offsets");
    s.offsets = offsets.data<int>();
    limit <<= width * 8 - 1;
  } else {
    s.width = cudf::size_of(input.type());
    for (int i = 0; i < output.precision; ++i)
      limit *= 10;
  }
  auto col =
    cudf::make_fixed_width_column(type, n, cudf::mask_state::UNINITIALIZED, ctx.stream, ctx.mr);
  auto view    = col->mutable_view();
  int sentinel = INT32_MAX;
  rmm::device_scalar<int> error(sentinel, ctx.stream, ctx.mr);
  bool ansi = ctx.default_eval_mode == EvalMode::ANSI;
  narrow<<<1 + (n - 1) / 256, 256, 0, ctx.stream.get()>>>(s,
                                                          n,
                                                          width,
                                                          limit,
                                                          ctx.default_eval_mode == EvalMode::LEGACY,
                                                          view.head(),
                                                          view.null_mask(),
                                                          ansi ? error.data() : nullptr);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  if (ansi) {
    int row = error.value(ctx.stream);
    if (row != INT32_MAX) throw cudf_spark_jni::exception_with_row_index(row);
  }
  col->set_null_count(cudf::null_count(view.null_mask(), 0, n, ctx.stream, ctx.mr));
  return ColumnHandle::from_owned_column(output, std::move(col));
}
void decimal(LogicalType const& t)
{
  CUDF_EXPECTS(t.kind == Kind::DECIMAL && t.precision > 0 && t.precision <= 38 && t.scale >= -38 &&
                 t.scale <= t.precision,
               "Invalid decimal type");
}
ColumnHandle widen(ColumnHandle const& input, ExecContext& ctx)
{
  auto t = input.logical_type();
  decimal(t);
  auto flat = input.materialize_flat({}, ctx);
  if (t.precision > 18) return flat;
  t.precision = 38;
  return ColumnHandle::from_owned_column(
    t, cudf::cast(flat.flat_view(), t.to_physical_cudf_type(), ctx.stream, ctx.mr));
}
}  // namespace
ColumnHandle make_decimal(ColumnHandle const& input,
                          LogicalType output,
                          ExecContext& ctx,
                          cudf::device_span<int const> row_ids)
{
  decimal(output);
  auto kind = input.logical_type().kind;
  CUDF_EXPECTS(kind >= Kind::INT8 && kind <= Kind::INT64, "Expected signed integer");
  auto flat = input.materialize_flat({}, ctx);
  return checked(flat.flat_view(), output, ctx, nullptr, row_ids);
}
ColumnHandle cast_integer(ColumnHandle const& strings,
                          LogicalType output,
                          ExecContext& ctx,
                          cudf::device_span<int const> row_ids)
{
  CUDF_EXPECTS(strings.logical_type().kind == Kind::STRING && output.kind >= Kind::INT8 &&
                 output.kind <= Kind::INT64,
               "Expected string to integer cast");
  auto flat = strings.materialize_flat({}, ctx);
  return checked(flat.flat_view(), output, ctx, nullptr, row_ids);
}
ColumnHandle decimal_binary(DecimalOp op,
                            ColumnHandle const& lhs,
                            ColumnHandle const& rhs,
                            LogicalType output,
                            ExecContext& ctx)
{
  decimal(output);
  auto left = widen(lhs, ctx), right = widen(rhs, ctx);
  auto a = left.flat_view(), b = right.flat_view();
  int scale = -output.scale;
  std::unique_ptr<cudf::table> result;
  switch (op) {
    case DecimalOp::ADD: result = cudf::jni::add_decimal128(a, b, scale, ctx.stream, ctx.mr); break;
    case DecimalOp::SUBTRACT:
      result = cudf::jni::sub_decimal128(a, b, scale, ctx.stream, ctx.mr);
      break;
    case DecimalOp::MULTIPLY:
      result = cudf::jni::multiply_decimal128(a, b, scale, false, ctx.stream, ctx.mr);
      break;
    case DecimalOp::DIVIDE:
      result = cudf::jni::divide_decimal128(a, b, scale, ctx.stream, ctx.mr);
      break;
    case DecimalOp::REMAINDER:
      result = cudf::jni::remainder_decimal128(a, b, scale, ctx.stream, ctx.mr);
      break;
    default: CUDF_FAIL("Unsupported decimal operation");
  }
  return checked(
    result->get_column(1).view(), output, ctx, result->get_column(0).view().data<bool>());
}
}  // namespace cudf_spark

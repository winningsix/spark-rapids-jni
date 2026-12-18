/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/convert/convert_datetime.hpp>

#include <rmm/device_buffer.hpp>

#include <cudf_spark/expr/scalars.hpp>

#include <cctype>

namespace cudf_spark {
namespace {
__global__ void localize(
  int64_t const* in, int size, SessionTransition const* table, int count, int64_t* out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size) return;
  auto value = in[i];
  int lo = 0, hi = count;
  while (lo + 1 < hi) {
    int mid = lo + (hi - lo) / 2;
    if (table[mid].utc_micros <= value)
      lo = mid;
    else
      hi = mid;
  }
  out[i] = static_cast<uint64_t>(value) + table[lo].offset_micros;
}
ColumnHandle local(ColumnHandle const& input, SessionTimeZone const& zone, ExecContext& ctx)
{
  auto flat = input.materialize_flat({}, ctx);
  auto t    = input.logical_type().kind;
  if (t == LogicalKind::DATE32 || t == LogicalKind::TIMESTAMP_NTZ) return flat;
  CUDF_EXPECTS(t == LogicalKind::TIMESTAMP_LTZ, "Expected date or timestamp");
  auto v = flat.flat_view();
  if (!v.size()) return flat;
  auto table = zone.transitions();
  rmm::device_buffer buffer(table.data(), table.size_bytes(), ctx.stream, ctx.mr);
  auto out = cudf::make_fixed_width_column(v.type(),
                                           v.size(),
                                           cudf::copy_bitmask(v, ctx.stream, ctx.mr),
                                           v.null_count(),
                                           ctx.stream,
                                           ctx.mr);
  localize<<<1 + (v.size() - 1) / 256, 256, 0, ctx.stream.get()>>>(
    v.data<int64_t>(),
    v.size(),
    static_cast<SessionTransition const*>(buffer.data()),
    table.size(),
    out->mutable_view().data<int64_t>());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  return ColumnHandle::from_owned_column({LogicalKind::TIMESTAMP_NTZ}, std::move(out));
}
__global__ void day_number(int64_t const* data, int n, int* days)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    constexpr int64_t day = 86400000000LL;
    days[i]               = data[i] / day - (data[i] % day < 0);
  }
}
std::string translate(std::string_view pattern)
{
  std::string fmt;
  bool quoted = false;
  while (!pattern.empty()) {
    if (pattern.starts_with("''")) {
      fmt += "'";
      pattern.remove_prefix(2);
      continue;
    }
    if (pattern.front() == '\'') {
      quoted = !quoted;
      pattern.remove_prefix(1);
      continue;
    }
    if (quoted || !std::isalpha(static_cast<unsigned char>(pattern.front()))) {
      if (pattern.front() == '%') fmt += '%';
      fmt += pattern.front();
      pattern.remove_prefix(1);
      continue;
    }
    size_t n = 1;
    while (n < pattern.size() && pattern[n] == pattern.front())
      ++n;
    auto token = pattern.substr(0, n);
    if (token == "yyyy")
      fmt += "%Y";
    else if (token == "yy")
      fmt += "%y";
    else if (token == "MM")
      fmt += "%m";
    else if (token == "dd")
      fmt += "%d";
    else if (token == "HH")
      fmt += "%H";
    else if (token == "mm")
      fmt += "%M";
    else if (token == "ss")
      fmt += "%S";
    else if (token.front() == 'S' && n <= 9)
      fmt += "%" + std::to_string(n) + "f";
    else
      CUDF_FAIL("Unsupported datetime pattern");
    pattern.remove_prefix(n);
  }
  CUDF_EXPECTS(!quoted, "Unclosed literal");
  return fmt;
}
}  // namespace
ColumnHandle to_date(ColumnHandle const& input, SessionTimeZone const& zone, ExecContext& ctx)
{
  auto flat = local(input, zone, ctx);
  auto v    = flat.flat_view();
  if (v.type().id() == cudf::type_id::TIMESTAMP_DAYS) return flat;
  LogicalType date{LogicalKind::DATE32};
  auto out = cudf::make_fixed_width_column(date.to_physical_cudf_type(),
                                           v.size(),
                                           cudf::copy_bitmask(v, ctx.stream, ctx.mr),
                                           v.null_count(),
                                           ctx.stream,
                                           ctx.mr);
  if (v.size())
    day_number<<<1 + (v.size() - 1) / 256, 256, 0, ctx.stream.get()>>>(
      v.data<int64_t>(), v.size(), out->mutable_view().data<int>());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  return ColumnHandle::from_owned_column(date, std::move(out));
}
ColumnHandle date_format(ColumnHandle const& input,
                         std::string_view pattern,
                         SessionTimeZone const& zone,
                         ExecContext& ctx)
{
  auto flat = local(input, zone, ctx);
  cudf::strings_column_view names(
    cudf::column_view{cudf::data_type{cudf::type_id::STRING}, 0, nullptr, nullptr, 0});
  return ColumnHandle::from_owned_column(
    {LogicalKind::STRING},
    cudf::strings::from_timestamps(
      flat.flat_view(), translate(pattern), names, ctx.stream, ctx.mr));
}
}  // namespace cudf_spark

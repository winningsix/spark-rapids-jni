/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/strings/combine.hpp>
#include <cudf/strings/contains.hpp>
#include <cudf/table/table_view.hpp>

#include <cudf_spark/expr/scalars.hpp>

namespace cudf_spark {
ColumnHandle like(ColumnHandle const& input,
                  std::string_view pattern,
                  ExecContext& ctx,
                  std::string_view escape)
{
  CUDF_EXPECTS(escape.size() <= 1, "Expected one ASCII escape character");
  if (!escape.empty())
    for (size_t i = 0; i < pattern.size(); ++i)
      if (pattern[i] == escape.front()) {
        ++i;
        CUDF_EXPECTS(i < pattern.size() &&
                       (pattern[i] == escape.front() || pattern[i] == '%' || pattern[i] == '_'),
                     "Invalid LIKE escape");
      }
  auto flat = input.materialize_flat({}, ctx);
  return ColumnHandle::from_owned_column(
    {LogicalKind::BOOLEAN},
    cudf::strings::like(
      cudf::strings_column_view(flat.flat_view()), pattern, escape, ctx.stream, ctx.mr));
}
ColumnHandle concat(std::span<ColumnHandle const> inputs, ExecContext& ctx)
{
  CUDF_EXPECTS(!inputs.empty(), "Missing concat arguments");
  std::vector<ColumnHandle> keep;
  std::vector<cudf::column_view> views;
  for (auto const& arg : inputs) {
    CUDF_EXPECTS(arg.logical_type().kind == LogicalKind::STRING, "Expected strings");
    keep.push_back(arg.materialize_flat({}, ctx));
    views.push_back(keep.back().flat_view());
  }
  if (inputs.size() == 1) return keep.front();
  cudf::string_scalar sep("", true, ctx.stream, ctx.mr), missing("", false, ctx.stream, ctx.mr);
  return ColumnHandle::from_owned_column(
    {LogicalKind::STRING},
    cudf::strings::concatenate(cudf::table_view{views},
                               sep,
                               missing,
                               cudf::strings::separator_on_nulls::YES,
                               ctx.stream,
                               ctx.mr));
}
}  // namespace cudf_spark

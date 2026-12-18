// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf_spark/cast.hpp>
#include <cudf_spark/json_path.hpp>

namespace cudf_spark_jni {

/// Evaluate a Spark JSON path. Malformed paths, absent values and inactive
/// rows produce null. Path depth errors follow parse_json_path.
std::unique_ptr<cudf::column> get_json_object(ColumnHandle const& input, std::string_view path,
                                              ActiveRowMask active = {}, ExecContext ctx = {});

/// One string column per literal field name, in request order. Duplicate
/// keys in the JSON object select the last non-null occurrence.
std::vector<std::unique_ptr<cudf::column>> json_tuple(ColumnHandle const& input,
                                                      std::vector<std::string> const& names,
                                                      ActiveRowMask active = {},
                                                      ExecContext ctx = {});

}  // namespace cudf_spark_jni

#if __has_include(<cudf_spark/data/batch_view.hpp>)
namespace cudf_spark {
inline auto get_json_object(ColumnHandle const& input, std::string_view path,
                            ActiveRowMask active = {}, ExecContext const& ctx = {})
{
  return cast_support::with_input(
      input, active, ctx, [&](auto const& view, auto mask, auto context) {
        return cudf_spark_jni::get_json_object(view, path, mask, context);
      });
}

inline auto json_tuple(ColumnHandle const& input, std::vector<std::string> const& names,
                       ActiveRowMask active = {}, ExecContext const& ctx = {})
{
  return cast_support::with_input(input, active, ctx,
                                  [&](auto const& view, auto mask, auto context) {
                                    return cudf_spark_jni::json_tuple(view, names, mask, context);
                                  });
}
}  // namespace cudf_spark
#endif

/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cudf_spark/data/batch_view.hpp>

#include <cudf/table/table.hpp>

#include <filesystem>
#include <string_view>

namespace cudf_spark::expr {
struct Program;
struct Options {
  EvalMode default_mode{EvalMode::LEGACY};
  // An empty path selects the precompiled interpreter. A private writable
  // directory enables specialization and persistent caching of linked cubins.
  std::filesystem::path cache_directory{};
};
struct CompiledExpression {
  std::shared_ptr<Program const> program;
  int nodes;
  bool cache_hit;
};

[[nodiscard]] bool check_supported(std::string_view extended_expression);
[[nodiscard]] CompiledExpression compile(std::string_view extended_expression,
                                         Options options = {});
// Borrow flat columns in base-schema order and transfer ownership of the results.
[[nodiscard]] std::unique_ptr<cudf::table> execute_table(CompiledExpression const&,
                                                         cudf::table_view,
                                                         ExecContext&,
                                                         bool filter = false);
// Selection and active bits refer to physical rows. Inactive outputs are null.
// An ANSI failure reports the smallest participating physical row index.
[[nodiscard]] BatchView execute(CompiledExpression const&,
                                BatchView const&,
                                ExecContext&,
                                ActiveRowMask active = {});
}  // namespace cudf_spark::expr

/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "eval.cuh"

#include <cuda.h>

#include <cudf_spark/expr/engine.hpp>

namespace cudf_spark::expr {
enum Projection { Like = 100, Concat, DateFormat, ToDate, MakeDecimal, Round, BRound, Coalesce, Reverse, Length, ScalarCast };
constexpr int Date = 8, Timestamp = 9, TimestampTZ = 10;
LogicalType logical(int type);
struct Module {
  CUmodule module{};
  CUfunction kernel{};
  ~Module()
  {
    if (module) cuModuleUnload(module);
  }
};
struct Program {
  Plan plan{};
  std::shared_ptr<Module> module;
  std::vector<int> fields;
  std::vector<std::string> paths;
  std::vector<std::string> zones;
  bool ansi{};
  bool projections{};
};
bool specialize(Program&, std::filesystem::path const&);
BatchView project(Program const&, BatchView const&, ExecContext&, ActiveRowMask);
}  // namespace cudf_spark::expr

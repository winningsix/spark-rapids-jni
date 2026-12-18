/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cudf_spark/ops/batch.hpp>
#include <cudf_spark/ops/partial_stage.hpp>
#include <functional>
namespace cudf_spark::ops
{
// Sequential, same-stream nodes. A scratch span may not escape the callback.
// Retained outputs are allocated separately through the context.
struct SubgraphNode {
  size_t scratch_bytes;
  size_t output_bytes;
  std::function<void(cudf::device_span<std::byte>, ExecContext&)> run;
};
struct SubgraphExecutor {
  [[nodiscard]] BatchView execute(BatchView batch, std::span<PartialStage const> stages,
                                  ExecContext& ctx) const;
  static MemoryEstimate estimate(std::span<SubgraphNode const>);
  static void execute(std::span<SubgraphNode const>, ExecContext&);
};
}  // namespace cudf_spark::ops

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cudf_spark/ops/subgraph_executor.hpp>
#include <cudf/utilities/error.hpp>
namespace cudf_spark::ops
{
MemoryEstimate SubgraphExecutor::estimate(std::span<SubgraphNode const> nodes)
{
  MemoryEstimate result;
  for (auto const& node : nodes) {
    result.min_scratch_bytes = std::max(result.min_scratch_bytes, node.scratch_bytes);
    CUDF_EXPECTS(node.output_bytes <= SIZE_MAX - result.estimated_output_bytes,
                 "Output size overflow");
    result.estimated_output_bytes += node.output_bytes;
  }
  result.optimal_scratch_bytes = result.min_scratch_bytes;
  return result;
}
void SubgraphExecutor::execute(std::span<SubgraphNode const> nodes, ExecContext& ctx)
{
  auto plan = estimate(nodes);
  auto hook = ctx.reservation_hook;
  size_t bytes = plan.min_scratch_bytes;
  auto granted = hook ? hook->reserve(plan, ctx.stream) : bytes;
  struct Reservation {
    MemoryReservationHook* hook;
    size_t granted;
    cuda::stream_ref stream;
    ~Reservation()
    {
      if (hook) hook->release(granted, stream);
    }
  } reservation{hook, granted, ctx.stream};
  CUDF_EXPECTS(granted >= bytes, "Scratch reservation too small");
  if (ctx.telemetry)
    ctx.telemetry->peak_reserved_bytes =
        std::max<uint64_t>(ctx.telemetry->peak_reserved_bytes, granted);
  rmm::device_buffer buffer(bytes, ctx.stream, ctx.mr);
  for (auto const& node : nodes)
    node.run({static_cast<std::byte*>(buffer.data()), node.scratch_bytes}, ctx);
}
}  // namespace cudf_spark::ops

namespace cudf_spark::ops {

BatchView SubgraphExecutor::execute(BatchView batch,
                                    std::span<PartialStage const> stages,
                                    ExecContext& ctx) const
{
  for (auto const& stage : stages) {
    batch = execute_partial(batch, stage, ctx);
  }
  return batch;
}

}  // namespace cudf_spark::ops

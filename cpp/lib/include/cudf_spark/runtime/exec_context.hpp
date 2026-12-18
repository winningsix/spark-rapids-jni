/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf_spark/data/logical_type.hpp>

#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/stream>
#include <rmm/resource_ref.hpp>

#include <cstddef>
#include <cstdint>

namespace cudf_spark {

struct MemoryEstimate {
  std::size_t min_scratch_bytes{0};
  std::size_t optimal_scratch_bytes{0};
  std::size_t estimated_output_bytes{0};
  bool supports_chunking{false};
};

class MemoryReservationHook {
 public:
  virtual ~MemoryReservationHook() = default;
  virtual std::size_t reserve(MemoryEstimate const& est, cuda::stream_ref stream) = 0;
  virtual void release(std::size_t bytes, cuda::stream_ref stream) noexcept       = 0;
};

struct ExecTelemetry {
  uint64_t rows_in{0};
  uint64_t rows_out{0};
  uint64_t peak_reserved_bytes{0};
  uint32_t kernel_launches{0};
  uint32_t dict_fastpath_hits{0};
  uint32_t deferred_gathers_saved{0};
};

struct ExecContext {
  cuda::stream_ref stream{cudf::get_default_stream()};
  rmm::device_async_resource_ref mr{cudf::get_current_device_resource_ref()};
  MemoryReservationHook* reservation_hook{nullptr};
  ExecTelemetry* telemetry{nullptr};
  EvalMode default_eval_mode{EvalMode::LEGACY};
  uint16_t session_tz_id{0};
};

}  // namespace cudf_spark

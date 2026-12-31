/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <cudf_spark/runtime/device_calibrator.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace cudf_spark {

/**
 * @brief Number of tracked operator categories in the FPM cost model.
 */
inline constexpr std::size_t kNumOperatorKinds = 7;

/**
 * @brief Bitmask flags corresponding to `OperatorKind` values for stage-level cost evaluation.
 */
enum StageOpMask : uint32_t {
  OP_MASK_SCAN_FILTER_PROJECT = 1U << static_cast<uint8_t>(OperatorKind::SCAN_FILTER_PROJECT),
  OP_MASK_HASH_JOIN           = 1U << static_cast<uint8_t>(OperatorKind::HASH_JOIN),
  OP_MASK_HASH_AGGREGATE      = 1U << static_cast<uint8_t>(OperatorKind::HASH_AGGREGATE),
  OP_MASK_SORT_ORDER          = 1U << static_cast<uint8_t>(OperatorKind::SORT_ORDER),
  OP_MASK_WINDOW_RANK         = 1U << static_cast<uint8_t>(OperatorKind::WINDOW_RANK),
  OP_MASK_ROLLUP_EXPAND       = 1U << static_cast<uint8_t>(OperatorKind::ROLLUP_EXPAND),
  OP_MASK_REPARTITION_SHUFFLE = 1U << static_cast<uint8_t>(OperatorKind::REPARTITION_SHUFFLE),
};

/**
 * @brief Target execution route chosen by `OffloadCostModel` for a query stage.
 */
enum class OffloadRoute : uint8_t {
  CPU_SHORT_CIRCUIT    = 0,
  HOST_PINNED_SIDECAR  = 1,
  GPU_OFFLOAD          = 2,
  WAKE_AND_OFFLOAD_GPU = 3,
};

/**
 * @brief Static and plan-derived stage characteristics fed into `OffloadCostModel::evaluate`.
 */
struct StageCostInput {
  std::size_t input_bytes{0};
  std::size_t build_bytes{0};
  std::size_t estimated_output_bytes{0};
  uint64_t row_count{0};
  uint32_t op_bitmask{OP_MASK_SCAN_FILTER_PROJECT};
  std::array<double, kNumOperatorKinds> per_op_weights{1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
  uint32_t total_columns{1};
  uint32_t unsupported_expr_columns{0};
  double input_device_resident_ratio{0.0};
  double output_device_resident_ratio{0.0};
  uint32_t cpu_cores{8};
  double cpu_price_per_sec{0.00012};
  double gpu_price_per_sec{0.00085};
  double latency_sla_priority{0.5};
};

/**
 * @brief Live elastic GPU worker-pool and queue telemetry supplied during routing evaluation.
 */
struct PoolQueueState {
  uint32_t active_gpu_workers{1};
  uint32_t sleeping_gpu_workers{0};
  uint64_t queued_wait_us{0};
  double warm_wake_latency_s{0.35};
  double cold_boot_latency_s{12.0};
};

/**
 * @brief Cost-model routing recommendation with analytical + FPM latency and dollar-cost estimates.
 */
struct OffloadDecision {
  OffloadRoute route{OffloadRoute::CPU_SHORT_CIRCUIT};
  double estimated_cpu_seconds{0.0};
  double estimated_gpu_seconds{0.0};
  double estimated_cpu_cost{0.0};
  double estimated_gpu_cost{0.0};
  double confidence_score{0.5};
};

/**
 * @brief Snapshot of online forward-pass metric (FPM) state for observability export.
 */
struct FpmTelemetrySnapshot {
  uint64_t total_samples{0};
  std::array<double, kNumOperatorKinds> throughput_multipliers{};
  std::array<uint64_t, kNumOperatorKinds> operator_sample_counts{};
};

/**
 * @brief Thread-safe zero-shadow-run hierarchical Roofline + log-space online FPM offload cost
 * model.
 */
class OffloadCostModel {
 public:
  /**
   * @brief Construct a cost model parameterized by a calibrated `DeviceProfile`.
   *
   * @param profile Calibrated hardware bandwidths (or default-constructed synthetic profile).
   */
  explicit OffloadCostModel(DeviceProfile const& profile = DeviceProfile{});

  /**
   * @brief Evaluate CPU vs. GPU execution latency, cost, and routing quadrant for a stage.
   *
   * @param stage Plan and input size metrics for the candidate stage.
   * @param queue Live active/sleeping GPU worker count and queue wait telemetry.
   * @return `OffloadDecision` containing the selected `OffloadRoute` and cost/time predictions.
   */
  [[nodiscard]] OffloadDecision evaluate(StageCostInput const& stage,
                                         PoolQueueState const& queue) const noexcept;

  /**
   * @brief Record forward-pass execution timings from a completed GPU stage to refine per-operator
   * log-space throughput multipliers via EWMA with one-time cold-warmup spike step-down.
   *
   * @param op_mask Bitmask of `StageOpMask` operators executed in the stage.
   * @param processed_bytes Total input + build bytes processed.
   * @param decode_us Host/PCIe decode and ingest duration in microseconds.
   * @param compute_us GPU kernel execution duration in microseconds.
   * @param pack_us Output materialization and pack duration in microseconds.
   */
  void record_execution_sample(uint32_t op_mask,
                               std::size_t processed_bytes,
                               uint64_t decode_us,
                               uint64_t compute_us,
                               uint64_t pack_us) noexcept;

  /**
   * @brief Query the current learned multiplicative throughput factor `exp(log_factor)` for `kind`.
   *
   * @param kind Operator category.
   * @return Positive multiplicative throughput adjustment (`1.0` prior before samples).
   */
  [[nodiscard]] double operator_throughput_multiplier(OperatorKind kind) const noexcept;

  /**
   * @brief Query the number of forward-pass execution samples recorded for `kind`.
   *
   * @param kind Operator category.
   * @return Recorded sample count.
   */
  [[nodiscard]] uint64_t sample_count(OperatorKind kind) const noexcept;

  /**
   * @brief Capture an atomic snapshot of all learned FPM multipliers and sample counts.
   *
   * @return `FpmTelemetrySnapshot` suitable for JSON / Prometheus exposition.
   */
  [[nodiscard]] FpmTelemetrySnapshot snapshot() const noexcept;

 private:
  struct OperatorFpmState {
    double log_factor{0.0};
    double first_sample_us_per_mib{0.0};
    uint64_t samples{0};
    bool warmup_stepdown_applied{false};
  };

  double hbm_bytes_per_sec_{0.0};
  double pcie_h2d_bytes_per_sec_{0.0};
  double pcie_d2h_bytes_per_sec_{0.0};

  mutable std::mutex mutex_{};
  std::array<OperatorFpmState, kNumOperatorKinds> fpm_states_{};
  uint64_t total_samples_{0};
};

}  // namespace cudf_spark

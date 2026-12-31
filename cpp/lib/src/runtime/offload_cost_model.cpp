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

#include <cudf_spark/runtime/offload_cost_model.hpp>

#include "nvtx_ranges.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cudf_spark {

namespace {

constexpr std::size_t kTinyStageThresholdBytes = 16'777'216ULL;
constexpr double kBytesPerMiB                  = 1'048'576.0;
constexpr double kDefaultHbmGbps               = 800.0;
constexpr double kDefaultPcieGbps              = 24.0;
constexpr double kCpuFeedPerCoreBytesPerSec    = 0.45e9;
constexpr double kCpuFeedMaxBytesPerSec        = 12.0e9;
constexpr double kGpuLaunchOverheadSec         = 0.0004;
constexpr double kZeroGpuColdBreakEvenFactor   = 1.8;
constexpr double kNormalEwmaAlpha              = 0.20;
constexpr double kWarmupStepDownAlpha          = 0.80;
constexpr double kWarmupSpikeRatioThreshold    = 0.75;

// Per-core CPU effective relational throughput (bytes/sec/core) for each OperatorKind.
constexpr std::array<double, kNumOperatorKinds> kCpuCoreBytesPerSec{
  0.60e9,  // SCAN_FILTER_PROJECT
  0.08e9,  // HASH_JOIN
  0.10e9,  // HASH_AGGREGATE
  0.06e9,  // SORT_ORDER
  0.055e9, // WINDOW_RANK
  0.07e9,  // ROLLUP_EXPAND
  0.14e9,  // REPARTITION_SHUFFLE
};

// Fraction of calibrated raw HBM bandwidth achieved per relational operator prior to FPM learning.
constexpr std::array<double, kNumOperatorKinds> kGpuHbmEfficiency{
  0.32,  // SCAN_FILTER_PROJECT
  0.14,  // HASH_JOIN
  0.18,  // HASH_AGGREGATE
  0.11,  // SORT_ORDER
  0.10,  // WINDOW_RANK
  0.15,  // ROLLUP_EXPAND
  0.22,  // REPARTITION_SHUFFLE
};

uint32_t normalized_op_mask(uint32_t mask) noexcept
{
  uint32_t const valid_bits = (1U << kNumOperatorKinds) - 1U;
  uint32_t const masked     = mask & valid_bits;
  return masked != 0U ? masked : static_cast<uint32_t>(OP_MASK_SCAN_FILTER_PROJECT);
}

double compute_cpu_seconds(StageCostInput const& stage,
                           double total_input_bytes,
                           uint32_t op_mask) noexcept
{
  double const cores     = static_cast<double>(std::max(1U, stage.cpu_cores));
  double const feed_bw   = std::min(kCpuFeedMaxBytesPerSec, kCpuFeedPerCoreBytesPerSec * cores);
  double const ingest_s  = total_input_bytes / feed_bw;
  double compute_s       = 0.0;

  for (std::size_t idx = 0; idx < kNumOperatorKinds; ++idx) {
    if ((op_mask & (1U << idx)) == 0U) { continue; }
    double const weight = std::max(0.05, stage.per_op_weights[idx]);
    double const op_bytes =
      (idx == static_cast<std::size_t>(OperatorKind::HASH_JOIN))
        ? (static_cast<double>(stage.input_bytes) + 2.0 * static_cast<double>(stage.build_bytes))
        : total_input_bytes;
    compute_s += (op_bytes * weight) / (kCpuCoreBytesPerSec[idx] * cores);
  }

  double const out_bytes = static_cast<double>(stage.estimated_output_bytes);
  double const pack_s    = out_bytes / std::max(feed_bw, 1.0e9);
  return ingest_s + compute_s + pack_s;
}

double compute_gpu_kernel_seconds(StageCostInput const& stage,
                                  double total_input_bytes,
                                  uint32_t op_mask,
                                  double hbm_bytes_per_sec,
                                  std::array<double, kNumOperatorKinds> const& multipliers,
                                  double worker_parallelism) noexcept
{
  double kernel_s = kGpuLaunchOverheadSec;
  for (std::size_t idx = 0; idx < kNumOperatorKinds; ++idx) {
    if ((op_mask & (1U << idx)) == 0U) { continue; }
    double const weight = std::max(0.05, stage.per_op_weights[idx]);
    double const op_bytes =
      (idx == static_cast<std::size_t>(OperatorKind::HASH_JOIN))
        ? (static_cast<double>(stage.input_bytes) + 2.0 * static_cast<double>(stage.build_bytes))
        : total_input_bytes;
    double const eff_bw =
      hbm_bytes_per_sec * kGpuHbmEfficiency[idx] * multipliers[idx] * worker_parallelism;
    kernel_s += (op_bytes * weight) / std::max(eff_bw, 1.0e7);
  }
  return kernel_s;
}

double compute_sidecar_penalty_seconds(StageCostInput const& stage,
                                       double total_input_bytes,
                                       double h2d_bw,
                                       double d2h_bw) noexcept
{
  if (stage.unsupported_expr_columns == 0U) { return 0.0; }
  double const total_cols = static_cast<double>(std::max(1U, stage.total_columns));
  double const side_frac =
    std::clamp(static_cast<double>(stage.unsupported_expr_columns) / total_cols, 0.0, 1.0);
  double const side_bytes = total_input_bytes * side_frac;
  double const cores      = static_cast<double>(std::max(1U, stage.cpu_cores));
  double const dma_s      = (side_bytes / d2h_bw) + (side_bytes / h2d_bw);
  double const cpu_eval_s = side_bytes / (0.35e9 * cores);
  return dma_s + cpu_eval_s;
}

bool prefers_gpu_objective(double cpu_s,
                           double gpu_s,
                           double cpu_cost,
                           double gpu_cost,
                           double sla_priority) noexcept
{
  double const sla       = std::clamp(sla_priority, 0.0, 1.0);
  double const time_norm = std::max(cpu_s + gpu_s, 1.0e-9);
  double const cost_norm = std::max(cpu_cost + gpu_cost, 1.0e-12);
  double const cpu_score = (1.0 - sla) * (cpu_cost / cost_norm) + sla * (cpu_s / time_norm);
  double const gpu_score = (1.0 - sla) * (gpu_cost / cost_norm) + sla * (gpu_s / time_norm);
  return gpu_score < cpu_score;
}

}  // namespace

OffloadCostModel::OffloadCostModel(DeviceProfile const& profile)
  : hbm_bytes_per_sec_{(profile.hbm_bandwidth_gbps > 1.0 ? profile.hbm_bandwidth_gbps
                                                         : kDefaultHbmGbps) *
                       1.0e9},
    pcie_h2d_bytes_per_sec_{(profile.pcie_h2d_gbps > 0.5 ? profile.pcie_h2d_gbps
                                                         : kDefaultPcieGbps) *
                            1.0e9},
    pcie_d2h_bytes_per_sec_{(profile.pcie_d2h_gbps > 0.5 ? profile.pcie_d2h_gbps
                                                         : kDefaultPcieGbps) *
                            1.0e9}
{
}

OffloadDecision OffloadCostModel::evaluate(StageCostInput const& stage,
                                           PoolQueueState const& queue) const noexcept
{
  SRJ_FUNC_RANGE();
  uint32_t const op_mask     = normalized_op_mask(stage.op_bitmask);
  std::size_t const raw_in   = stage.input_bytes + stage.build_bytes;
  double const total_in_b    = static_cast<double>(raw_in);
  double const out_b         = static_cast<double>(
    stage.estimated_output_bytes > 0 ? stage.estimated_output_bytes : stage.input_bytes / 2ULL);

  std::array<double, kNumOperatorKinds> multipliers{};
  uint64_t observed_samples = 0;
  {
    std::scoped_lock<std::mutex> lock{mutex_};
    for (std::size_t idx = 0; idx < kNumOperatorKinds; ++idx) {
      multipliers[idx] = std::exp(fpm_states_[idx].log_factor);
    }
    observed_samples = total_samples_;
  }

  double const cpu_s    = compute_cpu_seconds(stage, total_in_b, op_mask);
  double const cpu_cost = cpu_s * std::max(0.0, stage.cpu_price_per_sec);

  double const in_res  = std::clamp(stage.input_device_resident_ratio, 0.0, 1.0);
  double const out_res = std::clamp(stage.output_device_resident_ratio, 0.0, 1.0);

  double const eff_workers =
    queue.active_gpu_workers > 0 ? static_cast<double>(queue.active_gpu_workers) : 1.0;
  double const h2d_s = ((1.0 - in_res) * total_in_b) / (pcie_h2d_bytes_per_sec_ * eff_workers);
  double const d2h_s = ((1.0 - out_res) * out_b) / (pcie_d2h_bytes_per_sec_ * eff_workers);
  double const kernel_s = compute_gpu_kernel_seconds(
    stage, total_in_b, op_mask, hbm_bytes_per_sec_, multipliers, eff_workers);
  double const sidecar_s = compute_sidecar_penalty_seconds(
    stage, total_in_b, pcie_h2d_bytes_per_sec_, pcie_d2h_bytes_per_sec_);
  double const queue_wait_s = static_cast<double>(queue.queued_wait_us) * 1.0e-6;

  double const wake_s =
    queue.active_gpu_workers > 0
      ? 0.0
      : (queue.sleeping_gpu_workers > 0 ? std::max(0.0, queue.warm_wake_latency_s)
                                        : std::max(0.0, queue.cold_boot_latency_s));

  double const active_gpu_exec_s = h2d_s + kernel_s + d2h_s + sidecar_s;
  double const total_gpu_s       = wake_s + queue_wait_s + active_gpu_exec_s;
  // Compute billable GPU worker-seconds (excluding sleeping/unallocated cold-boot wall wait).
  double const billable_gpu_s    = active_gpu_exec_s * eff_workers +
                                (queue.active_gpu_workers == 0 ? wake_s * 0.25 : 0.0);
  double const gpu_cost          = billable_gpu_s * std::max(0.0, stage.gpu_price_per_sec);

  double const confidence =
    std::clamp(0.55 + 0.40 * (1.0 - std::exp(-0.30 * static_cast<double>(observed_samples))),
               0.50,
               0.98);

  OffloadDecision decision{
    .route                 = OffloadRoute::CPU_SHORT_CIRCUIT,
    .estimated_cpu_seconds = cpu_s,
    .estimated_gpu_seconds = total_gpu_s,
    .estimated_cpu_cost    = cpu_cost,
    .estimated_gpu_cost    = gpu_cost,
    .confidence_score      = confidence,
  };

  if (raw_in < kTinyStageThresholdBytes && in_res < 0.90) { return decision; }
  if (stage.unsupported_expr_columns > 2U) { return decision; }
  if (stage.unsupported_expr_columns > 0U && stage.total_columns < 4U) { return decision; }

  if (queue.active_gpu_workers == 0U) {
    if (stage.unsupported_expr_columns == 0U &&
        cpu_s > kZeroGpuColdBreakEvenFactor * wake_s &&
        total_gpu_s < cpu_s) {
      decision.route = OffloadRoute::WAKE_AND_OFFLOAD_GPU;
    }
    return decision;
  }

  if (!prefers_gpu_objective(cpu_s, total_gpu_s, cpu_cost, gpu_cost, stage.latency_sla_priority)) {
    return decision;
  }

  decision.route = stage.unsupported_expr_columns > 0U ? OffloadRoute::HOST_PINNED_SIDECAR
                                                       : OffloadRoute::GPU_OFFLOAD;
  return decision;
}

void OffloadCostModel::record_execution_sample(uint32_t op_mask,
                                               std::size_t processed_bytes,
                                               uint64_t decode_us,
                                               uint64_t compute_us,
                                               uint64_t pack_us) noexcept
{
  SRJ_FUNC_RANGE();
  if (processed_bytes == 0ULL) { return; }
  uint32_t const valid_mask = normalized_op_mask(op_mask);
  uint64_t const total_us   = std::max<uint64_t>(1ULL, decode_us + compute_us + pack_us);
  double const kernel_us =
    compute_us > 0ULL ? static_cast<double>(compute_us) : static_cast<double>(total_us) * 0.5;
  double const observed_sec    = kernel_us * 1.0e-6;
  double const sample_us_p_mib = static_cast<double>(total_us) /
                                 std::max(static_cast<double>(processed_bytes) / kBytesPerMiB, 1e-3);

  uint32_t active_ops = 0U;
  for (std::size_t idx = 0; idx < kNumOperatorKinds; ++idx) {
    if ((valid_mask & (1U << idx)) != 0U) { ++active_ops; }
  }
  double const per_op_sec = observed_sec / static_cast<double>(std::max(1U, active_ops));

  std::scoped_lock<std::mutex> lock{mutex_};
  for (std::size_t idx = 0; idx < kNumOperatorKinds; ++idx) {
    if ((valid_mask & (1U << idx)) == 0U) { continue; }
    double const prior_bw    = hbm_bytes_per_sec_ * kGpuHbmEfficiency[idx];
    double const prior_sec   = static_cast<double>(processed_bytes) / std::max(prior_bw, 1.0e7);
    double const ratio       = std::clamp(prior_sec / std::max(per_op_sec, 1.0e-9), 0.05, 20.0);
    double const log_obs     = std::log(ratio);
    OperatorFpmState& state  = fpm_states_[idx];

    if (state.samples == 0ULL) {
      state.log_factor              = log_obs;
      state.first_sample_us_per_mib = sample_us_p_mib;
    } else if (state.samples == 1ULL && !state.warmup_stepdown_applied &&
               sample_us_p_mib < kWarmupSpikeRatioThreshold * state.first_sample_us_per_mib) {
      state.log_factor =
        (1.0 - kWarmupStepDownAlpha) * state.log_factor + kWarmupStepDownAlpha * log_obs;
      state.warmup_stepdown_applied = true;
    } else {
      state.log_factor = (1.0 - kNormalEwmaAlpha) * state.log_factor + kNormalEwmaAlpha * log_obs;
    }
    ++state.samples;
  }
  ++total_samples_;
}

double OffloadCostModel::operator_throughput_multiplier(OperatorKind kind) const noexcept
{
  auto const idx = static_cast<std::size_t>(kind);
  if (idx >= kNumOperatorKinds) { return 1.0; }
  std::scoped_lock<std::mutex> lock{mutex_};
  return std::exp(fpm_states_[idx].log_factor);
}

uint64_t OffloadCostModel::sample_count(OperatorKind kind) const noexcept
{
  auto const idx = static_cast<std::size_t>(kind);
  if (idx >= kNumOperatorKinds) { return 0ULL; }
  std::scoped_lock<std::mutex> lock{mutex_};
  return fpm_states_[idx].samples;
}

FpmTelemetrySnapshot OffloadCostModel::snapshot() const noexcept
{
  std::scoped_lock<std::mutex> lock{mutex_};
  FpmTelemetrySnapshot telemetry{};
  telemetry.total_samples = total_samples_;
  for (std::size_t idx = 0; idx < kNumOperatorKinds; ++idx) {
    telemetry.throughput_multipliers[idx] = std::exp(fpm_states_[idx].log_factor);
    telemetry.operator_sample_counts[idx] = fpm_states_[idx].samples;
  }
  return telemetry;
}

}  // namespace cudf_spark

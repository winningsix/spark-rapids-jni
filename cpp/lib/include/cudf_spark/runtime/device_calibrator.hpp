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

#include <cudf_spark/runtime/exec_context.hpp>

#include <cudf/utilities/default_stream.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace cudf_spark {

/**
 * @brief Physical relational operator categories used for scratch memory estimation and FPM
 * cost-model tracking.
 */
enum class OperatorKind : uint8_t {
  SCAN_FILTER_PROJECT = 0,
  HASH_JOIN           = 1,
  HASH_AGGREGATE      = 2,
  SORT_ORDER          = 3,
  WINDOW_RANK         = 4,
  ROLLUP_EXPAND       = 5,
  REPARTITION_SHUFFLE = 6,
};

/**
 * @brief Calibrated GPU and host hardware profile with derived zero-configuration pool, spill,
 * concurrency, and batching budgets.
 */
struct DeviceProfile {
  int32_t device_id{0};
  std::size_t total_vram_bytes{0};
  std::size_t free_vram_bytes{0};
  int32_t sm_count{0};
  int32_t async_engine_count{0};
  std::size_t host_ram_bytes{0};
  double hbm_bandwidth_gbps{0.0};
  double pcie_h2d_gbps{0.0};
  double pcie_d2h_gbps{0.0};
  double calibration_time_ms{0.0};

  std::size_t recommended_pool_bytes{0};
  std::size_t device_spill_high_watermark_bytes{0};
  std::size_t device_spill_low_watermark_bytes{0};
  std::size_t host_spill_high_watermark_bytes{0};
  std::size_t host_spill_low_watermark_bytes{0};
  uint32_t max_concurrent_permits{2};

  /// Single-process multi-stream concurrency (`8` streams on `>= 28 GiB` pools with `>= 2` DMA CEs).
  uint32_t recommended_streams{2};
  /// Admission cap (`12` permits when `recommended_streams >= 8`) to keep decode/compute/pack full.
  uint32_t max_admission_permits{4};
  /// Single-process execution preferred over multi-process / MPS to share broadcast caches & pool.
  bool prefer_single_process{true};
  /// Whether the device supports stream-ordered CUDA memory pools (`cudaMemPool_t`).
  bool supports_cuda_async_pool{false};
  /// Initial RMM CUDA async pool bytes (`256 MiB` capped to pool).
  std::size_t async_pool_initial_bytes{0};
  /// Stream-ordered async pool release threshold (`recommended_pool_bytes`).
  std::size_t async_pool_release_threshold_bytes{0};
  /// Optimal single-stream Parquet/scan batch target (`549 MiB` on `>= 28 GiB` pools).
  std::size_t recommended_decode_batch_bytes{0};
  /// Pinned host Parquet RX staging pool target (`5 GiB` when `recommended_streams >= 5`).
  std::size_t recommended_host_rx_pool_bytes{0};

  /**
   * @brief Compute hybrid chunking target batch size (`64 MiB .. 549 MiB`) scaling inversely with
   * active stream concurrency.
   *
   * @param active_streams Number of concurrently active execution streams.
   * @return Recommended target batch size in bytes, aligned to `1 MiB`.
   */
  [[nodiscard]] std::size_t recommended_batch_bytes(uint32_t active_streams) const noexcept;

  /**
   * @brief Compute adaptive input/shuffle coalesce target (`128 MiB .. 256 MiB`) scaling smoothly
   * as the active worker count shrinks (`12 -> 4 -> 1`).
   *
   * @param active_workers Number of active GPU workers in the pool.
   * @return Recommended coalesce target size in bytes, aligned to `1 MiB`.
   */
  [[nodiscard]] std::size_t recommended_coalesce_bytes(uint32_t active_workers) const noexcept;
};

/**
 * @brief RAII wrapper around an RMM stream-ordered CUDA async memory pool (`cudaMemPool_t`)
 * calibrated from a `DeviceProfile`, exposing high-watermark telemetry (`cudaMemPoolAttrUsedMemHigh`).
 */
class CalibratedCudaAsyncPool {
 public:
  /**
   * @brief Construct a stream-ordered CUDA async memory pool from a calibrated `DeviceProfile`.
   *
   * @param profile Calibrated device profile supplying initial and release-threshold pool sizes.
   */
  explicit CalibratedCudaAsyncPool(DeviceProfile const& profile);

  /**
   * @brief Construct a stream-ordered CUDA async memory pool with explicit byte thresholds.
   *
   * @param initial_pool_bytes Initial pool allocation size in bytes.
   * @param release_threshold_bytes Release threshold in bytes before returning pages to OS/driver.
   * @param device_id Target CUDA device ordinal.
   */
  CalibratedCudaAsyncPool(std::size_t initial_pool_bytes,
                          std::size_t release_threshold_bytes,
                          int32_t device_id = 0);

  ~CalibratedCudaAsyncPool();

  CalibratedCudaAsyncPool(CalibratedCudaAsyncPool const&)            = delete;
  CalibratedCudaAsyncPool& operator=(CalibratedCudaAsyncPool const&) = delete;

  [[nodiscard]] cudaMemPool_t pool_handle() const noexcept;
  [[nodiscard]] cuda::mr::device_resource_ref resource_ref() noexcept;
  [[nodiscard]] uint64_t used_mem_high_bytes() const;
  void reset_used_mem_high();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/**
 * @brief Populate derived zero-configuration memory, watermark, and concurrency budgets on a
 * hardware profile.
 *
 * @param profile Hardware profile whose raw topology and memory fields are already populated.
 */
void populate_derived_budgets(DeviceProfile& profile) noexcept;

/**
 * @brief Calibrate a CUDA device via a stream-ordered pinned H2D/D2H and D2D bandwidth micro-probe
 * and derive zero-configuration execution budgets.
 *
 * @param device_id Target CUDA device ordinal.
 * @param probe_bytes Byte size of the micro-probe transfer buffer (clamped to a safe range).
 * @param stream CUDA stream used when `device_id` matches the calling thread's current device.
 * @return Populated `DeviceProfile` with measured bandwidths and derived budgets.
 */
[[nodiscard]] DeviceProfile calibrate_device(int32_t device_id       = 0,
                                             std::size_t probe_bytes = 16'777'216,
                                             cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Estimate operator scratch memory and output footprint from input, build, and fanout
 * parameters.
 *
 * @param kind Physical operator category.
 * @param input_bytes Probe or primary input byte size.
 * @param build_bytes Build-side byte size (used by hash joins).
 * @param fanout_factor Expected row/byte expansion factor (used by joins and rollup expand).
 * @return `MemoryEstimate` containing minimum scratch, optimal scratch, output estimate, and
 * chunking capability.
 */
[[nodiscard]] MemoryEstimate estimate_operator_scratch(OperatorKind kind,
                                                       std::size_t input_bytes,
                                                       std::size_t build_bytes = 0,
                                                       uint32_t fanout_factor  = 1) noexcept;

/**
 * @brief Thread-safe weighted concurrency and memory admission controller implementing
 * `MemoryReservationHook` with hysteresis spill signaling.
 */
class WeightedPermitController final : public MemoryReservationHook {
 public:
  /**
   * @brief Construct an admission controller configured from a calibrated `DeviceProfile`.
   *
   * @param profile Calibrated device profile supplying pool, watermark, and permit limits.
   */
  explicit WeightedPermitController(DeviceProfile const& profile);

  /**
   * @brief Construct an admission controller with explicit byte budget and permit capacity.
   *
   * @param budget_bytes Total reservable device memory budget in bytes.
   * @param max_permits Maximum concurrent weighted permits (`>= 1`).
   * @param high_watermark_bytes Device spill trigger threshold (`0` defaults to `90%` of budget).
   */
  WeightedPermitController(std::size_t budget_bytes,
                           uint32_t max_permits,
                           std::size_t high_watermark_bytes = 0);

  WeightedPermitController(WeightedPermitController const&)            = delete;
  WeightedPermitController& operator=(WeightedPermitController const&) = delete;

  /**
   * @brief Reserve scratch memory and weighted execution permits, blocking until capacity is
   * available.
   *
   * Grants `est.optimal_scratch_bytes` when sufficient headroom exists, degrading gracefully to
   * `est.min_scratch_bytes` under contention.
   *
   * @param est Operator memory estimate.
   * @param stream CUDA stream associated with the reservation.
   * @return Granted reservation size in bytes.
   * @throws std::overflow_error if `est.min_scratch_bytes` exceeds the controller's total budget.
   */
  std::size_t reserve(MemoryEstimate const& est, cuda::stream_ref stream) override;

  /**
   * @brief Attempt to reserve scratch memory and permits within a bounded timeout.
   *
   * @param est Operator memory estimate.
   * @param timeout Maximum wait duration before returning `0`.
   * @return Granted reservation size in bytes, or `0` if timed out.
   * @throws std::overflow_error if `est.min_scratch_bytes` exceeds the controller's total budget.
   */
  [[nodiscard]] std::size_t try_reserve(MemoryEstimate const& est,
                                        std::chrono::milliseconds timeout);

  /**
   * @brief Release previously reserved bytes and associated permit weight.
   *
   * @param bytes Number of bytes returned from `reserve` or `try_reserve`.
   * @param stream CUDA stream associated with the reservation.
   */
  void release(std::size_t bytes, cuda::stream_ref stream) noexcept override;

  /**
   * @brief Compute the weighted permit cost (`1 .. max_permits`) for a given scratch byte size.
   *
   * @param scratch_bytes Requested scratch reservation in bytes.
   * @return Weighted permit count in `[1, max_permits]`.
   */
  [[nodiscard]] uint32_t compute_permit_weight(std::size_t scratch_bytes) const noexcept;

  [[nodiscard]] std::size_t budget_bytes() const noexcept { return budget_bytes_; }
  [[nodiscard]] uint32_t max_permits() const noexcept { return max_permits_; }
  [[nodiscard]] std::size_t reserved_bytes() const noexcept;
  [[nodiscard]] std::size_t peak_reserved_bytes() const noexcept;
  [[nodiscard]] uint32_t active_permits() const noexcept;
  [[nodiscard]] bool spill_active() const noexcept;

 private:
  uint32_t unlocked_grant_permits(std::size_t granted_bytes) const noexcept;

  std::size_t budget_bytes_{0};
  uint32_t max_permits_{2};
  std::size_t high_watermark_bytes_{0};
  std::size_t low_watermark_bytes_{0};

  mutable std::mutex mutex_{};
  std::condition_variable cv_{};
  std::size_t reserved_bytes_{0};
  std::size_t peak_reserved_bytes_{0};
  uint32_t active_permits_{0};
  bool spill_active_{false};
};

}  // namespace cudf_spark

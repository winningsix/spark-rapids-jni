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

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cudf_spark {

/// Task-local handle identifying a managed `cudf::table` batch in `SpillTaskScope`.
using SpillBatchId = uint64_t;

/**
 * @brief Physical residency tier for a managed batch inside `CuCascadeSpillPool`.
 */
enum class SpillTier : uint8_t {
  GPU  = 0,  ///< Device VRAM (`cucascade::gpu_table_representation`)
  HOST = 1,  ///< NUMA-pinned host RAM (`cucascade::host_data_representation`)
  DISK = 2,  ///< Local NVMe/filesystem spill (`cucascade::disk_data_representation`)
};

/**
 * @brief Cumulative transfer telemetry for one directional tier transition.
 */
struct SpillMoveTelemetry {
  uint64_t count{0};
  uint64_t bytes{0};
  uint64_t elapsed_us{0};
};

/**
 * @brief Configuration for `CuCascadeSpillPool` across GPU, pinned Host, and Disk tiers.
 */
struct CuCascadePoolConfig {
  int32_t device_id{0};
  std::size_t gpu_capacity_bytes{0};
  std::size_t host_capacity_bytes{0};
  /// Maximum disk quota in bytes (`0` defaults to `90%` of available space on `spill_directory`).
  std::size_t disk_capacity_bytes{0};
  int32_t concurrent_slots{1};
  std::string spill_directory{};
  /// High watermark triggering GPU -> Host eviction (`0` derives `gpu_share / 2`, evicting to
  /// `gpu_high / 2`).
  std::size_t gpu_high_watermark_bytes{0};
  /// High watermark triggering Host -> Disk eviction (`0` derives `host_share * 3 / 4`, evicting to
  /// `host_high * 2 / 3`).
  std::size_t host_high_watermark_bytes{0};
  bool allow_gds{false};
  /// Probe `O_DIRECT` on `spill_directory` and automatically fall back to buffered `io_uring` I/O
  /// when the underlying filesystem rejects `O_DIRECT` (e.g. `tmpfs`).
  bool prefer_odirect{true};
};

/**
 * @brief Audit and transfer snapshot of a `CuCascadeSpillPool`.
 */
struct CuCascadePoolStats {
  uint64_t tasks_executed{0};
  uint64_t live_batches{0};
  uint64_t active_reservations{0};
  uint64_t reserved_bytes{0};
  uint64_t gpu_charged{0};
  uint64_t host_charged{0};
  uint64_t disk_charged{0};
  uint64_t peak_task_gpu_bytes{0};
  uint64_t errors{0};
  int32_t numa_node{-1};
  std::size_t gpu_share_bytes{0};
  std::size_t host_share_bytes{0};
  std::size_t gpu_high_bytes{0};
  std::size_t gpu_low_bytes{0};
  std::size_t host_high_bytes{0};
  std::size_t host_low_bytes{0};
  bool odirect_supported{false};
  bool buffered_fallback_active{false};
  bool real_cucascade_linked{false};
  SpillMoveTelemetry gpu_to_host{};
  SpillMoveTelemetry host_to_disk{};
  SpillMoveTelemetry disk_to_host{};
  SpillMoveTelemetry host_to_gpu{};

  /**
   * @brief Verify strict zero-leak invariant after all `SpillTaskScope` instances complete.
   *
   * @return `true` when zero batches, reservations, or disk bytes remain outstanding.
   */
  [[nodiscard]] bool is_zero_leak() const noexcept
  {
    return live_batches == 0 && active_reservations == 0 && disk_charged == 0;
  }
};

/**
 * @brief Thread-safe 3-tier (`GPU -> Pinned Host -> Disk`) memory reservation and spill pool
 * backed by `NVIDIA/cuCascade` (`cucascade::memory::memory_reservation_manager`).
 */
class CuCascadeSpillPool {
 public:
  struct ReservationTicket;

  /**
   * @brief Construct and initialize a 3-tier `CuCascadeSpillPool`.
   *
   * @param config Pool capacities, concurrency slots, and spill directory configuration.
   * @throws std::invalid_argument if capacities, slot count, or `spill_directory` are invalid.
   * @throws std::runtime_error if reservation spaces or I/O backends cannot be initialized.
   */
  explicit CuCascadeSpillPool(CuCascadePoolConfig const& config);

  ~CuCascadeSpillPool();

  CuCascadeSpillPool(CuCascadeSpillPool const&)            = delete;
  CuCascadeSpillPool& operator=(CuCascadeSpillPool const&) = delete;

  /**
   * @brief Compute bounded admission reservation size for an operator scratch estimate.
   *
   * @param estimate Operator minimum and optimal scratch estimates.
   * @return Reservation byte count in `[estimate.min_scratch_bytes, gpu_share_bytes()]`.
   * @throws std::length_error if `estimate.min_scratch_bytes > gpu_share_bytes()`.
   */
  [[nodiscard]] std::size_t compute_admission_charge(MemoryEstimate const& estimate) const;

  /**
   * @brief Pre-acquire a GPU reservation ticket before handing off to a `SpillTaskScope`.
   *
   * @param bytes Device reservation size in bytes (`<= gpu_share_bytes()`).
   * @return Shared ticket transferable into `SpillTaskScope`.
   * @throws std::runtime_error if the GPU reservation cannot be satisfied.
   */
  [[nodiscard]] std::shared_ptr<ReservationTicket> acquire_ticket(std::size_t bytes);

  /**
   * @brief Capture an atomic snapshot of pool counters, reservation balances, and tier migrations.
   *
   * @return Populated `CuCascadePoolStats`.
   */
  [[nodiscard]] CuCascadePoolStats snapshot() const;

  /**
   * @brief Serialize `snapshot()` into a compact JSON object string.
   *
   * @return JSON telemetry payload.
   */
  [[nodiscard]] std::string stats_json() const;

  /**
   * @brief Reset cumulative task and migration counters without disturbing active reservations.
   */
  void reset_stats() noexcept;

  [[nodiscard]] std::size_t gpu_share_bytes() const noexcept;
  [[nodiscard]] std::size_t host_share_bytes() const noexcept;
  [[nodiscard]] std::size_t gpu_high_bytes() const noexcept;
  [[nodiscard]] std::size_t host_high_bytes() const noexcept;

  /**
   * @brief Report whether `cudf_spark_lib` was compiled with `NVIDIA/cuCascade` enabled.
   */
  [[nodiscard]] static bool is_cucascade_enabled() noexcept;

 private:
  friend class SpillTaskScope;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/**
 * @brief RAII per-task execution scope attaching GPU & pinned-host `cuCascade` reservations to an
 * `ExecContext` and managing hysteresis spill (`gpu_high -> gpu_high / 2`,
 * `host_high -> host_high * 2 / 3`) across `GPU <-> HOST <-> DISK`.
 *
 * Not thread-safe across concurrent calls on the same `SpillTaskScope` instance; each worker task
 * constructs its own `SpillTaskScope` sharing the underlying `CuCascadeSpillPool`.
 */
class SpillTaskScope {
 public:
  /**
   * @brief Enter a spill-managed task scope, binding the pool's reservation-aware allocator to
   * `ctx.mr` and restoring `ctx.mr` automatically on scope exit.
   *
   * @param pool Shared 3-tier `CuCascadeSpillPool`.
   * @param ctx Task execution context whose stream and `mr` are bound for the task lifetime.
   * @param ticket Optional pre-acquired GPU reservation ticket.
   */
  SpillTaskScope(CuCascadeSpillPool& pool,
                 ExecContext& ctx,
                 std::shared_ptr<CuCascadeSpillPool::ReservationTicket> ticket = {});

  ~SpillTaskScope();

  SpillTaskScope(SpillTaskScope const&)            = delete;
  SpillTaskScope& operator=(SpillTaskScope const&) = delete;

  [[nodiscard]] std::size_t gpu_budget() const noexcept;
  [[nodiscard]] std::size_t host_budget() const noexcept;
  [[nodiscard]] std::size_t target_chunk_bytes() const noexcept;
  [[nodiscard]] ExecContext& context() noexcept;

  /**
   * @brief Evict resident batches with hysteresis (`gpu_high -> gpu_high / 2` and
   * `host_high -> host_high * 2 / 3`) so `needed_gpu_bytes` of workspace fits comfortably.
   *
   * @param needed_gpu_bytes Additional GPU workspace bytes needed before the next kernel launch.
   */
  void trim_to_fit(std::size_t needed_gpu_bytes);

  /**
   * @brief Force eviction of all non-empty GPU-resident batches into Host / Disk tiers.
   */
  void spill_all_gpu_batches();

  /**
   * @brief Register an owning `cudf::table` in the task scope and apply watermark eviction.
   *
   * @param table Non-null `cudf::table` to manage.
   * @return Task-local `SpillBatchId` handle.
   */
  [[nodiscard]] SpillBatchId put(std::unique_ptr<cudf::table> table);

  /**
   * @brief Slice an oversized `cudf::table` into offset-zero chunks bounded by `max_chunk_bytes`
   * (or `target_chunk_bytes()` when `0`) and register each chunk in the spill pool.
   *
   * @param table Input `cudf::table` to chunk and store.
   * @param max_chunk_bytes Optional per-chunk byte ceiling (`0` uses `target_chunk_bytes()`).
   * @return Ordered vector of `SpillBatchId` handles.
   */
  [[nodiscard]] std::vector<SpillBatchId> put_chunked(std::unique_ptr<cudf::table> table,
                                                      std::size_t max_chunk_bytes = 0);

  /**
   * @brief Materialize `id` back into device VRAM (promoting `DISK -> HOST -> GPU` as needed),
   * release its handle from the scope, and return ownership of the `cudf::table`.
   *
   * @param id Managed batch identifier previously returned by `put`.
   * @return Owning device `cudf::table`.
   */
  [[nodiscard]] std::unique_ptr<cudf::table> take(SpillBatchId id);

  /**
   * @brief Materialize a deep device copy of `id` while keeping `id` registered in `SpillTaskScope`
   * (used when probing or re-projecting a cached intermediate across multiple grouping sets).
   *
   * @param id Managed batch identifier.
   * @return Fresh device `cudf::table` copy.
   */
  [[nodiscard]] std::unique_ptr<cudf::table> clone_to_gpu(SpillBatchId id);

  /**
   * @brief Dispose a managed batch (including any `Tier::DISK` file and reservation) without
   * promoting it back to GPU memory.
   *
   * @param id Managed batch identifier to discard.
   */
  void discard(SpillBatchId id);

  [[nodiscard]] std::size_t batch_bytes(SpillBatchId id) const;
  [[nodiscard]] cudf::size_type batch_rows(SpillBatchId id) const;
  [[nodiscard]] SpillTier batch_tier(SpillBatchId id) const;
  [[nodiscard]] std::size_t live_batch_count() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cudf_spark

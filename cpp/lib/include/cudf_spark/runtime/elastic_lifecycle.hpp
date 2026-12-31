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

#include <cudf_spark/runtime/offload_cost_model.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace cudf_spark {

/**
 * @brief Three-state elastic GPU worker lifecycle state machine.
 */
enum class WorkerLifecycleState : uint8_t {
  ACTIVE   = 0,
  DRAINING = 1,
  SLEEPING = 2,
};

/**
 * @brief Veto reason emitted by the dual-loop anti-flap scale-down gate evaluator.
 */
enum class ScaleDownVetoReason : uint8_t {
  NONE                  = 0,
  NOT_IDLE_STATE        = 1,
  IN_FLIGHT_VETO        = 2,
  EPHEMERAL_STATE_GUARD = 3,
  SPACING_GATE          = 4,
  CONSECUTIVE_HOLD_GATE = 5,
};

/**
 * @brief Policy parameters controlling dual-loop scale-down hysteresis and spacing gates.
 */
struct ScaleDownGateConfig {
  uint64_t min_scale_down_spacing_ms{30'000};
  uint32_t required_consecutive_idle_ticks{6};
  double max_idle_utilization{0.15};
};

/**
 * @brief Decision returned by `ElasticWorkerLifecycle::evaluate_scale_down_gates`.
 */
struct ScaleDownDecision {
  bool allow_scale_down{false};
  ScaleDownVetoReason veto_reason{ScaleDownVetoReason::NONE};
  uint32_t consecutive_idle_ticks{0};
  int32_t pod_deletion_cost{0};
};

/**
 * @brief Result of a dynamic `libcuda.so.1` `cuCheckpoint` sleep or wake invocation.
 */
struct CheckpointResult {
  bool supported{false};
  bool succeeded{false};
  int32_t driver_error_code{0};
};

/**
 * @brief Thread-safe 3-state worker lifecycle controller managing graceful drain, instant drain
 * cancellation, ephemeral shuffle-byte tracking, Kubernetes `pod-deletion-cost`, anti-flap
 * scale-down gates, and `cuCheckpoint` warm sleep parking.
 */
class ElasticWorkerLifecycle {
 public:
  /**
   * @brief RAII guard representing an admitted in-flight GPU task on an `ACTIVE` worker.
   */
  class ScopedTaskGuard {
   public:
    ScopedTaskGuard() noexcept = default;
    explicit ScopedTaskGuard(ElasticWorkerLifecycle* owner) noexcept : owner_{owner} {}
    ~ScopedTaskGuard() noexcept { release(); }

    ScopedTaskGuard(ScopedTaskGuard const&)            = delete;
    ScopedTaskGuard& operator=(ScopedTaskGuard const&) = delete;

    ScopedTaskGuard(ScopedTaskGuard&& other) noexcept : owner_{other.owner_}
    {
      other.owner_ = nullptr;
    }

    ScopedTaskGuard& operator=(ScopedTaskGuard&& other) noexcept
    {
      if (this != &other) {
        release();
        owner_       = other.owner_;
        other.owner_ = nullptr;
      }
      return *this;
    }

    void release() noexcept
    {
      if (owner_ != nullptr) {
        owner_->exit_task();
        owner_ = nullptr;
      }
    }

    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }

   private:
    ElasticWorkerLifecycle* owner_{nullptr};
  };

  ElasticWorkerLifecycle() = default;

  ElasticWorkerLifecycle(ElasticWorkerLifecycle const&)            = delete;
  ElasticWorkerLifecycle& operator=(ElasticWorkerLifecycle const&) = delete;

  /**
   * @brief Query current worker lifecycle state.
   *
   * @return Current `WorkerLifecycleState`.
   */
  [[nodiscard]] WorkerLifecycleState state() const noexcept
  {
    return state_.load(std::memory_order_acquire);
  }

  /**
   * @brief Attempt to admit an in-flight task via RAII when worker is `ACTIVE`.
   *
   * @return Engaged `ScopedTaskGuard` if admitted, or `std::nullopt` if `DRAINING` / `SLEEPING`.
   */
  [[nodiscard]] std::optional<ScopedTaskGuard> try_acquire_task() noexcept;

  /**
   * @brief Explicitly enter an in-flight task (used by JNI callers without C++ stack RAII).
   *
   * @return `true` if admitted while `ACTIVE`, `false` otherwise.
   */
  [[nodiscard]] bool enter_task() noexcept;

  /**
   * @brief Explicitly complete an in-flight task previously admitted via `enter_task`.
   */
  void exit_task() noexcept;

  /**
   * @brief Atomically transition `ACTIVE -> DRAINING` (`idempotent` if already `DRAINING`).
   *
   * @return `true` if worker is now `DRAINING`, `false` if currently `SLEEPING`.
   */
  bool begin_drain() noexcept;

  /**
   * @brief Instantly cancel an in-progress drain (`DRAINING -> ACTIVE` in `0 ms`), waking any
   * blocked `/preStop` waiters immediately.
   *
   * @return `true` if state transitioned from `DRAINING` back to `ACTIVE`.
   */
  bool cancel_drain() noexcept;

  /**
   * @brief Register ephemeral shuffle or cached spill bytes hosted on this worker.
   *
   * @param bytes Number of ephemeral bytes added.
   */
  void add_ephemeral_bytes(std::size_t bytes) noexcept;

  /**
   * @brief Release ephemeral shuffle or cached spill bytes once consumed by downstream stages.
   *
   * @param bytes Number of ephemeral bytes released.
   */
  void release_ephemeral_bytes(std::size_t bytes) noexcept;

  /**
   * @brief Block up to `timeout_ms` until `in_flight_tasks == 0 && ephemeral_bytes == 0` while
   * remaining in `DRAINING` state.
   *
   * @param timeout_ms Maximum wait duration in milliseconds.
   * @return `true` if fully drained while still `DRAINING`, `false` on timeout or cancellation.
   */
  [[nodiscard]] bool wait_until_drained(uint64_t timeout_ms);

  /**
   * @brief Compute Kubernetes `controller.kubernetes.io/pod-deletion-cost` (`[0, 1'000'000]`).
   *
   * Stateless idle workers return `0` so cluster autoscalers evict zero-state pods first.
   *
   * @return Clamped integer deletion cost.
   */
  [[nodiscard]] int32_t pod_deletion_cost() const noexcept;

  /**
   * @brief Evaluate dual-loop scale-down gates (`InFlightVeto`, `EphemeralStateGuard`,
   * `SpacingGate`, `ConsecutiveHoldGate`) to prevent sawtooth burst flapping.
   *
   * @param current_utilization Observed worker utilization in `[0.0, 1.0]`.
   * @param now_ms Monotonic timestamp in milliseconds.
   * @param config Gate thresholds and spacing intervals.
   * @return `ScaleDownDecision` indicating whether scale-down is permitted and any veto reason.
   */
  [[nodiscard]] ScaleDownDecision evaluate_scale_down_gates(
    double current_utilization,
    uint64_t now_ms,
    ScaleDownGateConfig const& config = ScaleDownGateConfig{}) noexcept;

  /**
   * @brief Transition drained worker into `SLEEPING` state, parking pooled worker threads and
   * optionally invoking dynamic `libcuda.so.1` `cuCheckpoint` on `pid` (`> 0`).
   *
   * @param pid External process ID to checkpoint (`0` performs local thread parking + API probe).
   * @return `CheckpointResult` describing driver API availability and execution status.
   */
  CheckpointResult checkpoint_sleep(int32_t pid = 0) noexcept;

  /**
   * @brief Wake worker from `SLEEPING` back to `ACTIVE`, unparking pooled worker threads and
   * optionally restoring `pid` (`> 0`) via `libcuda.so.1` `cuCheckpoint`.
   *
   * @param pid External process ID to restore (`0` wakes local parked state).
   * @return `CheckpointResult` describing driver API availability and execution status.
   */
  CheckpointResult checkpoint_wake(int32_t pid = 0) noexcept;

  /**
   * @brief Predicate checked by pooled worker threads so they park on a condition variable rather
   * than calling `pthread_exit` (which would invoke CUDA TLS destructors while checkpointed).
   *
   * @return `true` when pooled worker threads must remain parked.
   */
  [[nodiscard]] bool should_park_worker_thread() const noexcept
  {
    return park_worker_threads_.load(std::memory_order_acquire);
  }

  /**
   * @brief Park the calling pooled worker thread until `should_park_worker_thread()` clears or
   * `timeout_ms` elapses.
   *
   * @param timeout_ms Maximum park wait in milliseconds.
   * @return `true` if woken to active execution, `false` if still parked after timeout.
   */
  bool park_worker_thread_until_awake(uint64_t timeout_ms) noexcept;

  [[nodiscard]] uint32_t in_flight_tasks() const noexcept;
  [[nodiscard]] std::size_t ephemeral_bytes() const noexcept;
  [[nodiscard]] uint64_t drain_cancel_count() const noexcept;

 private:
  mutable std::mutex mutex_{};
  std::condition_variable cv_{};
  std::atomic<WorkerLifecycleState> state_{WorkerLifecycleState::ACTIVE};
  std::atomic<bool> park_worker_threads_{false};
  uint32_t in_flight_tasks_{0};
  std::size_t ephemeral_bytes_{0};
  uint64_t drain_cancel_count_{0};
  uint32_t consecutive_idle_ticks_{0};
  uint64_t last_scale_event_ms_{0};
};

/**
 * @brief Lightweight POSIX HTTP/1.1 endpoint exposing Prometheus `/metrics`, JSON `/fpm`,
 * `/healthz`, `/readyz`, `/deletion-cost`, and graceful Kubernetes `POST /preStop`.
 */
class CloudNativeHttpEndpoint {
 public:
  /**
   * @brief Construct an HTTP endpoint bound to a worker lifecycle and optional cost model.
   *
   * @param lifecycle Worker lifecycle controller.
   * @param cost_model Optional FPM cost model for `/metrics` and `/fpm` exposition.
   * @param default_prestop_timeout_ms Default blocking drain timeout for `POST /preStop`.
   */
  explicit CloudNativeHttpEndpoint(ElasticWorkerLifecycle& lifecycle,
                                   OffloadCostModel const* cost_model  = nullptr,
                                   uint64_t default_prestop_timeout_ms = 5'000);

  ~CloudNativeHttpEndpoint();

  CloudNativeHttpEndpoint(CloudNativeHttpEndpoint const&)            = delete;
  CloudNativeHttpEndpoint& operator=(CloudNativeHttpEndpoint const&) = delete;

  /**
   * @brief Bind and start serving HTTP/1.1 requests on `bind_address:port`.
   *
   * @param port TCP port (`0` selects an ephemeral OS-assigned port).
   * @param bind_address IPv4 address string (defaults to loopback `"127.0.0.1"`).
   * @return Bound TCP port.
   * @throws std::runtime_error on socket/bind/listen failure.
   */
  uint16_t start(uint16_t port = 0, std::string const& bind_address = "127.0.0.1");

  /**
   * @brief Stop accepting connections and join all background HTTP threads.
   */
  void stop() noexcept;

  [[nodiscard]] bool running() const noexcept { return running_.load(std::memory_order_acquire); }
  [[nodiscard]] uint16_t bound_port() const noexcept { return bound_port_; }

 private:
  void accept_loop() noexcept;
  void worker_loop() noexcept;
  void handle_client(int client_fd) noexcept;

  ElasticWorkerLifecycle& lifecycle_;
  OffloadCostModel const* cost_model_{nullptr};
  uint64_t default_prestop_timeout_ms_{5'000};

  std::atomic<bool> running_{false};
  int listen_fd_{-1};
  uint16_t bound_port_{0};

  std::mutex queue_mutex_{};
  std::condition_variable queue_cv_{};
  std::deque<int> client_fds_{};
  std::thread accept_thread_{};
  std::vector<std::thread> worker_threads_{};
};

}  // namespace cudf_spark

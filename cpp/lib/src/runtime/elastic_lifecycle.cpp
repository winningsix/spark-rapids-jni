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

#include <cudf_spark/runtime/elastic_lifecycle.hpp>

#include "nvtx_ranges.hpp"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace cudf_spark {

namespace {

constexpr std::size_t kOneMiB               = 1'048'576ULL;
constexpr int32_t kMaxPodDeletionCost       = 1'000'000;
constexpr int32_t kInFlightTaskCostWeight   = 64;
constexpr int32_t kCudaErrorNotSupported    = 801;
constexpr std::size_t kHttpWorkerCount      = 4;
constexpr std::size_t kMaxHttpRequestBytes  = 4'096;

struct CuCheckpointLockArgs {
  std::size_t struct_size{sizeof(CuCheckpointLockArgs)};
  uint64_t timeout_ms{5'000};
  uint64_t reserved0{0};
};

struct CuCheckpointActionArgs {
  std::size_t struct_size{sizeof(CuCheckpointActionArgs)};
  uint64_t reserved0{0};
  uint64_t reserved1{0};
};

class DynamicCuCheckpointApi {
 public:
  using LockFn       = int (*)(int, CuCheckpointLockArgs*);
  using CheckpointFn = int (*)(int, CuCheckpointActionArgs*);
  using RestoreFn    = int (*)(int, CuCheckpointActionArgs*);
  using UnlockFn     = int (*)(int, CuCheckpointActionArgs*);

  static DynamicCuCheckpointApi const& instance() noexcept
  {
    static DynamicCuCheckpointApi const api{};
    return api;
  }

  [[nodiscard]] bool available() const noexcept
  {
    return lock_fn_ != nullptr && checkpoint_fn_ != nullptr && restore_fn_ != nullptr &&
           unlock_fn_ != nullptr;
  }

  [[nodiscard]] CheckpointResult sleep_process(int32_t pid) const noexcept
  {
    if (!available()) {
      return CheckpointResult{
        .supported = false, .succeeded = false, .driver_error_code = kCudaErrorNotSupported};
    }
    if (pid <= 0) {
      return CheckpointResult{.supported = true, .succeeded = true, .driver_error_code = 0};
    }
    CuCheckpointLockArgs lock_args{};
    int const lock_rc = lock_fn_(pid, &lock_args);
    if (lock_rc != 0) {
      return CheckpointResult{.supported         = (lock_rc != kCudaErrorNotSupported),
                              .succeeded         = false,
                              .driver_error_code = lock_rc};
    }
    CuCheckpointActionArgs ckpt_args{};
    int const ckpt_rc = checkpoint_fn_(pid, &ckpt_args);
    if (ckpt_rc != 0) {
      CuCheckpointActionArgs unlock_args{};
      (void)unlock_fn_(pid, &unlock_args);
      return CheckpointResult{.supported         = (ckpt_rc != kCudaErrorNotSupported),
                              .succeeded         = false,
                              .driver_error_code = ckpt_rc};
    }
    return CheckpointResult{.supported = true, .succeeded = true, .driver_error_code = 0};
  }

  [[nodiscard]] CheckpointResult wake_process(int32_t pid) const noexcept
  {
    if (!available()) {
      return CheckpointResult{
        .supported = false, .succeeded = false, .driver_error_code = kCudaErrorNotSupported};
    }
    if (pid <= 0) {
      return CheckpointResult{.supported = true, .succeeded = true, .driver_error_code = 0};
    }
    CuCheckpointActionArgs restore_args{};
    int const restore_rc = restore_fn_(pid, &restore_args);
    CuCheckpointActionArgs unlock_args{};
    int const unlock_rc = unlock_fn_(pid, &unlock_args);
    int const final_rc  = restore_rc != 0 ? restore_rc : unlock_rc;
    return CheckpointResult{.supported         = (final_rc != kCudaErrorNotSupported),
                            .succeeded         = (final_rc == 0),
                            .driver_error_code = final_rc};
  }

 private:
  DynamicCuCheckpointApi() noexcept
  {
    lib_handle_ = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (lib_handle_ == nullptr) { return; }
    lock_fn_       = reinterpret_cast<LockFn>(::dlsym(lib_handle_, "cuCheckpointProcessLock"));
    checkpoint_fn_ = reinterpret_cast<CheckpointFn>(
      ::dlsym(lib_handle_, "cuCheckpointProcessCheckpoint"));
    restore_fn_ =
      reinterpret_cast<RestoreFn>(::dlsym(lib_handle_, "cuCheckpointProcessRestore"));
    unlock_fn_ = reinterpret_cast<UnlockFn>(::dlsym(lib_handle_, "cuCheckpointProcessUnlock"));
  }

  ~DynamicCuCheckpointApi() noexcept
  {
    if (lib_handle_ != nullptr) { (void)::dlclose(lib_handle_); }
  }

  void* lib_handle_{nullptr};  // NOSONAR
  LockFn lock_fn_{nullptr};
  CheckpointFn checkpoint_fn_{nullptr};
  RestoreFn restore_fn_{nullptr};
  UnlockFn unlock_fn_{nullptr};
};

std::string_view state_name(WorkerLifecycleState st) noexcept
{
  switch (st) {
    case WorkerLifecycleState::ACTIVE: return "ACTIVE";
    case WorkerLifecycleState::DRAINING: return "DRAINING";
    case WorkerLifecycleState::SLEEPING: return "SLEEPING";
    default: return "UNKNOWN";
  }
}

std::string query_param_value(std::string_view query,
                              std::string_view key,
                              std::string_view fallback)
{
  std::size_t pos = 0;
  while (pos < query.size()) {
    std::size_t const amp  = query.find('&', pos);
    std::string_view token = amp == std::string_view::npos ? query.substr(pos)
                                                           : query.substr(pos, amp - pos);
    std::size_t const eq   = token.find('=');
    if (eq != std::string_view::npos && token.substr(0, eq) == key) {
      return std::string{token.substr(eq + 1)};
    }
    if (amp == std::string_view::npos) { break; }
    pos = amp + 1;
  }
  return std::string{fallback};
}

uint64_t parse_u64_or_default(std::string const& text, uint64_t fallback) noexcept
{
  if (text.empty()) { return fallback; }
  uint64_t acc = 0;
  for (char ch : text) {
    if (ch < '0' || ch > '9') { return fallback; }
    acc = acc * 10ULL + static_cast<uint64_t>(ch - '0');
  }
  return acc;
}

std::string build_metrics_body(ElasticWorkerLifecycle const& lifecycle,
                               OffloadCostModel const* cost_model)
{
  FpmTelemetrySnapshot const fpm =
    cost_model != nullptr ? cost_model->snapshot() : FpmTelemetrySnapshot{};
  std::ostringstream out;
  out << "# TYPE cudf_spark_worker_lifecycle_state gauge\n"
      << "cudf_spark_worker_lifecycle_state "
      << static_cast<uint32_t>(lifecycle.state()) << "\n"
      << "# TYPE cudf_spark_in_flight_tasks gauge\n"
      << "cudf_spark_in_flight_tasks " << lifecycle.in_flight_tasks() << "\n"
      << "# TYPE cudf_spark_ephemeral_bytes gauge\n"
      << "cudf_spark_ephemeral_bytes " << lifecycle.ephemeral_bytes() << "\n"
      << "# TYPE cudf_spark_pod_deletion_cost gauge\n"
      << "cudf_spark_pod_deletion_cost " << lifecycle.pod_deletion_cost() << "\n"
      << "# TYPE cudf_spark_drain_cancel_total counter\n"
      << "cudf_spark_drain_cancel_total " << lifecycle.drain_cancel_count() << "\n"
      << "# TYPE cudf_spark_fpm_samples_total counter\n"
      << "cudf_spark_fpm_samples_total " << fpm.total_samples << "\n";
  return out.str();
}

std::string build_fpm_json(ElasticWorkerLifecycle const& lifecycle,
                           OffloadCostModel const* cost_model)
{
  FpmTelemetrySnapshot const fpm =
    cost_model != nullptr ? cost_model->snapshot() : FpmTelemetrySnapshot{};
  std::ostringstream out;
  out << "{\"state\":\"" << state_name(lifecycle.state()) << "\","
      << "\"in_flight_tasks\":" << lifecycle.in_flight_tasks() << ","
      << "\"ephemeral_bytes\":" << lifecycle.ephemeral_bytes() << ","
      << "\"pod_deletion_cost\":" << lifecycle.pod_deletion_cost() << ","
      << "\"total_samples\":" << fpm.total_samples << ","
      << "\"throughput_multipliers\":[";
  for (std::size_t idx = 0; idx < kNumOperatorKinds; ++idx) {
    if (idx > 0) { out << ","; }
    out << fpm.throughput_multipliers[idx];
  }
  out << "]}";
  return out.str();
}

void write_http_response(int client_fd,
                         int status_code,
                         std::string_view status_text,
                         std::string_view content_type,
                         std::string_view body) noexcept
{
  std::ostringstream resp;
  resp << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
       << "Content-Type: " << content_type << "\r\n"
       << "Content-Length: " << body.size() << "\r\n"
       << "Connection: close\r\n\r\n"
       << body;
  std::string const payload = resp.str();
  std::size_t sent          = 0;
  while (sent < payload.size()) {
    ssize_t const written =
      ::send(client_fd, payload.data() + sent, payload.size() - sent, MSG_NOSIGNAL);
    if (written <= 0) { break; }
    sent += static_cast<std::size_t>(written);
  }
}

void serve_readyz(int client_fd, ElasticWorkerLifecycle const& lifecycle) noexcept
{
  auto const st  = lifecycle.state();
  bool const rdy = (st == WorkerLifecycleState::ACTIVE);
  std::string const body =
    std::string{"{\"ready\":"} + (rdy ? "true" : "false") + ",\"state\":\"" +
    std::string{state_name(st)} + "\"}";
  write_http_response(
    client_fd, rdy ? 200 : 503, rdy ? "OK" : "Service Unavailable", "application/json", body);
}

void serve_prestop(int client_fd,
                   std::string_view query,
                   ElasticWorkerLifecycle& lifecycle,
                   uint64_t default_timeout_ms) noexcept
{
  std::string const mode = query_param_value(query, "mode", "drain");
  uint64_t const timeout_ms =
    parse_u64_or_default(query_param_value(query, "timeout_ms", ""), default_timeout_ms);
  (void)lifecycle.begin_drain();
  bool const drained = lifecycle.wait_until_drained(timeout_ms);
  if (drained && mode == "checkpoint") { (void)lifecycle.checkpoint_sleep(0); }
  std::string const body =
    std::string{"{\"drained\":"} + (drained ? "true" : "false") + ",\"mode\":\"" + mode +
    "\",\"state\":\"" + std::string{state_name(lifecycle.state())} + "\"}";
  write_http_response(client_fd,
                      drained ? 200 : 503,
                      drained ? "OK" : "Service Unavailable",
                      "application/json",
                      body);
}

void dispatch_get_route(int client_fd,
                        std::string_view path,
                        ElasticWorkerLifecycle const& lifecycle,
                        OffloadCostModel const* cost_model) noexcept
{
  if (path == "/healthz") {
    write_http_response(client_fd, 200, "OK", "application/json", "{\"status\":\"ok\"}");
    return;
  }
  if (path == "/readyz") {
    serve_readyz(client_fd, lifecycle);
    return;
  }
  if (path == "/deletion-cost") {
    std::string const body =
      "{\"pod_deletion_cost\":" + std::to_string(lifecycle.pod_deletion_cost()) + "}";
    write_http_response(client_fd, 200, "OK", "application/json", body);
    return;
  }
  if (path == "/metrics") {
    write_http_response(client_fd,
                        200,
                        "OK",
                        "text/plain; version=0.0.4; charset=utf-8",
                        build_metrics_body(lifecycle, cost_model));
    return;
  }
  if (path == "/fpm") {
    write_http_response(
      client_fd, 200, "OK", "application/json", build_fpm_json(lifecycle, cost_model));
    return;
  }
  write_http_response(
    client_fd, 404, "Not Found", "application/json", "{\"error\":\"not_found\"}");
}

}  // namespace

std::optional<ElasticWorkerLifecycle::ScopedTaskGuard>
ElasticWorkerLifecycle::try_acquire_task() noexcept
{
  if (!enter_task()) { return std::nullopt; }
  return ScopedTaskGuard{this};
}

bool ElasticWorkerLifecycle::enter_task() noexcept
{
  std::scoped_lock<std::mutex> lock{mutex_};
  if (state_.load(std::memory_order_relaxed) != WorkerLifecycleState::ACTIVE) { return false; }
  ++in_flight_tasks_;
  consecutive_idle_ticks_ = 0;
  return true;
}

void ElasticWorkerLifecycle::exit_task() noexcept
{
  bool notify = false;
  {
    std::scoped_lock<std::mutex> lock{mutex_};
    if (in_flight_tasks_ > 0U) { --in_flight_tasks_; }
    notify = (in_flight_tasks_ == 0U && ephemeral_bytes_ == 0ULL);
  }
  if (notify) { cv_.notify_all(); }
}

bool ElasticWorkerLifecycle::begin_drain() noexcept
{
  SRJ_FUNC_RANGE();
  {
    std::scoped_lock<std::mutex> lock{mutex_};
    auto const cur = state_.load(std::memory_order_relaxed);
    if (cur == WorkerLifecycleState::SLEEPING) { return false; }
    state_.store(WorkerLifecycleState::DRAINING, std::memory_order_release);
  }
  cv_.notify_all();
  return true;
}

bool ElasticWorkerLifecycle::cancel_drain() noexcept
{
  SRJ_FUNC_RANGE();
  bool cancelled = false;
  {
    std::scoped_lock<std::mutex> lock{mutex_};
    if (state_.load(std::memory_order_relaxed) == WorkerLifecycleState::DRAINING) {
      state_.store(WorkerLifecycleState::ACTIVE, std::memory_order_release);
      ++drain_cancel_count_;
      cancelled = true;
    }
  }
  if (cancelled) { cv_.notify_all(); }
  return cancelled;
}

void ElasticWorkerLifecycle::add_ephemeral_bytes(std::size_t bytes) noexcept
{
  if (bytes == 0ULL) { return; }
  std::scoped_lock<std::mutex> lock{mutex_};
  if (ephemeral_bytes_ > std::numeric_limits<std::size_t>::max() - bytes) {
    ephemeral_bytes_ = std::numeric_limits<std::size_t>::max();
  } else {
    ephemeral_bytes_ += bytes;
  }
  consecutive_idle_ticks_ = 0;
}

void ElasticWorkerLifecycle::release_ephemeral_bytes(std::size_t bytes) noexcept
{
  bool notify = false;
  {
    std::scoped_lock<std::mutex> lock{mutex_};
    ephemeral_bytes_ = bytes <= ephemeral_bytes_ ? (ephemeral_bytes_ - bytes) : 0ULL;
    notify           = (in_flight_tasks_ == 0U && ephemeral_bytes_ == 0ULL);
  }
  if (notify) { cv_.notify_all(); }
}

bool ElasticWorkerLifecycle::wait_until_drained(uint64_t timeout_ms)
{
  SRJ_FUNC_RANGE();
  std::unique_lock<std::mutex> lock{mutex_};
  bool const woke = cv_.wait_for(
    lock, std::chrono::milliseconds{timeout_ms}, [this] {
      auto const cur = state_.load(std::memory_order_relaxed);
      return cur != WorkerLifecycleState::DRAINING ||
             (in_flight_tasks_ == 0U && ephemeral_bytes_ == 0ULL);
    });
  return woke && state_.load(std::memory_order_relaxed) == WorkerLifecycleState::DRAINING &&
         in_flight_tasks_ == 0U && ephemeral_bytes_ == 0ULL;
}

int32_t ElasticWorkerLifecycle::pod_deletion_cost() const noexcept
{
  std::scoped_lock<std::mutex> lock{mutex_};
  if (ephemeral_bytes_ == 0ULL && in_flight_tasks_ == 0U) { return 0; }
  uint64_t const eph_mib =
    (ephemeral_bytes_ / kOneMiB) + ((ephemeral_bytes_ % kOneMiB) != 0ULL ? 1ULL : 0ULL);
  uint64_t const raw_cost =
    eph_mib + static_cast<uint64_t>(in_flight_tasks_) * static_cast<uint64_t>(kInFlightTaskCostWeight);
  uint64_t const clamped =
    std::min<uint64_t>(raw_cost, static_cast<uint64_t>(kMaxPodDeletionCost));
  return static_cast<int32_t>(clamped);
}

ScaleDownDecision ElasticWorkerLifecycle::evaluate_scale_down_gates(
  double current_utilization,
  uint64_t now_ms,
  ScaleDownGateConfig const& config) noexcept
{
  SRJ_FUNC_RANGE();
  std::scoped_lock<std::mutex> lock{mutex_};
  auto compute_cost_unlocked = [this]() -> int32_t {
    if (ephemeral_bytes_ == 0ULL && in_flight_tasks_ == 0U) { return 0; }
    uint64_t const eph_mib =
      (ephemeral_bytes_ / kOneMiB) + ((ephemeral_bytes_ % kOneMiB) != 0ULL ? 1ULL : 0ULL);
    uint64_t const raw =
      eph_mib +
      static_cast<uint64_t>(in_flight_tasks_) * static_cast<uint64_t>(kInFlightTaskCostWeight);
    return static_cast<int32_t>(
      std::min<uint64_t>(raw, static_cast<uint64_t>(kMaxPodDeletionCost)));
  };

  int32_t const deletion_cost = compute_cost_unlocked();

  if (in_flight_tasks_ > 0U) {
    consecutive_idle_ticks_ = 0;
    return ScaleDownDecision{.allow_scale_down       = false,
                             .veto_reason            = ScaleDownVetoReason::IN_FLIGHT_VETO,
                             .consecutive_idle_ticks = 0,
                             .pod_deletion_cost      = deletion_cost};
  }
  if (current_utilization > config.max_idle_utilization) {
    consecutive_idle_ticks_ = 0;
    return ScaleDownDecision{.allow_scale_down       = false,
                             .veto_reason            = ScaleDownVetoReason::NOT_IDLE_STATE,
                             .consecutive_idle_ticks = 0,
                             .pod_deletion_cost      = deletion_cost};
  }
  if (ephemeral_bytes_ > 0ULL) {
    consecutive_idle_ticks_ = 0;
    return ScaleDownDecision{.allow_scale_down       = false,
                             .veto_reason            = ScaleDownVetoReason::EPHEMERAL_STATE_GUARD,
                             .consecutive_idle_ticks = 0,
                             .pod_deletion_cost      = deletion_cost};
  }

  ++consecutive_idle_ticks_;

  if (last_scale_event_ms_ > 0ULL &&
      now_ms < last_scale_event_ms_ + config.min_scale_down_spacing_ms) {
    return ScaleDownDecision{.allow_scale_down       = false,
                             .veto_reason            = ScaleDownVetoReason::SPACING_GATE,
                             .consecutive_idle_ticks = consecutive_idle_ticks_,
                             .pod_deletion_cost      = deletion_cost};
  }
  if (consecutive_idle_ticks_ < config.required_consecutive_idle_ticks) {
    return ScaleDownDecision{.allow_scale_down       = false,
                             .veto_reason            = ScaleDownVetoReason::CONSECUTIVE_HOLD_GATE,
                             .consecutive_idle_ticks = consecutive_idle_ticks_,
                             .pod_deletion_cost      = deletion_cost};
  }

  last_scale_event_ms_ = now_ms;
  return ScaleDownDecision{.allow_scale_down       = true,
                           .veto_reason            = ScaleDownVetoReason::NONE,
                           .consecutive_idle_ticks = consecutive_idle_ticks_,
                           .pod_deletion_cost      = deletion_cost};
}

CheckpointResult ElasticWorkerLifecycle::checkpoint_sleep(int32_t pid) noexcept
{
  SRJ_FUNC_RANGE();
  {
    std::scoped_lock<std::mutex> lock{mutex_};
    if (in_flight_tasks_ > 0U || ephemeral_bytes_ > 0ULL) {
      return CheckpointResult{
        .supported         = DynamicCuCheckpointApi::instance().available(),
        .succeeded         = false,
        .driver_error_code = -1,
      };
    }
    park_worker_threads_.store(true, std::memory_order_release);
    state_.store(WorkerLifecycleState::SLEEPING, std::memory_order_release);
  }
  cv_.notify_all();

  CheckpointResult const res = DynamicCuCheckpointApi::instance().sleep_process(pid);
  if (pid > 0 && !res.succeeded) {
    std::scoped_lock<std::mutex> lock{mutex_};
    park_worker_threads_.store(false, std::memory_order_release);
    state_.store(WorkerLifecycleState::DRAINING, std::memory_order_release);
    cv_.notify_all();
  }
  return res;
}

CheckpointResult ElasticWorkerLifecycle::checkpoint_wake(int32_t pid) noexcept
{
  SRJ_FUNC_RANGE();
  CheckpointResult const res = DynamicCuCheckpointApi::instance().wake_process(pid);
  {
    std::scoped_lock<std::mutex> lock{mutex_};
    park_worker_threads_.store(false, std::memory_order_release);
    state_.store(WorkerLifecycleState::ACTIVE, std::memory_order_release);
  }
  cv_.notify_all();
  return res;
}

bool ElasticWorkerLifecycle::park_worker_thread_until_awake(uint64_t timeout_ms) noexcept
{
  std::unique_lock<std::mutex> lock{mutex_};
  return cv_.wait_for(lock, std::chrono::milliseconds{timeout_ms}, [this] {
    return !park_worker_threads_.load(std::memory_order_acquire);
  });
}

uint32_t ElasticWorkerLifecycle::in_flight_tasks() const noexcept
{
  std::scoped_lock<std::mutex> lock{mutex_};
  return in_flight_tasks_;
}

std::size_t ElasticWorkerLifecycle::ephemeral_bytes() const noexcept
{
  std::scoped_lock<std::mutex> lock{mutex_};
  return ephemeral_bytes_;
}

uint64_t ElasticWorkerLifecycle::drain_cancel_count() const noexcept
{
  std::scoped_lock<std::mutex> lock{mutex_};
  return drain_cancel_count_;
}

CloudNativeHttpEndpoint::CloudNativeHttpEndpoint(ElasticWorkerLifecycle& lifecycle,
                                                 OffloadCostModel const* cost_model,
                                                 uint64_t default_prestop_timeout_ms)
  : lifecycle_{lifecycle},
    cost_model_{cost_model},
    default_prestop_timeout_ms_{default_prestop_timeout_ms}
{
}

CloudNativeHttpEndpoint::~CloudNativeHttpEndpoint() { stop(); }

uint16_t CloudNativeHttpEndpoint::start(uint16_t port, std::string const& bind_address)
{
  SRJ_FUNC_RANGE();
  if (running_.load(std::memory_order_acquire)) { return bound_port_; }

  int const sock_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (sock_fd < 0) { throw std::runtime_error("Failed to create CloudNativeHttpEndpoint socket"); }

  int reuse = 1;
  (void)::setsockopt(sock_fd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port   = htons(port);
  if (::inet_pton(AF_INET, bind_address.c_str(), &addr.sin_addr) != 1) {
    ::close(sock_fd);
    throw std::invalid_argument("Invalid IPv4 bind address for CloudNativeHttpEndpoint");
  }
  if (::bind(sock_fd, reinterpret_cast<sockaddr const*>(&addr), sizeof(addr)) != 0 ||
      ::listen(sock_fd, 32) != 0) {
    ::close(sock_fd);
    throw std::runtime_error("Failed to bind/listen CloudNativeHttpEndpoint socket");
  }

  sockaddr_in actual{};
  socklen_t actual_len = sizeof(actual);
  if (::getsockname(sock_fd, reinterpret_cast<sockaddr*>(&actual), &actual_len) != 0) {
    ::close(sock_fd);
    throw std::runtime_error("Failed to query bound port for CloudNativeHttpEndpoint");
  }

  listen_fd_  = sock_fd;
  bound_port_ = ntohs(actual.sin_port);
  running_.store(true, std::memory_order_release);

  worker_threads_.reserve(kHttpWorkerCount);
  for (std::size_t idx = 0; idx < kHttpWorkerCount; ++idx) {
    worker_threads_.emplace_back([this] { worker_loop(); });
  }
  accept_thread_ = std::thread([this] { accept_loop(); });
  return bound_port_;
}

void CloudNativeHttpEndpoint::stop() noexcept
{
  if (!running_.exchange(false, std::memory_order_acq_rel)) { return; }
  if (listen_fd_ >= 0) {
    (void)::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  queue_cv_.notify_all();
  if (accept_thread_.joinable()) { accept_thread_.join(); }
  for (auto& worker : worker_threads_) {
    if (worker.joinable()) { worker.join(); }
  }
  worker_threads_.clear();

  std::scoped_lock<std::mutex> lock{queue_mutex_};
  while (!client_fds_.empty()) {
    ::close(client_fds_.front());
    client_fds_.pop_front();
  }
  bound_port_ = 0;
}

void CloudNativeHttpEndpoint::accept_loop() noexcept
{
  while (running_.load(std::memory_order_acquire)) {
    pollfd pfd{.fd = listen_fd_, .events = POLLIN, .revents = 0};
    int const ready = ::poll(&pfd, 1, 25);
    if (ready <= 0 || (pfd.revents & POLLIN) == 0) { continue; }

    int const client_fd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (client_fd < 0) { continue; }

    {
      std::scoped_lock<std::mutex> lock{queue_mutex_};
      client_fds_.push_back(client_fd);
    }
    queue_cv_.notify_one();
  }
}

void CloudNativeHttpEndpoint::worker_loop() noexcept
{
  while (true) {
    int client_fd = -1;
    {
      std::unique_lock<std::mutex> lock{queue_mutex_};
      queue_cv_.wait(lock, [this] {
        return !running_.load(std::memory_order_acquire) || !client_fds_.empty();
      });
      if (client_fds_.empty()) { return; }
      client_fd = client_fds_.front();
      client_fds_.pop_front();
    }
    handle_client(client_fd);
    ::close(client_fd);
  }
}

void CloudNativeHttpEndpoint::handle_client(int client_fd) noexcept
{
  std::array<char, kMaxHttpRequestBytes> buf{};
  ssize_t const nread = ::recv(client_fd, buf.data(), buf.size() - 1, 0);
  if (nread <= 0) { return; }

  std::string_view const req{buf.data(), static_cast<std::size_t>(nread)};
  std::size_t const line_end = req.find("\r\n");
  std::string_view const line =
    line_end == std::string_view::npos ? req : req.substr(0, line_end);

  std::size_t const sp1 = line.find(' ');
  std::size_t const sp2 = sp1 == std::string_view::npos ? std::string_view::npos
                                                        : line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
    write_http_response(
      client_fd, 400, "Bad Request", "application/json", "{\"error\":\"malformed_request\"}");
    return;
  }

  std::string_view const method = line.substr(0, sp1);
  std::string_view const target = line.substr(sp1 + 1, sp2 - sp1 - 1);
  std::size_t const qmark       = target.find('?');
  std::string_view const path   = qmark == std::string_view::npos ? target : target.substr(0, qmark);
  std::string_view const query =
    qmark == std::string_view::npos ? std::string_view{} : target.substr(qmark + 1);

  if (method == "GET") {
    dispatch_get_route(client_fd, path, lifecycle_, cost_model_);
    return;
  }
  if (method == "POST" && path == "/preStop") {
    serve_prestop(client_fd, query, lifecycle_, default_prestop_timeout_ms_);
    return;
  }

  write_http_response(
    client_fd, 404, "Not Found", "application/json", "{\"error\":\"not_found\"}");
}

}  // namespace cudf_spark

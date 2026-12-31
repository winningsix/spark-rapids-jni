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

#include <cudf_spark/runtime/device_calibrator.hpp>
#include <cudf_spark/runtime/elastic_lifecycle.hpp>
#include <cudf_spark/runtime/offload_cost_model.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/cudf_gtest.hpp>

#include <rmm/cuda_device.hpp>

#include <cuda/stream>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <future>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace {

constexpr std::size_t kMiB = 1'048'576ULL;
constexpr std::size_t kGiB = 1'073'741'824ULL;

struct HttpReply {
  int status_code{0};
  std::string body{};
};

HttpReply send_http_request(uint16_t port, std::string const& method, std::string const& target)
{
  int const sock_fd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (sock_fd < 0) { throw std::runtime_error("socket() failed in test HTTP client"); }

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port   = htons(port);
  (void)::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

  if (::connect(sock_fd, reinterpret_cast<sockaddr const*>(&addr), sizeof(addr)) != 0) {
    ::close(sock_fd);
    throw std::runtime_error("connect() failed in test HTTP client");
  }

  std::string const req =
    method + " " + target + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
  std::size_t sent = 0;
  while (sent < req.size()) {
    ssize_t const written = ::send(sock_fd, req.data() + sent, req.size() - sent, MSG_NOSIGNAL);
    if (written <= 0) { break; }
    sent += static_cast<std::size_t>(written);
  }

  std::string raw{};
  char buffer[1'024]{};
  while (true) {
    ssize_t const nread = ::recv(sock_fd, buffer, sizeof(buffer), 0);
    if (nread <= 0) { break; }
    raw.append(buffer, static_cast<std::size_t>(nread));
  }
  ::close(sock_fd);

  HttpReply reply{};
  std::size_t const sp1 = raw.find(' ');
  if (sp1 != std::string::npos && sp1 + 4 <= raw.size()) {
    reply.status_code = std::stoi(raw.substr(sp1 + 1, 3));
  }
  std::size_t const hdr_end = raw.find("\r\n\r\n");
  if (hdr_end != std::string::npos) { reply.body = raw.substr(hdr_end + 4); }
  return reply;
}

}  // namespace

struct ElasticRuntimeTest : public cudf::test::BaseFixture {};

TEST_F(ElasticRuntimeTest, CalibrateDeviceLiveAndDerivedBudgets)
{
  auto probe_stream = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  auto const profile = cudf_spark::calibrate_device(0, 8ULL * kMiB, probe_stream);
  probe_stream.sync();

  EXPECT_EQ(profile.device_id, 0);
  EXPECT_GT(profile.total_vram_bytes, 0ULL);
  EXPECT_GT(profile.free_vram_bytes, 0ULL);
  EXPECT_LE(profile.free_vram_bytes, profile.total_vram_bytes);
  EXPECT_GT(profile.sm_count, 0);
  EXPECT_GE(profile.async_engine_count, 1);
  EXPECT_GT(profile.host_ram_bytes, 0ULL);
  EXPECT_GT(profile.hbm_bandwidth_gbps, 1.0);
  EXPECT_GT(profile.pcie_h2d_gbps, 0.5);
  EXPECT_GT(profile.pcie_d2h_gbps, 0.5);
  EXPECT_GT(profile.calibration_time_ms, 0.0);
  EXPECT_LT(profile.calibration_time_ms, 500.0);

  EXPECT_GT(profile.recommended_pool_bytes, 0ULL);
  EXPECT_EQ(profile.device_spill_low_watermark_bytes,
            profile.device_spill_high_watermark_bytes / 2ULL);
  EXPECT_EQ(profile.host_spill_low_watermark_bytes,
            (profile.host_spill_high_watermark_bytes * 2ULL) / 3ULL);
  EXPECT_GE(profile.max_concurrent_permits, 2U);
  EXPECT_LE(profile.max_concurrent_permits, 8U);

  auto const batch_1 = profile.recommended_batch_bytes(1);
  auto const batch_2 = profile.recommended_batch_bytes(2);
  auto const batch_8 = profile.recommended_batch_bytes(8);
  EXPECT_GE(batch_1, batch_2);
  EXPECT_GE(batch_2, batch_8);
  EXPECT_GE(batch_8, 64ULL * kMiB);
  EXPECT_LE(batch_1, 512ULL * kMiB);

  auto const coal_12 = profile.recommended_coalesce_bytes(12);
  auto const coal_4  = profile.recommended_coalesce_bytes(4);
  auto const coal_1  = profile.recommended_coalesce_bytes(1);
  EXPECT_EQ(coal_12, 128ULL * kMiB);
  EXPECT_GT(coal_4, coal_12);
  EXPECT_LT(coal_4, coal_1);
  EXPECT_EQ(coal_1, 256ULL * kMiB);

  cudf_spark::DeviceProfile single_ce{};
  single_ce.free_vram_bytes    = 80ULL * kGiB;
  single_ce.total_vram_bytes   = 80ULL * kGiB;
  single_ce.sm_count           = 132;
  single_ce.async_engine_count = 1;
  single_ce.host_ram_bytes     = 256ULL * kGiB;
  cudf_spark::populate_derived_budgets(single_ce);
  EXPECT_EQ(single_ce.max_concurrent_permits, 2U);

  EXPECT_THROW((void)cudf_spark::calibrate_device(-1, 4ULL * kMiB), std::invalid_argument);
  EXPECT_THROW((void)cudf_spark::calibrate_device(999, 4ULL * kMiB), std::invalid_argument);
}

TEST_F(ElasticRuntimeTest, OperatorScratchAndWeightedPermitController)
{
  using cudf_spark::OperatorKind;
  auto const join_est =
    cudf_spark::estimate_operator_scratch(OperatorKind::HASH_JOIN, 256ULL * kMiB, 64ULL * kMiB, 2);
  EXPECT_EQ(join_est.min_scratch_bytes, 256ULL * kMiB);
  EXPECT_EQ(join_est.optimal_scratch_bytes, 704ULL * kMiB);
  EXPECT_EQ(join_est.estimated_output_bytes, 512ULL * kMiB);
  EXPECT_TRUE(join_est.supports_chunking);

  auto const sort_est =
    cudf_spark::estimate_operator_scratch(OperatorKind::SORT_ORDER, 128ULL * kMiB);
  EXPECT_FALSE(sort_est.supports_chunking);
  EXPECT_EQ(sort_est.min_scratch_bytes, 256ULL * kMiB);

  auto const huge_est = cudf_spark::estimate_operator_scratch(
    OperatorKind::ROLLUP_EXPAND, std::numeric_limits<std::size_t>::max() / 2ULL, 0ULL, 8U);
  EXPECT_EQ(huge_est.optimal_scratch_bytes, std::numeric_limits<std::size_t>::max());

  cudf_spark::WeightedPermitController controller{1'000ULL * kMiB, 4U, 800ULL * kMiB};
  cudf_spark::ExecContext exec_ctx{};
  exec_ctx.reservation_hook = &controller;

  cudf_spark::MemoryEstimate const req_heavy{
    .min_scratch_bytes     = 450ULL * kMiB,
    .optimal_scratch_bytes = 850ULL * kMiB,
    .supports_chunking     = true,
  };
  auto const granted_first = exec_ctx.reservation_hook->reserve(req_heavy, exec_ctx.stream);
  EXPECT_EQ(granted_first, 850ULL * kMiB);
  EXPECT_TRUE(controller.spill_active());

  cudf_spark::MemoryEstimate const req_fit_min{
    .min_scratch_bytes     = 100ULL * kMiB,
    .optimal_scratch_bytes = 300ULL * kMiB,
    .supports_chunking     = true,
  };
  auto const granted_degraded =
    controller.try_reserve(req_fit_min, std::chrono::milliseconds{20});
  EXPECT_EQ(granted_degraded, 100ULL * kMiB);

  controller.release(granted_degraded, exec_ctx.stream);
  EXPECT_TRUE(controller.spill_active());

  std::atomic<bool> waiter_admitted{false};
  std::thread waiter([&controller, &exec_ctx, &waiter_admitted] {
    cudf_spark::MemoryEstimate const blocked_req{
      .min_scratch_bytes     = 300ULL * kMiB,
      .optimal_scratch_bytes = 300ULL * kMiB,
      .supports_chunking     = false,
    };
    auto const bytes = controller.reserve(blocked_req, exec_ctx.stream);
    waiter_admitted.store(bytes == 300ULL * kMiB, std::memory_order_release);
    controller.release(bytes, exec_ctx.stream);
  });

  std::this_thread::sleep_for(std::chrono::milliseconds{25});
  EXPECT_FALSE(waiter_admitted.load(std::memory_order_acquire));

  exec_ctx.reservation_hook->release(granted_first, exec_ctx.stream);
  waiter.join();
  EXPECT_TRUE(waiter_admitted.load(std::memory_order_acquire));
  EXPECT_EQ(controller.reserved_bytes(), 0ULL);
  EXPECT_EQ(controller.active_permits(), 0U);
  EXPECT_FALSE(controller.spill_active());

  cudf_spark::MemoryEstimate const impossible_req{
    .min_scratch_bytes     = 2'000ULL * kMiB,
    .optimal_scratch_bytes = 2'000ULL * kMiB,
  };
  EXPECT_THROW((void)controller.reserve(impossible_req, exec_ctx.stream), std::overflow_error);
}

TEST_F(ElasticRuntimeTest, OffloadCostModelQuadrantsAndWarmupStepDown)
{
  cudf_spark::DeviceProfile calibrated{};
  calibrated.hbm_bandwidth_gbps = 900.0;
  calibrated.pcie_h2d_gbps      = 28.0;
  calibrated.pcie_d2h_gbps      = 28.0;
  cudf_spark::OffloadCostModel model{calibrated};

  cudf_spark::PoolQueueState active_pool{
    .active_gpu_workers   = 2,
    .sleeping_gpu_workers = 0,
    .queued_wait_us       = 0,
    .warm_wake_latency_s  = 0.35,
    .cold_boot_latency_s  = 10.0,
  };

  // Quadrant 1: < 16 MiB non-resident stage -> CPU_SHORT_CIRCUIT
  cudf_spark::StageCostInput tiny_stage{};
  tiny_stage.input_bytes  = 8ULL * kMiB;
  tiny_stage.op_bitmask   = cudf_spark::OP_MASK_HASH_JOIN | cudf_spark::OP_MASK_HASH_AGGREGATE;
  auto const tiny_dec     = model.evaluate(tiny_stage, active_pool);
  EXPECT_EQ(tiny_dec.route, cudf_spark::OffloadRoute::CPU_SHORT_CIRCUIT);

  // Quadrant 2: Compute-heavy stage -> GPU_OFFLOAD, with residency credit lowering GPU time
  cudf_spark::StageCostInput heavy_stage{};
  heavy_stage.input_bytes            = 512ULL * kMiB;
  heavy_stage.build_bytes            = 128ULL * kMiB;
  heavy_stage.estimated_output_bytes = 128ULL * kMiB;
  heavy_stage.op_bitmask             = cudf_spark::OP_MASK_HASH_JOIN |
                                       cudf_spark::OP_MASK_HASH_AGGREGATE |
                                       cudf_spark::OP_MASK_SORT_ORDER;
  heavy_stage.total_columns          = 12;
  auto const host_fed_dec            = model.evaluate(heavy_stage, active_pool);
  EXPECT_EQ(host_fed_dec.route, cudf_spark::OffloadRoute::GPU_OFFLOAD);

  heavy_stage.input_device_resident_ratio  = 1.0;
  heavy_stage.output_device_resident_ratio = 1.0;
  auto const resident_dec                  = model.evaluate(heavy_stage, active_pool);
  EXPECT_EQ(resident_dec.route, cudf_spark::OffloadRoute::GPU_OFFLOAD);
  EXPECT_LT(resident_dec.estimated_gpu_seconds, host_fed_dec.estimated_gpu_seconds);

  // Quadrant 3: 1..2 unsupported columns -> HOST_PINNED_SIDECAR; >2 -> CPU_SHORT_CIRCUIT
  heavy_stage.input_device_resident_ratio = 0.0;
  heavy_stage.unsupported_expr_columns    = 2;
  auto const sidecar_dec                  = model.evaluate(heavy_stage, active_pool);
  EXPECT_EQ(sidecar_dec.route, cudf_spark::OffloadRoute::HOST_PINNED_SIDECAR);

  heavy_stage.unsupported_expr_columns = 4;
  auto const fallback_dec              = model.evaluate(heavy_stage, active_pool);
  EXPECT_EQ(fallback_dec.route, cudf_spark::OffloadRoute::CPU_SHORT_CIRCUIT);

  // Quadrant 4: 0-GPU cold wakeup break-even (est_cpu_s > 1.8 * boot_s)
  cudf_spark::PoolQueueState zero_gpu_cold{
    .active_gpu_workers   = 0,
    .sleeping_gpu_workers = 0,
    .queued_wait_us       = 0,
    .warm_wake_latency_s  = 0.35,
    .cold_boot_latency_s  = 10.0,
  };
  heavy_stage.unsupported_expr_columns = 0;
  auto const medium_cold_dec           = model.evaluate(heavy_stage, zero_gpu_cold);
  EXPECT_EQ(medium_cold_dec.route, cudf_spark::OffloadRoute::CPU_SHORT_CIRCUIT);

  cudf_spark::PoolQueueState zero_gpu_warm_sleep = zero_gpu_cold;
  zero_gpu_warm_sleep.sleeping_gpu_workers       = 1;
  auto const medium_warm_wake_dec = model.evaluate(heavy_stage, zero_gpu_warm_sleep);
  EXPECT_EQ(medium_warm_wake_dec.route, cudf_spark::OffloadRoute::WAKE_AND_OFFLOAD_GPU);

  cudf_spark::StageCostInput multi_gib_stage = heavy_stage;
  multi_gib_stage.input_bytes                = 16ULL * kGiB;
  multi_gib_stage.build_bytes                = 2ULL * kGiB;
  auto const large_cold_wake_dec             = model.evaluate(multi_gib_stage, zero_gpu_cold);
  EXPECT_EQ(large_cold_wake_dec.route, cudf_spark::OffloadRoute::WAKE_AND_OFFLOAD_GPU);

  // Online FPM log-space EWMA + one-time cold JIT spike step-down (alpha=0.80 vs 0.20)
  EXPECT_DOUBLE_EQ(model.operator_throughput_multiplier(cudf_spark::OperatorKind::HASH_JOIN), 1.0);
  model.record_execution_sample(
    cudf_spark::OP_MASK_HASH_JOIN, 256ULL * kMiB, 2'000ULL, 40'000ULL, 1'000ULL);
  double const after_cold =
    model.operator_throughput_multiplier(cudf_spark::OperatorKind::HASH_JOIN);
  EXPECT_LT(after_cold, 0.30);

  model.record_execution_sample(
    cudf_spark::OP_MASK_HASH_JOIN, 256ULL * kMiB, 500ULL, 2'000ULL, 500ULL);
  double const after_stepdown =
    model.operator_throughput_multiplier(cudf_spark::OperatorKind::HASH_JOIN);
  EXPECT_GT(after_stepdown, after_cold * 4.0);

  model.record_execution_sample(
    cudf_spark::OP_MASK_HASH_JOIN, 256ULL * kMiB, 500ULL, 2'000ULL, 500ULL);
  double const after_steady =
    model.operator_throughput_multiplier(cudf_spark::OperatorKind::HASH_JOIN);
  EXPECT_GT(after_steady, after_stepdown);
  EXPECT_EQ(model.sample_count(cudf_spark::OperatorKind::HASH_JOIN), 3ULL);
}

TEST_F(ElasticRuntimeTest, LifecycleScaleDownGatesAndCheckpointThreadParking)
{
  cudf_spark::ElasticWorkerLifecycle lifecycle{};
  EXPECT_EQ(lifecycle.state(), cudf_spark::WorkerLifecycleState::ACTIVE);
  EXPECT_EQ(lifecycle.pod_deletion_cost(), 0);

  cudf_spark::ScaleDownGateConfig const gate_cfg{
    .min_scale_down_spacing_ms       = 30'000,
    .required_consecutive_idle_ticks = 3,
    .max_idle_utilization            = 0.15,
  };

  {
    auto task_guard = lifecycle.try_acquire_task();
    ASSERT_TRUE(task_guard.has_value());
    EXPECT_EQ(lifecycle.pod_deletion_cost(), 64);
    auto const veto = lifecycle.evaluate_scale_down_gates(0.05, 1'000, gate_cfg);
    EXPECT_FALSE(veto.allow_scale_down);
    EXPECT_EQ(veto.veto_reason, cudf_spark::ScaleDownVetoReason::IN_FLIGHT_VETO);
  }
  EXPECT_EQ(lifecycle.pod_deletion_cost(), 0);

  lifecycle.add_ephemeral_bytes(4ULL * kMiB);
  EXPECT_EQ(lifecycle.pod_deletion_cost(), 4);
  auto const eph_veto = lifecycle.evaluate_scale_down_gates(0.05, 2'000, gate_cfg);
  EXPECT_FALSE(eph_veto.allow_scale_down);
  EXPECT_EQ(eph_veto.veto_reason, cudf_spark::ScaleDownVetoReason::EPHEMERAL_STATE_GUARD);
  lifecycle.release_ephemeral_bytes(4ULL * kMiB);
  EXPECT_EQ(lifecycle.pod_deletion_cost(), 0);

  // Sawtooth flap test: 2 idle ticks -> 1 busy spike -> resets consecutive hold counter to 0!
  EXPECT_EQ(lifecycle.evaluate_scale_down_gates(0.02, 3'000, gate_cfg).veto_reason,
            cudf_spark::ScaleDownVetoReason::CONSECUTIVE_HOLD_GATE);
  EXPECT_EQ(lifecycle.evaluate_scale_down_gates(0.02, 4'000, gate_cfg).veto_reason,
            cudf_spark::ScaleDownVetoReason::CONSECUTIVE_HOLD_GATE);
  auto const spike_veto = lifecycle.evaluate_scale_down_gates(0.85, 5'000, gate_cfg);
  EXPECT_FALSE(spike_veto.allow_scale_down);
  EXPECT_EQ(spike_veto.veto_reason, cudf_spark::ScaleDownVetoReason::NOT_IDLE_STATE);
  EXPECT_EQ(spike_veto.consecutive_idle_ticks, 0U);

  EXPECT_FALSE(lifecycle.evaluate_scale_down_gates(0.02, 6'000, gate_cfg).allow_scale_down);
  EXPECT_FALSE(lifecycle.evaluate_scale_down_gates(0.02, 7'000, gate_cfg).allow_scale_down);
  auto const allowed = lifecycle.evaluate_scale_down_gates(0.02, 8'000, gate_cfg);
  EXPECT_TRUE(allowed.allow_scale_down);
  EXPECT_EQ(allowed.veto_reason, cudf_spark::ScaleDownVetoReason::NONE);

  // SpacingGate blocks another scale-down within 30'000 ms
  auto const spaced = lifecycle.evaluate_scale_down_gates(0.02, 20'000, gate_cfg);
  EXPECT_FALSE(spaced.allow_scale_down);
  EXPECT_EQ(spaced.veto_reason, cudf_spark::ScaleDownVetoReason::SPACING_GATE);

  // Instant drain cancellation & worker thread parking across checkpoint_sleep / checkpoint_wake
  lifecycle.add_ephemeral_bytes(2ULL * kMiB);
  EXPECT_TRUE(lifecycle.begin_drain());
  EXPECT_FALSE(lifecycle.try_acquire_task().has_value());

  auto cancel_future = std::async(std::launch::async, [&lifecycle] {
    return lifecycle.wait_until_drained(5'000);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds{20});
  EXPECT_TRUE(lifecycle.cancel_drain());
  EXPECT_FALSE(cancel_future.get());
  EXPECT_EQ(lifecycle.state(), cudf_spark::WorkerLifecycleState::ACTIVE);
  EXPECT_EQ(lifecycle.drain_cancel_count(), 1ULL);
  lifecycle.release_ephemeral_bytes(2ULL * kMiB);

  auto const sleep_res = lifecycle.checkpoint_sleep(0);
  EXPECT_TRUE(sleep_res.succeeded);
  EXPECT_EQ(lifecycle.state(), cudf_spark::WorkerLifecycleState::SLEEPING);
  EXPECT_TRUE(lifecycle.should_park_worker_thread());

  std::atomic<bool> worker_resumed{false};
  std::thread pooled_worker([&lifecycle, &worker_resumed] {
    if (lifecycle.park_worker_thread_until_awake(3'000)) {
      worker_resumed.store(true, std::memory_order_release);
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds{20});
  EXPECT_FALSE(worker_resumed.load(std::memory_order_acquire));

  (void)lifecycle.checkpoint_wake(0);
  pooled_worker.join();
  EXPECT_TRUE(worker_resumed.load(std::memory_order_acquire));
  EXPECT_EQ(lifecycle.state(), cudf_spark::WorkerLifecycleState::ACTIVE);
}

TEST_F(ElasticRuntimeTest, CloudNativeHttpEndpointConcurrentPreStopAndMetrics)
{
  cudf_spark::OffloadCostModel model{};
  model.record_execution_sample(
    cudf_spark::OP_MASK_SCAN_FILTER_PROJECT, 64ULL * kMiB, 400ULL, 800ULL, 200ULL);

  cudf_spark::ElasticWorkerLifecycle lifecycle{};
  cudf_spark::CloudNativeHttpEndpoint server{lifecycle, &model, 3'000};
  uint16_t const port = server.start(0, "127.0.0.1");
  ASSERT_GT(port, 0U);

  auto const health = send_http_request(port, "GET", "/healthz");
  EXPECT_EQ(health.status_code, 200);
  EXPECT_NE(health.body.find("\"ok\""), std::string::npos);

  auto const ready_ok = send_http_request(port, "GET", "/readyz");
  EXPECT_EQ(ready_ok.status_code, 200);

  auto const metrics = send_http_request(port, "GET", "/metrics");
  EXPECT_EQ(metrics.status_code, 200);
  EXPECT_NE(metrics.body.find("cudf_spark_fpm_samples_total 1"), std::string::npos);

  auto const fpm = send_http_request(port, "GET", "/fpm");
  EXPECT_EQ(fpm.status_code, 200);
  EXPECT_NE(fpm.body.find("\"total_samples\":1"), std::string::npos);

  auto const zero_cost = send_http_request(port, "GET", "/deletion-cost");
  EXPECT_EQ(zero_cost.status_code, 200);
  EXPECT_NE(zero_cost.body.find("\"pod_deletion_cost\":0"), std::string::npos);

  // Hold 16 MiB of ephemeral shuffle data, then issue concurrent POST /preStop?mode=drain
  lifecycle.add_ephemeral_bytes(16ULL * kMiB);
  EXPECT_NE(send_http_request(port, "GET", "/deletion-cost").body.find("\"pod_deletion_cost\":16"),
            std::string::npos);

  auto prestop_future = std::async(std::launch::async, [port] {
    return send_http_request(port, "POST", "/preStop?mode=drain&timeout_ms=3000");
  });

  // Verify /readyz immediately transitions to 503 while /preStop is still waiting on ephemeral data
  bool observed_503 = false;
  for (int attempt = 0; attempt < 100; ++attempt) {
    if (send_http_request(port, "GET", "/readyz").status_code == 503) {
      observed_503 = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{10});
  }
  ASSERT_TRUE(observed_503);
  EXPECT_EQ(prestop_future.wait_for(std::chrono::milliseconds{20}), std::future_status::timeout);

  // Release ephemeral shuffle bytes -> /preStop completes with 200 OK
  lifecycle.release_ephemeral_bytes(16ULL * kMiB);
  auto const prestop_reply = prestop_future.get();
  EXPECT_EQ(prestop_reply.status_code, 200);
  EXPECT_NE(prestop_reply.body.find("\"drained\":true"), std::string::npos);

  // Test checkpoint mode on /preStop -> transitions to SLEEPING, then wake back to ACTIVE
  EXPECT_TRUE(lifecycle.cancel_drain());
  EXPECT_EQ(send_http_request(port, "GET", "/readyz").status_code, 200);

  auto const ckpt_reply =
    send_http_request(port, "POST", "/preStop?mode=checkpoint&timeout_ms=2000");
  EXPECT_EQ(ckpt_reply.status_code, 200);
  EXPECT_EQ(lifecycle.state(), cudf_spark::WorkerLifecycleState::SLEEPING);
  EXPECT_EQ(send_http_request(port, "GET", "/readyz").status_code, 503);

  (void)lifecycle.checkpoint_wake(0);
  EXPECT_EQ(send_http_request(port, "GET", "/readyz").status_code, 200);
  server.stop();
}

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

#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace cudf_spark {

namespace {

constexpr std::size_t kOneMiB              = 1'048'576;
constexpr std::size_t kOneGiB              = 1'073'741'824;
constexpr std::size_t kMinBatchBytes       = std::size_t{64} * kOneMiB;
constexpr std::size_t kStandardBatchBytes  = std::size_t{512} * kOneMiB;
constexpr std::size_t kSaturatedBatchBytes = std::size_t{549} * kOneMiB;
constexpr std::size_t kSaturatedPoolMin    = std::size_t{28} * kOneGiB;
constexpr std::size_t kMinCoalBytes        = std::size_t{128} * kOneMiB;
constexpr std::size_t kMaxCoalBytes        = std::size_t{256} * kOneMiB;
constexpr std::size_t kMinProbeBytes       = std::size_t{1} * kOneMiB;
constexpr std::size_t kMaxProbeBytes       = std::size_t{64} * kOneMiB;

std::size_t align_down(std::size_t value, std::size_t alignment) noexcept
{
  return (value / alignment) * alignment;
}

std::size_t sat_mul(std::size_t lhs, std::size_t rhs) noexcept
{
  if (lhs == 0 || rhs == 0) { return 0; }
  if (lhs > std::numeric_limits<std::size_t>::max() / rhs) {
    return std::numeric_limits<std::size_t>::max();
  }
  return lhs * rhs;
}

std::size_t sat_add(std::size_t lhs, std::size_t rhs) noexcept
{
  if (lhs > std::numeric_limits<std::size_t>::max() - rhs) {
    return std::numeric_limits<std::size_t>::max();
  }
  return lhs + rhs;
}

std::size_t query_host_ram_bytes() noexcept
{
  long const pages     = ::sysconf(_SC_PHYS_PAGES);
  long const page_size = ::sysconf(_SC_PAGE_SIZE);
  if (pages <= 0 || page_size <= 0) { return 16ULL * kOneGiB; }
  return sat_mul(static_cast<std::size_t>(pages), static_cast<std::size_t>(page_size));
}

class ScopedDeviceSwitch {
 public:
  explicit ScopedDeviceSwitch(int32_t target_device)
  {
    JNI_CUDA_TRY(cudaGetDevice(&prev_device_));
    if (prev_device_ != target_device) {
      JNI_CUDA_TRY(cudaSetDevice(target_device));
      switched_ = true;
    }
  }

  ~ScopedDeviceSwitch()
  {
    if (switched_) { (void)cudaSetDevice(prev_device_); }
  }

  ScopedDeviceSwitch(ScopedDeviceSwitch const&)            = delete;
  ScopedDeviceSwitch& operator=(ScopedDeviceSwitch const&) = delete;

  [[nodiscard]] bool switched() const noexcept { return switched_; }

 private:
  int32_t prev_device_{0};
  bool switched_{false};
};

class ScopedStreamOwner {
 public:
  ScopedStreamOwner(cuda::stream_ref caller_stream, bool force_new_stream)
    : stream_{caller_stream.get()}
  {
    if (force_new_stream) {
      JNI_CUDA_TRY(cudaStreamCreateWithFlags(&owned_, cudaStreamNonBlocking));
      stream_ = owned_;
    }
  }

  ~ScopedStreamOwner()
  {
    if (owned_ != nullptr) { (void)cudaStreamDestroy(owned_); }
  }

  ScopedStreamOwner(ScopedStreamOwner const&)            = delete;
  ScopedStreamOwner& operator=(ScopedStreamOwner const&) = delete;

  [[nodiscard]] cudaStream_t get() const noexcept { return stream_; }

 private:
  cudaStream_t owned_{nullptr};
  cudaStream_t stream_{nullptr};
};

class PinnedProbeBuffer {
 public:
  explicit PinnedProbeBuffer(std::size_t bytes) : size_{bytes}
  {
    JNI_CUDA_TRY(cudaHostAlloc(&data_, size_, cudaHostAllocDefault));
    std::memset(data_, 0x5A, size_);
  }

  ~PinnedProbeBuffer()
  {
    if (data_ != nullptr) { (void)cudaFreeHost(data_); }
  }

  PinnedProbeBuffer(PinnedProbeBuffer const&)            = delete;
  PinnedProbeBuffer& operator=(PinnedProbeBuffer const&) = delete;

  [[nodiscard]] std::byte* data() const noexcept { return static_cast<std::byte*>(data_); }

 private:
  void* data_{nullptr};  // NOSONAR
  std::size_t size_{0};
};

class ScopedCudaEvent {
 public:
  ScopedCudaEvent() { JNI_CUDA_TRY(cudaEventCreate(&event_)); }
  ~ScopedCudaEvent()
  {
    if (event_ != nullptr) { (void)cudaEventDestroy(event_); }
  }

  ScopedCudaEvent(ScopedCudaEvent const&)            = delete;
  ScopedCudaEvent& operator=(ScopedCudaEvent const&) = delete;

  [[nodiscard]] cudaEvent_t get() const noexcept { return event_; }

 private:
  cudaEvent_t event_{nullptr};
};

class StreamDrainGuard {
 public:
  explicit StreamDrainGuard(cudaStream_t stream) noexcept : stream_{stream} {}
  ~StreamDrainGuard()
  {
    if (active_ && stream_ != nullptr) { (void)cudaStreamSynchronize(stream_); }
  }

  StreamDrainGuard(StreamDrainGuard const&)            = delete;
  StreamDrainGuard& operator=(StreamDrainGuard const&) = delete;

  void disarm() noexcept { active_ = false; }

 private:
  cudaStream_t stream_{nullptr};
  bool active_{true};
};

double measure_copy_gbps(void* dst,  // NOSONAR
                         void const* src,  // NOSONAR
                         std::size_t bytes,
                         cudaMemcpyKind kind,
                         uint32_t iterations,
                         cudaStream_t stream,
                         cudaEvent_t start_evt,
                         cudaEvent_t stop_evt)
{
  JNI_CUDA_TRY(cudaMemcpyAsync(dst, src, bytes, kind, stream));
  JNI_CUDA_TRY(cudaEventRecord(start_evt, stream));
  for (uint32_t iter = 0; iter < iterations; ++iter) {
    JNI_CUDA_TRY(cudaMemcpyAsync(dst, src, bytes, kind, stream));
  }
  JNI_CUDA_TRY(cudaEventRecord(stop_evt, stream));
  JNI_CUDA_TRY(cudaEventSynchronize(stop_evt));

  float elapsed_ms = 0.0F;
  JNI_CUDA_TRY(cudaEventElapsedTime(&elapsed_ms, start_evt, stop_evt));
  double const safe_ms     = std::max(static_cast<double>(elapsed_ms), 1.0e-4);
  double const total_bytes = static_cast<double>(bytes) * static_cast<double>(iterations);
  return (total_bytes / (safe_ms * 1.0e-3)) * 1.0e-9;
}

}  // namespace

std::size_t DeviceProfile::recommended_batch_bytes(uint32_t active_streams) const noexcept
{
  uint32_t const streams = std::max(1U, active_streams);
  std::size_t const max_batch =
    recommended_pool_bytes >= kSaturatedPoolMin ? kSaturatedBatchBytes : kStandardBatchBytes;
  std::size_t const pool_cap =
    recommended_pool_bytes > 0
      ? std::max<std::size_t>(kMinBatchBytes, recommended_pool_bytes / std::size_t{8})
      : max_batch;
  std::size_t const single_stream_target = std::min<std::size_t>(max_batch, pool_cap);
  std::size_t const raw_target =
    std::clamp<std::size_t>(single_stream_target / streams, kMinBatchBytes, max_batch);
  return std::max<std::size_t>(kMinBatchBytes, align_down(raw_target, kOneMiB));
}

std::size_t DeviceProfile::recommended_coalesce_bytes(uint32_t active_workers) const noexcept
{
  uint32_t const workers = std::max(1U, active_workers);
  double const scale =
    std::clamp((12.0 - static_cast<double>(workers)) / 11.0, 0.0, 1.0);
  auto const span_bytes = static_cast<double>(kMaxCoalBytes - kMinCoalBytes);
  auto const raw_bytes =
    kMinCoalBytes + static_cast<std::size_t>(std::llround(scale * span_bytes));
  std::size_t const aligned = align_down(raw_bytes, kOneMiB);
  return std::clamp<std::size_t>(aligned, kMinCoalBytes, kMaxCoalBytes);
}

void populate_derived_budgets(DeviceProfile& profile) noexcept
{
  // On 32+ GiB GPUs (free >= 31 GiB), allocate 88% so the single-process pool reaches >= 28 GiB;
  // on smaller GPUs retain 80% headroom.
  std::size_t const raw_pool =
    profile.free_vram_bytes >= std::size_t{31} * kOneGiB
      ? (profile.free_vram_bytes / std::size_t{100}) * std::size_t{88}
      : (profile.free_vram_bytes / std::size_t{10}) * std::size_t{8};
  profile.recommended_pool_bytes =
    raw_pool >= std::size_t{2} * kOneMiB ? align_down(raw_pool, std::size_t{2} * kOneMiB)
                                         : raw_pool;

  profile.device_spill_high_watermark_bytes =
    (profile.recommended_pool_bytes / std::size_t{10}) * std::size_t{9};
  profile.device_spill_low_watermark_bytes =
    profile.device_spill_high_watermark_bytes / std::size_t{2};

  std::size_t const host_cap = profile.host_ram_bytes / std::size_t{2};
  std::size_t const pool_2x  = sat_mul(profile.recommended_pool_bytes, std::size_t{2});
  profile.host_spill_high_watermark_bytes =
    pool_2x > 0 ? std::min<std::size_t>(host_cap, pool_2x) : host_cap;
  profile.host_spill_low_watermark_bytes =
    (profile.host_spill_high_watermark_bytes * std::size_t{2}) / std::size_t{3};

  int32_t const sm_permits = std::clamp(profile.sm_count / 10, 2, 8);
  int32_t const pool_gib =
    static_cast<int32_t>(profile.recommended_pool_bytes / kOneGiB);
  int32_t const vram_permits =
    profile.recommended_pool_bytes >= kSaturatedPoolMin ? 8 : std::clamp(pool_gib / 4 + 1, 2, 8);
  int32_t const copy_permits =
    profile.async_engine_count <= 1 ? 2 : std::clamp(profile.async_engine_count * 4, 2, 8);
  profile.max_concurrent_permits =
    static_cast<uint32_t>(std::min({sm_permits, vram_permits, copy_permits}));

  profile.prefer_single_process = true;
  profile.recommended_streams   = profile.max_concurrent_permits;
  profile.max_admission_permits =
    profile.recommended_streams >= 8U ? 12U : profile.max_concurrent_permits * 2U;
  profile.async_pool_initial_bytes =
    std::min<std::size_t>(std::size_t{256} * kOneMiB, profile.recommended_pool_bytes);
  profile.async_pool_release_threshold_bytes = profile.recommended_pool_bytes;
  profile.recommended_decode_batch_bytes     = profile.recommended_batch_bytes(1U);
  profile.recommended_host_rx_pool_bytes =
    profile.recommended_streams >= 5U ? std::size_t{5'120} * kOneMiB
                                      : std::size_t{1'536} * kOneMiB;
}

DeviceProfile calibrate_device(int32_t device_id,
                               std::size_t probe_bytes,
                               cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  auto const start_wall = std::chrono::steady_clock::now();

  int32_t device_count = 0;
  JNI_CUDA_TRY(cudaGetDeviceCount(&device_count));
  JNI_EXPECTS(device_id >= 0 && device_id < device_count,
              "Invalid CUDA device ordinal for calibration",
              std::invalid_argument);

  ScopedDeviceSwitch dev_guard{device_id};
  ScopedStreamOwner probe_stream{stream, dev_guard.switched()};

  DeviceProfile profile{};
  profile.device_id = device_id;
  JNI_CUDA_TRY(cudaMemGetInfo(&profile.free_vram_bytes, &profile.total_vram_bytes));
  JNI_CUDA_TRY(
    cudaDeviceGetAttribute(&profile.sm_count, cudaDevAttrMultiProcessorCount, device_id));
  JNI_CUDA_TRY(
    cudaDeviceGetAttribute(&profile.async_engine_count, cudaDevAttrAsyncEngineCount, device_id));
  int32_t mem_pools_supported = 0;
  JNI_CUDA_TRY(
    cudaDeviceGetAttribute(&mem_pools_supported, cudaDevAttrMemoryPoolsSupported, device_id));
  profile.supports_cuda_async_pool = (mem_pools_supported != 0);
  profile.host_ram_bytes           = query_host_ram_bytes();

  std::size_t const max_safe_probe =
    std::max<std::size_t>(kMinProbeBytes, profile.free_vram_bytes / std::size_t{16});
  std::size_t const actual_probe = std::clamp<std::size_t>(
    probe_bytes, kMinProbeBytes, std::min<std::size_t>(kMaxProbeBytes, max_safe_probe));

  PinnedProbeBuffer host_buf{actual_probe};
  StreamDrainGuard drain_guard{probe_stream.get()};
  auto const mr = cudf::get_current_device_resource_ref();
  rmm::device_buffer dev_src{actual_probe, cuda::stream_ref{probe_stream.get()}, mr};
  rmm::device_buffer dev_dst{actual_probe, cuda::stream_ref{probe_stream.get()}, mr};
  ScopedCudaEvent start_evt{};
  ScopedCudaEvent stop_evt{};

  profile.pcie_h2d_gbps = measure_copy_gbps(dev_src.data(),
                                            host_buf.data(),
                                            actual_probe,
                                            cudaMemcpyHostToDevice,
                                            2U,
                                            probe_stream.get(),
                                            start_evt.get(),
                                            stop_evt.get());
  profile.hbm_bandwidth_gbps = measure_copy_gbps(dev_dst.data(),
                                                 dev_src.data(),
                                                 actual_probe,
                                                 cudaMemcpyDeviceToDevice,
                                                 4U,
                                                 probe_stream.get(),
                                                 start_evt.get(),
                                                 stop_evt.get());
  profile.pcie_d2h_gbps = measure_copy_gbps(host_buf.data(),
                                            dev_dst.data(),
                                            actual_probe,
                                            cudaMemcpyDeviceToHost,
                                            2U,
                                            probe_stream.get(),
                                            start_evt.get(),
                                            stop_evt.get());
  JNI_CUDA_TRY(cudaStreamSynchronize(probe_stream.get()));
  drain_guard.disarm();

  populate_derived_budgets(profile);

  auto const end_wall = std::chrono::steady_clock::now();
  profile.calibration_time_ms =
    std::chrono::duration<double, std::milli>(end_wall - start_wall).count();
  return profile;
}

MemoryEstimate estimate_operator_scratch(OperatorKind kind,
                                         std::size_t input_bytes,
                                         std::size_t build_bytes,
                                         uint32_t fanout_factor) noexcept
{
  uint32_t const fanout = std::max(1U, fanout_factor);
  switch (kind) {
    case OperatorKind::SCAN_FILTER_PROJECT:
      return MemoryEstimate{
        .min_scratch_bytes      = input_bytes / 2ULL,
        .optimal_scratch_bytes  = sat_add(input_bytes, input_bytes / 4ULL),
        .estimated_output_bytes = sat_mul(input_bytes, fanout),
        .supports_chunking      = true,
      };
    case OperatorKind::HASH_JOIN: {
      std::size_t const build_min = sat_mul(build_bytes, 2ULL);
      std::size_t const build_opt = sat_mul(build_bytes, 3ULL);
      std::size_t const expanded  = sat_mul(input_bytes, fanout);
      return MemoryEstimate{
        .min_scratch_bytes      = sat_add(build_min, input_bytes / 2ULL),
        .optimal_scratch_bytes  = sat_add(build_opt, expanded),
        .estimated_output_bytes = expanded,
        .supports_chunking      = true,
      };
    }
    case OperatorKind::HASH_AGGREGATE:
      return MemoryEstimate{
        .min_scratch_bytes     = input_bytes,
        .optimal_scratch_bytes = sat_mul(input_bytes, std::size_t{2}),
        .estimated_output_bytes =
          std::max<std::size_t>(input_bytes / std::size_t{4},
                                std::min<std::size_t>(input_bytes, std::size_t{64} * kOneMiB)),
        .supports_chunking = true,
      };
    case OperatorKind::SORT_ORDER:
      return MemoryEstimate{
        .min_scratch_bytes      = sat_mul(input_bytes, 2ULL),
        .optimal_scratch_bytes  = sat_mul(input_bytes, 3ULL),
        .estimated_output_bytes = input_bytes,
        .supports_chunking      = false,
      };
    case OperatorKind::WINDOW_RANK:
      return MemoryEstimate{
        .min_scratch_bytes      = sat_mul(input_bytes, 2ULL),
        .optimal_scratch_bytes  = sat_add(sat_mul(input_bytes, 3ULL), input_bytes / 2ULL),
        .estimated_output_bytes = sat_add(input_bytes, input_bytes / 8ULL),
        .supports_chunking      = false,
      };
    case OperatorKind::ROLLUP_EXPAND: {
      std::size_t const expanded = sat_mul(input_bytes, fanout);
      return MemoryEstimate{
        .min_scratch_bytes      = expanded,
        .optimal_scratch_bytes  = sat_mul(expanded, 2ULL),
        .estimated_output_bytes = expanded,
        .supports_chunking      = true,
      };
    }
    case OperatorKind::REPARTITION_SHUFFLE:
      return MemoryEstimate{
        .min_scratch_bytes      = sat_add(input_bytes, input_bytes / 4ULL),
        .optimal_scratch_bytes  = sat_mul(input_bytes, 2ULL),
        .estimated_output_bytes = input_bytes,
        .supports_chunking      = true,
      };
    default:
      return MemoryEstimate{
        .min_scratch_bytes      = input_bytes,
        .optimal_scratch_bytes  = input_bytes,
        .estimated_output_bytes = input_bytes,
        .supports_chunking      = true,
      };
  }
}

WeightedPermitController::WeightedPermitController(DeviceProfile const& profile)
  : WeightedPermitController(profile.recommended_pool_bytes,
                             profile.max_concurrent_permits,
                             profile.device_spill_high_watermark_bytes)
{
}

WeightedPermitController::WeightedPermitController(std::size_t budget_bytes,
                                                   uint32_t max_permits,
                                                   std::size_t high_watermark_bytes)
  : budget_bytes_{budget_bytes},
    max_permits_{std::max(1U, max_permits)},
    high_watermark_bytes_{high_watermark_bytes > 0 ? std::min(high_watermark_bytes, budget_bytes)
                                                   : (budget_bytes / 10ULL) * 9ULL},
    low_watermark_bytes_{high_watermark_bytes_ / 2ULL}
{
}

uint32_t WeightedPermitController::compute_permit_weight(std::size_t scratch_bytes) const noexcept
{
  if (budget_bytes_ == 0 || scratch_bytes == 0) { return 1U; }
  std::size_t const unit_bytes = std::max<std::size_t>(1, budget_bytes_ / max_permits_);
  std::size_t const raw_weight = scratch_bytes / unit_bytes;
  return static_cast<uint32_t>(
    std::clamp<std::size_t>(raw_weight, 1, static_cast<std::size_t>(max_permits_)));
}

uint32_t WeightedPermitController::unlocked_grant_permits(std::size_t granted_bytes) const noexcept
{
  return compute_permit_weight(granted_bytes);
}

std::size_t WeightedPermitController::reserve(MemoryEstimate const& est, cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  (void)stream;
  std::size_t const min_req = est.min_scratch_bytes;
  std::size_t const opt_req = std::max(min_req, est.optimal_scratch_bytes);
  JNI_EXPECTS(min_req <= budget_bytes_,
              "Requested minimum operator scratch exceeds total pool budget",
              std::overflow_error);

  std::unique_lock<std::mutex> lock{mutex_};
  cv_.wait(lock, [this, min_req] {
    uint32_t const min_weight = unlocked_grant_permits(min_req);
    return reserved_bytes_ + min_req <= budget_bytes_ &&
           active_permits_ + min_weight <= max_permits_;
  });

  uint32_t const opt_weight = unlocked_grant_permits(opt_req);
  bool const can_grant_opt  = (reserved_bytes_ + opt_req <= budget_bytes_) &&
                             (active_permits_ + opt_weight <= max_permits_);
  std::size_t const granted = can_grant_opt ? opt_req : min_req;
  uint32_t const weight     = can_grant_opt ? opt_weight : unlocked_grant_permits(min_req);

  reserved_bytes_ += granted;
  active_permits_ += weight;
  peak_reserved_bytes_ = std::max(peak_reserved_bytes_, reserved_bytes_);
  if (reserved_bytes_ >= high_watermark_bytes_) { spill_active_ = true; }
  return granted;
}

std::size_t WeightedPermitController::try_reserve(MemoryEstimate const& est,
                                                  std::chrono::milliseconds timeout)
{
  SRJ_FUNC_RANGE();
  std::size_t const min_req = est.min_scratch_bytes;
  std::size_t const opt_req = std::max(min_req, est.optimal_scratch_bytes);
  JNI_EXPECTS(min_req <= budget_bytes_,
              "Requested minimum operator scratch exceeds total pool budget",
              std::overflow_error);

  std::unique_lock<std::mutex> lock{mutex_};
  bool const ready = cv_.wait_for(lock, timeout, [this, min_req] {
    uint32_t const min_weight = unlocked_grant_permits(min_req);
    return reserved_bytes_ + min_req <= budget_bytes_ &&
           active_permits_ + min_weight <= max_permits_;
  });
  if (!ready) { return 0; }

  uint32_t const opt_weight = unlocked_grant_permits(opt_req);
  bool const can_grant_opt  = (reserved_bytes_ + opt_req <= budget_bytes_) &&
                             (active_permits_ + opt_weight <= max_permits_);
  std::size_t const granted = can_grant_opt ? opt_req : min_req;
  uint32_t const weight     = can_grant_opt ? opt_weight : unlocked_grant_permits(min_req);

  reserved_bytes_ += granted;
  active_permits_ += weight;
  peak_reserved_bytes_ = std::max(peak_reserved_bytes_, reserved_bytes_);
  if (reserved_bytes_ >= high_watermark_bytes_) { spill_active_ = true; }
  return granted;
}

void WeightedPermitController::release(std::size_t bytes, cuda::stream_ref stream) noexcept
{
  (void)stream;
  {
    std::scoped_lock<std::mutex> lock{mutex_};
    uint32_t const weight = unlocked_grant_permits(bytes);
    reserved_bytes_       = bytes <= reserved_bytes_ ? (reserved_bytes_ - bytes) : 0ULL;
    active_permits_       = weight <= active_permits_ ? (active_permits_ - weight) : 0U;
    if (reserved_bytes_ == 0ULL) { active_permits_ = 0U; }
    if (spill_active_ && reserved_bytes_ <= low_watermark_bytes_) { spill_active_ = false; }
  }
  cv_.notify_all();
}

std::size_t WeightedPermitController::reserved_bytes() const noexcept
{
  std::scoped_lock<std::mutex> lock{mutex_};
  return reserved_bytes_;
}

std::size_t WeightedPermitController::peak_reserved_bytes() const noexcept
{
  std::scoped_lock<std::mutex> lock{mutex_};
  return peak_reserved_bytes_;
}

uint32_t WeightedPermitController::active_permits() const noexcept
{
  std::scoped_lock<std::mutex> lock{mutex_};
  return active_permits_;
}

bool WeightedPermitController::spill_active() const noexcept
{
  std::scoped_lock<std::mutex> lock{mutex_};
  return spill_active_;
}

struct CalibratedCudaAsyncPool::Impl {
  explicit Impl(std::size_t initial_bytes, std::size_t release_threshold_bytes)
    : resource{initial_bytes, release_threshold_bytes}
  {
  }
  rmm::mr::cuda_async_memory_resource resource;
};

CalibratedCudaAsyncPool::CalibratedCudaAsyncPool(DeviceProfile const& profile)
  : CalibratedCudaAsyncPool(
      profile.async_pool_initial_bytes > 0 ? profile.async_pool_initial_bytes
                                           : std::size_t{256} * kOneMiB,
      profile.async_pool_release_threshold_bytes > 0 ? profile.async_pool_release_threshold_bytes
                                                     : profile.recommended_pool_bytes,
      profile.device_id)
{
}

CalibratedCudaAsyncPool::CalibratedCudaAsyncPool(std::size_t initial_pool_bytes,
                                                 std::size_t release_threshold_bytes,
                                                 int32_t device_id)
{
  SRJ_FUNC_RANGE();
  ScopedDeviceSwitch dev_guard{device_id};
  std::size_t const safe_initial = std::max<std::size_t>(kOneMiB, initial_pool_bytes);
  std::size_t const safe_release = std::max<std::size_t>(safe_initial, release_threshold_bytes);
  impl_                          = std::make_unique<Impl>(safe_initial, safe_release);
}

CalibratedCudaAsyncPool::~CalibratedCudaAsyncPool() = default;

cudaMemPool_t CalibratedCudaAsyncPool::pool_handle() const noexcept
{
  return impl_ ? impl_->resource.pool_handle() : nullptr;
}

cuda::mr::device_resource_ref CalibratedCudaAsyncPool::resource_ref() noexcept
{
  return cuda::mr::device_resource_ref{impl_->resource};
}

uint64_t CalibratedCudaAsyncPool::used_mem_high_bytes() const
{
  uint64_t peak = 0;
  if (impl_ != nullptr && impl_->resource.pool_handle() != nullptr) {
    JNI_CUDA_TRY(
      cudaMemPoolGetAttribute(impl_->resource.pool_handle(), cudaMemPoolAttrUsedMemHigh, &peak));
  }
  return peak;
}

void CalibratedCudaAsyncPool::reset_used_mem_high()
{
  uint64_t zero = 0;
  if (impl_ != nullptr && impl_->resource.pool_handle() != nullptr) {
    JNI_CUDA_TRY(
      cudaMemPoolSetAttribute(impl_->resource.pool_handle(), cudaMemPoolAttrUsedMemHigh, &zero));
  }
}

}  // namespace cudf_spark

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

#include <cudf_spark/spill/cucascade_pool.hpp>

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/copying.hpp>
#include <cudf/utilities/memory_resource.hpp>

#ifdef CUDF_SPARK_HAS_CUCASCADE
#include <cucascade/cudf/builtin_converters.hpp>
#include <cucascade/cudf/disk_io_context.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/numa_region_pinned_host_allocator.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#endif

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace cudf_spark {

namespace {

constexpr std::size_t kMiB             = 1'048'576ULL;
constexpr std::size_t kMinTierCapacity = 16ULL * kMiB;
constexpr std::size_t kDiskAlignBytes  = 4'096ULL;

bool probe_odirect_support(std::filesystem::path const& directory) noexcept
{
  std::string tmpl = (directory / ".cudf_spark_odirect_XXXXXX").string();
  int const base_fd = ::mkstemp(tmpl.data());
  if (base_fd < 0) { return false; }
  ::close(base_fd);

  int const direct_fd = ::open(tmpl.c_str(), O_RDWR | O_DIRECT | O_CLOEXEC);
  if (direct_fd < 0) {
    ::unlink(tmpl.c_str());
    return false;
  }

  void* aligned_buf = nullptr;
  bool supported    = false;
  if (::posix_memalign(&aligned_buf, kDiskAlignBytes, kDiskAlignBytes) == 0 &&
      aligned_buf != nullptr) {
    std::memset(aligned_buf, 0, kDiskAlignBytes);
    ssize_t const written = ::pwrite(direct_fd, aligned_buf, kDiskAlignBytes, 0);
    supported             = (written == static_cast<ssize_t>(kDiskAlignBytes));
    std::free(aligned_buf);
  }
  ::close(direct_fd);
  ::unlink(tmpl.c_str());
  return supported;
}

std::size_t count_column_nodes(cudf::column_view col) noexcept
{
  std::size_t total = 1;
  for (cudf::size_type i = 0; i < col.num_children(); ++i) {
    total += count_column_nodes(col.child(i));
  }
  return total;
}

std::size_t count_table_nodes(cudf::table_view view) noexcept
{
  std::size_t total = 0;
  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    total += count_column_nodes(view.column(i));
  }
  return total;
}

bool column_has_nonzero_offset(cudf::column_view col) noexcept
{
  if (col.offset() != 0) { return true; }
  for (cudf::size_type i = 0; i < col.num_children(); ++i) {
    if (column_has_nonzero_offset(col.child(i))) { return true; }
  }
  return false;
}

bool table_has_nonzero_offset(cudf::table_view view) noexcept
{
  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    if (column_has_nonzero_offset(view.column(i))) { return true; }
  }
  return false;
}

struct AtomicMoveCounter {
  std::atomic<uint64_t> count{0};
  std::atomic<uint64_t> bytes{0};
  std::atomic<uint64_t> elapsed_us{0};

  void reset() noexcept
  {
    count.store(0, std::memory_order_relaxed);
    bytes.store(0, std::memory_order_relaxed);
    elapsed_us.store(0, std::memory_order_relaxed);
  }

  [[nodiscard]] SpillMoveTelemetry load() const noexcept
  {
    return SpillMoveTelemetry{
      count.load(std::memory_order_relaxed),
      bytes.load(std::memory_order_relaxed),
      elapsed_us.load(std::memory_order_relaxed),
    };
  }
};

}  // namespace

#ifdef CUDF_SPARK_HAS_CUCASCADE

namespace {
namespace cc  = cucascade;
namespace mem = cucascade::memory;
using DiskRep = cc::disk_data_representation;
using GpuRep  = cc::gpu_table_representation;
using HostRep = cc::host_data_representation;
using mem::Tier;

SpillTier from_cc_tier(Tier tier) noexcept
{
  switch (tier) {
    case Tier::GPU: return SpillTier::GPU;
    case Tier::HOST: return SpillTier::HOST;
    case Tier::DISK: return SpillTier::DISK;
    default: return SpillTier::GPU;
  }
}
}  // namespace

struct CuCascadeSpillPool::ReservationTicket {
  std::unique_ptr<mem::reservation> device_reservation{};
};

struct CuCascadeSpillPool::Impl {
  std::size_t gpu_share{0};
  std::size_t host_share{0};
  std::size_t gpu_high{0};
  std::size_t host_high{0};
  int32_t numa_node{-1};
  bool odirect_supported{false};
  bool buffered_fallback_active{false};

  std::shared_ptr<cc::io::ioctx> disk_io_ctx{};
  mem::memory_reservation_manager manager;
  cc::representation_converter_registry converters{};
  mem::memory_space* gpu_space{nullptr};
  mem::memory_space* host_space{nullptr};
  mem::memory_space* disk_space{nullptr};
  mem::reservation_aware_resource_adaptor* gpu_tracker{nullptr};

  std::atomic<uint64_t> tasks_executed{0};
  std::atomic<uint64_t> live_batches{0};
  std::atomic<uint64_t> peak_task_gpu_bytes{0};
  std::atomic<uint64_t> errors{0};
  AtomicMoveCounter gpu_to_host{};
  AtomicMoveCounter host_to_disk{};
  AtomicMoveCounter disk_to_host{};
  AtomicMoveCounter host_to_gpu{};

  Impl(mem::gpu_memory_space_config const& gpu_cfg,
       mem::host_memory_space_config const& host_cfg,
       mem::disk_memory_space_config const& disk_cfg,
       int32_t concurrent_slots,
       std::size_t requested_gpu_high,
       std::size_t requested_host_high,
       bool odirect_ok,
       bool buffered_fallback,
       std::shared_ptr<cc::io::ioctx> io_ctx)
    : gpu_share{gpu_cfg.reservation_limit() / static_cast<std::size_t>(concurrent_slots)},
      host_share{(host_cfg.reservation_limit() / static_cast<std::size_t>(concurrent_slots) / kMiB) *
                 kMiB},
      gpu_high{requested_gpu_high > 0
                 ? std::min<std::size_t>(requested_gpu_high, (gpu_share * 4U) / 5U)
                 : gpu_share / 2U},
      host_high{requested_host_high > 0
                  ? std::min<std::size_t>(requested_host_high, (host_share * 4U) / 5U)
                  : (host_share * 3U) / 4U},
      numa_node{host_cfg.numa_id},
      odirect_supported{odirect_ok},
      buffered_fallback_active{buffered_fallback},
      disk_io_ctx{std::move(io_ctx)},
      manager{std::vector<mem::memory_space_config>{gpu_cfg, host_cfg, disk_cfg}},
      gpu_space{manager.get_memory_space(Tier::GPU, gpu_cfg.device_id)},
      host_space{manager.get_memory_space(Tier::HOST, host_cfg.numa_id)},
      disk_space{manager.get_memory_space(Tier::DISK, disk_cfg.disk_id)},
      gpu_tracker{gpu_space->get_memory_resource_of<Tier::GPU>()}
  {
    cc::register_builtin_converters(converters);
  }

  ~Impl()
  {
    manager.shutdown();
    disk_io_ctx.reset();
  }
};

CuCascadeSpillPool::CuCascadeSpillPool(CuCascadePoolConfig const& config)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(config.concurrent_slots >= 1,
              "concurrent_slots must be at least 1",
              std::invalid_argument);
  JNI_EXPECTS(!config.spill_directory.empty(),
              "spill_directory must be non-empty",
              std::invalid_argument);
  auto const slots = static_cast<std::size_t>(config.concurrent_slots);
  JNI_EXPECTS(config.gpu_capacity_bytes / slots >= kMinTierCapacity &&
                config.host_capacity_bytes / slots >= kMinTierCapacity,
              "CuCascadeSpillPool requires >= 16 MiB GPU and >= 16 MiB pinned host per slot",
              std::invalid_argument);

  std::filesystem::path const spill_path{config.spill_directory};
  std::filesystem::create_directories(spill_path);

  bool const odirect_ok        = probe_odirect_support(spill_path);
  bool const buffered_fallback = !config.prefer_odirect || !odirect_ok;
  int const resolved_numa      = mem::gpu_numa_node(config.device_id);

  cc::disk_io_context_options io_opts{};
  io_opts.backend =
    config.allow_gds ? cc::disk_io_backend::automatic : cc::disk_io_backend::uring;
  io_opts.staging_numa_node   = resolved_numa;
  io_opts.io.uring_n_reactors = 2;
  if (buffered_fallback) {
    io_opts.io.cache.mode = cc::io::cache::cache_mode::os;
    io_opts.io.apply_cache_mode();
  } else {
    io_opts.io.cache.mode = cc::io::cache::cache_mode::none;
    io_opts.io.apply_cache_mode();
  }
  auto io_ctx = cc::make_disk_io_context(io_opts);

  mem::gpu_memory_space_config gpu_cfg{};
  gpu_cfg.device_id                  = config.device_id;
  gpu_cfg.memory_capacity            = config.gpu_capacity_bytes;
  gpu_cfg.reservation_limit_fraction = 1.0;
  gpu_cfg.per_stream_reservation     = false;
  gpu_cfg.mr_factory_fn              = [](int, std::size_t) {
    return cuda::mr::any_resource<cuda::mr::device_accessible>{
      cudf::get_current_device_resource_ref()};
  };

  mem::host_memory_space_config host_cfg{};
  host_cfg.numa_id                    = resolved_numa;
  host_cfg.memory_capacity            = config.host_capacity_bytes;
  host_cfg.reservation_limit_fraction = 1.0;
  host_cfg.block_size                 = kMiB;
  std::size_t const max_blocks        = std::max<std::size_t>(8ULL, config.host_capacity_bytes / kMiB);
  host_cfg.pool_size                  = std::min<std::size_t>(32ULL, max_blocks);
  host_cfg.initial_number_pools       = 1;
  host_cfg.make_portable              = true;
  host_cfg.share_host_pool            = false;

  mem::disk_memory_space_config disk_cfg{};
  disk_cfg.disk_id     = 0;
  disk_cfg.mount_paths = spill_path.string();
  std::size_t const avail_disk =
    (std::filesystem::space(spill_path).available / 10ULL) * 9ULL;
  disk_cfg.memory_capacity =
    config.disk_capacity_bytes > 0 ? config.disk_capacity_bytes : avail_disk;
  disk_cfg.allow_gds  = config.allow_gds;
  disk_cfg.io_context = io_ctx;

  impl_ = std::make_unique<Impl>(gpu_cfg,
                                 host_cfg,
                                 disk_cfg,
                                 config.concurrent_slots,
                                 config.gpu_high_watermark_bytes,
                                 config.host_high_watermark_bytes,
                                 odirect_ok,
                                 buffered_fallback,
                                 std::move(io_ctx));
}

CuCascadeSpillPool::~CuCascadeSpillPool() = default;

bool CuCascadeSpillPool::is_cucascade_enabled() noexcept { return true; }

std::size_t CuCascadeSpillPool::gpu_share_bytes() const noexcept { return impl_->gpu_share; }
std::size_t CuCascadeSpillPool::host_share_bytes() const noexcept { return impl_->host_share; }
std::size_t CuCascadeSpillPool::gpu_high_bytes() const noexcept { return impl_->gpu_high; }
std::size_t CuCascadeSpillPool::host_high_bytes() const noexcept { return impl_->host_high; }

std::size_t CuCascadeSpillPool::compute_admission_charge(MemoryEstimate const& estimate) const
{
  SRJ_FUNC_RANGE();
  if (estimate.min_scratch_bytes > impl_->gpu_share) {
    throw std::length_error("Minimum operator tile exceeds CuCascadeSpillPool GPU share");
  }
  return std::min(impl_->gpu_share,
                  std::max(estimate.min_scratch_bytes, estimate.optimal_scratch_bytes));
}

std::shared_ptr<CuCascadeSpillPool::ReservationTicket> CuCascadeSpillPool::acquire_ticket(
  std::size_t bytes)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(bytes > 0 && bytes <= impl_->gpu_share,
              "Requested ticket size out of GPU share bounds",
              std::invalid_argument);
  auto ticket                = std::make_shared<ReservationTicket>();
  ticket->device_reservation = impl_->gpu_space->make_reservation_or_null(bytes);
  if (!ticket->device_reservation) {
    throw std::runtime_error("CuCascadeSpillPool GPU reservation admission exhausted");
  }
  return ticket;
}

void CuCascadeSpillPool::reset_stats() noexcept
{
  impl_->tasks_executed.store(0, std::memory_order_relaxed);
  impl_->peak_task_gpu_bytes.store(0, std::memory_order_relaxed);
  impl_->errors.store(0, std::memory_order_relaxed);
  impl_->gpu_to_host.reset();
  impl_->host_to_disk.reset();
  impl_->disk_to_host.reset();
  impl_->host_to_gpu.reset();
}

CuCascadePoolStats CuCascadeSpillPool::snapshot() const
{
  SRJ_FUNC_RANGE();
  CuCascadePoolStats out{};
  out.tasks_executed         = impl_->tasks_executed.load(std::memory_order_relaxed);
  out.live_batches           = impl_->live_batches.load(std::memory_order_relaxed);
  out.active_reservations    = impl_->manager.get_active_reservation_count();
  out.reserved_bytes         = impl_->manager.get_total_reserved_memory();
  out.gpu_charged            = impl_->gpu_tracker->get_total_allocated_bytes();
  out.host_charged =
    impl_->host_space->get_memory_resource_of<Tier::HOST>()->get_total_allocated_bytes();
  out.disk_charged             = impl_->disk_space->get_total_reserved_memory();
  out.peak_task_gpu_bytes      = impl_->peak_task_gpu_bytes.load(std::memory_order_relaxed);
  out.errors                   = impl_->errors.load(std::memory_order_relaxed);
  out.numa_node                = impl_->numa_node;
  out.gpu_share_bytes          = impl_->gpu_share;
  out.host_share_bytes         = impl_->host_share;
  out.gpu_high_bytes           = impl_->gpu_high;
  out.gpu_low_bytes            = impl_->gpu_high / 2ULL;
  out.host_high_bytes          = impl_->host_high;
  out.host_low_bytes           = (impl_->host_high * 2ULL) / 3ULL;
  out.odirect_supported        = impl_->odirect_supported;
  out.buffered_fallback_active = impl_->buffered_fallback_active;
  out.real_cucascade_linked    = true;
  out.gpu_to_host              = impl_->gpu_to_host.load();
  out.host_to_disk             = impl_->host_to_disk.load();
  out.disk_to_host             = impl_->disk_to_host.load();
  out.host_to_gpu              = impl_->host_to_gpu.load();
  return out;
}

std::string CuCascadeSpillPool::stats_json() const
{
  SRJ_FUNC_RANGE();
  auto const telemetry = snapshot();
  std::ostringstream out;
  out << "{\"tasks\":" << telemetry.tasks_executed << ",\"live_batches\":" << telemetry.live_batches
      << ",\"active_reservations\":" << telemetry.active_reservations
      << ",\"reserved_bytes\":" << telemetry.reserved_bytes
      << ",\"gpu_charged\":" << telemetry.gpu_charged
      << ",\"host_charged\":" << telemetry.host_charged
      << ",\"disk_charged\":" << telemetry.disk_charged
      << ",\"peak_task_gpu_bytes\":" << telemetry.peak_task_gpu_bytes
      << ",\"errors\":" << telemetry.errors << ",\"numa_node\":" << telemetry.numa_node
      << ",\"gpu_share\":" << telemetry.gpu_share_bytes
      << ",\"host_share\":" << telemetry.host_share_bytes
      << ",\"gpu_high\":" << telemetry.gpu_high_bytes << ",\"gpu_low\":" << telemetry.gpu_low_bytes
      << ",\"host_high\":" << telemetry.host_high_bytes
      << ",\"host_low\":" << telemetry.host_low_bytes
      << ",\"odirect_supported\":" << (telemetry.odirect_supported ? "true" : "false")
      << ",\"buffered_fallback_active\":" << (telemetry.buffered_fallback_active ? "true" : "false")
      << ",\"real_cucascade_linked\":true";
  auto const append_move = [&out](char const* label, SpillMoveTelemetry const& mv) {
    out << ",\"" << label << "\":" << mv.count << ",\"" << label << "_bytes\":" << mv.bytes
        << ",\"" << label << "_us\":" << mv.elapsed_us;
  };
  append_move("gpu_host", telemetry.gpu_to_host);
  append_move("host_disk", telemetry.host_to_disk);
  append_move("disk_host", telemetry.disk_to_host);
  append_move("host_gpu", telemetry.host_to_gpu);
  out << "}";
  return out.str();
}

struct SpillTaskScope::Impl {
  struct ManagedBlock {
    std::size_t logical_bytes{0};
    std::size_t reservation_charge{0};
    cudf::size_type row_count{0};
    std::unique_ptr<mem::reservation> disk_reservation{};
    std::shared_ptr<cc::data_batch> batch{};
    Tier tier{Tier::GPU};
  };

  CuCascadeSpillPool::Impl& pool;
  ExecContext& ctx;
  cuda::mr::device_resource_ref original_mr;
  std::unique_ptr<mem::reservation> host_reservation{};
  std::map<SpillBatchId, ManagedBlock> blocks{};
  SpillBatchId next_id{0};
  std::size_t pinned_used_bytes{0};
  std::size_t gpu_batch_bytes{0};
  int uncaught_on_entry{std::uncaught_exceptions()};

  std::unique_ptr<mem::reservation> reserve_exact(mem::memory_space* space, std::size_t bytes)
  {
    auto res = pool.manager.request_reservation(
      mem::specific_memory_space(space->get_tier(), space->get_device_id()), bytes);
    if (!res || res->size() != bytes) {
      throw std::runtime_error("Short reservation returned by CuCascadeSpillPool");
    }
    return res;
  }

  Impl(CuCascadeSpillPool::Impl& pool_impl,
       ExecContext& context_ref,
       std::shared_ptr<CuCascadeSpillPool::ReservationTicket> ticket)
    : pool{pool_impl}, ctx{context_ref}, original_mr{context_ref.mr}
  {
    auto device_res = (ticket && ticket->device_reservation)
                        ? std::move(ticket->device_reservation)
                        : reserve_exact(pool.gpu_space, pool.gpu_share);
    host_reservation = reserve_exact(pool.host_space, pool.host_share);
    if (!pool.gpu_tracker->attach_reservation_to_tracker(
          ctx.stream, std::move(device_res), std::make_unique<mem::fail_reservation_limit_policy>())) {
      throw std::logic_error("Nested SpillTaskScope on the same worker thread is unsupported");
    }
    ctx.mr = pool.gpu_space->get_default_allocator();
    pool.tasks_executed.fetch_add(1, std::memory_order_relaxed);
  }

  ~Impl() noexcept
  {
    if (std::uncaught_exceptions() > uncaught_on_entry) {
      pool.errors.fetch_add(1, std::memory_order_relaxed);
    }
    try {
      ctx.stream.sync();
    } catch (...) {
    }
    uint64_t const task_peak = pool.gpu_tracker->get_peak_allocated_bytes(ctx.stream);
    uint64_t prev_peak       = pool.peak_task_gpu_bytes.load(std::memory_order_relaxed);
    while (prev_peak < task_peak &&
           !pool.peak_task_gpu_bytes.compare_exchange_weak(
             prev_peak, task_peak, std::memory_order_relaxed)) {}

    std::size_t const remaining = blocks.size();
    blocks.clear();
    pool.live_batches.fetch_sub(remaining, std::memory_order_relaxed);
    ctx.mr = original_mr;
    pool.gpu_tracker->reset_stream_reservation(ctx.stream);
    host_reservation.reset();
  }

  [[nodiscard]] std::size_t current_gpu_used() const noexcept
  {
    auto const tracked = pool.gpu_tracker->get_allocated_bytes(ctx.stream);
    return std::max<std::size_t>(tracked, gpu_batch_bytes);
  }

  template <typename TargetRep>
  void convert_block(ManagedBlock& block,
                     mem::reservation& target_res,
                     Tier target_tier,
                     AtomicMoveCounter& counter)
  {
    auto const start = std::chrono::steady_clock::now();
    {
      auto lock = block.batch->to_mutable();
      lock.convert_to<TargetRep>(pool.converters, target_res, ctx.stream);
    }
    block.tier         = target_tier;
    auto const elapsed = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start)
        .count());
    counter.elapsed_us.fetch_add(elapsed, std::memory_order_relaxed);
    counter.count.fetch_add(1, std::memory_order_relaxed);
    counter.bytes.fetch_add(block.logical_bytes, std::memory_order_relaxed);
  }

  void ensure_host_room(std::size_t needed_host_bytes)
  {
    if (needed_host_bytes > pool.host_share) {
      throw std::length_error("Spill block charge exceeds pinned host share; slice chunk first");
    }
    if (pinned_used_bytes + needed_host_bytes <= pool.host_high) { return; }

    std::size_t const host_low_target = (pool.host_high * 2ULL) / 3ULL;
    for (auto& [id, block] : blocks) {
      (void)id;
      if (pinned_used_bytes + needed_host_bytes <= host_low_target) { break; }
      if (block.tier != Tier::HOST) { continue; }
      block.disk_reservation = pool.disk_space->make_reservation_or_null(block.reservation_charge);
      if (!block.disk_reservation) {
        throw std::runtime_error("Local spill disk reservation quota exhausted");
      }
      convert_block<DiskRep>(block, *block.disk_reservation, Tier::DISK, pool.host_to_disk);
      pinned_used_bytes -= block.reservation_charge;
    }
  }

  void trim_to_fit(std::size_t needed_gpu_bytes)
  {
    if (current_gpu_used() + needed_gpu_bytes <= pool.gpu_high) { return; }

    std::size_t const gpu_low_target = pool.gpu_high / 2ULL;
    for (auto& [id, block] : blocks) {
      (void)id;
      if (current_gpu_used() + needed_gpu_bytes <= gpu_low_target) { break; }
      if (block.tier != Tier::GPU || block.logical_bytes == 0) { continue; }
      ensure_host_room(block.reservation_charge);
      convert_block<HostRep>(block, *host_reservation, Tier::HOST, pool.gpu_to_host);
      gpu_batch_bytes -= block.logical_bytes;
      pinned_used_bytes += block.reservation_charge;
      ensure_host_room(0);
    }
  }

  void promote_to_gpu(ManagedBlock& block)
  {
    if (block.tier == Tier::GPU) { return; }
    trim_to_fit(block.logical_bytes);
    if (block.tier == Tier::DISK) {
      ensure_host_room(block.reservation_charge);
      convert_block<HostRep>(block, *host_reservation, Tier::HOST, pool.disk_to_host);
      block.disk_reservation.reset();
      pinned_used_bytes += block.reservation_charge;
    }
    auto const start = std::chrono::steady_clock::now();
    {
      auto lock = block.batch->to_mutable();
      lock.convert_to<GpuRep>(pool.converters, pool.gpu_space, ctx.stream);
    }
    block.tier         = Tier::GPU;
    auto const elapsed = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start)
        .count());
    pool.host_to_gpu.elapsed_us.fetch_add(elapsed, std::memory_order_relaxed);
    pool.host_to_gpu.count.fetch_add(1, std::memory_order_relaxed);
    pool.host_to_gpu.bytes.fetch_add(block.logical_bytes, std::memory_order_relaxed);
    pinned_used_bytes -= block.reservation_charge;
    gpu_batch_bytes += block.logical_bytes;
  }
};

SpillTaskScope::SpillTaskScope(CuCascadeSpillPool& pool,
                               ExecContext& ctx,
                               std::shared_ptr<CuCascadeSpillPool::ReservationTicket> ticket)
  : impl_{std::make_unique<Impl>(*pool.impl_, ctx, std::move(ticket))}
{
}

SpillTaskScope::~SpillTaskScope() = default;

std::size_t SpillTaskScope::gpu_budget() const noexcept { return impl_->pool.gpu_share; }
std::size_t SpillTaskScope::host_budget() const noexcept { return impl_->pool.host_share; }
ExecContext& SpillTaskScope::context() noexcept { return impl_->ctx; }

std::size_t SpillTaskScope::target_chunk_bytes() const noexcept
{
  std::size_t const by_gpu  = std::max<std::size_t>(4ULL * kMiB, impl_->pool.gpu_high / 2ULL);
  std::size_t const by_host = std::max<std::size_t>(4ULL * kMiB, impl_->pool.host_high / 2ULL);
  return std::min<std::size_t>({256ULL * kMiB, by_gpu, by_host});
}

void SpillTaskScope::trim_to_fit(std::size_t needed_gpu_bytes)
{
  SRJ_FUNC_RANGE();
  impl_->trim_to_fit(needed_gpu_bytes);
}

void SpillTaskScope::spill_all_gpu_batches()
{
  SRJ_FUNC_RANGE();
  for (auto& [id, block] : impl_->blocks) {
    (void)id;
    if (block.tier != Tier::GPU || block.logical_bytes == 0) { continue; }
    impl_->ensure_host_room(block.reservation_charge);
    impl_->convert_block<HostRep>(
      block, *impl_->host_reservation, Tier::HOST, impl_->pool.gpu_to_host);
    impl_->gpu_batch_bytes -= block.logical_bytes;
    impl_->pinned_used_bytes += block.reservation_charge;
    impl_->ensure_host_room(0);
  }
}

SpillBatchId SpillTaskScope::put(std::unique_ptr<cudf::table> table)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(table != nullptr, "Cannot insert null table into SpillTaskScope", std::invalid_argument);
  if (table_has_nonzero_offset(table->view())) {
    table = std::make_unique<cudf::table>(table->view(), impl_->ctx.stream, impl_->ctx.mr);
  }
  SpillBatchId const id         = ++impl_->next_id;
  std::size_t const bytes       = table->alloc_size();
  cudf::size_type const rows    = table->num_rows();
  std::size_t const node_count  = count_table_nodes(table->view());
  std::size_t const disk_pad    = node_count * 3ULL * kDiskAlignBytes + 65'536ULL;
  std::size_t const charge      = bytes == 0 ? kMiB : ((bytes + disk_pad + kMiB - 1ULL) / kMiB) * kMiB;

  if (charge > impl_->pool.host_share && rows > 1) {
    throw std::length_error(
      "Single batch exceeds host spill share; use put_chunked() to split into bounded tiles");
  }

  auto rep = GpuRep::make_written_on(std::move(table), *impl_->pool.gpu_space, impl_->ctx.stream);
  impl_->blocks.emplace(
    id,
    Impl::ManagedBlock{bytes, charge, rows, {}, cc::data_batch::make(id, std::move(rep)), Tier::GPU});
  impl_->gpu_batch_bytes += bytes;
  impl_->pool.live_batches.fetch_add(1, std::memory_order_relaxed);
  impl_->trim_to_fit(0);
  return id;
}

std::vector<SpillBatchId> SpillTaskScope::put_chunked(std::unique_ptr<cudf::table> table,
                                                      std::size_t max_chunk_bytes)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(table != nullptr, "Cannot insert null table into put_chunked", std::invalid_argument);
  std::size_t const limit = max_chunk_bytes > 0 ? max_chunk_bytes : target_chunk_bytes();
  std::vector<SpillBatchId> out{};
  if (table->alloc_size() <= limit || table->num_rows() < 2) {
    out.push_back(put(std::move(table)));
    return out;
  }

  cudf::size_type const total_rows = table->num_rows();
  auto const step                  = static_cast<cudf::size_type>(std::max<std::size_t>(
    1ULL, (static_cast<std::size_t>(total_rows) * limit) / table->alloc_size()));
  for (cudf::size_type begin = 0; begin < total_rows;) {
    cudf::size_type const end = begin + std::min(total_rows - begin, step);
    auto sliced               = cudf::slice(table->view(), {begin, end}, impl_->ctx.stream);
    impl_->trim_to_fit(limit * 2ULL);
    auto owned = std::make_unique<cudf::table>(sliced.front(), impl_->ctx.stream, impl_->ctx.mr);
    out.push_back(put(std::move(owned)));
    begin = end;
  }
  return out;
}

std::unique_ptr<cudf::table> SpillTaskScope::take(SpillBatchId id)
{
  SRJ_FUNC_RANGE();
  auto it = impl_->blocks.find(id);
  JNI_EXPECTS(it != impl_->blocks.end(), "Unknown or already consumed SpillBatchId", std::out_of_range);
  auto& block = it->second;
  impl_->promote_to_gpu(block);
  std::unique_ptr<cudf::table> out;
  {
    auto lock = block.batch->to_mutable();
    out       = lock.get_data()->cast<GpuRep>().release_table(impl_->ctx.stream);
  }
  impl_->gpu_batch_bytes -= block.logical_bytes;
  impl_->blocks.erase(it);
  impl_->pool.live_batches.fetch_sub(1, std::memory_order_relaxed);
  return out;
}

std::unique_ptr<cudf::table> SpillTaskScope::clone_to_gpu(SpillBatchId id)
{
  SRJ_FUNC_RANGE();
  auto owned  = take(id);
  auto cloned = std::make_unique<cudf::table>(owned->view(), impl_->ctx.stream, impl_->ctx.mr);
  auto re_id  = put(std::move(owned));
  if (re_id != id) {
    auto node  = impl_->blocks.extract(re_id);
    node.key() = id;
    impl_->blocks.insert(std::move(node));
  }
  return cloned;
}

void SpillTaskScope::discard(SpillBatchId id)
{
  SRJ_FUNC_RANGE();
  auto it = impl_->blocks.find(id);
  if (it == impl_->blocks.end()) { return; }
  auto& block = it->second;
  if (block.tier == Tier::GPU) {
    impl_->gpu_batch_bytes -= block.logical_bytes;
  } else if (block.tier == Tier::HOST) {
    impl_->pinned_used_bytes -= block.reservation_charge;
  }
  block.batch.reset();
  block.disk_reservation.reset();
  impl_->blocks.erase(it);
  impl_->pool.live_batches.fetch_sub(1, std::memory_order_relaxed);
}

std::size_t SpillTaskScope::batch_bytes(SpillBatchId id) const
{
  return impl_->blocks.at(id).logical_bytes;
}

cudf::size_type SpillTaskScope::batch_rows(SpillBatchId id) const
{
  return impl_->blocks.at(id).row_count;
}

SpillTier SpillTaskScope::batch_tier(SpillBatchId id) const
{
  return from_cc_tier(impl_->blocks.at(id).tier);
}

std::size_t SpillTaskScope::live_batch_count() const noexcept { return impl_->blocks.size(); }

#else

struct CuCascadeSpillPool::ReservationTicket {};
struct CuCascadeSpillPool::Impl {};
struct SpillTaskScope::Impl {};

CuCascadeSpillPool::CuCascadeSpillPool(CuCascadePoolConfig const&)
{
  JNI_FAIL("CuCascadeSpillPool requires CUDF_SPARK_ENABLE_CUCASCADE=ON", std::runtime_error);
}
CuCascadeSpillPool::~CuCascadeSpillPool() = default;
bool CuCascadeSpillPool::is_cucascade_enabled() noexcept { return false; }
std::size_t CuCascadeSpillPool::gpu_share_bytes() const noexcept { return 0; }
std::size_t CuCascadeSpillPool::host_share_bytes() const noexcept { return 0; }
std::size_t CuCascadeSpillPool::gpu_high_bytes() const noexcept { return 0; }
std::size_t CuCascadeSpillPool::host_high_bytes() const noexcept { return 0; }
std::size_t CuCascadeSpillPool::compute_admission_charge(MemoryEstimate const&) const { return 0; }
std::shared_ptr<CuCascadeSpillPool::ReservationTicket> CuCascadeSpillPool::acquire_ticket(
  std::size_t)
{
  return nullptr;
}
CuCascadePoolStats CuCascadeSpillPool::snapshot() const { return {}; }
std::string CuCascadeSpillPool::stats_json() const { return "{}"; }
void CuCascadeSpillPool::reset_stats() noexcept {}

SpillTaskScope::SpillTaskScope(CuCascadeSpillPool&,
                               ExecContext&,
                               std::shared_ptr<CuCascadeSpillPool::ReservationTicket>)
{
  JNI_FAIL("SpillTaskScope requires CUDF_SPARK_ENABLE_CUCASCADE=ON", std::runtime_error);
}
SpillTaskScope::~SpillTaskScope()                                       = default;
std::size_t SpillTaskScope::gpu_budget() const noexcept                 { return 0; }
std::size_t SpillTaskScope::host_budget() const noexcept                { return 0; }
std::size_t SpillTaskScope::target_chunk_bytes() const noexcept         { return 0; }
ExecContext& SpillTaskScope::context() noexcept                         { std::abort(); }
void SpillTaskScope::trim_to_fit(std::size_t)                           {}
void SpillTaskScope::spill_all_gpu_batches()                            {}
SpillBatchId SpillTaskScope::put(std::unique_ptr<cudf::table>)          { return 0; }
std::vector<SpillBatchId> SpillTaskScope::put_chunked(std::unique_ptr<cudf::table>, std::size_t)
{
  return {};
}
std::unique_ptr<cudf::table> SpillTaskScope::take(SpillBatchId)         { return nullptr; }
std::unique_ptr<cudf::table> SpillTaskScope::clone_to_gpu(SpillBatchId) { return nullptr; }
void SpillTaskScope::discard(SpillBatchId)                              {}
std::size_t SpillTaskScope::batch_bytes(SpillBatchId) const             { return 0; }
cudf::size_type SpillTaskScope::batch_rows(SpillBatchId) const          { return 0; }
SpillTier SpillTaskScope::batch_tier(SpillBatchId) const                { return SpillTier::GPU; }
std::size_t SpillTaskScope::live_batch_count() const noexcept           { return 0; }

#endif

}  // namespace cudf_spark

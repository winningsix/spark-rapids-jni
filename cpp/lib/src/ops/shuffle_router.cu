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
#include "composite.cuh"
#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cub/block/block_scan.cuh>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/utilities/traits.hpp>
#include <cudf_spark/ops/shuffle_router.hpp>

#include <chrono>
#include <numeric>

namespace cudf_spark::ops {
namespace {
using namespace detail;
constexpr int tile = threads * 8;
__global__ void hash_rows(const __grid_constant__ Keys k, int const* sel, int n, int* out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = k.hash(physical(sel, i));
}

struct DirectRoute {
  int32_t bucket;
  int32_t row_in_bucket;
};

struct FixedDirectLayout {
  int32_t num_cols{0};
  uint8_t const* src_ptrs[ShuffleRouter::kMaxDirectPackColumns]{};
  int32_t widths[ShuffleRouter::kMaxDirectPackColumns]{};
};

__global__ void spark_pmod_inplace(int32_t* hashes, int32_t num_rows, int32_t partitions)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= num_rows) { return; }
  int32_t part = hashes[idx] % partitions;
  if (part < 0) { part += partitions; }
  hashes[idx] = part;
}

__global__ void route_rows_from_hashes(int32_t const* hashes,
                                       int32_t num_rows,
                                       int32_t partitions,
                                       int32_t* global_counts,
                                       DirectRoute* routes)
{
  extern __shared__ int32_t smem[];
  int32_t* s_counts = smem;
  int32_t* s_bases  = smem + partitions;

  for (int32_t p = static_cast<int32_t>(threadIdx.x); p < partitions;
       p += static_cast<int32_t>(blockDim.x)) {
    s_counts[p] = 0;
  }
  __syncthreads();

  int32_t const row  = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  int32_t bucket     = -1;
  int32_t local_rank = 0;
  if (row < num_rows) {
    int32_t part = hashes[row] % partitions;
    if (part < 0) { part += partitions; }
    bucket     = part;
    local_rank = atomicAdd(&s_counts[part], 1);
  }
  __syncthreads();

  for (int32_t p = static_cast<int32_t>(threadIdx.x); p < partitions;
       p += static_cast<int32_t>(blockDim.x)) {
    int32_t const cnt = s_counts[p];
    s_bases[p]        = cnt > 0 ? atomicAdd(&global_counts[p], cnt) : 0;
  }
  __syncthreads();

  if (row < num_rows) { routes[row] = DirectRoute{bucket, s_bases[bucket] + local_rank}; }
}

__global__ void route_rows_from_keys(const __grid_constant__ Keys k,
                                     int32_t num_rows,
                                     int32_t partitions,
                                     int32_t* global_counts,
                                     DirectRoute* routes)
{
  extern __shared__ int32_t smem[];
  int32_t* s_counts = smem;
  int32_t* s_bases  = smem + partitions;

  for (int32_t p = static_cast<int32_t>(threadIdx.x); p < partitions;
       p += static_cast<int32_t>(blockDim.x)) {
    s_counts[p] = 0;
  }
  __syncthreads();

  int32_t const row  = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  int32_t bucket     = -1;
  int32_t local_rank = 0;
  if (row < num_rows) {
    int32_t const hv = k.hash(row);
    int32_t part     = (partitions & (partitions - 1)) == 0 ? (hv & (partitions - 1))
                                                            : (hv % partitions);
    if (part < 0) { part += partitions; }
    bucket     = part;
    local_rank = atomicAdd(&s_counts[part], 1);
  }
  __syncthreads();

  for (int32_t p = static_cast<int32_t>(threadIdx.x); p < partitions;
       p += static_cast<int32_t>(blockDim.x)) {
    int32_t const cnt = s_counts[p];
    s_bases[p]        = cnt > 0 ? atomicAdd(&global_counts[p], cnt) : 0;
  }
  __syncthreads();

  if (row < num_rows) { routes[row] = DirectRoute{bucket, s_bases[bucket] + local_rank}; }
}

__global__ void scatter_fixed_direct(const __grid_constant__ FixedDirectLayout layout,
                                     DirectRoute const* routes,
                                     int32_t num_rows,
                                     uint8_t* const* targets,
                                     int32_t const* bucket_counts)
{
  int32_t const row = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_rows) { return; }
  DirectRoute const rt = routes[row];
  for (int32_t col = 0; col < layout.num_cols; ++col) {
    uint8_t* dst       = targets[rt.bucket * layout.num_cols + col];
    uint8_t const* src = layout.src_ptrs[col];
    int32_t const w    = layout.widths[col];
    // Zero 64-byte alignment tail padding so wire transfers & initcheck see zero stale bytes.
    if (rt.row_in_bucket == 0) {
      std::size_t const logical_end =
        static_cast<std::size_t>(bucket_counts[rt.bucket]) * static_cast<std::size_t>(w);
      std::size_t const aligned_end = (logical_end + 63ULL) & ~std::size_t{63};
      for (std::size_t pad = logical_end; pad < aligned_end; ++pad) {
        dst[pad] = 0;
      }
    }
    if (w == 4) {
      reinterpret_cast<uint32_t*>(dst)[rt.row_in_bucket] =
        reinterpret_cast<uint32_t const*>(src)[row];
    } else {
      reinterpret_cast<uint64_t*>(dst)[rt.row_in_bucket] =
        reinterpret_cast<uint64_t const*>(src)[row];
    }
  }
}

bool build_fixed_direct_layout(cudf::table_view const& input,
                               int partitions,
                               int min_rows,
                               FixedDirectLayout& layout) noexcept
{
  if (partitions < 2 || partitions > ShuffleRouter::kMaxDirectPackPartitions ||
      input.num_columns() <= 0 || input.num_columns() > ShuffleRouter::kMaxDirectPackColumns ||
      input.num_rows() < std::max(1, min_rows)) {
    return false;
  }
  layout.num_cols = input.num_columns();
  for (int32_t col_idx = 0; col_idx < layout.num_cols; ++col_idx) {
    auto const col = input.column(col_idx);
    if (col.has_nulls() || col.num_children() > 0 || !cudf::is_fixed_width(col.type())) {
      return false;
    }
    int32_t const width = static_cast<int32_t>(cudf::size_of(col.type()));
    if (width != 4 && width != 8) { return false; }
    layout.widths[col_idx] = width;
    layout.src_ptrs[col_idx] =
      static_cast<uint8_t const*>(col.head()) +
      static_cast<std::size_t>(col.offset()) * static_cast<std::size_t>(width);
  }
  return true;
}

BatchView make_flat_batch_view(cudf::table_view const& input)
{
  std::vector<ColumnHandle> cols;
  cols.reserve(static_cast<std::size_t>(input.num_columns()));
  for (int32_t idx = 0; idx < input.num_columns(); ++idx) {
    cols.push_back(ColumnHandle::from_flat({}, input.column(idx)));
  }
  return BatchView{input.num_rows(), std::move(cols)};
}

DirectPackedPartitions finish_direct_scatter(cudf::table_view const& input,
                                             FixedDirectLayout const& layout,
                                             rmm::device_uvector<int32_t>& d_counts,
                                             rmm::device_uvector<DirectRoute> const& d_routes,
                                             int partitions,
                                             ExecContext& ctx,
                                             std::chrono::steady_clock::time_point t0)
{
  DirectPackedPartitions out{};
  out.stats.used_direct_layout = true;
  out.row_counts.resize(static_cast<std::size_t>(partitions), 0);

  JNI_CUDA_TRY(cudaMemcpyAsync(out.row_counts.data(),
                               d_counts.data(),
                               static_cast<std::size_t>(partitions) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost,
                               ctx.stream.get()));
  ctx.stream.sync();
  out.stats.d2h_downloads = 1;

  auto const t_routed      = std::chrono::steady_clock::now();
  out.stats.hash_route_us  = static_cast<uint64_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(t_routed - t0).count());

  out.partitions.resize(static_cast<std::size_t>(partitions));
  std::vector<uint8_t*> host_targets(
    static_cast<std::size_t>(partitions) * static_cast<std::size_t>(layout.num_cols), nullptr);

  for (int32_t p = 0; p < partitions; ++p) {
    int32_t const count = out.row_counts[static_cast<std::size_t>(p)];
    auto& bucket        = out.partitions[static_cast<std::size_t>(p)];
    if (count == 0) {
      std::vector<cudf::column_view> empty_cols;
      empty_cols.reserve(static_cast<std::size_t>(layout.num_cols));
      for (int32_t col_idx = 0; col_idx < layout.num_cols; ++col_idx) {
        empty_cols.emplace_back(input.column(col_idx).type(), 0, nullptr, nullptr, 0);
      }
      bucket.table         = cudf::table_view{empty_cols};
      bucket.data.gpu_data = std::make_unique<rmm::device_buffer>(0, ctx.stream, ctx.mr);
      bucket.data.metadata = std::make_unique<std::vector<uint8_t>>(
        cudf::pack_metadata(bucket.table, nullptr, 0));
      continue;
    }

    std::size_t col_offsets[ShuffleRouter::kMaxDirectPackColumns]{};
    std::size_t total_bytes = 0;
    for (int32_t col_idx = 0; col_idx < layout.num_cols; ++col_idx) {
      col_offsets[col_idx] = total_bytes;
      std::size_t const logical =
        static_cast<std::size_t>(count) * static_cast<std::size_t>(layout.widths[col_idx]);
      total_bytes += (logical + 63ULL) & ~std::size_t{63};
    }
    bucket.data.gpu_data = std::make_unique<rmm::device_buffer>(total_bytes, ctx.stream, ctx.mr);
    auto* base           = static_cast<uint8_t*>(bucket.data.gpu_data->data());
    std::vector<cudf::column_view> bucket_cols;
    bucket_cols.reserve(static_cast<std::size_t>(layout.num_cols));
    for (int32_t col_idx = 0; col_idx < layout.num_cols; ++col_idx) {
      uint8_t* col_ptr = base + col_offsets[col_idx];
      host_targets[static_cast<std::size_t>(p) * static_cast<std::size_t>(layout.num_cols) +
                   static_cast<std::size_t>(col_idx)] = col_ptr;
      bucket_cols.emplace_back(input.column(col_idx).type(), count, col_ptr, nullptr, 0);
    }
    bucket.table         = cudf::table_view{bucket_cols};
    bucket.data.metadata = std::make_unique<std::vector<uint8_t>>(
      cudf::pack_metadata(bucket.table, base, total_bytes));
  }

  rmm::device_buffer d_targets(
    host_targets.size() * sizeof(uint8_t*), ctx.stream, cudf::get_current_device_resource_ref());
  JNI_CUDA_TRY(cudaMemcpyAsync(d_targets.data(),
                               host_targets.data(),
                               host_targets.size() * sizeof(uint8_t*),
                               cudaMemcpyHostToDevice,
                               ctx.stream.get()));
  out.stats.h2d_uploads = 1;

  int32_t const rows = input.num_rows();
  int32_t const grid = (rows + 255) / 256;
  scatter_fixed_direct<<<grid, 256, 0, ctx.stream.get()>>>(
    layout,
    d_routes.data(),
    rows,
    static_cast<uint8_t* const*>(d_targets.data()),
    d_counts.data());
  JNI_CHECK_CUDA(ctx.stream.get());
  ctx.stream.sync();

  auto const t_done         = std::chrono::steady_clock::now();
  out.stats.scatter_pack_us = static_cast<uint64_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(t_done - t_routed).count());
  return out;
}

cudf::packed_table pack_table_slice_aligned(cudf::table_view const& slice_tv, ExecContext& ctx)
{
  cudf::packed_table out{};
  int32_t const ncols = slice_tv.num_columns();
  int32_t const nrows = slice_tv.num_rows();
  if (nrows == 0 || ncols == 0) {
    std::vector<cudf::column_view> empty_cols;
    empty_cols.reserve(static_cast<std::size_t>(ncols));
    for (int32_t c = 0; c < ncols; ++c) {
      empty_cols.emplace_back(slice_tv.column(c).type(), 0, nullptr, nullptr, 0);
    }
    out.table         = cudf::table_view{empty_cols};
    out.data.gpu_data = std::make_unique<rmm::device_buffer>(0, ctx.stream, ctx.mr);
    out.data.metadata =
      std::make_unique<std::vector<uint8_t>>(cudf::pack_metadata(out.table, nullptr, 0));
    return out;
  }

  // Fallback to cudf::pack for variable-width / nested columns.
  for (int32_t c = 0; c < ncols; ++c) {
    auto const col = slice_tv.column(c);
    if (col.num_children() > 0 || !cudf::is_fixed_width(col.type())) {
      out.data  = cudf::pack(slice_tv, ctx.stream, ctx.mr);
      out.table = cudf::unpack(out.data);
      return out;
    }
  }

  std::vector<std::size_t> data_offs(static_cast<std::size_t>(ncols), 0ULL);
  std::vector<std::size_t> mask_offs(static_cast<std::size_t>(ncols), 0ULL);
  std::vector<std::size_t> data_lens(static_cast<std::size_t>(ncols), 0ULL);
  std::vector<std::size_t> mask_lens(static_cast<std::size_t>(ncols), 0ULL);
  std::size_t total_bytes = 0ULL;

  for (int32_t c = 0; c < ncols; ++c) {
    auto const col        = slice_tv.column(c);
    std::size_t const w   = cudf::size_of(col.type());
    std::size_t const dsz = static_cast<std::size_t>(nrows) * w;
    data_offs[static_cast<std::size_t>(c)] = total_bytes;
    data_lens[static_cast<std::size_t>(c)] = dsz;
    total_bytes += (dsz + 63ULL) & ~std::size_t{63};
    if (col.nullable()) {
      std::size_t const msz = cudf::bitmask_allocation_size_bytes(nrows);
      mask_offs[static_cast<std::size_t>(c)] = total_bytes;
      mask_lens[static_cast<std::size_t>(c)] = msz;
      total_bytes += (msz + 63ULL) & ~std::size_t{63};
    }
  }

  out.data.gpu_data = std::make_unique<rmm::device_buffer>(total_bytes, ctx.stream, ctx.mr);
  JNI_CUDA_TRY(cudaMemsetAsync(out.data.gpu_data->data(), 0, total_bytes, ctx.stream.get()));
  auto* base = static_cast<uint8_t*>(out.data.gpu_data->data());

  std::vector<cudf::column_view> packed_cols;
  packed_cols.reserve(static_cast<std::size_t>(ncols));
  for (int32_t c = 0; c < ncols; ++c) {
    auto const col        = slice_tv.column(c);
    std::size_t const w   = cudf::size_of(col.type());
    uint8_t* dst_data     = base + data_offs[static_cast<std::size_t>(c)];
    uint8_t const* src_d  =
      static_cast<uint8_t const*>(col.head()) + static_cast<std::size_t>(col.offset()) * w;
    JNI_CUDA_TRY(cudaMemcpyAsync(
      dst_data, src_d, data_lens[static_cast<std::size_t>(c)], cudaMemcpyDeviceToDevice, ctx.stream.get()));

    cudf::bitmask_type const* dst_mask = nullptr;
    if (col.nullable()) {
      auto mask_buf = cudf::copy_bitmask(col, ctx.stream, cudf::get_current_device_resource_ref());
      uint8_t* mptr = base + mask_offs[static_cast<std::size_t>(c)];
      JNI_CUDA_TRY(cudaMemcpyAsync(
        mptr,
        mask_buf.data(),
        std::min<std::size_t>(mask_buf.size(), mask_lens[static_cast<std::size_t>(c)]),
        cudaMemcpyDeviceToDevice,
        ctx.stream.get()));
      dst_mask = reinterpret_cast<cudf::bitmask_type const*>(mptr);
    }
    packed_cols.emplace_back(col.type(), nrows, dst_data, dst_mask, col.null_count());
  }

  out.table = cudf::table_view{packed_cols};
  out.data.metadata =
    std::make_unique<std::vector<uint8_t>>(cudf::pack_metadata(out.table, base, total_bytes));
  return out;
}

DirectPackedPartitions multipass_from_routed(cudf::table_view const& input,
                                             RoutedBatch const& routed,
                                             int partitions,
                                             ExecContext& ctx,
                                             std::chrono::steady_clock::time_point t0)
{
  DirectPackedPartitions out{};
  out.stats.used_direct_layout = false;
  int32_t const rows           = input.num_rows();
  auto const t_routed          = std::chrono::steady_clock::now();
  out.stats.hash_route_us      = static_cast<uint64_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(t_routed - t0).count());

  if (rows == 0) {
    out.row_counts.assign(static_cast<std::size_t>(partitions), 0);
    return out;
  }

  auto temp_mr = cudf::get_current_device_resource_ref();
  cudf::column_view sel_col{cudf::data_type{cudf::type_id::INT32},
                            rows,
                            routed.rows.selection().indices.data(),
                            nullptr,
                            0};
  auto sorted_tbl = cudf::gather(
    input, sel_col, cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, temp_mr);

  out.partitions.resize(static_cast<std::size_t>(partitions));
  out.row_counts.resize(static_cast<std::size_t>(partitions), 0);
  for (int32_t p = 0; p < partitions; ++p) {
    int32_t const beg   = routed.offsets[static_cast<std::size_t>(p)];
    int32_t const end   = routed.offsets[static_cast<std::size_t>(p) + 1ULL];
    int32_t const count = end - beg;
    out.row_counts[static_cast<std::size_t>(p)] = count;
    auto const sliced_views = cudf::slice(sorted_tbl->view(), {beg, end}, ctx.stream);
    out.partitions[static_cast<std::size_t>(p)] =
      pack_table_slice_aligned(sliced_views.front(), ctx);
  }
  sorted_tbl.reset();
  ctx.stream.sync();

  auto const t_done         = std::chrono::steady_clock::now();
  out.stats.scatter_pack_us = static_cast<uint64_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(t_done - t_routed).count());
  return out;
}

DirectPackedPartitions multipass_from_hashes(cudf::table_view const& input,
                                             rmm::device_uvector<int32_t>& hashes,
                                             int partitions,
                                             ExecContext& ctx,
                                             std::chrono::steady_clock::time_point t0)
{
  DirectPackedPartitions out{};
  out.stats.used_direct_layout = false;
  int32_t const rows           = input.num_rows();
  if (rows == 0) {
    out.row_counts.assign(static_cast<std::size_t>(partitions), 0);
    return out;
  }

  if (partitions > 1) {
    int32_t const grid = (rows + 255) / 256;
    spark_pmod_inplace<<<grid, 256, 0, ctx.stream.get()>>>(hashes.data(), rows, partitions);
    JNI_CHECK_CUDA(ctx.stream.get());
  }

  cudf::column_view part_map{
    cudf::data_type{cudf::type_id::INT32}, rows, hashes.data(), nullptr, 0};
  auto temp_mr = cudf::get_current_device_resource_ref();
  auto [sorted_tbl, offsets] =
    partitions > 1 ? cudf::partition(input, part_map, partitions, ctx.stream, temp_mr)
                   : std::pair<std::unique_ptr<cudf::table>, std::vector<cudf::size_type>>{
                       nullptr, std::vector<cudf::size_type>{0, rows}};

  auto const t_routed     = std::chrono::steady_clock::now();
  out.stats.hash_route_us = static_cast<uint64_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(t_routed - t0).count());

  cudf::table_view split_src = sorted_tbl ? sorted_tbl->view() : input;
  out.partitions.resize(static_cast<std::size_t>(partitions));
  out.row_counts.resize(static_cast<std::size_t>(partitions), 0);
  for (int32_t p = 0; p < partitions; ++p) {
    int32_t const beg = static_cast<int32_t>(offsets[static_cast<std::size_t>(p)]);
    int32_t const end = static_cast<int32_t>(offsets[static_cast<std::size_t>(p) + 1ULL]);
    out.row_counts[static_cast<std::size_t>(p)] = end - beg;
    auto const sliced_views = cudf::slice(split_src, {beg, end}, ctx.stream);
    out.partitions[static_cast<std::size_t>(p)] =
      pack_table_slice_aligned(sliced_views.front(), ctx);
  }
  sorted_tbl.reset();
  ctx.stream.sync();

  auto const t_done         = std::chrono::steady_clock::now();
  out.stats.scatter_pack_us = static_cast<uint64_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(t_done - t_routed).count());
  return out;
}

struct Routing {
  Keys k, limits;
  int const *sel, *limit_ids;
  int64_t const* bounds;
  int p;
  __device__ int partition(int i) const
  {
    int row = physical(sel, i);
    if (!bounds && !limits.size) {
      int h = k.hash(row);
      int part = (p & (p - 1)) == 0 ? h & (p - 1) : h % p;
      return part < 0 ? part + p : part;
    }
    int lo = 0, hi = p - 1;
    while (lo < hi) {
      int mid = (lo + hi) / 2;
      bool above;
      if (bounds) {
        auto const& f = k.fields[0];
        int r = f.row(row);
        above = r >= 0 && f.number(r) > bounds[mid];
      }
      else
        above = k.compare(row, limits, physical(limit_ids, mid)) > 0;
      if (above)
        lo = mid + 1;
      else
        hi = mid;
    }
    return lo;
  }
};
template <class Tag>
__global__ void classify(const __grid_constant__ Routing routing, int n, Tag* tags, int* totals)
{
  extern __shared__ int counts[];
  int t = threadIdx.x;
  for (int j = t; j < routing.p; j += threads) counts[j] = 0;
  __syncthreads();
  for (int j = t; j < tile; j += threads) {
    int i = blockIdx.x * tile + j;
    if (i >= n) break;
    int part = routing.partition(i);
    tags[i] = part;
    atomicAdd(counts + part, 1);
  }
  __syncthreads();
  for (int j = t; j < routing.p; j += threads)
    if (counts[j]) atomicAdd(totals + j, counts[j]);
}
__global__ void prefix(int* counts, int p, int* offsets)
{
  using Scan = cub::BlockScan<int, threads>;
  __shared__ Scan::TempStorage storage;
  int carry = 0;
  for (int base = 0; base < p; base += threads) {
    int i = base + threadIdx.x, sum, total;
    int value = i < p ? counts[i] : 0;
    Scan(storage).ExclusiveSum(value, sum, total);
    if (i < p) offsets[i] = counts[i] = carry + sum;
    carry += total;
    __syncthreads();
  }
  if (!threadIdx.x) offsets[p] = carry;
}

__global__ void scatter(int const* sel, int n, int p, uint8_t const* tags, int* cursors, int* out)
{
  __shared__ int base[threads];
  int t = threadIdx.x;
  base[t] = 0;
  __syncthreads();
  int rank[8], part[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int i = blockIdx.x * tile + t + j * threads;
    if (i < n) {
      part[j] = tags[i];
      rank[j] = atomicAdd(base + part[j], 1);
    }
  }
  __syncthreads();
  if (t < p) base[t] = atomicAdd(cursors + t, base[t]);
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int i = blockIdx.x * tile + t + j * threads;
    if (i < n) out[base[part[j]] + rank[j]] = sel ? sel[i] : i;
  }
}

__global__ void scatter_wide(int const* sel, int n, uint16_t const* tags, int* cursors, int* out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[atomicAdd(cursors + tags[i], 1)] = physical(sel, i);
}
RoutedBatch route(BatchView const& b, Routing routing, ExecContext& c)
{
  int p = routing.p;
  CUDF_EXPECTS(p > 0 && p <= 4096, "Expected 1 to 4096 partitions");
  int n = b.num_rows();
  std::vector<int> offsets(p + 1);
  if (!n) return {b, std::move(offsets)};
  auto s = c.stream;
  auto rows = std::make_shared<rmm::device_uvector<int>>(n, s, c.mr);
  rmm::device_uvector<int> counts(2 * p + 1, s, c.mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(counts.data(), 0, p * sizeof(int), s.get()));
  auto split = [&]<class Tag>() {
    rmm::device_uvector<Tag> tags(n, s, c.mr);
    int grid = (n - 1) / tile + 1;
    classify<<<grid, threads, p * sizeof(int), s.get()>>>(routing, n, tags.data(), counts.data());
    prefix<<<1, threads, 0, s.get()>>>(counts.data(), p, counts.data() + p);
    if constexpr (sizeof(Tag) == 1)
      scatter<<<grid, threads, 0, s.get()>>>(routing.sel, n, p, tags.data(), counts.data(),
                                             rows->data());
    else
      scatter_wide<<<blocks(n), threads, 0, s.get()>>>(routing.sel, n, tags.data(), counts.data(),
                                                       rows->data());
  };
  if (p <= 256)
    split.template operator()<uint8_t>();
  else
    split.template operator()<uint16_t>();
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  CUDF_CUDA_TRY(cudaMemcpyAsync(offsets.data(), counts.data() + p, offsets.size() * sizeof(int),
                                cudaMemcpyDeviceToHost, s.get()));
  s.sync();
  return {b.with_selection({{rows->data(), rows->size()}, rows}), std::move(offsets)};
}
} // namespace
rmm::device_uvector<int> ShuffleRouter::hashes(BatchView const& b, std::span<int const> cols,
                                               ExecContext& c)
{
  auto k = keys(b, cols, c);
  rmm::device_uvector<int> out(b.num_rows(), c.stream, c.mr);
  if (b.num_rows()) {
    hash_rows<<<blocks(b.num_rows()), threads, 0, c.stream.get()>>>(k, b.selection().indices.data(),
                                                                    b.num_rows(), out.data());
    CUDF_CUDA_TRY(cudaPeekAtLastError());
  }
  return out;
}
rmm::device_uvector<int> ShuffleRouter::hashes(BatchView const& b, int key, ExecContext& c)
{
  return hashes(b, {&key, 1}, c);
}
RoutedBatch ShuffleRouter::hash(BatchView const& b, std::span<int const> cols, int p,
                                ExecContext& c)
{
  return route(b, {keys(b, cols, c), {}, b.selection().indices.data(), nullptr, nullptr, p}, c);
}
RoutedBatch ShuffleRouter::hash(BatchView const& b, int key, int p, ExecContext& c)
{
  return hash(b, {&key, 1}, p, c);
}
RoutedBatch ShuffleRouter::range(BatchView const& b, std::span<int const> cols,
                                 BatchView const& bounds, ExecContext& c)
{
  CUDF_EXPECTS(bounds.num_rows() < 4096, "Too many bounds");
  std::vector<int> order(bounds.num_columns());
  std::iota(order.begin(), order.end(), 0);
  auto k = keys(b, cols, c), limits = keys(bounds, order, c);
  k.check(limits);
  return route(b,
               {k, limits, b.selection().indices.data(), bounds.selection().indices.data(), nullptr,
                bounds.num_rows() + 1},
               c);
}
RoutedBatch ShuffleRouter::range(BatchView const& b, int key, std::span<int64_t const> bounds,
                                 ExecContext& c)
{
  CUDF_EXPECTS(bounds.size() < 4096 && std::is_sorted(bounds.begin(), bounds.end()),
               "Invalid range bounds");
  auto k = keys(b, {&key, 1}, c);
  auto t = k.fields[0].type;
  CUDF_EXPECTS(t != id::STRING && t != id::FLOAT32 && t != id::FLOAT64 && t != id::DECIMAL128,
               "Use typed bounds");
  rmm::device_buffer limits(bounds.data(), bounds.size_bytes(), c.stream, c.mr);
  return route(b,
               {k,
                {},
                b.selection().indices.data(),
                nullptr,
                static_cast<int64_t const*>(limits.data()),
                int(bounds.size() + 1)},
               c);
}
BatchView RoutedBatch::partition(int index) const
{
  CUDF_EXPECTS(index >= 0 && size_t(index) + 1 < offsets.size(), "Partition index out of bounds");
  int n = offsets[index + 1] - offsets[index];
  if (!n) {
    // Empty selections denote identity in the shared contract. Slice the
    // columns instead.
    std::vector<ColumnHandle> cols;
    for (auto const& h : rows.columns()) {
      auto v = h.flat_view();
      cols.push_back(ColumnHandle::from_owned_column(h.logical_type(), cudf::empty_like(v)));
    }
    return {0, std::move(cols)};
  }
  auto sel = rows.selection();
  sel.indices = sel.indices.subspan(offsets[index], n);
  return rows.with_selection(sel);
}

bool ShuffleRouter::can_direct_pack(cudf::table_view const& input,
                                    int partitions,
                                    int min_rows) noexcept
{
  FixedDirectLayout layout{};
  return build_fixed_direct_layout(input, partitions, min_rows, layout);
}

DirectPackedPartitions ShuffleRouter::pack_partitions_multipass(cudf::table_view const& input,
                                                                std::span<int const> key_cols,
                                                                int partitions,
                                                                ExecContext& ctx)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(partitions > 0 && partitions <= 4'096, "Expected 1 to 4096 partitions");
  auto const t0    = std::chrono::steady_clock::now();
  auto const batch = make_flat_batch_view(input);
  auto temp_ctx    = ctx;
  temp_ctx.mr      = cudf::get_current_device_resource_ref();
  auto routed      = hash(batch, key_cols, partitions, temp_ctx);
  return multipass_from_routed(input, routed, partitions, ctx, t0);
}

DirectPackedPartitions ShuffleRouter::pack_partitions_direct(cudf::table_view const& input,
                                                             std::span<int const> key_cols,
                                                             int partitions,
                                                             ExecContext& ctx,
                                                             int min_rows)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(partitions > 0 && partitions <= 4'096, "Expected 1 to 4096 partitions");
  FixedDirectLayout layout{};
  if (!build_fixed_direct_layout(input, partitions, min_rows, layout)) {
    return pack_partitions_multipass(input, key_cols, partitions, ctx);
  }

  auto const t0      = std::chrono::steady_clock::now();
  auto const batch   = make_flat_batch_view(input);
  auto const k       = keys(batch, key_cols, ctx);
  auto temp_mr       = cudf::get_current_device_resource_ref();
  int32_t const rows = input.num_rows();
  rmm::device_uvector<int32_t> d_counts(static_cast<std::size_t>(partitions), ctx.stream, temp_mr);
  rmm::device_uvector<DirectRoute> d_routes(static_cast<std::size_t>(rows), ctx.stream, temp_mr);
  JNI_CUDA_TRY(
    cudaMemsetAsync(d_counts.data(), 0, d_counts.size() * sizeof(int32_t), ctx.stream.get()));

  int32_t const grid        = (rows + 255) / 256;
  std::size_t const smem_sz = 2ULL * static_cast<std::size_t>(partitions) * sizeof(int32_t);
  route_rows_from_keys<<<grid, 256, smem_sz, ctx.stream.get()>>>(
    k, rows, partitions, d_counts.data(), d_routes.data());
  JNI_CHECK_CUDA(ctx.stream.get());

  return finish_direct_scatter(input, layout, d_counts, d_routes, partitions, ctx, t0);
}

DirectPackedPartitions ShuffleRouter::pack_partitions_direct_prehashed(
  cudf::table_view const& input,
  cudf::device_span<int32_t const> prehashed,
  int partitions,
  ExecContext& ctx,
  int min_rows)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(partitions > 0 && partitions <= 4'096, "Expected 1 to 4096 partitions");
  JNI_EXPECTS(prehashed.size() == static_cast<std::size_t>(input.num_rows()),
              "Prehashed span length must match input row count");
  auto const t0    = std::chrono::steady_clock::now();
  auto temp_mr     = cudf::get_current_device_resource_ref();
  FixedDirectLayout layout{};
  if (!build_fixed_direct_layout(input, partitions, min_rows, layout)) {
    rmm::device_uvector<int32_t> hash_copy(prehashed.size(), ctx.stream, temp_mr);
    if (!prehashed.empty()) {
      JNI_CUDA_TRY(cudaMemcpyAsync(hash_copy.data(),
                                   prehashed.data(),
                                   prehashed.size_bytes(),
                                   cudaMemcpyDeviceToDevice,
                                   ctx.stream.get()));
    }
    return multipass_from_hashes(input, hash_copy, partitions, ctx, t0);
  }

  int32_t const rows = input.num_rows();
  rmm::device_uvector<int32_t> d_counts(static_cast<std::size_t>(partitions), ctx.stream, temp_mr);
  rmm::device_uvector<DirectRoute> d_routes(static_cast<std::size_t>(rows), ctx.stream, temp_mr);
  JNI_CUDA_TRY(
    cudaMemsetAsync(d_counts.data(), 0, d_counts.size() * sizeof(int32_t), ctx.stream.get()));

  int32_t const grid        = (rows + 255) / 256;
  std::size_t const smem_sz = 2ULL * static_cast<std::size_t>(partitions) * sizeof(int32_t);
  route_rows_from_hashes<<<grid, 256, smem_sz, ctx.stream.get()>>>(
    prehashed.data(), rows, partitions, d_counts.data(), d_routes.data());
  JNI_CHECK_CUDA(ctx.stream.get());

  return finish_direct_scatter(input, layout, d_counts, d_routes, partitions, ctx, t0);
}

} // namespace cudf_spark::ops

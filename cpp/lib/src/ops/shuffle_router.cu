/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "composite.cuh"
#include <cub/block/block_scan.cuh>
#include <cudf/copying.hpp>
#include <cudf_spark/ops/shuffle_router.hpp>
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
} // namespace cudf_spark::ops

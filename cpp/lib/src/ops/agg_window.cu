/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "composite.cuh"
#include "keys.cuh"
#include <cudf_spark/ops/agg_window.hpp>
#include <cudf_spark/ops/subgraph_executor.hpp>

namespace cudf_spark::ops {
namespace {
using namespace detail;
using word = unsigned long long;
struct Sum {
  word total;
  int valid;
};
struct Input {
  Keys keys;
  IntColumn value;
  bool rollup;
  int const* ids;
  int n;
  // Store immutable input row numbers, avoiding sentinel keys and publication
  // races.
  __device__ int find(int* slots, int i) const
  {
    int row = physical(ids, i);
    unsigned capacity = 2u * n;
    unsigned slot = unsigned(keys.hash(row)) % capacity;
    for (;;) {
      int rep = atomicCAS(slots + slot, -1, i);
      if (rep < 0) return slot;
      if (keys.compare(row, keys, physical(ids, rep)) == 0) return slot;
      slot = (slot + 1) % capacity;
    }
  }
};

__global__ void sum_rows(const __grid_constant__ Input input, int* slots, Sum* sums)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= input.n) return;
  int r = physical(input.ids, i);
  auto& sum = sums[input.find(slots, i)];
  if (input.value.present(r)) {
    atomicAdd(&sum.total, word(input.value.data[r]));
    atomicAdd(&sum.valid, 1);
  }
}
__global__ void expand(const __grid_constant__ Input input, int const* slots, Sum const* sums,
                       PartialSum* rows, int* count)
{
  int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= input.n * 2 || slots[slot] < 0) return;
  int row = physical(input.ids, slots[slot]);
  auto s = sums[slot];
  int nulls = 0;
  int values[2]{};
  int width = input.keys.size;
  for (int j = 0; j < width; ++j) {
    auto const& f = input.keys.fields[j];
    int r = f.row(row);
    nulls = (nulls << 1) | (r < 0);
    if (j < 2 && r >= 0 && f.type == id::INT32) values[j] = f.get<int>(r);
  }
  int levels = input.rollup ? width + 1 : 1;
  auto out = rows + atomicAdd(count, levels);
  for (int j = 0; j < levels; ++j) {
    int mask = (1 << j) - 1;
    out[j] = {width - j >= 1 ? values[0] : 0,
              width - j >= 2 ? values[1] : 0,
              nulls | mask,
              mask,
              int64_t(s.total),
              s.valid,
              row};
  }
}

// Each slot keeps its best candidate. Displaced candidates continue to the
// next slot. The low 31 bits encode the reverse logical position for ties.
__global__ void compete(const __grid_constant__ Input input, int* slots, word* winners, int k)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= input.n) return;
  int r = physical(input.ids, i);
  word order = input.value.present(r) ? 1ull + (unsigned(input.value.data[r]) ^ 0x80000000u) : 0;
  word entry = (order << 31) | (INT_MAX - i);
  auto group = winners + size_t(input.find(slots, i)) * k;
  for (int j = 0; j < k && entry; ++j) {
    auto old = atomicMax(group + j, entry);
    entry = old < entry ? old : entry;
  }
}
__global__ void collect(const __grid_constant__ Input input, word const* winners, int k, int* rows,
                        int* count)
{
  int slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= 2 * input.n) return;
  auto group = winners + size_t(slot) * k;
  if (!group[0]) return;
  int length = 1;
  while (length < k && group[length]) ++length;
  int base = atomicAdd(count, length);
  for (int j = 0; j < length; ++j)
    rows[base + j] = physical(input.ids, INT_MAX - int(group[j] & INT_MAX));
}
MemoryEstimate layout(int n, size_t stride, size_t result_stride)
{
  CUDF_EXPECTS(n >= 0 && n <= INT_MAX / 2, "Too many input rows");
  size_t slots = 2ull * n;
  CUDF_EXPECTS(!slots || (stride + sizeof(int)) <= (SIZE_MAX - sizeof(int)) / slots,
               "Scratch overflow");
  size_t bytes = n ? slots * (stride + sizeof(int)) + sizeof(int) : 0;
  return {bytes, bytes, n * result_stride, false};
}

template <class T, class F> int grouped(Input in, MemoryEstimate plan, ExecContext& c, F launch)
{
  if (!in.n) return 0;
  int size = 0;
  SubgraphNode node{
      plan.min_scratch_bytes, plan.estimated_output_bytes, [&](auto scratch, ExecContext& ctx) {
        auto s = ctx.stream.get();
        auto count = reinterpret_cast<int*>(scratch.data() + scratch.size()) - 1;
        auto slots = count - 2 * in.n;
        auto states = reinterpret_cast<T*>(scratch.data());
        CUDF_CUDA_TRY(cudaMemsetAsync(states, 0, scratch.size(), s));
        CUDF_CUDA_TRY(cudaMemsetAsync(slots, 255, 2ull * in.n * sizeof(int), s));
        launch(states, slots, count, s);
        CUDF_CUDA_TRY(cudaPeekAtLastError());
        CUDF_CUDA_TRY(cudaMemcpyAsync(&size, count, sizeof(int), cudaMemcpyDeviceToHost, s));
        ctx.stream.sync();
      }};
  SubgraphExecutor::execute({&node, 1}, c);
  return size;
}
PartialSums aggregate(Input in, ExecContext& c)
{
  auto plan = in.rollup ? AggWindow::rollup_estimate(in.n, in.keys.size)
                        : AggWindow::aggregate_estimate(in.n, false);
  rmm::device_uvector<PartialSum> rows(plan.estimated_output_bytes / sizeof(PartialSum), c.stream,
                                       c.mr);
  int n = grouped<Sum>(in, plan, c, [&](Sum* sums, int* slots, int* count, cudaStream_t s) {
    sum_rows<<<blocks(in.n), threads, 0, s>>>(in, slots, sums);
    expand<<<blocks(in.n * 2), threads, 0, s>>>(in, slots, sums, rows.data(), count);
  });
  rows.resize(n, c.stream);
  return {std::move(rows), n};
}
} // namespace

MemoryEstimate AggWindow::aggregate_estimate(int rows, bool rollup)
{
  CUDF_EXPECTS(!rollup || rows <= INT_MAX / 3, "Rollup too large");
  return layout(rows, sizeof(Sum), sizeof(PartialSum) * (rollup ? 3 : 1));
}
MemoryEstimate AggWindow::window_estimate(int rows, int k)
{
  CUDF_EXPECTS(k > 0, "Expected positive K");
  return layout(rows, sizeof(word) * std::min(k, rows), sizeof(int));
}
MemoryEstimate AggWindow::rollup_estimate(int rows, int width)
{
  CUDF_EXPECTS(width > 0 && width <= 16 && rows <= INT_MAX / (width + 1), "Invalid rollup size");
  return layout(rows, sizeof(Sum), sizeof(PartialSum) * (width + 1));
}
PartialSums AggWindow::rollup(BatchView const& b, int x, int y, int value, ExecContext& c)
{
  int cols[]{x, y};
  return rollup(b, cols, value, c);
}
PartialSums AggWindow::pre_join(BatchView const& b, int x, int value, ExecContext& c)
{
  return pre_join(b, {&x, 1}, value, c);
}
PartialSums AggWindow::rollup(BatchView const& b, std::span<int const> cols, int value,
                              ExecContext& c)
{
  return aggregate(
      {keys(b, cols, c), int_column(b, value), true, b.selection().indices.data(), b.num_rows()},
      c);
}
PartialSums AggWindow::pre_join(BatchView const& b, std::span<int const> cols, int value,
                                ExecContext& c)
{
  return aggregate(
      {keys(b, cols, c), int_column(b, value), false, b.selection().indices.data(), b.num_rows()},
      c);
}
BatchView AggWindow::top_k(BatchView const& b, int group, int score, int k, ExecContext& c)
{
  return top_k(b, {&group, 1}, score, k, c);
}
BatchView AggWindow::top_k(BatchView const& b, std::span<int const> cols, int score, int k,
                           ExecContext& c)
{
  auto plan = window_estimate(b.num_rows(), k);
  Input in{keys(b, cols, c), int_column(b, score), false, b.selection().indices.data(),
           b.num_rows()};
  if (!in.n) return b;
  k = std::min(k, in.n);
  auto ids = std::make_shared<rmm::device_uvector<int>>(in.n, c.stream, c.mr);
  int n = grouped<word>(in, plan, c, [&](word* winners, int* slots, int* count, cudaStream_t s) {
    compete<<<blocks(in.n), threads, 0, s>>>(in, slots, winners, k);
    collect<<<blocks(in.n * 2), threads, 0, s>>>(in, winners, k, ids->data(), count);
  });
  return b.with_selection({{ids->data(), size_t(n)}, ids});
}
} // namespace cudf_spark::ops

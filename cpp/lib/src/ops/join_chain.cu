/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "composite.cuh"
#include "hash.cuh"
#include <cuda/atomic>
#include <cudf_spark/ops/join_chain.hpp>
#include <cudf_spark/ops/subgraph_executor.hpp>
#include <stdexcept>

namespace cudf_spark::ops {
namespace {
using namespace detail;
using word = unsigned long long;
struct JoinFields {
  Keys tuple;
  __device__ bool read(int row, int& key) const
  {
    auto const& f = tuple.fields[0];
    if (tuple.size == 1 && f.type == id::INT32) {
      int r = f.row(row);
      if (r < 0) return false;
      key = f.get<int>(r);
      return true;
    }
    bool valid = true;
    key = tuple.hash(row, &valid);
    return valid;
  }
};
struct Index {
  JoinFields keys;
  int const* selection;
  int n;
  int* heads;
  int* next;
  __device__ unsigned bucket(int key) const { return unsigned(hash32(key)) % n; }
};
// Populate the bounded set in shared memory while clearing the Bloom buffer.
// Once overflow is known the rest of the grid can bypass all set probes.
__global__ void initialize(const __grid_constant__ Index index, BuildSideFilterStats* state)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < SparkBloomFilter::words) state->bloom.bits[i] = 0;
  if (blockIdx.x) return;
  __shared__ word entries[32];
  __shared__ int overflow;
  if (i < 32) entries[i] = ~word{0};
  if (i == 0) {
    state->minimum = INT_MAX;
    state->maximum = INT_MIN;
    state->non_nulls = 0;
    overflow = 0;
  }
  __syncthreads();
  if (i < index.n) {
    int row = physical(index.selection, i);
    int key;
    if (index.keys.read(row, key)) {
      word value = unsigned(key);
      unsigned h = hash64(key, 0);
      int j = 0;
      for (; j < 32; ++j) {
        auto old = atomicCAS(entries + ((h + j) & 31), ~word{0}, value);
        if (old == ~word{0} || old == value) break;
      }
      if (j == 32) atomicExch(&overflow, 1);
    }
  }
  __syncthreads();
  if (i < 32) state->small_in_values[i] = entries[i];
  if (i == 0) state->overflow = overflow;
}

__device__ void accumulate(BuildSideFilterStats* state, unsigned* bits, int key)
{
  unsigned h1 = hash64(key, 0);
  unsigned h2 = hash64(key, h1);
  for (unsigned j = 1; j <= 4; ++j) {
    unsigned h = h1 + j * h2;
    unsigned bit = ((h >> 31) ? ~h : h) % (SparkBloomFilter::words * 32);
    atomicOr(bits + ((bit / 32) ^ 1), 1u << ((bit % 32) ^ 24));
  }
  if (cuda::atomic_ref<int, cuda::thread_scope_device>(state->overflow)
          .load(cuda::memory_order_relaxed))
    return;
  word value = static_cast<unsigned>(key);
  for (int i = 0; i < 32; ++i) {
    auto& slot = state->small_in_values[(h1 + i) & 31];
    auto old =
        cuda::atomic_ref<word, cuda::thread_scope_device>(slot).load(cuda::memory_order_relaxed);
    if (old == ~word{0}) old = atomicCAS(&slot, ~word{0}, value);
    if (old == ~word{0} || old == value) return;
  }
  atomicExch(&state->overflow, 1);
}

template <bool insert, bool local>
__global__ void build(const __grid_constant__ Index index, BuildSideFilterStats* state)
{
  // For large builds merge a block-local Bloom array once, replacing random
  // global updates with coalesced word reductions.
  __shared__ unsigned partial[local ? SparkBloomFilter::words : 1];
  if constexpr (local) {
    for (int j = threadIdx.x; j < SparkBloomFilter::words; j += threads) partial[j] = 0;
    __syncthreads();
  }
  int lo = INT_MAX, hi = INT_MIN, count = 0;
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < unsigned(index.n);
       i += gridDim.x * blockDim.x) {
    int row = physical(index.selection, i);
    int key;
    if (!index.keys.read(row, key)) continue;
    if constexpr (insert) index.next[i] = atomicExch(index.heads + index.bucket(key), i);
    accumulate(state, local ? partial : state->bloom.bits, key);
    lo = min(lo, key);
    hi = max(hi, key);
    ++count;
  }
  __shared__ int minimum[8], maximum[8], valid[8];
  int warp = threadIdx.x / 32;
  int lane = threadIdx.x % 32;
  lo = __reduce_min_sync(~0u, lo);
  hi = __reduce_max_sync(~0u, hi);
  count = __reduce_add_sync(~0u, count);
  if (!lane) {
    minimum[warp] = lo;
    maximum[warp] = hi;
    valid[warp] = count;
  }
  __syncthreads();
  if constexpr (local) {
    for (int j = threadIdx.x; j < SparkBloomFilter::words; j += threads)
      atomicOr(state->bloom.bits + j, partial[j]);
  }
  if (threadIdx.x < 8) {
    lo = __reduce_min_sync(255, minimum[lane]);
    hi = __reduce_max_sync(255, maximum[lane]);
    count = __reduce_add_sync(255, valid[lane]);
    if (!lane) {
      atomicMin(&state->minimum, lo);
      atomicMax(&state->maximum, hi);
      atomicAdd(&state->non_nulls, count);
    }
  }
}

DeviceStats launch(Index index, ExecContext& c)
{
  DeviceStats result(1, c.stream, c.mr);
  auto s = c.stream.get();
  initialize<<<blocks(SparkBloomFilter::words), threads, 0, s>>>(index, result.data());
  if (index.n) {
    if (index.n >= 262144) {
      if (index.heads)
        build<true, true><<<128, threads, 0, s>>>(index, result.data());
      else
        build<false, true><<<128, threads, 0, s>>>(index, result.data());
    }
    else {
      if (index.heads)
        build<true, false><<<(blocks(index.n) + 3) / 4, threads, 0, s>>>(index, result.data());
      else
        build<false, false><<<(blocks(index.n) + 3) / 4, threads, 0, s>>>(index, result.data());
    }
  }
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  return result;
}

struct Probe {
  JoinFields key;
  int side;
  int n;
  int tables;
  int const* old_ids;
  __device__ int row(int t, int i) const { return old_ids ? old_ids[size_t(t) * n + i] : i; }
};
// Reserve exact output intervals before writing any row maps. The 64-bit
// counter detects a duplicate fanout exceeding the signed row limit.
template <bool emit>
__global__ void probe(const __grid_constant__ Index index, const __grid_constant__ Probe left,
                      word* total, int* starts, int count, int* output)
{
  int64_t const tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= static_cast<int64_t>(left.n)) return;
  int const i = static_cast<int>(tid);
  int r = left.row(left.side, i);
  int key;
  if (!left.key.read(r, key)) return;
  int64_t offset = emit ? static_cast<int64_t>(starts[i]) : 0LL;
  for (int j = index.heads[index.bucket(key)]; j != -1; j = index.next[j]) {
    int b = physical(index.selection, j);
    if (index.keys.tuple.compare(b, left.key.tuple, r) != 0) continue;
    if constexpr (emit) {
      if (offset >= 0 && offset < static_cast<int64_t>(count)) {
        for (int t = 0; t < left.tables; ++t)
          output[size_t(t) * count + static_cast<size_t>(offset)] = left.row(t, i);
        output[size_t(left.tables) * count + static_cast<size_t>(offset)] = b;
      }
    }
    ++offset;
  }
  if constexpr (!emit) {
    word const prev = atomicAdd(total, static_cast<word>(offset));
    starts[i]       = prev <= static_cast<word>(INT_MAX) ? static_cast<int>(prev) : INT_MAX;
  }
}
} // namespace

DeviceStats build_filter_stats(BatchView const& b, int key, ExecContext& c)
{
  return build_filter_stats(b, {&key, 1}, c);
}
DeviceStats build_filter_stats(BatchView const& b, std::span<int const> cols, ExecContext& c)
{
  return launch({{keys(b, cols, c)}, b.selection().indices.data(), b.num_rows(), nullptr, nullptr},
                c);
}

MemoryEstimate JoinChain::estimate(int n, int m)
{
  CUDF_EXPECTS(n >= 0 && m >= 0, "Negative row count");
  size_t bytes = n && m ? sizeof(word) + sizeof(int) * (size_t(n) + 2ull * m) : 0;
  return {bytes, bytes, sizeof(BuildSideFilterStats), false};
}
JoinResult JoinChain::run(BatchView const& first, std::span<JoinStep const> steps, ExecContext& c)
{
  JoinResult result{first.num_rows(), {first}, nullptr, {}};
  for (auto const& step : steps) {
    auto const& b = step.build;
    int side = step.probe_table;
    CUDF_EXPECTS(side >= 0 && size_t(side) < result.sources.size(), "Invalid join dependency");
    auto right = keys(b, step.build_key.columns, c);
    Probe left{{keys(result.sources[side], step.probe_key.columns, c)},
               side,
               result.count,
               int(result.sources.size()),
               result.row_ids ? result.row_ids->data() : first.selection().indices.data()};
    left.key.tuple.check(right);
    auto m = b.num_rows();
    auto plan = estimate(left.n, m);
    auto join = [&](cudf::device_span<std::byte> scratch, ExecContext& ctx) {
      if (!m || !left.n) {
        result.filters.push_back(build_filter_stats(b, step.build_key.columns, ctx));
        result.count = 0;
        result.row_ids.reset();
        return;
      }
      auto total = reinterpret_cast<word*>(scratch.data());
      auto heads = reinterpret_cast<int*>(total + 1);
      Index index{{right}, b.selection().indices.data(), m, heads, heads + m};
      auto starts = index.next + m;
      auto s = ctx.stream.get();
      CUDF_CUDA_TRY(cudaMemsetAsync(total, 0, sizeof(word), s));
      CUDF_CUDA_TRY(cudaMemsetAsync(heads, 255, sizeof(int) * m, s));
      result.filters.push_back(launch(index, ctx));
      probe<false><<<blocks(left.n), threads, 0, s>>>(index, left, total, starts, 0, nullptr);
      word matches = 0;
      CUDF_CUDA_TRY(cudaMemcpyAsync(&matches, total, sizeof(word), cudaMemcpyDeviceToHost, s));
      ctx.stream.sync();
      CUDF_EXPECTS(matches <= static_cast<word>(INT_MAX),
                   "Join result too large",
                   std::overflow_error);
      result.count = static_cast<int>(matches);
      auto ids = std::make_shared<rmm::device_uvector<int>>(matches * (left.tables + 1), ctx.stream,
                                                            ctx.mr);
      if (matches) {
        probe<true><<<blocks(left.n), threads, 0, s>>>(index, left, total, starts, result.count,
                                                       ids->data());
        CUDF_CUDA_TRY(cudaPeekAtLastError());
      }
      result.row_ids = std::move(ids);
    };
    SubgraphNode node{plan.min_scratch_bytes, plan.estimated_output_bytes, join};
    SubgraphExecutor::execute({&node, 1}, c);
    result.sources.push_back(b);
  }
  return result;
}
SelectionVector JoinResult::selection(int table) const
{
  CUDF_EXPECTS(table >= 0 && size_t(table) < sources.size(), "Invalid source");
  if (!count) return {};
  if (!row_ids) return sources[table].selection();
  return {{row_ids->data() + size_t(table) * count, size_t(count)}, row_ids};
}
} // namespace cudf_spark::ops

/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_buffer.hpp>

#include <cub/block/block_scan.cuh>
#include <cuda/atomic>

#include <cudf_spark/ops/partial_stage.hpp>

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace cudf_spark::ops {
namespace {
constexpr int max_keys = 8;
using index            = cudf::size_type;

struct Slot {
  union {
    unsigned long long sum;
    struct {
      index start;
      index output;
    } window;
  };
  index representative;  // logical row + 1, zero means empty
  index count;
};

struct alignas(64) Header {
  index groups;
  index inputs;
  index outputs;
  index overflow;
  index nulls[max_keys + 1];
  unsigned maxima[2];
  index invalid_selection;
};

struct Layout {
  unsigned slots;
  MemoryEstimate estimate;
};

Layout layout(PartialStage const& stage, index rows)
{
  bool const window = stage.op == PartialOp::WINDOW_TOP_K;
  if (rows < 0 || stage.max_groups <= 0 || stage.keys.empty() || stage.keys.size() > max_keys ||
      (window ? (stage.k < 1 || stage.k > 100)
              : (stage.k != 0 ||
                 (stage.op != PartialOp::PRE_EXPAND && stage.op != PartialOp::PRE_JOIN)))) {
    throw std::invalid_argument("Invalid partial stage shape, group bound or window limit");
  }
  if (rows == 0) { return {}; }

  auto const groups = std::min(rows, stage.max_groups);
  auto const slots  = std::bit_ceil(static_cast<unsigned>(groups)) * 2u;
  if (slots == 0 || (window && slots > 0x7fffffffu)) {
    throw std::length_error("Group bound exceeds hash capacity");
  }
  auto const bytes = sizeof(Header) + slots * sizeof(Slot) + (window ? rows * sizeof(index) : 0);
  auto const outputs =
    window ? std::min<std::size_t>(rows, static_cast<std::size_t>(groups) * stage.k) * sizeof(index)
           : groups * (stage.keys.size() * sizeof(index) + 2 * sizeof(int64_t)) +
               (stage.keys.size() + 1) * cudf::bitmask_allocation_size_bytes(groups);
  return {slots, {bytes, bytes, outputs, false}};
}
}  // namespace

MemoryEstimate ScratchEstimator::operator()(PartialStage const& stage, index rows) const
{
  return layout(stage, rows).estimate;
}

namespace {
template <typename T>
struct Input {
  T const* data;
  cudf::bitmask_type const* mask;
  unsigned offset;

  __device__ bool valid(index i) const
  {
    auto bit = offset + i;
    return !mask || (mask[bit / 32] & (1u << (bit % 32)));
  }
};

struct Batch {
  Input<index> keys[max_keys];
  Input<int64_t> value;
  index const* selection;
  index rows;
  index base_rows;
  int width;

  __device__ index physical(index i) const { return selection ? selection[i] : i; }
};

template <typename T>
Input<T> input_column(BatchView const& batch, index col, LogicalKind kind)
{
  if (col < 0 || col >= batch.num_columns()) { throw std::out_of_range("Invalid column index"); }
  auto const& handle = batch.columns()[col];
  auto const view    = handle.flat_view();
  if (handle.encoding() != ColumnEncoding::FLAT || handle.logical_type().kind != kind ||
      view.type() != handle.logical_type().to_physical_cudf_type() ||
      view.size() != batch.physical_base_rows()) {
    throw std::invalid_argument(
      "Expected flat INT32 keys and flat INT64 measure matching batch size");
  }
  return {view.data<T>(), view.null_mask(), static_cast<unsigned>(view.offset())};
}

struct Workspace {
  Header* header;
  Slot* table;
  unsigned slots;
  index* ids;
};

// Publish only the index of an immutable input tuple. Readers never need to
// wait for another lane to finish writing keys or initializing accumulators.
template <bool insert>
__device__ Slot* probe(Batch const& b, Workspace w, index logical)
{
  auto row = b.physical(logical);
  if (insert && b.selection && static_cast<unsigned>(row) >= static_cast<unsigned>(b.base_rows)) {
    atomicExch(&w.header->invalid_selection, 1);
    return nullptr;
  }
  unsigned hash = 0;
  for (int j = 0; j < b.width; ++j) {
    auto key = b.keys[j];
    auto x   = key.valid(row) ? static_cast<unsigned>(key.data[row]) : 0x89abcdefu;
    hash     = (hash ^ x) * 0x9e3779b1u;
    hash ^= hash >> 16;
  }
  for (unsigned step = 0; step < w.slots; ++step) {
    // Stop long probe chains once an underestimated group bound is certain.
    if (insert && step == 32 && atomicAdd(&w.header->groups, 0) > w.slots / 2) {
      atomicExch(&w.header->overflow, 1);
      return nullptr;
    }
    auto& slot = w.table[(hash + step) & (w.slots - 1)];
    cuda::atomic_ref<index, cuda::thread_scope_device> rep(slot.representative);
    index id = rep.load(cuda::memory_order_relaxed);
    if (insert && !id && rep.compare_exchange_strong(id, logical + 1, cuda::memory_order_relaxed)) {
      atomicAdd(&w.header->groups, 1);
      return &slot;
    }
    if (!id) { break; }
    auto other = b.physical(id - 1);
    bool match = true;
    for (int j = 0; j < b.width; ++j) {
      auto key   = b.keys[j];
      bool valid = key.valid(row);
      if (valid != key.valid(other) || (valid && key.data[row] != key.data[other])) {
        match = false;
        break;
      }
    }
    if (match) { return &slot; }
  }
  atomicExch(&w.header->overflow, 1);
  return nullptr;
}

constexpr unsigned threads = 256;

// Compute the domain on the device. Negative keys cast to large unsigned
// values and use the general hash path. Store per-column maxima in the header.
template <int width>
__global__ void key_bounds(Batch b, Header* header)
{
  unsigned maxima[width]{};
  for (auto i = blockIdx.x * threads + threadIdx.x; i < b.rows; i += gridDim.x * threads) {
#pragma unroll
    for (int j = 0; j < width; ++j) {
      maxima[j] = max(maxima[j], unsigned(b.keys[j].data[i]));
    }
  }
#pragma unroll
  for (int j = 0; j < width; ++j) {
    auto x = maxima[j];
    for (int delta = 16; delta; delta /= 2) {
      x = max(x, __shfl_down_sync(0xffffffff, x, delta));
    }
    if ((threadIdx.x & 31) == 0) { atomicMax(header->maxima + j, x); }
  }
}

__device__ bool dense(Workspace w)
{
  auto x = w.header->maxima[0];
  auto y = w.header->maxima[1];
  return x < w.slots && y < w.slots && (uint64_t(x) + 1) * (uint64_t(y) + 1) <= w.slots;
}

template <bool window, int width = 0>
__global__ void reduce_rows(Batch b, Workspace w)
{
  auto const i = blockIdx.x * threads + threadIdx.x;
  if (i >= b.rows) { return; }
  // If the full Cartesian domain fits, mixed-radix indexing is a perfect
  // hash. Only the first writer records a representative for key projection.
  if (width && dense(w)) {
    unsigned key = b.keys[0].data[i];
    if constexpr (width == 2) { key = key * (w.header->maxima[1] + 1) + b.keys[1].data[i]; }
    auto& entry = w.table[key];
    if constexpr (!window) {
      atomicAdd(&entry.sum, static_cast<unsigned long long>(b.value.data[i]));
    }
    if (atomicAdd(&entry.count, 1) == 0) {
      entry.representative = i + 1;
      atomicAdd(&w.header->groups, 1);
    }
    return;
  }
  auto* slot = probe<true>(b, w, i);
  if (!slot) { return; }
  if constexpr (window) {
    atomicAdd(&slot->count, 1);
  } else {
    auto row = width ? i : b.physical(i);
    if (width || b.value.valid(row)) {
      atomicAdd(&slot->sum, static_cast<unsigned long long>(b.value.data[row]));
      atomicAdd(&slot->count, 1);
    }
  }
}

// Reserve disjoint input and output ranges for each window partition, or
// count output nulls for exact cuDF metadata before allocating aggregate columns.
__global__ void prepare(Batch b, Workspace w, index k)
{
  auto const i = blockIdx.x * threads + threadIdx.x;
  if (i >= w.slots) { return; }
  auto& slot = w.table[i];
  if (!slot.representative) { return; }
  if (k) {
    slot.window.start  = atomicAdd(&w.header->inputs, slot.count);
    slot.window.output = atomicAdd(&w.header->outputs, min(k, slot.count));
    slot.count         = 0;
  } else {
    auto row = b.physical(slot.representative - 1);
    for (int j = 0; j < b.width; ++j) {
      if (!b.keys[j].valid(row)) { atomicAdd(w.header->nulls + j, 1); }
    }
    if (!slot.count) { atomicAdd(w.header->nulls + b.width, 1); }
  }
}

struct Result {
  index* keys[max_keys];
  int64_t* sum;
  int64_t* count;
  cudf::bitmask_type* masks[max_keys + 1];

  __device__ void set_valid(index j, index row) const
  {
    if (masks[j]) { atomicOr(masks[j] + row / 32, 1u << (row % 32)); }
  }
};

__global__ void emit_groups(Batch b, Workspace w, Result out)
{
  auto const i = blockIdx.x * threads + threadIdx.x;
  if (i >= w.slots) { return; }
  auto const& slot = w.table[i];
  if (!slot.representative) { return; }
  auto row = b.physical(slot.representative - 1);
  auto pos = atomicAdd(&w.header->outputs, 1);
  for (int j = 0; j < b.width; ++j) {
    bool valid       = b.keys[j].valid(row);
    out.keys[j][pos] = valid ? b.keys[j].data[row] : 0;
    if (valid) { out.set_valid(j, pos); }
  }
  out.sum[pos]   = static_cast<int64_t>(slot.sum);
  out.count[pos] = slot.count;
  if (slot.count) { out.set_valid(b.width, pos); }
}

template <bool flat>
__global__ void scatter(Batch b, Workspace w)
{
  auto const i = blockIdx.x * threads + threadIdx.x;
  if (i >= b.rows) { return; }
  auto* slot = flat && dense(w) ? w.table + b.keys[0].data[i] : probe<false>(b, w, i);
  if (slot) { w.ids[slot->window.start + atomicAdd(&slot->count, 1)] = i; }
}

// Lexicographic order on three unsigned words. INT64_MIN and null share a
// score code. The high bit of the position puts all nulls after INT64_MIN.
struct Rank {
  unsigned words[3];
  __device__ bool matches(Rank prefix, Rank mask) const
  {
    return (words[0] & mask.words[0]) == prefix.words[0] &&
           (words[1] & mask.words[1]) == prefix.words[1] &&
           (words[2] & mask.words[2]) == prefix.words[2];
  }
};

__device__ Rank rank_of(Batch const& b, index i)
{
  auto row   = b.physical(i);
  bool valid = b.value.valid(row);
  auto score = valid ? (static_cast<uint64_t>(b.value.data[row]) ^ 0x7fffffffffffffffULL) : ~0ULL;
  return {{unsigned(score >> 32), unsigned(score), unsigned(i) | (valid ? 0u : 0x80000000u)}};
}

// MSD radix selection. Emit entire winning bins and refine just the bin
// straddling k. No permutation by score, sort or fixed partition size limit.
__global__ void select_k(Batch b, Workspace w, index k, index* selected)
{
  auto const& slot = w.table[blockIdx.x];
  if (!slot.representative) { return; }
  auto const n    = unsigned(slot.count);
  auto const* ids = w.ids + slot.window.start;
  auto* output    = selected + slot.window.output;
  auto const lane = threadIdx.x;
  if (n <= k) {
    if (lane < n) { output[lane] = b.physical(ids[lane]); }
    return;
  }

  using Scan = cub::BlockScan<index, threads>;
  __shared__ typename Scan::TempStorage temp;
  __shared__ index bins[threads];
  __shared__ unsigned boundary;
  __shared__ index written;
  if (lane == 0) { written = 0; }
  constexpr unsigned cache_size = 3072;
  __shared__ Rank cache[cache_size];
  for (auto t = lane; t < n && t < cache_size; t += threads) {
    cache[t] = rank_of(b, ids[t]);
  }
  Rank prefix{}, mask{};
  for (unsigned pass = 0; pass < 12; ++pass) {
    unsigned word  = pass / 4;
    unsigned shift = 24 - 8 * (pass % 4);
    bins[lane]     = 0;
    __syncthreads();
    for (auto t = lane; t < n; t += threads) {
      auto rank = t < cache_size ? cache[t] : rank_of(b, ids[t]);
      if (rank.matches(prefix, mask)) { atomicAdd(bins + ((rank.words[word] >> shift) & 255), 1); }
    }
    __syncthreads();
    auto count = bins[lane];
    index before;
    Scan(temp).ExclusiveSum(count, before);
    auto remaining = k - written;
    if (before < remaining && before + count >= remaining) {
      boundary = lane + unsigned(before + count == remaining);
    }
    __syncthreads();
    auto cut = boundary;
    for (auto t = lane; t < n; t += threads) {
      auto rank = t < cache_size ? cache[t] : rank_of(b, ids[t]);
      if (rank.matches(prefix, mask) && ((rank.words[word] >> shift) & 255) < cut) {
        output[atomicAdd(&written, 1)] = b.physical(ids[t]);
      }
    }
    __syncthreads();
    if (written == k) { return; }
    mask.words[word] |= 255u << shift;
    prefix.words[word] |= cut << shift;
  }
}

class Reservation {
 public:
  Reservation(ExecContext& ctx, MemoryEstimate est)
    : context(ctx),
      bytes(ctx.reservation_hook ? ctx.reservation_hook->reserve(est, ctx.stream)
                                 : est.min_scratch_bytes)
  {
    if (bytes < est.min_scratch_bytes) {
      ctx.reservation_hook->release(bytes, ctx.stream);
      throw std::bad_alloc{};
    }
    if (ctx.telemetry) {
      auto& peak = ctx.telemetry->peak_reserved_bytes;
      peak       = std::max<uint64_t>(peak, bytes);
    }
  }
  Reservation(Reservation const&)            = delete;
  Reservation& operator=(Reservation const&) = delete;
  ~Reservation()
  {
    if (context.reservation_hook) { context.reservation_hook->release(bytes, context.stream); }
  }

 private:
  ExecContext& context;
  std::size_t bytes;
};

unsigned blocks(unsigned n) { return (n + threads - 1) / threads; }

BatchView aggregate_output(Batch const& b, Workspace w, Header const& meta, ExecContext& ctx)
{
  std::vector<ColumnHandle> columns;
  Result out{};
  for (int j = 0; j < b.width + 2; ++j) {
    auto const nulls = j <= b.width ? meta.nulls[j] : 0;
    LogicalType type{j < b.width ? LogicalKind::INT32 : LogicalKind::INT64, j <= b.width};
    auto col =
      cudf::make_numeric_column(type.to_physical_cudf_type(),
                                meta.groups,
                                nulls ? cudf::mask_state::ALL_NULL : cudf::mask_state::UNALLOCATED,
                                ctx.stream,
                                ctx.mr);
    auto view = col->mutable_view();
    if (j < b.width) {
      out.keys[j] = view.data<index>();
    } else if (j == b.width) {
      out.sum = view.data<int64_t>();
    } else {
      out.count = view.data<int64_t>();
    }
    if (nulls) { out.masks[j] = view.null_mask(); }
    col->set_null_count(nulls);
    columns.push_back(ColumnHandle::from_owned_column(type, std::move(col)));
  }
  if (meta.groups) {
    emit_groups<<<blocks(w.slots), threads, 0, ctx.stream.get()>>>(b, w, out);
    CUDF_CUDA_TRY(cudaPeekAtLastError());
  }
  return {meta.groups, std::move(columns)};
}
}  // namespace

BatchView execute_partial(BatchView const& input, PartialStage const& stage, ExecContext& ctx)
{
  auto const [slots, est] = layout(stage, input.num_rows());
  bool window             = stage.op == PartialOp::WINDOW_TOP_K;
  if (!window && ctx.default_eval_mode != EvalMode::LEGACY) {
    throw std::invalid_argument("Partial SUM requires legacy arithmetic");
  }
  Batch b{};
  b.rows      = input.num_rows();
  b.base_rows = input.physical_base_rows();
  b.width     = static_cast<int>(stage.keys.size());
  b.selection = input.selection().is_trivial() ? nullptr : input.selection().indices.data();
  b.value     = input_column<int64_t>(input, stage.value, LogicalKind::INT64);
  for (int j = 0; j < b.width; ++j) {
    b.keys[j] = input_column<index>(input, stage.keys[j], LogicalKind::INT32);
  }
  if (!b.rows) { return window ? input : aggregate_output(b, {}, {}, ctx); }

  Reservation reservation(ctx, est);
  auto stream = ctx.stream.get();
  rmm::device_buffer arena(est.min_scratch_bytes, ctx.stream, ctx.mr);
  auto* header = static_cast<Header*>(arena.data());
  auto* table  = reinterpret_cast<Slot*>(header + 1);
  Workspace w{header, table, slots, reinterpret_cast<index*>(table + slots)};
  CUDF_CUDA_TRY(cudaMemsetAsync(header, 0, sizeof(Header) + slots * sizeof(Slot), stream));
  bool flat       = !b.selection && !b.keys[0].mask && !b.value.mask;
  bool use_bounds = flat && (b.width == 1 || (!window && b.width == 2 && !b.keys[1].mask));
  if (use_bounds) {
    auto grid = std::min(blocks(b.rows), 2048u);
    if (b.width == 1) {
      key_bounds<1><<<grid, threads, 0, stream>>>(b, header);
    } else {
      key_bounds<2><<<grid, threads, 0, stream>>>(b, header);
    }
  }
  if (window && use_bounds) {
    reduce_rows<true, 1><<<blocks(b.rows), threads, 0, stream>>>(b, w);
  } else if (window) {
    reduce_rows<true><<<blocks(b.rows), threads, 0, stream>>>(b, w);
  } else if (use_bounds && b.width == 1) {
    reduce_rows<false, 1><<<blocks(b.rows), threads, 0, stream>>>(b, w);
  } else if (use_bounds) {
    reduce_rows<false, 2><<<blocks(b.rows), threads, 0, stream>>>(b, w);
  } else {
    reduce_rows<false><<<blocks(b.rows), threads, 0, stream>>>(b, w);
  }
  prepare<<<blocks(slots), threads, 0, stream>>>(b, w, stage.k);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  Header meta;
  CUDF_CUDA_TRY(cudaMemcpyAsync(&meta, header, sizeof(meta), cudaMemcpyDeviceToHost, stream));
  ctx.stream.sync();
  if (meta.invalid_selection) { throw std::out_of_range("Invalid selection row"); }
  if (meta.overflow || meta.groups > stage.max_groups) {
    throw std::overflow_error("Partial stage exceeded distinct group bound");
  }
  if (ctx.telemetry) {
    ctx.telemetry->rows_in += b.rows;
    ctx.telemetry->rows_out += window ? meta.outputs : meta.groups;
    ctx.telemetry->kernel_launches += (window ? 4 : 3) + use_bounds;
  }
  if (!window) { return aggregate_output(b, w, meta, ctx); }

  auto ids = std::make_shared<rmm::device_uvector<index>>(meta.outputs, ctx.stream, ctx.mr);
  if (use_bounds) {
    scatter<true><<<blocks(b.rows), threads, 0, stream>>>(b, w);
  } else {
    scatter<false><<<blocks(b.rows), threads, 0, stream>>>(b, w);
  }
  select_k<<<slots, threads, 0, stream>>>(b, w, stage.k, ids->data());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  return input.with_selection({cudf::device_span<index const>{ids->data(), ids->size()}, ids});
}

}  // namespace cudf_spark::ops

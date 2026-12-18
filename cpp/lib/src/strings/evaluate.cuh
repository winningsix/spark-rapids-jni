// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf_spark/strings.hpp>
#include <cudf/version_config.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/functional.h>
#include <thrust/scan.h>
#include <stdexcept>

namespace cudf_spark::evaluate
{
using Mask = cudf::bitmask_type;
using Id = cudf::type_id;

inline auto allocate_chars(size_t bytes, ExecContext& ctx)
{
#if CUDF_VERSION_LT(27, 2, 0)
  return rmm::device_buffer(bytes, ctx.stream, ctx.mr);
#else
  return cuda::device_buffer<char>(ctx.stream, ctx.mr, bytes, cuda::no_init);
#endif
}

inline void require(bool ok, char const* msg)
{
  if (!ok)
    throw std::invalid_argument(msg);
}

__device__ inline bool valid(Mask const* bits, int i)
{
  return !bits || ((bits[i / 32] >> (i % 32)) & 1u);
}

struct Input {
  int rows{}, offset{}, keys{}, index_offset{};
  Mask const* mask{};
  Mask const* index_mask{};
  void const* indices{};
  int index_bytes{};
  bool const* constant{};
  void const* values{};
  void const* offsets{};
  bool large{};
  int bytes{};
  Utf8View const* views{};

  bool cacheable() const { return indices && keys && keys <= rows / 2; }

  __device__ int key(int i) const
  {
    if (!indices)
      return i;
    i += index_offset;
    if (!valid(index_mask, i))
      return -1;
    int k = index_bytes == 4   ? static_cast<int32_t const*>(indices)[i]
            : index_bytes == 2 ? static_cast<int16_t const*>(indices)[i]
                               : static_cast<int8_t const*>(indices)[i];
    return k >= 0 && k < keys ? k : -1;
  }

  __device__ int position(int i) const
  {
    if (constant)
      return *constant ? 0 : -1;
    int k = key(i);
    return k >= 0 && valid(mask, k + offset) ? k + offset : -1;
  }

  __device__ Utf8View string(int i) const
  {
    int k = position(i);
    if (k < 0)
      return {nullptr, -1};
    if (views)
      return views[k];
    auto chars = static_cast<char const*>(values);
    if (constant)
      return {chars, bytes};
    auto small = static_cast<int32_t const*>(offsets);
    auto big = static_cast<int64_t const*>(offsets);
    int64_t begin = large ? big[k] : small[k];
    int64_t end = large ? big[k + 1] : small[k + 1];
    return {chars ? chars + begin : nullptr, static_cast<int>(end - begin)};
  }

  template <typename T>
  __device__ T get(int k) const
  {
    return static_cast<T const*>(values)[k];
  }
};

template <class Scalar>
inline void const* scalar_data(cudf::scalar const& s)
{
  return dynamic_cast<Scalar const&>(s).data();
}

inline Input input(ColumnHandle const& h, ExecContext& ctx, int64_t* dictionary_bytes = nullptr)
{
  Input r{};
  r.rows = h.size();
  require(r.rows >= 0, "Negative row count");
  auto type = h.logical_type().to_physical_cudf_type();
  if (h.encoding() == ColumnEncoding::CONSTANT) {
    auto const& s = h.constant_scalar();
    require(s.type() == type, "Unexpected scalar type");
    r.constant = s.validity_data();
    switch (type.id()) {
      case Id::STRING: {
        auto const& v = dynamic_cast<cudf::string_scalar const&>(s);
        r.values = v.data();
        r.bytes = v.size();
        break;
      }
      case Id::INT8:
        r.values = scalar_data<cudf::numeric_scalar<int8_t>>(s);
        break;
      case Id::INT16:
        r.values = scalar_data<cudf::numeric_scalar<int16_t>>(s);
        break;
      case Id::INT32:
        r.values = scalar_data<cudf::numeric_scalar<int32_t>>(s);
        break;
      case Id::INT64:
        r.values = scalar_data<cudf::numeric_scalar<int64_t>>(s);
        break;
      case Id::FLOAT32:
        r.values = scalar_data<cudf::numeric_scalar<float>>(s);
        break;
      case Id::FLOAT64:
        r.values = scalar_data<cudf::numeric_scalar<double>>(s);
        break;
      case Id::DECIMAL32:
        r.values = scalar_data<cudf::fixed_point_scalar<numeric::decimal32>>(s);
        break;
      case Id::DECIMAL64:
        r.values = scalar_data<cudf::fixed_point_scalar<numeric::decimal64>>(s);
        break;
      case Id::DECIMAL128:
        r.values = scalar_data<cudf::fixed_point_scalar<numeric::decimal128>>(s);
        break;
      case Id::TIMESTAMP_DAYS:
        r.values = scalar_data<cudf::timestamp_scalar<cudf::timestamp_D>>(s);
        break;
      case Id::TIMESTAMP_MICROSECONDS:
        r.values = scalar_data<cudf::timestamp_scalar<cudf::timestamp_us>>(s);
        break;
      default:
        throw std::invalid_argument("Unsupported scalar");
    }
    return r;
  }
  cudf::column_view values, ids;
  if (h.encoding() == ColumnEncoding::DICTIONARY) {
    ids = h.dict_indices();
    require(h.dict_values().encoding() == ColumnEncoding::FLAT, "Expected flat dictionary keys");
    values = h.dict_values().flat_view();
  } else {
    require(h.encoding() == ColumnEncoding::FLAT, "Materialize deferred input first");
    values = h.flat_view();
    if (values.type().id() == Id::DICTIONARY32) {
      // make_empty_column(DICTIONARY32) has no children to annotate or read.
      if (values.is_empty() && values.num_children() == 0)
        return r;
      cudf::dictionary_column_view d(values);
      ids = d.get_indices_annotated();
      values = d.keys();
    }
  }
  if (ids.size()) {
    auto id = ids.type().id();
    require(id == Id::INT8 || id == Id::INT16 || id == Id::INT32, "Invalid dictionary index type");
    r.index_bytes = id == Id::INT32 ? 4 : id == Id::INT16 ? 2 : 1;
    r.indices = ids.head();
    r.index_mask = ids.null_mask();
    r.index_offset = ids.offset();
    r.keys = values.size();
  }
  require(values.type() == type, "Column and logical type disagree");
  r.offset = values.offset();
  r.mask = values.null_mask();
  r.values = values.head();
  if (type.id() == Id::STRING && values.size()) {
    cudf::strings_column_view s(values);
    r.values = s.chars_begin(ctx.stream);
    auto offsets = s.offsets();
    r.offsets = offsets.head();
    r.large = offsets.type().id() == Id::INT64;
    if (dictionary_bytes && r.indices && !r.large)
      *dictionary_bytes = s.chars_size(ctx.stream);
  }
  return r;
}

inline Input strings(StringInput const& h, ExecContext& ctx, int64_t* dictionary_bytes = nullptr)
{
  if (auto v = std::get_if<StringViews>(&h)) {
    require(
        v->size >= 0 && v->offset >= 0 && v->offset <= INT32_MAX - v->size && (v->data || !v->size),
        "Invalid string view range");
    Input r{};
    r.rows = v->size;
    r.views = v->data;
    r.offset = v->offset;
    r.mask = v->validity;
    return r;
  }
  auto const& col = std::get<ColumnHandle>(h);
  require(col.logical_type().kind == LogicalKind::STRING, "Expected strings");
  return input(col, ctx, dictionary_bytes);
}

struct Status {
  int nulls = 0;
  int first = INT32_MAX;
};

template <class T>
struct Result {
  T value{};
  bool present = false;
  bool error = false;
};

template <class T, class Op>
__global__ void evaluate_rows(int n, Mask const* active, T* data, Mask* mask, Status* status, Op op)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  Result<T> value{};
  if (i < n && valid(active, i))
    value = op(i);
  if (i < n)
    data[i] = value.present ? value.value : T{};
  // Only the first failing lane in each warp can be the first logical error.
  unsigned errors = __ballot_sync(0xffffffff, value.error);
  if (errors && i % 32 == __ffs(errors) - 1)
    atomicMin(&status->first, i);
  unsigned bits = __ballot_sync(0xffffffff, value.present);
  if (i < n && i % 32 == 0)
    mask[i / 32] = bits;
  int missing = __syncthreads_count(i < n && !value.present);
  if (threadIdx.x == 0 && missing)
    atomicAdd(&status->nulls, missing);
}

inline int blocks(int n) { return 1 + (n - 1) / 256; }

template <class T, class Op>
Status launch(int n, ActiveRowMask active, T* data, Mask* mask, ExecContext& ctx, Op op)
{
  require(active.all_active || (active.num_rows == n && active.bitmask), "Invalid active mask");
  auto s = ctx.stream;
  Status status;
  rmm::device_uvector<Status> device(1, s, ctx.mr);
  device.set_element_async(0, status, s);
  evaluate_rows<<<blocks(n), 256, 0, s.get()>>>(n, active.all_active ? nullptr : active.bitmask,
                                                data, mask, device.data(), op);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  status = device.element(0, s);
  if (status.first != INT32_MAX && ctx.default_eval_mode == EvalMode::ANSI)
    throw cudf_spark_jni::exception_with_row_index(status.first);
  if (ctx.telemetry) {
    ctx.telemetry->rows_in += n;
    ctx.telemetry->rows_out += n;
    ++ctx.telemetry->kernel_launches;
  }
  return status;
}

template <class T, class Op>
ColumnHandle fixed(int n, LogicalKind kind, ActiveRowMask active, ExecContext& ctx, Op op)
{
  LogicalType type{kind};
  auto col = cudf::make_fixed_width_column(type.to_physical_cudf_type(), n,
                                           cudf::mask_state::UNINITIALIZED, ctx.stream, ctx.mr);
  if (n) {
    auto v = col->mutable_view();
    auto status = launch(n, active, static_cast<T*>(v.head()), v.null_mask(), ctx, op);
    col->set_null_count(status.nulls);
  }
  return ColumnHandle::from_owned_column(type, std::move(col));
}

template <class T, class Op>
__global__ void evaluate_keys(Op op, int n, T* out)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = op(i);
}

// The caller projects each varying operand onto the same key space.
template <class T, class Op>
rmm::device_uvector<T> cache_keys(ExecContext& ctx, Op op, int n)
{
  rmm::device_uvector<T> cache(n, ctx.stream, ctx.mr);
  evaluate_keys<<<blocks(n), 256, 0, ctx.stream.get()>>>(op, n, cache.data());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  if (ctx.telemetry) {
    ++ctx.telemetry->dict_fastpath_hits;
    ++ctx.telemetry->kernel_launches;
  }
  return cache;
}

template <class T, class Op>
rmm::device_uvector<T> cache_keys(ExecContext& ctx, Op op)
{
  op.col.indices = nullptr;
  return cache_keys<T>(ctx, op, op.col.keys);
}

// Cache errors along with results so unused keys and inactive rows cannot throw.
template <class T, class Op>
ColumnHandle gather_by_key(LogicalKind kind, ActiveRowMask active, ExecContext& ctx, Input col,
                           Op key_op)
{
  auto cache = cache_keys<Result<T>>(ctx, key_op, col.keys);
  return fixed<T>(col.rows, kind, active, ctx,
                  [col, results = cache.data()] __device__(int i) -> Result<T> {
                    auto k = col.key(i);
                    return k < 0 ? Result<T>{} : results[k];
                  });
}

template <class T, class Op>
ColumnHandle by_key(LogicalKind kind, ActiveRowMask active, ExecContext& ctx, Op op)
{
  auto col = op.col;
  if (!col.cacheable())
    return fixed<T>(col.rows, kind, active, ctx, op);
  op.col.indices = nullptr;
  return gather_by_key<T>(kind, active, ctx, col, op);
}

// Packed loads read two adjacent words even when the shift is zero.
// All key caches need initialized padding beyond the last key.
inline constexpr int cache_padding = sizeof(unsigned);

inline rmm::device_uvector<char> make_cache(int64_t bytes, ExecContext& ctx)
{
  rmm::device_uvector<char> cache(bytes + cache_padding, ctx.stream, ctx.mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(cache.data(), 0, cache.size(), ctx.stream.get()));
  return cache;
}

// Adjacent lanes copy successive words of one output string. A zero-width
// range in the scanned offsets skips null keys, null indices and inactive rows.
template <int copy_lanes, class Indices, class Keys>
__global__ void copy_cached(Indices col, Keys keys, int const* offsets, char* chars)
{
  int i = blockIdx.x * (blockDim.x / copy_lanes) + threadIdx.x / copy_lanes;
  if (i >= col.rows)
    return;
  int begin = offsets[i], n = offsets[i + 1] - begin;
  if (n) {
    auto src = keys.data(col.key(i));
    unsigned lane = threadIdx.x % copy_lanes;
    unsigned len = n;
    char* dest = chars + begin;
    // Disjoint, aligned output words with partial bytes at either end.
    // The source cache is padded to permit a final unaligned read.
    unsigned head = (-static_cast<unsigned>(begin)) & 3u;
    for (unsigned b = lane; b < head && b < len; b += copy_lanes)
      dest[b] = src[b];
    if (head >= len)
      return;
    unsigned j = head + 4 * lane;
#pragma unroll 2
    for (; j + 4 <= len; j += 4 * copy_lanes) {
      unsigned shift = reinterpret_cast<uintptr_t>(src + j) & 3u;
      auto words = reinterpret_cast<unsigned const*>(src + j - shift);
      *reinterpret_cast<unsigned*>(dest + j) = __funnelshift_r(words[0], words[1], 8 * shift);
    }
    unsigned tail = head + ((len - head) & ~3u);
    for (unsigned b = tail + lane; b < len; b += copy_lanes)
      dest[b] = src[b];
  }
}

// Scan into the final offsets. The caller supplies either a checked sum
// or plain addition when a bound on the expanded output is known.
template <class Indices, class Keys, class Sum>
ColumnHandle gather_strings(Indices col, Keys keys, ActiveRowMask active, ExecContext& ctx, Sum sum)
{
  require(col.rows < INT32_MAX, "Too many string offsets");
  auto s = ctx.stream;
  auto mask = cudf::create_null_mask(col.rows, cudf::mask_state::UNINITIALIZED, s, ctx.mr);
  auto offsets = cudf::make_numeric_column(cudf::data_type{Id::INT32}, col.rows + 1,
                                           cudf::mask_state::UNALLOCATED, s, ctx.mr);
  auto starts = offsets->mutable_view().template data<int>();
  CUDF_CUDA_TRY(cudaMemsetAsync(starts, 0, sizeof(int), s.get()));
  auto status = launch(col.rows, active, starts + 1, mask.data(), ctx,
                       [col, keys] __device__(int i) -> Result<int> {
                         auto k = col.key(i);
                         int n = k < 0 ? -1 : keys.size(k);
                         return {n, n >= 0};
                       });
  auto policy = rmm::exec_policy_nosync(s, ctx.mr);
  thrust::inclusive_scan(policy, starts, starts + col.rows + 1, starts, sum);
  int total;
  CUDF_CUDA_TRY(cudaMemcpyAsync(&total, starts + col.rows, sizeof(int), cudaMemcpyDeviceToHost,
                               s.get()));
  s.sync();
  if (total < 0)
    throw std::overflow_error("String output exceeds INT32 offsets");
  auto chars = allocate_chars(total, ctx);
  // For short outputs a four-lane group often leaves lanes idle. Use the
  // scanned byte count to select a group size without another device read.
  auto copy = [&]<int lanes>() {
    copy_cached<lanes><<<1 + (col.rows - 1) / (256 / lanes), 256, 0, s.get()>>>(
        col, keys, starts, static_cast<char*>(chars.data()));
  };
  if (total <= 16LL * col.rows)
    copy.template operator()<2>();
  else
    copy.template operator()<4>();
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  if (ctx.telemetry)
    ++ctx.telemetry->kernel_launches;
  return ColumnHandle::from_owned_column(
      {LogicalKind::STRING},
      cudf::make_strings_column(col.rows, std::move(offsets), std::move(chars), status.nulls,
                                std::move(mask)));
}

template <class Op>
__global__ void write_strings(int n, int64_t const* starts, int* offsets, char* chars, Op op)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    offsets[i] = static_cast<int>(starts[i]);
    if (starts[i + 1] > starts[i])
      op(i, chars + starts[i]);
  }
  if (i == 0)
    offsets[n] = static_cast<int>(starts[n]);
}

template <class Op>
ColumnHandle variable(int n, ActiveRowMask active, ExecContext& ctx, Op op)
{
  LogicalType type{LogicalKind::STRING};
  if (!n)
    return ColumnHandle::from_owned_column(type, cudf::make_empty_column(Id::STRING));
  require(n < INT32_MAX, "Too many string offsets");
  auto s = ctx.stream;
  auto mask = cudf::create_null_mask(n, cudf::mask_state::UNINITIALIZED, s, ctx.mr);
  rmm::device_uvector<int64_t> sizes(n + 1, s, ctx.mr);
  sizes.set_element_to_zero_async(0, s);
  auto status = launch(n, active, sizes.data() + 1, mask.data(), ctx,
                       [op] __device__(int i) -> Result<int64_t> { return op(i, nullptr); });
  auto policy = rmm::exec_policy_nosync(s, ctx.mr);
  thrust::inclusive_scan(policy, sizes.begin(), sizes.end(), sizes.begin());
  auto total = sizes.element(n, s);
  if (total > INT32_MAX)
    throw std::overflow_error("String output exceeds INT32 offsets");
  auto offsets = cudf::make_numeric_column(cudf::data_type{Id::INT32}, n + 1,
                                           cudf::mask_state::UNALLOCATED, s, ctx.mr);
  auto chars = allocate_chars(total, ctx);
  write_strings<<<blocks(n), 256, 0, s.get()>>>(
      n, sizes.data(), offsets->mutable_view().data<int>(), static_cast<char*>(chars.data()), op);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  if (ctx.telemetry)
    ++ctx.telemetry->kernel_launches;
  return ColumnHandle::from_owned_column(
      type, cudf::make_strings_column(n, std::move(offsets), std::move(chars), status.nulls,
                                      std::move(mask)));
}
}  // namespace cudf_spark::evaluate

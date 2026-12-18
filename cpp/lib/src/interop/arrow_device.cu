/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/version_config.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <rmm/device_uvector.hpp>

#include <thrust/scan.h>
#include <thrust/system/cuda/execution_policy.h>

#include <arrow/c/abi.h>
#include <cudf_spark/interop/arrow_device.hpp>

#include <charconv>
#include <cstring>

namespace cudf_spark {
namespace {
using Kind = LogicalKind;
using Mask = cudf::bitmask_type;

struct SchemaData {
  std::string format;
  std::string metadata;
  void append(std::string_view s)
  {
    int32_t n = s.size();
    metadata.append(reinterpret_cast<char const*>(&n), sizeof(n));
    metadata.append(s);
  }
};

std::string format(LogicalType const& t)
{
  switch (t.kind) {
    case Kind::BOOLEAN: return "b";
    case Kind::INT8: return "c";
    case Kind::INT16: return "s";
    case Kind::INT32: return "i";
    case Kind::INT64: return "l";
    case Kind::FLOAT32: return "f";
    case Kind::FLOAT64: return "g";
    case Kind::DATE32: return "tdD";
    case Kind::STRING: return t.prefer_string_view ? "vu" : "u";
    case Kind::TIMESTAMP_LTZ: return "tsu:UTC";
    case Kind::TIMESTAMP_NTZ: return "tsu:";
    case Kind::DECIMAL:
      CUDF_EXPECTS(t.precision > 0 && t.precision <= 38, "Bad decimal precision");
      return "d:" + std::to_string(t.precision) + "," + std::to_string(t.scale) + "," +
             std::to_string(t.precision <= 9    ? 32
                            : t.precision <= 18 ? 64
                                                : 128);
    default: CUDF_FAIL("Unsupported Arrow logical type");
  }
}

int parse_number(std::string_view s)
{
  int n;
  auto r = std::from_chars(s.data(), s.data() + s.size(), n);
  CUDF_EXPECTS(r.ec == std::errc{} && r.ptr == s.data() + s.size(), "Invalid numeric metadata");
  return n;
}

LogicalType parse(ArrowSchema const& schema)
{
  std::string_view f{schema.format};
  LogicalType t;
  t.nullable = schema.flags & ARROW_FLAG_NULLABLE;
  if (f.starts_with("d:")) {
    auto comma = f.find(',');
    auto end   = f.find(',', comma + 1);
    CUDF_EXPECTS(comma != f.npos, "Invalid decimal format");
    auto precision = parse_number(f.substr(2, comma - 2));
    auto scale     = parse_number(f.substr(comma + 1, end - comma - 1));
    CUDF_EXPECTS(precision >= 1 && precision <= 38 && scale >= -128 && scale <= 127,
                 "Invalid decimal");
    t.kind      = Kind::DECIMAL;
    t.precision = precision;
    t.scale     = scale;
    CUDF_EXPECTS(f == format(t) || (end == f.npos && precision > 18),
                 "Decimal storage width mismatch");
    return t;
  }
  t.prefer_string_view = f == "vu";
  for (auto k : {Kind::BOOLEAN,
                 Kind::INT8,
                 Kind::INT16,
                 Kind::INT32,
                 Kind::INT64,
                 Kind::FLOAT32,
                 Kind::FLOAT64,
                 Kind::DATE32,
                 Kind::STRING,
                 Kind::TIMESTAMP_LTZ,
                 Kind::TIMESTAMP_NTZ}) {
    t.kind = k;
    if (f != format(t)) continue;
    if (schema.metadata && (k == Kind::TIMESTAMP_NTZ || k == Kind::TIMESTAMP_LTZ)) {
      auto p      = schema.metadata;
      auto length = [&]() {
        int32_t n;
        std::memcpy(&n, p, 4);
        p += 4;
        CUDF_EXPECTS(n >= 0, "Bad metadata length");
        return n;
      };
      auto field = [&]() {
        auto n = length();
        std::string_view s(p, n);
        p += n;
        return s;
      };
      for (auto n = length(); n > 0; --n) {
        auto key   = field();
        auto value = field();
        if (key == "spark.tz_id") {
          auto id = parse_number(value);
          CUDF_EXPECTS(id >= 0 && id <= UINT16_MAX, "Invalid timezone ID");
          t.tz_id = id;
        }
      }
    }
    return t;
  }
  CUDF_FAIL("Unsupported Arrow format");
}

struct View {
  int32_t length;
  char prefix[4];
  int32_t buffer;
  int32_t offset;
};
static_assert(sizeof(View) == 16);

struct Export {
  ColumnHandle column;
  void const* buffers[4]{};
  std::unique_ptr<rmm::device_uvector<View>> views;
  std::unique_ptr<rmm::device_uvector<int64_t>> bytes;
  std::unique_ptr<rmm::device_uvector<Mask>> bits;
  cudaEvent_t ready{};
  ~Export()
  {
    if (ready) cudaEventDestroy(ready);
  }
};

struct Import {
  ArrowArray array{};
  ~Import()
  {
    if (array.release) array.release(&array);
  }
};

__device__ bool valid(Mask const* mask, int i) { return !mask || ((mask[i / 32] >> (i % 32)) & 1); }
__global__ void pack(bool const* data, Mask* out, int start, int end)
{
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  auto word  = __ballot_sync(~0u, i >= start && i < end && data[i]);
  if (i < end && i % 32 == 0) out[i / 32] = word;
}
__global__ void unpack(uint8_t const* bits, bool* out, int start, int n)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = (bits[(start + i) / 8] >> ((start + i) % 8)) & 1;
}

__global__ void make_views(int const* offsets,
                           char const* chars,
                           Mask const* mask,
                           int start,
                           int end,
                           View* views,
                           int64_t* bytes)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!i) *bytes = end ? offsets[end] : 0;
  if (i >= end) return;
  View v{};
  if (i >= start && valid(mask, i)) {
    int begin    = offsets[i];
    v.length     = offsets[i + 1] - begin;
    auto payload = reinterpret_cast<char*>(&v) + 4;
    int count    = v.length <= 12 ? v.length : 4;
    for (int j = 0; j < count; ++j)
      payload[j] = chars[begin + j];
    if (v.length > 12) v.offset = begin;
  }
  views[i] = v;
}

// Scan lengths once. The last prefix gives the exact byte allocation, including
// for slices and nulls. Invalid references poison the sum before any
// dereference.
__global__ void lengths(View const* views,
                        Mask const* mask,
                        int start,
                        int n,
                        int64_t* sizes,
                        int buffers,
                        int64_t const* bytes,
                        char const* const* addresses)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!i) sizes[0] = 0;
  if (i >= n) return;
  View v       = valid(mask, start + i) ? views[start + i] : View{};
  bool bad     = v.length < 0 || (v.length > 12 && (v.buffer < 0 || v.buffer >= buffers ||
                                                v.offset < 0 || !addresses[v.buffer] ||
                                                int64_t(v.offset) + v.length > bytes[v.buffer]));
  sizes[i + 1] = bad ? int64_t{INT32_MAX} + 1 : v.length;
}
__global__ void flatten(View const* views,
                        char const* const* buffers,
                        int start,
                        int n,
                        int64_t const* sizes,
                        int* offsets,
                        char* chars)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!i) offsets[n] = sizes[n];
  if (i >= n) return;
  int begin  = sizes[i];
  offsets[i] = begin;
  int len    = sizes[i + 1] - begin;
  if (!len) return;
  auto v = views + start + i;
  auto p = len <= 12 ? reinterpret_cast<char const*>(v) + 4 : buffers[v->buffer] + v->offset;
  for (int j = 0; j < len; ++j)
    chars[begin + j] = p[j];
}
template <typename T>
__global__ void read_last(T const* src, int64_t* dest)
{
  *dest = *src;
}

template <typename T>
auto mapped(size_t count)
{
  T* p{};
  CUDF_CUDA_TRY(cudaMallocHost(&p, count * sizeof(T)));
  return std::unique_ptr<T, decltype(&cudaFreeHost)>{p, cudaFreeHost};
}

int64_t last(int64_t const* p, ExecContext& ctx)
{
  auto result = mapped<int64_t>(1);
  read_last<<<1, 1, 0, ctx.stream.get()>>>(p, result.get());
  ctx.stream.sync();
  return *result;
}
}  // namespace

void export_device(ColumnHandle const& source,
                   ArrowSchema& schema,
                   ArrowDeviceArray& array,
                   ExecContext& ctx)
{
  CUDF_EXPECTS(!array.array.release && !schema.release, "Output already initialized");
  auto s        = std::make_unique<SchemaData>();
  auto a        = std::make_unique<Export>();
  a->column     = source.materialize_flat({}, ctx);
  auto const& t = a->column.logical_type();
  auto c        = a->column.flat_view();
  CUDF_EXPECTS(c.type() == t.to_physical_cudf_type(), "Physical type mismatch");
  s->format = format(t);
  if (t.kind == Kind::TIMESTAMP_NTZ || t.kind == Kind::TIMESTAMP_LTZ) {
    int32_t count = 1;
    s->metadata.append(reinterpret_cast<char const*>(&count), 4);
    s->append("spark.tz_id");
    s->append(std::to_string(t.tz_id));
  }
  int device;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  int end       = c.offset() + c.size();
  int blocks    = 1 + (end - 1) / 256;
  auto stream   = ctx.stream.get();
  int count     = 2;
  a->buffers[0] = c.null_mask();
  a->buffers[1] = c.head();
  if (t.kind == Kind::BOOLEAN && end) {
    a->bits =
      std::make_unique<rmm::device_uvector<Mask>>((size_t(end) + 31) / 32, ctx.stream, ctx.mr);
    pack<<<blocks, 256, 0, stream>>>(c.head<bool>(), a->bits->data(), c.offset(), end);
    a->buffers[1] = a->bits->data();
  } else if (t.kind == Kind::STRING) {
    int const* offsets = nullptr;
    if (end) {
      auto o = cudf::strings_column_view(c).offsets();
      CUDF_EXPECTS(o.type().id() == cudf::type_id::INT32, "Expected 32-bit string offsets");
      offsets = o.data<int>();
    }
    count         = 3;
    a->buffers[1] = offsets;
    a->buffers[2] = c.head();
    if (t.prefer_string_view) {
      count    = 4;
      a->views = std::make_unique<rmm::device_uvector<View>>(end, ctx.stream, ctx.mr);
      a->bytes = std::make_unique<rmm::device_uvector<int64_t>>(1, ctx.stream, ctx.mr);
      make_views<<<blocks, 256, 0, stream>>>(offsets,
                                             c.head<char>(),
                                             c.null_mask(),
                                             c.offset(),
                                             end,
                                             a->views->data(),
                                             a->bytes->data());
      a->buffers[1] = a->views->data();
      a->buffers[3] = a->bytes->data();
    }
  }
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  CUDF_CUDA_TRY(cudaEventCreateWithFlags(&a->ready, cudaEventDisableTiming));
  CUDF_CUDA_TRY(cudaEventRecord(a->ready, stream));
  schema = {s->format.c_str(),
            "",
            s->metadata.empty() ? nullptr : s->metadata.data(),
            t.nullable ? ARROW_FLAG_NULLABLE : 0,
            0,
            nullptr,
            nullptr,
            [](ArrowSchema* p) {
              delete static_cast<SchemaData*>(p->private_data);
              p->release = nullptr;
            },
            s.get()};
  array  = {{c.size(),
             c.null_count(),
             c.offset(),
             count,
             0,
             a->buffers,
             nullptr,
             nullptr,
             [](ArrowArray* p) {
              delete static_cast<Export*>(p->private_data);
              p->release = nullptr;
            },
             a.get()},
            device,
            ARROW_DEVICE_CUDA,
            &a->ready,
            {}};
  s.release();
  a.release();
}

namespace {
__global__ void realign(Mask const* mask, Mask* out, int start, int n)
{
  int i     = blockIdx.x * blockDim.x + threadIdx.x;
  auto word = __ballot_sync(~0u, i < n && valid(mask, start + i));
  if (i < n && i % 32 == 0) out[i / 32] = word;
}

__global__ void count_missing(Mask const* mask, int start, int n, int* count)
{
  int i        = blockIdx.x * blockDim.x + threadIdx.x;
  auto missing = __ballot_sync(~0u, i < n && !valid(mask, start + i));
  if ((i % 32) == 0 && missing) atomicAdd(count, __popc(missing));
}

ColumnHandle convert(LogicalType t,
                     ArrowArray const& a,
                     ExecContext& ctx,
                     std::shared_ptr<Import> owner)
{
  int n = a.length, start = a.offset;
  auto mask = static_cast<Mask const*>(a.buffers[0]);
  int nulls = a.null_count;
  if (nulls == -1) {
    nulls = 0;
    if (mask && n) {
      auto count = mapped<int>(1);
      *count     = 0;
      count_missing<<<1 + (n - 1) / 256, 256, 0, ctx.stream.get()>>>(mask, start, n, count.get());
      ctx.stream.sync();
      nulls = *count;
    }
  }
  CUDF_EXPECTS(!nulls || (mask && t.nullable), "Invalid validity bitmap");
  ColumnStatsCache stats{nulls ? TriState::FALSE_VAL : TriState::TRUE_VAL, nulls};
  auto type = t.to_physical_cudf_type();
  auto data = a.buffers[1];
  if (!n) return ColumnHandle::from_owned_column(t, cudf::make_empty_column(type), stats);
  CUDF_EXPECTS(data, "Missing data");
  if (t.kind != Kind::BOOLEAN && !t.prefer_string_view) {
    std::vector<cudf::column_view> children;
    if (t.kind == Kind::STRING) {
      CUDF_EXPECTS(start + n < INT32_MAX, "Offsets exceed column size limit");
      children.emplace_back(cudf::data_type{cudf::type_id::INT32}, start + n + 1, data, nullptr, 0);
      data = a.buffers[2];
    }
    return ColumnHandle::from_flat(t, {type, n, data, mask, nulls, start, children}, stats, owner);
  }

  auto stream = ctx.stream.get();
  int blocks  = 1 + (n - 1) / 256;
  auto bits   = cudf::create_null_mask(
    n, nulls ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED, ctx.stream, ctx.mr);
  if (nulls) realign<<<blocks, 256, 0, stream>>>(mask, bits.data(), start, n);
  std::unique_ptr<cudf::column> result;
  if (t.kind == Kind::BOOLEAN) {
#if CUDF_VERSION_LT(27, 2, 0)
    rmm::device_buffer values(n * sizeof(bool), ctx.stream, ctx.mr);
#else
    auto values = cuda::device_buffer<bool>(ctx.stream, ctx.mr, n, cuda::no_init);
#endif
    unpack<<<blocks, 256, 0, stream>>>(static_cast<uint8_t const*>(data), static_cast<bool*>(values.data()), start, n);
    result = std::make_unique<cudf::column>(type, n, std::move(values), std::move(bits), nulls);
  } else {
    CUDF_EXPECTS(n < INT32_MAX, "Offsets exceed column size limit");
    auto views     = static_cast<View const*>(data);
    int buffers    = a.n_buffers - 3;
    auto addresses = mapped<char const*>(buffers + 1);
    for (int i = 0; i < buffers; ++i)
      addresses.get()[i] = static_cast<char const*>(a.buffers[i + 2]);
    auto bytes = static_cast<int64_t const*>(a.buffers[a.n_buffers - 1]);
    CUDF_EXPECTS(!buffers || bytes, "Missing buffer sizes");
    rmm::device_uvector<int64_t> sizes(n + 1, ctx.stream, ctx.mr);
    lengths<<<blocks, 256, 0, stream>>>(
      views, mask, start, n, sizes.data(), buffers, bytes, addresses.get());
    thrust::inclusive_scan(
      thrust::cuda::par_nosync.on(stream), sizes.begin(), sizes.end(), sizes.begin());
    stats.cached_chars_bytes = last(sizes.data() + n, ctx);
    CUDF_EXPECTS(stats.cached_chars_bytes <= INT32_MAX, "Invalid or oversized string view");
#if CUDF_VERSION_LT(27, 2, 0)
    rmm::device_buffer chars(stats.cached_chars_bytes, ctx.stream, ctx.mr);
#else
    cuda::device_buffer<char> chars(ctx.stream, ctx.mr, stats.cached_chars_bytes, cuda::no_init);
#endif
    auto offsets = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                             n + 1,
                                             cudf::mask_state::UNALLOCATED,
                                             ctx.stream,
                                             ctx.mr);
    flatten<<<blocks, 256, 0, stream>>>(views,
                                        addresses.get(),
                                        start,
                                        n,
                                        sizes.data(),
                                        offsets->mutable_view().data<int>(),
                                        static_cast<char*>(chars.data()));
    ctx.stream.sync();
    result =
      cudf::make_strings_column(n, std::move(offsets), std::move(chars), nulls, std::move(bits));
  }
  // The producer may free its buffers as soon as the input is consumed.
  ctx.stream.sync();
  return ColumnHandle::from_owned_column(t, std::move(result), stats);
}
}  // namespace

ColumnHandle import_device(ArrowSchema const& schema, ArrowDeviceArray& array, ExecContext& ctx)
{
  int device;
  CUDF_CUDA_TRY(cudaGetDevice(&device));
  auto& a = array.array;
  CUDF_EXPECTS(array.device_type == ARROW_DEVICE_CUDA && array.device_id == device,
               "Expected local CUDA array");
  CUDF_EXPECTS(a.release && schema.format && !a.dictionary && !schema.dictionary && !a.n_children &&
                 !schema.n_children && a.buffers && a.length >= 0 && a.length <= INT32_MAX &&
                 a.offset >= 0 && a.offset <= INT32_MAX - a.length && a.null_count >= -1 &&
                 a.null_count <= a.length,
               "Invalid Arrow array");
  auto t = parse(schema);
  CUDF_EXPECTS(t.prefer_string_view ? (a.n_buffers >= 3 && a.n_buffers < INT32_MAX)
                                    : a.n_buffers == (t.kind == Kind::STRING ? 3 : 2),
               "Invalid buffer count");
  if (array.sync_event)
    CUDF_CUDA_TRY(
      cudaStreamWaitEvent(ctx.stream.get(), *static_cast<cudaEvent_t*>(array.sync_event), 0));
  auto owner   = std::make_shared<Import>();
  auto result  = convert(t, a, ctx, owner);
  owner->array = a;
  a.release    = nullptr;
  return result;
}
}  // namespace cudf_spark

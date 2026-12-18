// SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

#include <cudf_spark/conditionals.hpp>
#include <cudf_spark/exception_with_row_index.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/strings/strings_column_view.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/std/type_traits>

#include <algorithm>
#include <array>
#include <limits>
#include <vector>

namespace cudf_spark::conditionals {
namespace {
using cudf::bitmask_type;
using cudf::data_type;
using cudf::size_type;
using cudf::string_view;
using cudf::type_id;
using row::Cell;
using Result = std::unique_ptr<cudf::column>;

void check(cudaError_t status) {
  if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}

template <typename F>
decltype(auto) dispatch(type_id id, F f) {
  switch (id) {
    case type_id::BOOL8: return f.template operator()<bool>();
    case type_id::INT8: return f.template operator()<int8_t>();
    case type_id::INT16: return f.template operator()<int16_t>();
    case type_id::INT32:
    case type_id::DECIMAL32: return f.template operator()<int32_t>();
    case type_id::INT64:
    case type_id::DECIMAL64: return f.template operator()<int64_t>();
    case type_id::DECIMAL128: return f.template operator()<__int128_t>();
    case type_id::FLOAT32: return f.template operator()<float>();
    case type_id::FLOAT64: return f.template operator()<double>();
    case type_id::STRING: return f.template operator()<string_view>();
    default: throw std::invalid_argument("Unsupported conditional type");
  }
}

struct Status {
  int nulls;
  int first_error;
};

struct Row {
  int index;
  int size;
  Mode mode;
  Status* status;

  __device__ void fail() const {
    // Reverse the index so zero is an unambiguous no-error sentinel.
    if (mode == Mode::ANSI) { atomicMax(&status->first_error, size - index); }
  }
};

__device__ inline bool bit(bitmask_type const* mask, int i) {
  return (mask[i / 32] >> (i % 32)) & 1u;
}

// The index and key buffers each have their own offset and validity.
// A broadcast uses one row of device storage, regardless of the batch size.
struct Reader {
  void const* data{};
  bitmask_type const* valid{};
  int offset{};
  int size{};
  bool broadcast{};
  bitmask_type const* errors{};
  void const* indices{};
  bitmask_type const* index_valid{};
  int index_offset{};
  int index_bytes{};
  void const* offsets{};
  bool large_strings{};

  __device__ int64_t byte_offset(int i) const {
    return large_strings ? static_cast<int64_t const*>(offsets)[i]
                         : static_cast<int32_t const*>(offsets)[i];
  }

  template <typename T>
  __device__ Cell<T> get(Row r) const {
    int i = r.index;
    if (errors && r.mode != Mode::LEGACY && bit(errors, i)) {
      r.fail();
      return {};
    }
    if (broadcast) { i = 0; }
    if (index_bytes) {
      i += index_offset;
      if (index_valid && !bit(index_valid, i)) { return {}; }
      auto const key = index_bytes == 1   ? static_cast<uint8_t const*>(indices)[i]
                       : index_bytes == 2 ? static_cast<uint16_t const*>(indices)[i]
                                          : static_cast<uint32_t const*>(indices)[i];
      if (key >= static_cast<unsigned>(size)) {
        r.fail();
        return {};
      }
      i = static_cast<int>(key);
    }
    i += offset;
    if (valid && !bit(valid, i)) { return {}; }
    if constexpr (cuda::std::is_same_v<T, string_view>) {
      auto const start = byte_offset(i);
      auto const end   = byte_offset(i + 1);
      // Empty strings need a non-null address even for empty character buffers.
      auto const ptr = data ? static_cast<char const*>(data) + start : "";
      return {string_view{ptr, static_cast<int>(end - start)}, true};
    } else {
      return {static_cast<T const*>(data)[i], true};
    }
  }
};

// Keep one-row scalar buffers alive through the kernel. The public scalar
// factory avoids a link dependency on private numeric scalar base classes.
struct Readers {
  Options const& opts;
  std::vector<Result> constants{};
  std::vector<Reader> host{};

  Reader operator()(Input const& input, int n, data_type type);
};

Reader Readers::operator()(Input const& input, int n, data_type type) {
  if (input.size != n || input.type() != type) {
    throw std::invalid_argument("Conditional operands must match in size, type and scale");
  }
  Reader out{};
  out.errors = input.errors;
  auto v     = input.values;
  if (input.scalar) {
    constants.push_back(cudf::make_column_from_scalar(*input.scalar, 1, opts.stream,
                                                      cudf::memory_resources{opts.mr, opts.mr}));
    v             = constants.back()->view();
    out.broadcast = true;
  }
  out.data   = v.head();
  out.size   = v.size();
  out.offset = v.offset();
  out.valid  = v.null_mask();
  if (type.id() == type_id::STRING && v.size()) {
    cudf::strings_column_view strings(v);
    auto const offsets = strings.offsets();
    out.data           = strings.chars_begin(opts.stream);
    out.large_strings  = offsets.type().id() == type_id::INT64;
    out.offsets        = offsets.head();
  }
  auto const& ids = input.indices;
  if (ids.type().id() != type_id::EMPTY) {
    out.indices      = ids.head();
    out.index_offset = ids.offset();
    out.index_valid  = ids.null_mask();
    switch (ids.type().id()) {
      case type_id::INT8:
      case type_id::UINT8: out.index_bytes = 1; break;
      case type_id::INT16:
      case type_id::UINT16: out.index_bytes = 2; break;
      case type_id::UINT32:
      case type_id::INT32: out.index_bytes = 4; break;
      default: throw std::invalid_argument("Unsupported dictionary index type");
    }
  }
  return out;
}

template <typename T, typename Operation>
__global__ void evaluate(Operation op, int n, bitmask_type const* active, Mode mode, T* data,
                         bitmask_type* mask, Status* status) {
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  Cell<T> result{};
  if (i < n) {
    if (!active || bit(active, i)) { result = op(Row{i, n, mode, status}); }
    if constexpr (cuda::std::is_same_v<T, string_view>) {
      data[i] = result.valid ? result.value : string_view{nullptr, 0};
    } else {
      data[i] = result.valid ? result.value : T{};
    }
  }
  if constexpr (!cuda::std::is_same_v<T, string_view>) {
    auto const word = __ballot_sync(0xffffffff, result.valid);
    if ((i & 31) == 0 && i < n) {
      mask[i / 32]    = word;
      int const count = min(n - i, 32) - __popc(word);
      if (count) { atomicAdd(&status->nulls, count); }
    }
  }
}

template <typename T, typename Operation>
Result run(int n, data_type type, Options const& opts, Operation op) {
  if (!n) { return cudf::make_empty_column(type); }
  auto stream = opts.stream;
  auto mr     = opts.mr;
  rmm::device_uvector<Status> status(1, stream, mr);
  check(cudaMemsetAsync(status.data(), 0, sizeof(Status), stream.get()));
  auto launch = [&](T* data, bitmask_type* mask) {
    evaluate<<<(n + 255u) / 256, 256, 0, stream.get()>>>(op, n, opts.active, opts.mode, data, mask,
                                                         status.data());
    check(cudaGetLastError());
    auto const s = status.element(0, stream);
    if (s.first_error) { throw cudf_spark_jni::exception_with_row_index(n - s.first_error); }
    return s.nulls;
  };
  if constexpr (cuda::std::is_same_v<T, string_view>) {
    rmm::device_uvector<string_view> output(n, stream, mr);
    launch(output.data(), nullptr);
    return cudf::make_strings_column(
        cudf::device_span<string_view const>{output.data(), output.size()}, string_view{nullptr, 0},
        stream, cudf::memory_resources{mr, mr});
  } else {
    auto result =
        cudf::make_fixed_width_column(type, n, cudf::mask_state::UNINITIALIZED, stream, mr);
    auto view = result->mutable_view();
    result->set_null_count(launch(static_cast<T*>(view.head()), view.null_mask()));
    return result;
  }
}

template <typename T>
struct Comparison {
  Reader lhs, rhs;
  Predicate op;
  __device__ Cell<bool> operator()(Row r) const {
    auto x = lhs.get<T>(r);
    if (!x.valid && op != Predicate::EQUAL_NULL_SAFE) { return {}; }
    return row::compare(x, rhs.get<T>(r), op);
  }
};

template <typename T>
struct Select {
  Reader const* inputs;
  int tests;
  int count;
  __device__ Cell<T> operator()(Row r) const {
    auto read = [&](int i) { return i < count ? inputs[tests + i].get<T>(r) : Cell<T>{}; };
    if (!tests) { return row::coalesce(count, read); }
    // Same first non-null true rule as select_first_true_fn in case_when.cu.
    return row::case_when(tests, [&](int i) { return inputs[i].get<bool>(r); }, read);
  }
};

template <typename T>
struct Membership {
  Reader input;
  Reader const* list;
  int count;
  __device__ Cell<bool> operator()(Row r) const {
    if (!count) { return {false, true}; }
    return row::in_list(input.get<T>(r), count, [&](int i) { return list[i].get<T>(r); });
  }
};

struct Integer {
  Reader input;
  type_id type;
  __device__ Cell<int64_t> get(Row r) const {
    auto widen = [](auto x) -> Cell<int64_t> { return {x.value, x.valid}; };
    switch (type) {
      case type_id::INT8: return widen(input.get<int8_t>(r));
      case type_id::INT16: return widen(input.get<int16_t>(r));
      case type_id::INT32: return widen(input.get<int32_t>(r));
      default: return input.get<int64_t>(r);
    }
  }
};

template <typename T>
struct BitShift {
  Integer lhs, rhs;
  Shift op;
  __device__ Cell<T> operator()(Row r) const {
    auto x = lhs.get(r);
    if (!x.valid) { return {}; }
    auto y = rhs.get(r);
    return {row::shift(static_cast<T>(x.value), static_cast<int32_t>(y.value), op), y.valid};
  }
};

rmm::device_uvector<Reader> upload(std::span<Input const> tests, std::span<Input const> values,
                                   int n, data_type type, Readers& reader) {
  auto const& opts = reader.opts;
  if (tests.size() + values.size() > std::numeric_limits<int>::max()) {
    throw std::invalid_argument("Too many operands");
  }
  auto& host = reader.host;
  host.reserve(tests.size() + values.size());
  for (auto const& p : tests) { host.push_back(reader(p, n, data_type{type_id::BOOL8})); }
  for (auto const& x : values) { host.push_back(reader(x, n, type)); }
  rmm::device_uvector<Reader> device(host.size(), opts.stream, opts.mr);
  if (!host.empty()) {
    check(cudaMemcpyAsync(device.data(), host.data(), host.size() * sizeof(Reader),
                          cudaMemcpyHostToDevice, opts.stream.get()));
  }
  return device;
}

// A complete CASE over non-null flat columns has no null mask or error
// reduction. Keep the first-match loop independent of the value loads.
template <typename T>
__global__ void dense_case(Reader const* inputs, int tests, int n, T* output) {
  int const i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  int j = 0;
  for (; j < tests; ++j) {
    auto const& p = inputs[j];
    if (static_cast<bool const*>(p.data)[p.offset + i]) { break; }
  }
  auto const& value = inputs[tests + j];
  output[i]         = static_cast<T const*>(value.data)[value.offset + i];
}

Result select(std::span<Input const> tests, std::span<Input const> values, Options const& opts) {
  if (values.empty()) { throw std::invalid_argument("Expected at least one value"); }
  auto const type = values.front().type();
  auto const n    = values.front().size;
  Readers reader{opts};
  auto readers     = upload(tests, values, n, type, reader);
  bool const dense = n > 0 && !opts.active && !tests.empty() && values.size() == tests.size() + 1 &&
                     std::all_of(reader.host.begin(), reader.host.end(), [](Reader const& x) {
                       return !x.valid && !x.errors && !x.broadcast && !x.index_bytes;
                     });
  return dispatch(type.id(), [&]<typename T>() {
    if constexpr (!cuda::std::is_same_v<T, string_view>) {
      if (dense) {
        auto result = cudf::make_fixed_width_column(type, n, cudf::mask_state::UNALLOCATED,
                                                    opts.stream, opts.mr);
        dense_case<<<(n + 255u) / 256, 256, 0, opts.stream.get()>>>(
            readers.data(), int(tests.size()), n, static_cast<T*>(result->mutable_view().head()));
        check(cudaGetLastError());
        return result;
      }
    }
    return run<T>(n, type, opts, Select<T>{readers.data(), int(tests.size()), int(values.size())});
  });
}
}  // namespace

Result compare(Input const& lhs, Input const& rhs, Predicate op, Options opts) {
  Readers reader{opts};
  auto const a = reader(lhs, lhs.size, lhs.type());
  auto const b = reader(rhs, lhs.size, lhs.type());
  return dispatch(lhs.type().id(), [&]<typename T>() {
    return run<bool>(lhs.size, data_type{type_id::BOOL8}, opts, Comparison<T>{a, b, op});
  });
}

Result is_nan(Input const& value, Options opts) {
  Readers reader{opts};
  auto const a    = reader(value, value.size, value.type());
  bool const fp32 = value.type().id() == type_id::FLOAT32;
  if (!fp32 && value.type().id() != type_id::FLOAT64) {
    throw std::invalid_argument("Expected floating point input");
  }
  return run<bool>(value.size, data_type{type_id::BOOL8}, opts, [=] __device__(Row r) {
    auto test = [](auto x) { return Cell<bool>{x.valid && cuda::std::isnan(x.value), true}; };
    return fp32 ? test(a.get<float>(r)) : test(a.get<double>(r));
  });
}

Result shift(Input const& value, Input const& distance, Shift op, Options opts) {
  Readers reader{opts};
  auto integer = [&](Input const& x) {
    auto const id = x.type().id();
    if (id != type_id::INT8 && id != type_id::INT16 && id != type_id::INT32 &&
        id != type_id::INT64) {
      throw std::invalid_argument("Expected signed integer input");
    }
    return Integer{reader(x, value.size, x.type()), id};
  };
  auto a = integer(value);
  auto b = integer(distance);
  if (a.type == type_id::INT64) {
    return run<int64_t>(value.size, value.type(), opts, BitShift<int64_t>{a, b, op});
  }
  return run<int32_t>(value.size, data_type{type_id::INT32}, opts, BitShift<int32_t>{a, b, op});
}

Result case_when(std::span<Input const> tests, std::span<Input const> values, Options opts) {
  if (tests.empty() || (values.size() != tests.size() && values.size() != tests.size() + 1)) {
    throw std::invalid_argument("Expected one value per predicate and an optional ELSE");
  }
  return select(tests, values, opts);
}

Result if_then(Input const& test, Input const& yes, Input const& no, Options opts) {
  return case_when({&test, 1}, std::array{yes, no}, opts);
}

Result coalesce(std::span<Input const> values, Options opts) { return select({}, values, opts); }

Result in_list(Input const& value, std::span<Input const> candidates, Options opts) {
  Readers reader{opts};
  auto const a = reader(value, value.size, value.type());
  auto list    = upload({}, candidates, value.size, value.type(), reader);
  return dispatch(value.type().id(), [&]<typename T>() {
    return run<bool>(value.size, data_type{type_id::BOOL8}, opts,
                     Membership<T>{a, list.data(), int(candidates.size())});
  });
}

}  // namespace cudf_spark::conditionals

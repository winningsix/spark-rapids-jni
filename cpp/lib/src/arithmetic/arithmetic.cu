// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

#include "decimal_row.cuh"

#include <cudf/column/column_factories.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/device_scalar.hpp>

namespace cudf_spark {
namespace {
using namespace row;
using Kind = LogicalKind;
using Id = cudf::type_id;
using Mask = cudf::bitmask_type;

void check(bool condition, char const* reason)
{
  if (!condition)
    throw std::invalid_argument(reason);
}

void validate(LogicalType const& type)
{
  check(type.kind >= Kind::INT8 && type.kind <= Kind::DECIMAL,
        "Arithmetic requires numeric inputs");
  if (type.kind == Kind::DECIMAL)
    check(type.precision > 0 && type.precision <= 38 && type.scale >= -38 && type.scale <= 38,
          "Invalid decimal precision or scale");
}

__device__ inline bool selected(Mask const* mask, int i)
{
  return !mask || ((mask[i / 32] >> (i % 32)) & 1u);
}

// Non-owning POD for the kernel. Indices carry their own slice and null mask.
// Check the parent validity before reading an index (null indices are undefined).
struct Input {
  void const* data{};
  Mask const* mask{};
  int offset{};
  int size{};
  Id type{};
  bool const* scalar_valid{};
  void const* indices{};
  Mask const* index_mask{};
  int index_offset{};
  Id index_type{};

  __device__ int index(int i) const
  {
    if (scalar_valid)
      return *scalar_valid ? 0 : -1;
    if (indices) {
      i += index_offset;
      if (!selected(index_mask, i))
        return -1;
      switch (index_type) {
        case Id::INT8:
          i = static_cast<int8_t const*>(indices)[i];
          break;
        case Id::UINT8:
          i = static_cast<uint8_t const*>(indices)[i];
          break;
        case Id::INT16:
          i = static_cast<int16_t const*>(indices)[i];
          break;
        case Id::UINT16:
          i = static_cast<uint16_t const*>(indices)[i];
          break;
        case Id::INT32:
          i = static_cast<int32_t const*>(indices)[i];
          break;
        default:
          i = static_cast<uint32_t const*>(indices)[i];
      }
      if (i < 0 || i >= size)
        return -1;
    }
    i += offset;
    return selected(mask, i) ? i : -1;
  }
  template <class T>
  __device__ T get(int i) const
  {
    return static_cast<T const*>(data)[i];
  }
  __device__ i128 rep(int i) const
  {
    if (type == Id::DECIMAL32)
      return get<int32_t>(i);
    if (type == Id::DECIMAL64 || type == Id::INT64)
      return get<int64_t>(i);
    return get<i128>(i);
  }
};

void const* scalar_data(cudf::scalar const& s)
{
  switch (s.type().id()) {
    case Id::INT8:
      return static_cast<cudf::numeric_scalar<int8_t> const&>(s).data();
    case Id::INT16:
      return static_cast<cudf::numeric_scalar<int16_t> const&>(s).data();
    case Id::INT32:
      return static_cast<cudf::numeric_scalar<int32_t> const&>(s).data();
    case Id::INT64:
      return static_cast<cudf::numeric_scalar<int64_t> const&>(s).data();
    case Id::FLOAT32:
      return static_cast<cudf::numeric_scalar<float> const&>(s).data();
    case Id::FLOAT64:
      return static_cast<cudf::numeric_scalar<double> const&>(s).data();
    case Id::DECIMAL32:
      return static_cast<cudf::fixed_point_scalar<numeric::decimal32> const&>(s).data();
    case Id::DECIMAL64:
      return static_cast<cudf::fixed_point_scalar<numeric::decimal64> const&>(s).data();
    case Id::DECIMAL128:
      return static_cast<cudf::fixed_point_scalar<numeric::decimal128> const&>(s).data();
    default:
      throw std::invalid_argument("Unsupported scalar");
  }
}

Input operand(ColumnHandle const& h)
{
  validate(h.logical_type());
  auto type = h.logical_type().to_physical_cudf_type();
  auto matches = [type](cudf::data_type t) {
    return type.id() == t.id() && type.scale() == t.scale();
  };
  check(h.size() >= 0, "Invalid row count");
  if (h.encoding() == ColumnEncoding::CONSTANT) {
    auto const& s = h.constant_scalar();
    check(matches(s.type()), "Scalar storage mismatch");
    return {scalar_data(s), nullptr, 0, 1, type.id(), s.validity_data()};
  }
  cudf::column_view values, indices;
  if (h.encoding() == ColumnEncoding::DICTIONARY) {
    check(h.dict_values().encoding() == ColumnEncoding::FLAT, "Expected flat keys");
    indices = h.dict_indices();
    values = h.dict_values().flat_view();
  } else {
    check(h.encoding() == ColumnEncoding::FLAT, "Materialize deferred inputs first");
    values = h.flat_view();
    if (values.type().id() == Id::DICTIONARY32) {
      if (!values.size())
        return {};
      cudf::dictionary_column_view dict(values);
      indices = dict.get_indices_annotated();
      values = dict.keys();
    }
  }
  check(matches(values.type()), "Column storage mismatch");
  Input result{values.head(), values.null_mask(), values.offset(), values.size(), type.id()};
  if (indices.size()) {
    auto id = indices.type().id();
    check(id == Id::INT8 || id == Id::UINT8 || id == Id::INT16 || id == Id::UINT16 ||
              id == Id::INT32 || id == Id::UINT32,
          "Expected integer dictionary indices");
    result.indices = indices.head();
    result.index_offset = indices.offset();
    result.index_mask = indices.null_mask();
    result.index_type = id;
  }
  return result;
}

struct Stats {
  int nulls;
  int reverse_error;
};

template <class Fn>
__global__ void evaluate(int n, Mask const* active, Input a, Input b, Input c, void* output,
                         Mask* valid, Stats* stats, bool ansi, Fn fn)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  bool ok = false, error = false;
  if (i < n) {
    int ix = selected(active, i) ? a.index(i) : -1;
    int iy = b.data ? b.index(i) : 0;
    int iz = c.data ? c.index(i) : 0;
    if (ix >= 0 && iy >= 0 && iz >= 0) {
      ok = fn(i, output, a, ix, b, iy, c, iz);
      error = !ok;
    }
    if (!ok)
      fn.zero(i, output);
  }
  auto bits = __ballot_sync(0xffffffff, ok);
  if (!(i % 32) && i < n)
    valid[i / 32] = bits;
  // One contended update per block, even when every row is null.
  int nulls = __syncthreads_count(i < n && !ok);
  if (threadIdx.x == 0 && nulls)
    atomicAdd(&stats->nulls, nulls);
  if (ansi) {
    auto errors = __ballot_sync(0xffffffff, error);
    if (!(i % 32) && errors) {
      // Encode n - first_row so a zero-initialized counter means success.
      atomicMax(&stats->reverse_error, n - i - (__ffs(errors) - 1));
    }
  }
}

template <class T>
struct Store {
  __device__ static void zero(int i, void* out) { static_cast<T*>(out)[i] = 0; }
  __device__ static bool put(int i, void* out, Result<T> v)
  {
    static_cast<T*>(out)[i] = v.value;
    return v.valid;
  }
};

template <class T, bool Fused = false>
struct Numeric : Store<T> {
  Op op;
  EvalMode mode;
  int places;
  __device__ bool operator()(int i, void* out, Input a, int ix, Input b, int iy, Input c,
                             int iz) const
  {
    T x = a.get<T>(ix), y = b.data ? b.get<T>(iy) : T{};
    if constexpr (Fused) {
      auto p = integer(Op::MULTIPLY, x, y, mode, 0);
      if (!p.valid)
        return false;
      auto s = integer(Op::ADD, p.value, c.get<T>(iz), mode, 0);
      if (!s.valid)
        return false;
      return this->put(i, out, integer(op, s.value, T{}, mode, places));
    } else if constexpr (cuda::std::is_floating_point_v<T>) {
      return this->put(i, out, floating(op, x, y, places));
    } else {
      return this->put(i, out, integer(op, x, y, mode, places));
    }
  }
};

template <class T, bool Real>
struct Quotient : Store<cuda::std::conditional_t<Real, double, int64_t>> {
  EvalMode mode;
  __device__ bool operator()(int i, void* out, Input a, int ix, Input b, int iy, Input, int) const
  {
    auto x = a.get<T>(ix), y = b.get<T>(iy);
    if (!y)
      return false;
    if constexpr (Real)
      return this->put(i, out, {double(x) / double(y), true});
    else
      return this->put(i, out, narrow<int64_t>(i128(x) / i128(y), mode));
  }
};

struct Decimal {
  Op op;
  int sx, sy, scale, places;
  i128 bound;
  Id storage;
  EvalMode mode;
  __device__ void store(int i, void* out, i128 v) const
  {
    if (storage == Id::DECIMAL32)
      static_cast<int32_t*>(out)[i] = v;
    else if (storage == Id::DECIMAL128)
      static_cast<i128*>(out)[i] = v;
    else
      static_cast<int64_t*>(out)[i] = v;
  }
  __device__ void zero(int i, void* out) const { store(i, out, 0); }
  __device__ bool operator()(int i, void* out, Input a, int ix, Input b, int iy, Input, int) const
  {
    auto x = a.rep(ix);
    if (op == Op::UNSCALED_VALUE) {
      // Decimal.toUnscaledLong uses an exact narrowing conversion.
      auto const unscaled = narrow<int64_t>(x, EvalMode::TRY);
      store(i, out, unscaled.value);
      return unscaled.valid;
    }
    auto r = decimal(op, x, b.data ? b.rep(iy) : 0, sx, sy, scale, places, bound);
    if (!r.valid)
      return false;
    store(i, out, r.value);
    return op != Op::INTEGER_DIVIDE || narrow<int64_t>(r.value, mode).valid;
  }
};

ColumnHandle run(Op op, ColumnHandle const& lhs, ColumnHandle const* rhs,
                 ColumnHandle const* addend, LogicalType output, int places, ExecContext const& ctx,
                 ActiveRowMask mask)
{
  validate(output);
  auto n = lhs.size();
  check((!rhs || rhs->size() == n) && (!addend || addend->size() == n), "Row count mismatch");
  check(mask.all_active || (mask.num_rows == n && (!n || mask.bitmask)), "Invalid active mask");
  auto a = operand(lhs);
  auto b = rhs ? operand(*rhs) : Input{};
  auto c = addend ? operand(*addend) : Input{};
  Kind kind = lhs.logical_type().kind;
  bool dec = kind == Kind::DECIMAL;
  bool integral = kind >= Kind::INT8 && kind <= Kind::INT64;
  check(!rhs || rhs->logical_type().kind == kind, "Coerce operands before arithmetic");
  if (addend) {
    check(integral && addend->logical_type().kind == kind && output.kind == kind &&
              (op == Op::ROUND || op == Op::BROUND),
          "Expected signed integers and a rounding operation");
  } else {
    check(op >= Op::ADD && op <= Op::UNSCALED_VALUE && (op <= Op::PMOD) == (rhs != nullptr),
          "Invalid arity");
    if (op == Op::MAKE_DECIMAL)
      check(kind == Kind::INT64 && output.kind == Kind::DECIMAL, "Expected long to decimal");
    else if (op == Op::UNSCALED_VALUE)
      check(dec && output.kind == Kind::INT64, "Expected decimal to long");
    else if (op == Op::INTEGER_DIVIDE)
      check((dec || integral) && output.kind == Kind::INT64, "Expected DIV to long");
    else if (op == Op::DIVIDE && integral)
      check(output.kind == Kind::FLOAT64, "Expected true division to double");
    else
      check(output.kind == kind, "Output kind mismatch");
  }
  auto type = output.to_physical_cudf_type();
  auto stream = ctx.stream;
  auto result =
      cudf::make_fixed_width_column(type, n, cudf::mask_state::UNINITIALIZED, stream, ctx.mr);
  if (!n)
    return ColumnHandle::from_owned_column(output, std::move(result));
  auto view = result->mutable_view();
  Stats const initial{};
  rmm::device_scalar<Stats> stats(initial, stream, ctx.mr);
  auto mode = ctx.default_eval_mode;
  auto launch = [&](auto fn) {
    evaluate<<<1 + (n - 1) / 256, 256, 0, stream.get()>>>(
        n, mask.all_active ? nullptr : mask.bitmask, a, b, c, view.head(), view.null_mask(),
        stats.data(), mode == EvalMode::ANSI, fn);
    CUDF_CUDA_TRY(cudaPeekAtLastError());
  };
  auto numeric = [&]<class T>() {
    if constexpr (cuda::std::is_integral_v<T>) {
      if (addend)
        return launch(Numeric<T, true>{{}, op, mode, places});
      if (op == Op::DIVIDE)
        return launch(Quotient<T, true>{{}, mode});
      if (op == Op::INTEGER_DIVIDE)
        return launch(Quotient<T, false>{{}, mode});
    }
    launch(Numeric<T>{{}, op, mode, places});
  };
  if (dec || op == Op::MAKE_DECIMAL) {
    launch(Decimal{op, lhs.logical_type().scale, rhs ? rhs->logical_type().scale : 0,
                   output.kind == Kind::DECIMAL ? output.scale : 0, places,
                   power10(output.kind == Kind::DECIMAL ? output.precision : 38), type.id(), mode});
  } else {
    switch (kind) {
      case Kind::INT8:
        numeric.template operator()<int8_t>();
        break;
      case Kind::INT16:
        numeric.template operator()<int16_t>();
        break;
      case Kind::INT32:
        numeric.template operator()<int32_t>();
        break;
      case Kind::INT64:
        numeric.template operator()<int64_t>();
        break;
      case Kind::FLOAT32:
        numeric.template operator()<float>();
        break;
      case Kind::FLOAT64:
        numeric.template operator()<double>();
        break;
      default:
        throw std::invalid_argument("Invalid type");
    }
  }
  if (ctx.telemetry) {
    ctx.telemetry->rows_in += n;
    ctx.telemetry->rows_out += n;
    ++ctx.telemetry->kernel_launches;
    if (a.indices || b.indices || c.indices)
      ++ctx.telemetry->dict_fastpath_hits;
  }
  auto info = stats.value(stream);
  if (mode == EvalMode::ANSI && info.reverse_error)
    throw exception_with_row_index(n - info.reverse_error);
  if (info.nulls) {
    result->set_null_count(info.nulls);
  } else {
    result->set_null_mask(cuda::device_buffer<Mask>{stream, ctx.mr, 0, cuda::no_init}, 0);
  }
  output.nullable |= info.nulls != 0;
  return ColumnHandle::from_owned_column(output, std::move(result));
}
}  // namespace

ColumnHandle arithmetic(Op op, ColumnHandle const& a, ColumnHandle const& b, LogicalType out,
                        ExecContext const& ctx, ActiveRowMask mask)
{
  return run(op, a, &b, nullptr, out, 0, ctx, mask);
}
ColumnHandle arithmetic(Op op, ColumnHandle const& a, LogicalType out, int places,
                        ExecContext const& ctx, ActiveRowMask mask)
{
  return run(op, a, nullptr, nullptr, out, places, ctx, mask);
}
ColumnHandle multiply_add_round(ColumnHandle const& a, ColumnHandle const& b, ColumnHandle const& c,
                                Op op, int places, ExecContext const& ctx, ActiveRowMask mask)
{
  return run(op, a, &b, &c, a.logical_type(), places, ctx, mask);
}
}  // namespace cudf_spark

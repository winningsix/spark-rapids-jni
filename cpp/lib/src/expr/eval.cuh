/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Shared by nvcc and NVRTC. Keep the launch ABI independent of host headers.
namespace cudf_spark::expr {
enum NodeKind { Input, Literal, Unary, Binary, Cast, IfThen, Switch, Guard, Json };
enum Op {
  None,
  Add,
  Sub,
  Mul,
  Div,
  Rem,
  BitAnd,
  BitOr,
  BitXor,
  Equal,
  Less,
  Greater,
  IsNull,
  IsNan,
  Not,
  Negate,
  Abs,
  BitNot,
  LogicalAnd,
  LogicalOr
};
enum Type { Bool, I8, I16, I32, I64, F32, F64, Text };
enum Mode { Legacy, Ansi, Try };
struct ExprIR {
  int kind, op, type, source, mode, guard, a, b, c;
  long long imm;
};
constexpr int max_nodes = 48, max_fields = 8;
struct Plan {
  ExprIR nodes[max_nodes];
  int roots[max_fields];
  int count, outputs;
};
struct Value {
  __int128 x;
  bool valid, error;
};
struct Column {
  void const* data;
  unsigned const* mask;
  int offset, size;
};
struct Launch {
  Column inputs[max_fields], indices;
  void* output[max_fields];
  unsigned* masks[max_fields];
  int const* selection;
  unsigned const* active;
  int rows, physical;
  int* error;
  int* nulls;
  Value* keys;
};
#if defined(__CUDACC__)
__device__ inline bool test(unsigned const* bits, int i)
{
  return !bits || ((bits[i / 32] >> (i % 32)) & 1);
}
__device__ inline __int128 read(void const* p, int i, int type)
{
  // Decimal codes pack precision in the high byte and biased scale in the low byte.
  if (type > Text) {
    if ((type >> 8) > 18) return static_cast<__int128 const*>(p)[i];
    type = (type >> 8) > 9 ? I64 : I32;
  }
  switch (type) {
    case Bool: return static_cast<bool const*>(p)[i];
    case I8: return static_cast<signed char const*>(p)[i];
    case I16: return static_cast<short const*>(p)[i];
    case I32: return static_cast<int const*>(p)[i];
    case F32: return __float_as_int(static_cast<float const*>(p)[i]);
    case F64: return __double_as_longlong(static_cast<double const*>(p)[i]);
    default: return static_cast<long long const*>(p)[i];
  }
}
__device__ inline void write(void* p, int i, int type, __int128 x)
{
  if (type > Text) {
    if ((type >> 8) > 18) {
      static_cast<__int128*>(p)[i] = x;
      return;
    }
    type = (type >> 8) > 9 ? I64 : I32;
  }
  switch (type) {
    case Bool: static_cast<bool*>(p)[i] = x; break;
    case I8: static_cast<signed char*>(p)[i] = x; break;
    case I16: static_cast<short*>(p)[i] = x; break;
    case I32: static_cast<int*>(p)[i] = x; break;
    case F32: static_cast<float*>(p)[i] = __int_as_float(x); break;
    case F64: static_cast<double*>(p)[i] = __longlong_as_double(x); break;
    default: static_cast<long long*>(p)[i] = x;
  }
}
__device__ inline Value failure(int mode) { return {0, false, mode == Ansi}; }
__device__ inline Value integer(__int128 x, int type, int mode)
{
  long long y = type == I8    ? (signed char)x
                : type == I16 ? (short)x
                : type == I32 ? (int)x
                              : (long long)x;
  return x != y && mode != Legacy ? failure(mode) : Value{y, true, false};
}
__device__ inline Value floating(double x, int type)
{
  return {type == F32 ? __float_as_int(float(x)) : __double_as_longlong(x), true, false};
}
template <class T>
__device__ __forceinline__ Value fp_op(ExprIR const& n, T x, T y)
{
  switch (n.op) {
    case Add: return floating(x + y, n.type);
    case Sub: return floating(x - y, n.type);
    case Mul: return floating(x * y, n.type);
    case Div: return y == 0 ? failure(n.mode) : floating(x / y, n.type);
    case Negate: return floating(-x, n.type);
    case Abs: return floating(fabs(x), n.type);
    case Equal: return {x == y || (isnan(x) && isnan(y)), true, false};
    case Less: return {x < y || (!isnan(x) && isnan(y)), true, false};
    case Greater: return {x > y || (isnan(x) && !isnan(y)), true, false};
  }
  return {};
}
__device__ inline double as_double(__int128 x, int source)
{
  return source == F32 ? double(__int_as_float(x)) : __longlong_as_double(x);
}
// Two 9-digit or two 18-digit operands, including their sum, fit the
// physical signed type. Check Spark precision before evaluating the next node.
template <class T>
__device__ __forceinline__ Value small_decimal(ExprIR const& n, Value a, Value b)
{
  T limit = 1;
  for (int i = 0; i < (n.type >> 8); ++i)
    limit *= 10;
  T x = a.x, y = b.x;
  if (n.op == Negate || (n.op == Abs && x < 0)) x = -x;
  T result = n.op == Sub ? x - y : x + y;
  return result <= -limit || result >= limit ? failure(n.mode) : Value{result, true, false};
}
__device__ __forceinline__ Value step(ExprIR const& n, Value const* v, Launch const& l, int row)
{
  if (n.guard >= 0 && !v[n.guard].x) return {};
  if (n.kind == Input) {
    auto const& col = l.inputs[n.a];
    int i           = col.offset + row;
    if (row >= col.size || !test(col.mask, i)) return {};
    return {read(col.data, i, n.type), true, false};
  }
  if (n.kind == Literal) return {n.imm, n.a != 0, false};
  auto a = v[n.a];
  if (n.kind == Guard) return {int((a.valid && a.x) != bool(n.b)), true, false};
  if (a.error) return a;
  if (n.kind == IfThen || n.kind == Switch) return v[a.valid && a.x ? n.b : n.c];
  if (n.op == IsNull) return {!a.valid, true, false};
  if (n.op == IsNan) return {a.valid && isnan(as_double(a.x, n.source)), true, false};
  Value b = n.kind == Binary ? v[n.b] : Value{0, true, false};
  if (n.op == LogicalAnd || n.op == LogicalOr) {
    // Errors are values until emit(). A decisive left operand suppresses
    // right-side errors. A null left operand still needs the right operand.
    bool decisive = n.op == LogicalOr;
    if (a.valid && bool(a.x) == decisive) return a;
    if (b.error || a.valid || (b.valid && bool(b.x) == decisive)) return b;
    return {};
  }
  if (b.error) return b;
  if (!a.valid || !b.valid) return {};
  if (n.kind == Cast) {
    if (n.type >= F32)
      return floating(n.source >= F32 ? as_double(a.x, n.source) : double(a.x), n.type);
    if (n.source >= F32) {
      double value = trunc(as_double(a.x, n.source));
      // JVM conversion first saturates to int or long. A subsequent byte
      // or short conversion keeps the low bits in legacy mode.
      long long high = n.type == I64 ? 9223372036854775807LL : 2147483647LL;
      long long low  = -high - 1;
      if (isnan(value)) return n.mode == Legacy ? Value{0, true, false} : failure(n.mode);
      if (value < double(low) || value >= -double(low)) {
        if (n.mode != Legacy) return failure(n.mode);
        return integer(value < 0 ? low : high, n.type, n.mode);
      }
      return integer((long long)value, n.type, n.mode);
    }
    return integer(a.x, n.type, n.mode);
  }
  if (n.source > Text) {
    if (n.op == Equal) return {a.x == b.x, true, false};
    if (n.op == Less) return {a.x < b.x, true, false};
    if (n.op == Greater) return {a.x > b.x, true, false};
    if ((n.type >> 8) <= 9) return small_decimal<int>(n, a, b);
    if ((n.type >> 8) <= 18) return small_decimal<long long>(n, a, b);
    __int128 limit = 1;
    for (int i = 0; i < (n.type >> 8); ++i)
      limit *= 10;
    // Compare before adding two same-sign 38-digit numbers.
    __int128 x = a.x;
    __int128 y = n.op == Sub ? -b.x : b.x;
    if (n.op == Negate || (n.op == Abs && x < 0)) x = -x;
    if ((y > 0 && x >= limit - y) || (y < 0 && x <= -limit - y)) return failure(n.mode);
    return {x + y, true, false};
  }
  if (n.source == F32) return fp_op(n, __int_as_float(a.x), __int_as_float(b.x));
  if (n.source == F64) return fp_op(n, __longlong_as_double(a.x), __longlong_as_double(b.x));
  __int128 x = a.x, y = b.x;
  switch (n.op) {
    case Add: return integer(x + y, n.type, n.mode);
    case Sub: return integer(x - y, n.type, n.mode);
    case Mul: return integer(x * y, n.type, n.mode);
    case Div: return y == 0 ? failure(n.mode) : integer(x / y, n.type, n.mode);
    case Rem: return y == 0 ? failure(n.mode) : integer(x % y, n.type, n.mode);
    case BitAnd: return {a.x & b.x, true, false};
    case BitOr: return {a.x | b.x, true, false};
    case BitXor: return {a.x ^ b.x, true, false};
    case BitNot: return {~a.x, true, false};
    case Not: return {!a.x, true, false};
    case Negate: return integer(-x, n.type, n.mode);
    case Abs: return integer(x < 0 ? -x : x, n.type, n.mode);
    case Equal: return {x == y, true, false};
    case Less: return {x < y, true, false};
    case Greater: return {x > y, true, false};
    default: return {};
  }
}
__device__ inline int selected(Launch const& l, int i)
{
  if (i >= l.rows) return -1;
  int row = l.selection ? l.selection[i] : i;
  return row >= 0 && row < l.physical && test(l.active, row) ? row : -1;
}
__device__ inline void emit(Launch const& l, int i, int row, int out, int type, Value r)
{
  if (row >= 0 && r.error) atomicMin(l.error, row);
  if (i < l.rows) write(l.output[out], i, type, r.valid ? r.x : 0);
  if (l.masks[out]) {
    auto bits = __ballot_sync(~0u, row >= 0 && r.valid);
    if (i < l.rows && i % 32 == 0) {
      l.masks[out][i / 32] = bits;
      int count            = min(32, l.rows - i) - __popc(bits);
      if (count) atomicAdd(l.nulls + out, count);
    }
  }
}
#endif
}  // namespace cudf_spark::expr

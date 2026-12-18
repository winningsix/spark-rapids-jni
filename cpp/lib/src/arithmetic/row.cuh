// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf_spark/arithmetic.hpp>
#include <cuda/std/limits>
#include <cuda/std/cmath>

namespace cudf_spark::row {
using Op = ArithmeticOp;
using i128 = __int128_t;
using u128 = __uint128_t;

template <class T>
struct Result {
  T value{};
  bool valid = false;
};

__host__ __device__ inline i128 power10(int n)
{
  i128 v = 1;
  while (n-- > 0) v *= 10;
  return v;
}

// Widen before the operation. Narrowing gives the low two's complement bits
// for LEGACY, including MIN / -1 and abs(MIN).
template <class T, class Wide>
__device__ inline Result<T> narrow(Wide v, EvalMode mode)
{
  T out = static_cast<T>(v);
  return {out, mode == EvalMode::LEGACY || static_cast<Wide>(out) == v};
}

template <class T>
__device__ inline Result<T> integer(Op op, T x, T y, EvalMode mode, int places)
{
  using Wide = cuda::std::conditional_t<(sizeof(T) < 8), int64_t, i128>;
  Wide a = x, b = y;
  switch (op) {
    case Op::ADD:
      return narrow<T>(a + b, mode);
    case Op::SUBTRACT:
      return narrow<T>(a - b, mode);
    case Op::MULTIPLY:
      return narrow<T>(a * b, mode);
    case Op::NEGATE:
      return narrow<T>(-a, mode);
    case Op::ABS:
      return narrow<T>(a < 0 ? -a : a, mode);
    case Op::REMAINDER:
    case Op::PMOD: {
      if (!b)
        return {};
      auto r = a % b;
      if (op == Op::PMOD && r < 0 && b > 0)
        r += b;
      return {static_cast<T>(r), true};
    }
    case Op::ROUND:
    case Op::BROUND: {
      if (places >= 0)
        return {x, true};
      if (places < -(cuda::std::numeric_limits<T>::digits10 + 1))
        return {0, true};
      // Constant division remains in the native input width. Only the
      // final product needs widening to detect a carry out of range.
      if (places == -1) {
        auto q = x / 10;
        auto r = x % 10;
        if (r < 0)
          r = -r;
        if (r > 5 || (r == 5 && (op == Op::ROUND || q % 2 != 0)))
          q += x < 0 ? -1 : 1;
        return narrow<T>(Wide(q) * 10, mode);
      }
      Wide d = 1;
      for (int i = 0; i > places; --i) d *= 10;
      Wide v = a < 0 ? -a : a;
      Wide q = v / d, r = v % d;
      q += r > d / 2 || (r == d / 2 && (op == Op::ROUND || (q & 1)));
      return narrow<T>((a < 0 ? -q : q) * d, mode);
    }
    default:
      return {};
  }
}

template <class T>
__device__ inline T round_float(T value, int places, bool even)
{
  if (!isfinite(value))
    return value;
  if (value == 0 || places < -308)
    return 0;
  if (places > 323)
    return value;
  double x = fabs(static_cast<double>(value));
  // Split very large powers to avoid a spurious infinity during scaling.
  double scale = pow(10., min(308, abs(places)));
  double extra = places > 308 ? pow(10., places - 308) : 1.;
  double scaled = places < 0 ? x / scale : x * scale * extra;
  // From 2^52 on, adding a half step can round back to the same
  // integer, falsely turning an exact value into a tie.
  if (scaled >= 0x1p52)
    return value;
  double whole = floor(scaled);
  // Multiplication can move a decimal tie by one ulp (e.g. 1.005).
  // Compare with the half step in input units before selecting a neighbour.
  double mid = places < 0 ? (whole + 0.5) * scale : (whole + 0.5) / extra / scale;
  double rounded = whole + (x > mid || (x == mid && (!even || fmod(whole, 2.) != 0)));
  double result = places < 0 ? rounded * scale : rounded / extra / scale;
  return static_cast<T>(value < 0 && result != 0 ? -result : result);
}

template <class T>
__device__ inline Result<T> floating(Op op, T a, T b, int places)
{
  switch (op) {
    case Op::ADD:
      return {a + b, true};
    case Op::SUBTRACT:
      return {a - b, true};
    case Op::MULTIPLY:
      return {a * b, true};
    case Op::DIVIDE:
      return b == 0 ? Result<T>{} : Result<T>{a / b, true};
    case Op::NEGATE:
      return {-a, true};
    case Op::ABS:
      return {cuda::std::abs(a), true};
    case Op::REMAINDER:
    case Op::PMOD: {
      if (b == 0)
        return {};
      T r = cuda::std::fmod(a, b);
      if (op == Op::PMOD && r < 0)
        r = cuda::std::fmod(r + b, b);
      return {r, true};
    }
    case Op::ROUND:
    case Op::BROUND:
      return {round_float(a, places, op == Op::BROUND), true};
    default:
      return {};
  }
}
}  // namespace cudf_spark::row

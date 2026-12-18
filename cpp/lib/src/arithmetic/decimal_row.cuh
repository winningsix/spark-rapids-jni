// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "row.cuh"

namespace cudf_spark::row {
// Largest intermediate: 38-digit numerator shifted by up to 114 places
// (two input scales and an output scale). Store magnitudes separately from
// signs, so cancellation happens before precision checks. Base 10^9 keeps
// a limb product plus carry inside uint64_t.
struct Magnitude {
  static constexpr uint32_t base = 1000000000;
  uint32_t limb[18]{};
  int size = 0;

  __device__ explicit Magnitude(u128 x = 0)
  {
    while (x) {
      limb[size++] = x % base;
      x /= base;
    }
  }
  __device__ void trim()
  {
    while (size && !limb[size - 1]) --size;
  }
  __device__ int compare(Magnitude const& b) const
  {
    if (size != b.size)
      return size - b.size;
    for (int i = size - 1; i >= 0; --i) {
      if (limb[i] != b.limb[i])
        return int(limb[i]) - int(b.limb[i]);
    }
    return 0;
  }
  __device__ void add(Magnitude const& b)
  {
    uint32_t carry = 0;
    size = max(size, b.size);
    for (int i = 0; i < size; ++i) {
      uint32_t v = limb[i] + b.limb[i] + carry;
      carry = v >= base;
      limb[i] = v - carry * base;
    }
    if (carry)
      limb[size++] = carry;
  }
  // Requires *this >= b.
  __device__ void subtract(Magnitude const& b)
  {
    int borrow = 0;
    for (int i = 0; i < size; ++i) {
      int v = int(limb[i]) - int(b.limb[i]) - borrow;
      borrow = v < 0;
      limb[i] = v + borrow * base;
    }
    trim();
  }
  __device__ static Magnitude product(Magnitude const& a, Magnitude const& b)
  {
    Magnitude out;
    out.size = a.size + b.size;
    for (int i = 0; i < a.size; ++i) {
      uint64_t carry = 0;
      for (int j = 0; j < b.size; ++j) {
        uint64_t v = uint64_t(a.limb[i]) * b.limb[j] + out.limb[i + j] + carry;
        out.limb[i + j] = v % base;
        carry = v / base;
      }
      out.limb[i + b.size] = carry;
    }
    out.trim();
    return out;
  }
  __device__ void shift(int digits)
  {
    if (!size || !digits)
      return;
    while (digits >= 9) {
      for (int i = size; i > 0; --i) limb[i] = limb[i - 1];
      limb[0] = 0;
      ++size;
      digits -= 9;
    }
    uint32_t factor = 1;
    while (digits-- > 0) factor *= 10;
    uint64_t carry = 0;
    for (int i = 0; i < size; ++i) {
      uint64_t v = uint64_t(limb[i]) * factor + carry;
      limb[i] = v % base;
      carry = v / base;
    }
    if (carry)
      limb[size++] = carry;
  }
  __device__ int drop_one()
  {
    uint32_t rem = 0;
    for (int i = size - 1; i >= 0; --i) {
      uint32_t v = limb[i];
      limb[i] = v / 10 + rem * (base / 10);
      rem = v % 10;
    }
    trim();
    return rem;
  }
  __device__ void rescale(int change, bool even = false)
  {
    if (change >= 0) {
      shift(change);
      return;
    }
    bool sticky = false;
    while (change++ < -1 && size) sticky |= drop_one() != 0;
    int digit = drop_one();
    if (digit > 5 || (digit == 5 && (!even || sticky || (limb[0] & 1))))
      add(Magnitude(1));
  }
  // Decimal long division. Leave the exact remainder in *this.
  __device__ Magnitude divide(Magnitude const& d)
  {
    Magnitude q, step = d;
    int places = 0;
    while (compare(step) >= 0) {
      step.shift(1);
      ++places;
    }
    while (places-- > 0) {
      step.drop_one();
      q.shift(1);
      while (compare(step) >= 0) {
        subtract(step);
        ++q.limb[0];
        if (!q.size)
          q.size = 1;
      }
    }
    return q;
  }
  __device__ Result<i128> finish(bool negative, i128 bound) const
  {
    if (size > 5 || (size == 5 && limb[4] >= 100))
      return {};
    u128 value = 0;
    for (int i = size - 1; i >= 0; --i) {
      value = value * base + limb[i];
      if (value >= static_cast<u128>(bound))
        return {};
    }
    return {negative ? -static_cast<i128>(value) : static_cast<i128>(value), true};
  }
};

__device__ inline u128 magnitude(i128 v)
{
  return v < 0 ? 0 - static_cast<u128>(v) : static_cast<u128>(v);
}

// All scales below are Spark scales, including the requested result scale.
__device__ inline Result<i128> decimal(Op op, i128 x, i128 y, int sx, int sy, int out, int places,
                                       i128 bound)
{
  if (op == Op::MAKE_DECIMAL || (sx == out && (op == Op::ABS || op == Op::NEGATE))) {
    if (magnitude(x) >= static_cast<u128>(bound))
      return {};
    return {op == Op::NEGATE ? -x : op == Op::ABS && x < 0 ? -x : x, true};
  }
  bool neg = x < 0;
  Magnitude a(magnitude(x)), b(magnitude(y));
  int scale = sx;
  switch (op) {
    case Op::ADD:
    case Op::SUBTRACT:
    case Op::REMAINDER:
    case Op::PMOD: {
      scale = max(sx, sy);
      a.shift(scale - sx);
      b.shift(scale - sy);
      if (op == Op::REMAINDER || op == Op::PMOD) {
        if (!b.size)
          return {};
        a.divide(b);
        if (op == Op::PMOD && neg && a.size && y > 0) {
          b.subtract(a);
          a = b;
          neg = false;
        }
      } else if (neg == ((y < 0) != (op == Op::SUBTRACT)))
        a.add(b);
      else if (a.compare(b) >= 0)
        a.subtract(b);
      else {
        b.subtract(a);
        a = b;
        neg = !neg;
      }
      break;
    }
    case Op::MULTIPLY:
      a = Magnitude::product(a, b);
      neg = neg != (y < 0);
      scale = sx + sy;
      break;
    case Op::DIVIDE:
    case Op::INTEGER_DIVIDE: {
      if (!b.size)
        return {};
      int shift = out + sy - sx;
      if (shift > 0)
        a.shift(shift);
      else
        b.shift(-shift);
      auto q = a.divide(b);
      if (op == Op::DIVIDE) {
        a.add(a);
        if (a.compare(b) >= 0)
          q.add(Magnitude(1));
      }
      return q.finish(neg != (y < 0), bound);
    }
    case Op::ROUND:
    case Op::BROUND:
      if (places < sx - 39)
        return {0, true};
      if (places < sx) {
        a.rescale(places - sx, op == Op::BROUND);
        scale = places;
      }
      break;
    case Op::NEGATE:
      neg = !neg;
      break;
    case Op::ABS:
      neg = false;
      break;
    default:
      return {};
  }
  a.rescale(out - scale);
  return a.finish(neg, bound);
}
}  // namespace cudf_spark::row

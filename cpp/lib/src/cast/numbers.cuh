/*
 * Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once
#include "ftos_converter.cuh"
#include <cuda/std/bit>
#include <cuda/std/cmath>
#include <cuda/std/limits>
namespace cudf_spark_jni::numbers {
__device__ __inline__ bool is_digit(char c) { return c >= '0' && c <= '9'; }

// (1) Scale `digits * 10^q` exactly into a 128-bit value.
//
// Returns `quotient128 * 2^binary_scale` exactly equal to `digits * 10^q`, plus
// the q<0 truncation remainder that the rounding step will fold into the
// sticky bit. Three sub-cases:
//   q < 0:  quotient128 = (digits << 64) / 10^|q|, binary_scale = -64.
//   q > 0:  quotient128 = digits * 10^q (exact in 128 bits), binary_scale = 0.
//   q == 0: quotient128 = digits, binary_scale = 0.
//
// Caller precondition: `digits > 2^53 AND |q| <= 19`. Under those bounds 10^|q|
// fits in uint64_t and `digits * 10^q` fits in 128 bits.
struct scaled_uint128 {
  __uint128_t quotient128;
  uint64_t division_rem;
  int binary_scale;
};

__device__ __inline__ scaled_uint128 scale_digits_times_pow10(uint64_t digits, int q)
{
  assert(digits > (1ULL << 53));
  int const abs_q = cuda::std::abs(q);
  assert(abs_q <= 19);

  // 10^abs_q for abs_q in [0, 19], exact as uint64_t.
  static constexpr uint64_t k_pow10[20] = {1ULL,
                                           10ULL,
                                           100ULL,
                                           1'000ULL,
                                           10'000ULL,
                                           100'000ULL,
                                           1'000'000ULL,
                                           10'000'000ULL,
                                           100'000'000ULL,
                                           1'000'000'000ULL,
                                           10'000'000'000ULL,
                                           100'000'000'000ULL,
                                           1'000'000'000'000ULL,
                                           10'000'000'000'000ULL,
                                           100'000'000'000'000ULL,
                                           1'000'000'000'000'000ULL,
                                           10'000'000'000'000'000ULL,
                                           100'000'000'000'000'000ULL,
                                           1'000'000'000'000'000'000ULL,
                                           10'000'000'000'000'000'000ULL};
  uint64_t const pow10_abs_q            = k_pow10[abs_q];

  if (q < 0) {
    __uint128_t const numerator = static_cast<__uint128_t>(digits) << 64;
    __uint128_t const quotient  = numerator / pow10_abs_q;
    // Equivalent to `numerator % pow10_abs_q` but saves one 128-bit division
    // by reusing `quotient`.
    uint64_t const rem =
      static_cast<uint64_t>(numerator - quotient * static_cast<__uint128_t>(pow10_abs_q));
    return {quotient, rem, -64};
  }
  if (q > 0) {
    __uint128_t const quotient =
      static_cast<__uint128_t>(digits) * static_cast<__uint128_t>(pow10_abs_q);
    return {quotient, 0, 0};
  }
  return {static_cast<__uint128_t>(digits), 0, 0};
}

// (2) Locate the MSB of a non-zero 128-bit value.
//
// `__clzll(x)` is the CUDA count-leading-zeros intrinsic on a 64-bit unsigned
// integer, so `63 - __clzll(x)` is the index of the most-significant set bit.
// For 128-bit inputs we split into hi/lo limbs and only inspect the upper when
// it is non-zero; otherwise the MSB lives in the lower 64 bits.
//
// Caller precondition guarantees `value != 0` (see callers of
// `scale_digits_times_pow10`: every branch produces a value at least `digits`,
// which is > 2^53).
__device__ __inline__ int locate_msb_uint128(__uint128_t value)
{
  uint64_t const hi = static_cast<uint64_t>(value >> 64);
  if (hi != 0) { return 127 - __clzll(hi); }
  uint64_t const lo = static_cast<uint64_t>(value);
  assert(lo != 0);
  return 63 - __clzll(lo);
}

// (3) Round the top 53 bits of a 128-bit integer to nearest-ties-to-even.
//
// `msb_pos` is the bit index of the leading 1 (so the 53-bit mantissa is at
// bits [msb_pos-52 .. msb_pos]). The remaining low bits feed the round and
// sticky decisions; the q<0 truncation remainder threads in as an additional
// sticky input. On overflow back into bit 53 the function renormalizes by
// shifting right and incrementing the unbiased exponent.
struct rounded_mantissa {
  uint64_t mantissa;
  int unbiased_exp;
};

__device__ __inline__ rounded_mantissa round_top_53_bits(__uint128_t quotient128,
                                                         uint64_t division_rem,
                                                         int msb_pos,
                                                         int binary_scale)
{
  int const shift = msb_pos - 52;

  // Caller precondition: digits > 2^53 implies msb_pos(quotient128) > 52 in
  // every (q < 0, q == 0, q > 0) scaling branch, so `shift > 0` always holds
  // and the `shift <= 0` left-shift branch is unreachable.
  assert(shift > 0);

  // Shift in [1, 127]. All bit ops use __uint128_t to avoid undefined 64-bit
  // shifts at the shift == 64 boundary.
  uint64_t const mantissa    = static_cast<uint64_t>(quotient128 >> shift);
  bool const round_bit       = (static_cast<uint64_t>(quotient128 >> (shift - 1)) & 1ULL) != 0;
  __uint128_t const low_mask = (static_cast<__uint128_t>(1) << (shift - 1)) - 1;
  bool const sticky          = ((quotient128 & low_mask) != 0) || (division_rem != 0);

  uint64_t rounded = mantissa;
  if (round_bit && (sticky || (mantissa & 1ULL))) { rounded += 1; }

  int unbiased_exp = msb_pos + binary_scale;
  if (rounded >= (1ULL << 53)) {
    rounded >>= 1;
    unbiased_exp += 1;
  }
  return {rounded, unbiased_exp};
}

// (4) Assemble the IEEE 754 double bit pattern.
//
// Combines the normalized 53-bit mantissa, the unbiased exponent, and the sign
// into the standard 1+11+52 layout, then bit-casts to double.
__device__ __inline__ double assemble_ieee754_double(uint64_t mantissa, int unbiased_exp, int sign)
{
  int const biased_exp = unbiased_exp + 1023;

  // Subnormal range (biased_exp <= 0) and overflow-to-infinity (biased_exp
  // >= 0x7FF) are both unreachable: msb_pos lies in [53, 127] under the
  // caller's precondition, binary_scale lies in {0, -64}, so unbiased_exp is
  // in [-11, 127] and biased_exp is in [1012, 1150], well inside the normal
  // range [1, 0x7FE]. The default path handles subnormals and overflows.
  assert(biased_exp > 0 && biased_exp < 0x7FF);

  uint64_t const mant_bits = mantissa & ((1ULL << 52) - 1);
  uint64_t bits            = (static_cast<uint64_t>(biased_exp) << 52) | mant_bits;
  if (sign < 0) { bits |= (1ULL << 63); }
  return cuda::std::bit_cast<double>(bits);
}

// For digits above 2^53 and |q| <= 19 the decimal factor fits in uint64_t.
// Retain the low bits through scaling and round just once to binary64.
__device__ __inline__ double correctly_rounded_uint64_times_pow10(uint64_t digits, int q, int sign)
{
  auto const scaled = scale_digits_times_pow10(digits, q);
  int const msb_pos = locate_msb_uint128(scaled.quotient128);
  auto const rounded =
    round_top_53_bits(scaled.quotient128, scaled.division_rem, msb_pos, scaled.binary_scale);
  return assemble_ieee754_double(rounded.mantissa, rounded.unbiased_exp, sign);
}

using wide = __uint128_t;

struct decimal {
  wide digits{};
  int64_t exponent{};
  bool negative{};
  int guard{};
};

__device__ inline bool parse(char const* s, int n, decimal& v, bool allow_point = true,
                             bool allow_exp = true, bool floating = false)
{
  int i = 0;
  if (i < n && (s[i] == '+' || s[i] == '-')) v.negative = s[i++] == '-';
  bool dot = false;
  bool seen = false;
  int kept = 0;
  int64_t dropped = 0;
  for (; i < n; ++i) {
    char c = s[i];
    if (c == '.' && allow_point && !dot) {
      dot = true;
      continue;
    }
    if (!is_digit(c)) break;
    seen = true;
    v.exponent -= dot;
    if (!kept && c == '0') continue;
    if (kept < 38) {
      v.digits = v.digits * 10 + (c - '0');
      ++kept;
    } else if (dropped++ == 0) {
      v.guard = c - '0';
    }
  }
  if (allow_exp && i < n && (s[i] == 'e' || s[i] == 'E')) {
    ++i;
    bool neg = i < n && s[i] == '-';
    if (neg || (i < n && s[i] == '+')) ++i;
    if (i == n || !is_digit(s[i])) return false;
    int64_t e = 0;
    while (i < n && is_digit(s[i])) {
      if (e <= INT_MAX) e = e * 10 + s[i] - '0';
      ++i;
    }
    v.exponent += neg ? -e : e;
    if (!floating && (e > INT_MAX || v.exponent < INT_MIN || v.exponent > INT_MAX)) return false;
  }
  v.exponent += dropped;
  return seen && i == n;
}

// At a rounding boundary the input can differ from a binary midpoint only
// after the 38 digits retained by parse(). Compare the original significand
// to the exact decimal expansion of (2 * lower + 1) * 2^(step - 1).
static __device__ __noinline__ bool round_at_midpoint(decimal v, uint64_t lower, int step,
                                                      char const* source, int n)
{
  // A binary64 midpoint needs at most 768 significant decimal digits
  // (54 bits multiplied by at most 5^1075).
  constexpr uint32_t base = 1'000'000'000;
  uint32_t limbs[86];
  int count = 0;
  for (uint64_t x = 2 * lower + 1; x; x /= base) limbs[count++] = x % base;
  int power = step - 1;
  for (int left = abs(power); left > 0;) {
    uint32_t factor = 1;
    int chunk = min(left, power < 0 ? 12 : 29);
    left -= chunk;
    if (power < 0) {
      for (int j = 0; j < chunk; ++j) factor *= 5;
    } else {
      factor <<= chunk;
    }
    uint64_t carry = 0;
    for (int j = 0; j < count; ++j) {
      uint64_t x = uint64_t(limbs[j]) * factor + carry;
      limbs[j] = x % base;
      carry = x / base;
    }
    if (carry) limbs[count++] = carry;
  }

  int places = 1;
  uint32_t divisor = 1;
  while (limbs[count - 1] / divisor >= 10) {
    divisor *= 10;
    ++places;
  }
  int midpoint_point = min(0, power) + 9 * (count - 1) + places;
  char digits[39];
  int start = sizeof(digits);
  for (wide x = v.digits; x; x /= 10) digits[--start] = '0' + x % 10;
  int input_point = int(v.exponent) + int(sizeof(digits)) - start;
  if (input_point != midpoint_point) return input_point > midpoint_point;
  if (!source) {
    source = digits + start;
    n = int(sizeof(digits)) - start;
  }
  int i = 0;
  while (i < n && (!is_digit(source[i]) || source[i] == '0')) ++i;
  for (int j = count - 1; j >= 0; --j) {
    for (; divisor; divisor /= 10) {
      if (i < n && source[i] == '.') ++i;
      int actual = i < n && is_digit(source[i]) ? source[i++] - '0' : 0;
      int expected = (limbs[j] / divisor) % 10;
      if (actual != expected) return actual > expected;
    }
    divisor = base / 10;
  }
  for (; i < n && (source[i] == '.' || is_digit(source[i])); ++i)
    if (source[i] > '0') return true;
  return lower & 1;
}

// Scale a lower bound in chunks of at most 10^8. Each truncation retains
// at least 100 bits. Across at most 46 chunks the relative error stays
// below 2^-92, including any discarded decimal tail. Only a value this
// close to a midpoint needs the full decimal comparison.
template <typename T>
__device__ inline T as_real(decimal v, char const* source = nullptr, int n = 0)
{
  using limits = cuda::std::numeric_limits<T>;
  T sign = v.negative ? T(-1) : T(1);
  if (!v.digits || v.exponent < -362) return sign * T(0);
  if (v.exponent > 308) return sign * limits::infinity();
  int q = int(v.exponent);
  if (v.digits <= UINT64_MAX && abs(q) <= 19) {
    uint64_t d = v.digits;
    if constexpr (sizeof(T) == 8) {
      if (d > (1ULL << 53))
        return correctly_rounded_uint64_times_pow10(d, q, int(sign));
    }
    // Both operands are exactly representable. Use one target-width rounding.
    if (d <= (1ULL << limits::digits) && (sizeof(T) == 8 || abs(q) <= 10)) {
      uint64_t factor = 1;
      for (int j = 0; j < abs(q); ++j) factor *= 10;
      return sign * (q < 0 ? T(d) / T(factor) : T(d) * T(factor));
    }
  }
  wide x = v.digits;
  int scale = 0;
  while (q) {
    int chunk = min(abs(q), 8);
    uint32_t factor = 1;
    for (int j = 0; j < chunk; ++j) factor *= 10;
    int shift = (q < 0 ? 127 : 100) - locate_msb_uint128(x);
    x = shift < 0 ? x >> -shift : x << shift;
    scale -= shift;
    if (q < 0) {
      x /= factor;
      q += chunk;
    } else {
      x *= factor;
      q -= chunk;
    }
  }
  int top = locate_msb_uint128(x);
  int exponent = top + scale;
  if (exponent >= limits::max_exponent) return sign * limits::infinity();
  constexpr int min_step = limits::min_exponent - limits::digits;
  if (exponent < min_step - 1) {
    // Half the smallest subnormal is itself a power of two. A truncated
    // lower bound just below it has a smaller exponent than the midpoint.
    bool up = exponent == min_step - 2 && round_at_midpoint(v, 0, min_step, source, n);
    return sign * (up ? limits::denorm_min() : T(0));
  }
  int step = max(exponent + 1, limits::min_exponent) - limits::digits;
  int shift = step - scale;
  if (shift <= 0) return sign * T(ldexp(double(uint64_t(x)), scale));
  uint64_t lower = shift == 128 ? 0 : uint64_t(x >> shift);
  wide half = wide(1) << (shift - 1);
  wide tail = x & (half + (half - 1));
  bool up = tail > half;
  if (!up && half - tail <= (x >> 92))
    up = round_at_midpoint(v, lower, step, source, n);
  return sign * T(ldexp(double(lower + up), step));
}

__device__ inline double json_number(char const* p, int n)
{
  decimal value{};
  parse(p, n, value, true, true, true);
  return as_real<double>(value, p, n);
}
}  // namespace cudf_spark_jni::numbers

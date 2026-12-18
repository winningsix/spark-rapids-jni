// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "rows.cuh"
#include "numbers.cuh"

namespace cudf_spark_jni::rows {
using numbers::decimal;
using numbers::wide;

__host__ __device__ inline bool integer(id t)
{
  return t >= id::INT8 && t <= id::INT64;
}
__host__ __device__ inline bool floating(id t)
{
  return t == id::FLOAT32 || t == id::FLOAT64;
}
__host__ __device__ inline bool fixed(id t)
{
  return t == id::DECIMAL32 || t == id::DECIMAL64 || t == id::DECIMAL128;
}

__device__ inline int64_t integral(input_view const& v, int i)
{
  switch (v.type) {
    case id::INT8:
      return static_cast<int8_t const*>(v.data)[i];
    case id::INT16:
      return static_cast<int16_t const*>(v.data)[i];
    case id::INT32:
    case id::DECIMAL32:
      return static_cast<int32_t const*>(v.data)[i];
    default:
      return static_cast<int64_t const*>(v.data)[i];
  }
}

__device__ inline decimal exact(input_view const& v, int i)
{
  __int128_t x =
      v.type == id::DECIMAL128 ? static_cast<__int128_t const*>(v.data)[i] : integral(v, i);
  return {x < 0 ? -wide(x) : wide(x), v.scale, x < 0};
}

__device__ inline double real(input_view const& v, int i)
{
  return v.type == id::FLOAT32 ? static_cast<float const*>(v.data)[i]
                               : static_cast<double const*>(v.data)[i];
}

__device__ inline bool matches(StringView s, char const* word)
{
  for (int j = 0; j < s.bytes; ++j)
    if (!word[j] || (s.data[j] | 32) != word[j])
      return false;
  return !word[s.bytes];
}

template <typename T>
__device__ inline bool parse_real(StringView s, T& result)
{
  bool signed_value = s.bytes && (*s.data == '-' || *s.data == '+');
  StringView body{s.data + signed_value, s.bytes - signed_value};
  if (matches(body, "inf") || matches(body, "infinity")) {
    result = *s.data == '-' ? -INFINITY : INFINITY;
    return true;
  }
  if (matches(body, "nan")) {
    result = NAN;
    return true;
  }
  if (s.bytes) {
    char last = s.data[s.bytes - 1] | 32;
    if (last == 'd' || last == 'f')
      --s.bytes;
  }
  decimal d{};
  if (!numbers::parse(s.data, s.bytes, d, true, true, true))
    return false;
  result = numbers::as_real<T>(d, s.data, s.bytes);
  return true;
}

struct target_type {
  id type;
  int scale;
  wide limit;
  EvalMode mode;
};

/// Truncate toward zero for integral targets. Decimal ties round away from
/// zero. The guard digit is needed when all retained digits fit the result.
__device__ inline bool rescale(decimal& d, target_type t, bool wrap)
{
  int64_t shift = d.exponent - t.scale;
  if (shift < -39) {
    d.digits = 0;
  } else if (shift < 0) {
    for (; shift < 0; ++shift) {
      d.guard = d.digits % 10;
      d.digits /= 10;
    }
    if (fixed(t.type) && d.guard >= 5)
      ++d.digits;
  } else if (!shift) {
    if (fixed(t.type) && d.guard >= 5)
      ++d.digits;
  } else if (d.digits) {
    if (shift > 38)
      return false;
    for (; shift; --shift) {
      if (!wrap && d.digits > t.limit / 10)
        return false;
      d.digits *= 10;
    }
  }
  return wrap || d.digits < t.limit || (integer(t.type) && d.negative && d.digits == t.limit);
}

__device__ inline bool store_int(void* dst, int row, id type, int64_t x, bool wrap)
{
  switch (type) {
    case id::INT8:
      static_cast<int8_t*>(dst)[row] = int8_t(x);
      return wrap || x == int8_t(x);
    case id::INT16:
      static_cast<int16_t*>(dst)[row] = int16_t(x);
      return wrap || x == int16_t(x);
    case id::INT32:
    case id::DECIMAL32:
      static_cast<int32_t*>(dst)[row] = int32_t(x);
      return wrap || x == int32_t(x);
    default:
      static_cast<int64_t*>(dst)[row] = x;
      return true;
  }
}

/// JVM narrowing converts via a saturating int32 before byte/short truncation.
__device__ inline bool narrow(double x, target_type t, int64_t& value)
{
  double y = trunc(x);
  if (t.mode != EvalMode::LEGACY) {
    double bound = double(uint64_t(t.limit));
    if (!(y >= -bound && y < bound))
      return false;
  }
  bool large = t.type == id::INT64;
  double bound = large ? 0x1p63 : 0x1p31;
  value = isnan(y)      ? 0
          : y >= bound  ? (large ? INT64_MAX : INT32_MAX)
          : y <= -bound ? (large ? INT64_MIN : INT32_MIN)
                        : int64_t(y);
  return true;
}

template <typename T>
__device__ inline bool to_real(input_view const& v, int i, StringView s, T& x)
{
  if (v.type == id::STRING)
    return parse_real(s, x);
  if (integer(v.type))
    x = T(integral(v, i));
  else if (floating(v.type))
    x = T(real(v, i));
  else
    x = numbers::as_real<T>(exact(v, i));
  return true;
}

__device__ inline bool convert(input_view const& v, int i, target_type t, void* dst, int row)
{
  bool legacy = t.mode == EvalMode::LEGACY;
  if (integer(v.type) && integer(t.type)) {
    return store_int(dst, row, t.type, integral(v, i), legacy);
  }
  StringView s{};
  if (v.type == id::STRING) {
    s = v.string_at(i);
    while (s.bytes && static_cast<unsigned char>(*s.data) <= ' ') {
      ++s.data;
      --s.bytes;
    }
    while (s.bytes && static_cast<unsigned char>(s.data[s.bytes - 1]) <= ' ') --s.bytes;
  }
  if (floating(t.type)) {
    if (t.type == id::FLOAT32)
      return to_real(v, i, s, static_cast<float*>(dst)[row]);
    return to_real(v, i, s, static_cast<double*>(dst)[row]);
  }
  decimal d{};
  if (v.type == id::STRING) {
    if (!numbers::parse(s.data, s.bytes, d, legacy || fixed(t.type), fixed(t.type)))
      return false;
  } else if (floating(v.type)) {
    auto x = real(v, i);
    if (integer(t.type)) {
      int64_t val;
      return narrow(x, t, val) && store_int(dst, row, t.type, val, legacy);
    }
    if (!isfinite(x))
      return false;
    // Spark promotes float to double before BigDecimal.valueOf.
    char text[32];
    int len = ftos_converter::float_to_string(x, text);
    if (!numbers::parse(text, len, d))
      return false;
  } else {
    d = exact(v, i);
  }
  bool wrap = legacy && integer(t.type) && fixed(v.type);
  if (!rescale(d, t, wrap))
    return false;
  wide bits = d.negative ? -d.digits : d.digits;
  if (t.type == id::DECIMAL128) {
    static_cast<__int128_t*>(dst)[row] = __int128_t(bits);
    return true;
  }
  return store_int(dst, row, t.type, int64_t(bits), true);
}

__device__ inline int format_decimal(decimal d, char* out, bool plain)
{
  if (plain && !d.digits && d.exponent > 0)
    d.exponent = 0;
  char digits[40];
  int n = 0;
  do {
    digits[n++] = '0' + d.digits % 10;
    d.digits /= 10;
  } while (d.digits);
  int len = 0;
  auto put = [&](char c) {
    if (out)
      out[len] = c;
    ++len;
  };
  if (d.negative)
    put('-');
  int point = n + int(d.exponent);
  if (!plain && (d.exponent > 0 || point - 1 < -6)) {
    put(digits[n - 1]);
    if (n > 1)
      put('.');
    for (int j = n - 2; j >= 0; --j) put(digits[j]);
    put('E');
    put(point >= 1 ? '+' : '-');
    int exp = abs(point - 1);
    if (exp >= 10)
      put('0' + exp / 10);
    put('0' + exp % 10);
  } else {
    if (point <= 0)
      put('0');
    for (int j = min(0, point); j < max(point, n); ++j) {
      if (j == point)
        put('.');
      put(j < 0 || j >= n ? '0' : digits[n - j - 1]);
    }
  }
  return len;
}

struct formatter {
  bool plain;
  __device__ inline text_result operator()(input_view const& v, int i, char* dst) const
  {
    int len;
    if (v.type == id::STRING) {
      auto s = v.string_at(i);
      if (dst && s.bytes)
        memcpy(dst, s.data, s.bytes);
      len = s.bytes;
    } else if (floating(v.type)) {
      char text[32];
      auto x = real(v, i);
      if (v.type == id::FLOAT32 &&
          fabs(x) == double(cuda::std::numeric_limits<float>::denorm_min())) {
        len = x < 0 ? 8 : 7;
        memcpy(text, x < 0 ? "-1.4E-45" : "1.4E-45", len);
      } else if (v.type == id::FLOAT32) {
        len = ftos_converter::float_to_string(float(x), text);
      } else if (ftos_converter::is_min_subnormal_double(x)) {
        len = ftos_converter::d2s_buffered_n_json(x, text);
      } else {
        len = ftos_converter::float_to_string(x, text);
      }
      if (dst)
        memcpy(dst, text, len);
    } else {
      len = format_decimal(exact(v, i), dst, plain);
    }
    return {true, len, len};
  }
};
}  // namespace cudf_spark_jni::rows

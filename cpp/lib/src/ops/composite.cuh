/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "hash.cuh"
#include "keys.cuh"
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>

namespace cudf_spark::ops::detail {
using id = cudf::type_id;

struct Field {
  void const* data;
  void const* offsets;
  uint32_t const* mask;
  int offset;
  id type;
  int scale;
  bool large;
  void const* indices;
  uint32_t const* index_mask;
  int index_offset, width;

  __device__ static bool missing(uint32_t const* bits, int r)
  {
    return bits && !(bits[r / 32] & (1u << (r % 32)));
  }
  __device__ int row(int i) const
  {
    if (indices) {
      i += index_offset;
      if (missing(index_mask, i)) return -1;
      if (width == 1)
        i = static_cast<uint8_t const*>(indices)[i];
      else if (width == 2)
        i = static_cast<uint16_t const*>(indices)[i];
      else
        i = static_cast<int const*>(indices)[i];
    }
    i += offset;
    return missing(mask, i) ? -1 : i;
  }
  template <class T> __device__ T get(int r) const { return static_cast<T const*>(data)[r]; }
  __device__ int64_t number(int r) const
  {
    switch (type) {
    case id::BOOL8: return get<int8_t>(r) != 0;
    case id::INT8: return get<int8_t>(r);
    case id::INT16: return get<int16_t>(r);
    case id::INT32:
    case id::DECIMAL32:
    case id::TIMESTAMP_DAYS: return get<int>(r);
    default: return get<int64_t>(r);
    }
  }
  __device__ int64_t start(int r) const
  {
    return large ? static_cast<int64_t const*>(offsets)[r] : static_cast<int const*>(offsets)[r];
  }
  __device__ int hash(int r, int seed) const
  {
    switch (type) {
    case id::STRING: {
      auto begin = start(r);
      return hash_string(static_cast<char const*>(data) + begin, start(r + 1) - begin, seed);
    }
    case id::FLOAT32: {
      auto x = get<float>(r);
      return hash32(isnan(x) ? 0x7fc00000u : __float_as_uint(x == 0 ? 0.f : x), seed);
    }
    case id::FLOAT64: {
      auto x = get<double>(r);
      return hash64(isnan(x) ? 0x7ff8000000000000ULL : __double_as_longlong(x == 0 ? 0. : x), seed);
    }
    case id::DECIMAL128: {
      // Java BigInteger.toByteArray uses minimal signed big-endian bytes.
      auto x = get<__int128_t>(r);
      char bytes[16];
      int i = 16;
      do {
        bytes[--i] = char(x);
        x >>= 8;
      } while (i && !((x == 0 && bytes[i] >= 0) || (x == -1 && bytes[i] < 0)));
      return hash_string(bytes + i, 16 - i, seed);
    }
    case id::DECIMAL32:
    case id::DECIMAL64:
    case id::INT64:
    case id::TIMESTAMP_MICROSECONDS: return hash64(number(r), seed);
    default: return hash32(number(r), seed);
    }
  }
  template <class T> __device__ static int compare(T x, T y) { return (x > y) - (x < y); }
  __device__ int compare_at(int a, Field const& other, int b) const
  {
    a = row(a);
    b = other.row(b);
    if (a < 0 || b < 0) return (a >= 0) - (b >= 0);
    switch (type) {
    case id::STRING: {
      auto x = start(a), y = other.start(b);
      auto n = start(a + 1) - x, m = other.start(b + 1) - y;
      auto l = static_cast<uint8_t const*>(data) + x;
      auto r = static_cast<uint8_t const*>(other.data) + y;
      for (int64_t j = 0; j < n && j < m; ++j)
        if (l[j] != r[j]) return compare(l[j], r[j]);
      return compare(n, m);
    }
    case id::FLOAT32:
    case id::FLOAT64: {
      double x = type == id::FLOAT32 ? get<float>(a) : get<double>(a);
      double y = type == id::FLOAT32 ? other.get<float>(b) : other.get<double>(b);
      return isnan(x) || isnan(y) ? compare(bool(isnan(x)), bool(isnan(y))) : compare(x, y);
    }
    case id::DECIMAL128: return compare(get<__int128_t>(a), other.get<__int128_t>(b));
    default: return compare(number(a), other.number(b));
    }
  }
};

// Passed in kernel parameter memory. No device descriptor allocation or host
// lifetime dependency.
struct Keys {
  Field fields[16];
  int size;
  __device__ int hash(int row, bool* valid = nullptr) const
  {
    int seed = 42;
    for (int i = 0; i < size; ++i) {
      auto const& f = fields[i];
      int r = f.row(row);
      if (r >= 0)
        seed = f.hash(r, seed);
      else if (valid)
        *valid = false;
    }
    return seed;
  }
  __device__ int compare(int a, Keys const& other, int b) const
  {
    for (int i = 0; i < size; ++i) {
      int d = fields[i].compare_at(a, other.fields[i], b);
      if (d) return d;
    }
    return 0;
  }
  void check(Keys const& other) const
  {
    CUDF_EXPECTS(size == other.size, "Key arity mismatch");
    for (int i = 0; i < size; ++i)
      CUDF_EXPECTS(fields[i].type == other.fields[i].type &&
                       fields[i].scale == other.fields[i].scale,
                   "Key type mismatch");
  }
};
inline Keys keys(BatchView const& b, std::span<int const> cols, ExecContext& c)
{
  Keys out{};
  CUDF_EXPECTS(!cols.empty() && cols.size() <= std::size(out.fields),
               "Expected 1 to 16 key columns");
  for (int col : cols) {
    CUDF_EXPECTS(col >= 0 && col < b.num_columns(), "Invalid key index");
    auto const& h = b.columns()[col];
    CUDF_EXPECTS(h.size() == b.physical_base_rows() && (h.encoding() == ColumnEncoding::FLAT ||
                                                        h.encoding() == ColumnEncoding::DICTIONARY),
                 "Invalid physical key");
    auto v = h.flat_view();
    auto& f = out.fields[out.size++];
    if (h.encoding() == ColumnEncoding::DICTIONARY || v.type().id() == id::DICTIONARY32) {
      auto idx = v;
      if (h.encoding() == ColumnEncoding::DICTIONARY)
        v = h.dict_values().flat_view();
      else {
        cudf::dictionary_column_view d(v);
        idx = d.get_indices_annotated();
        v = d.keys();
      }
      auto t = idx.type().id();
      CUDF_EXPECTS(t == id::UINT8 || t == id::UINT16 || t == id::UINT32 || t == id::INT32,
                   "Invalid index type");
      f.indices = idx.head();
      f.index_mask = idx.null_mask();
      f.index_offset = idx.offset();
      f.width = t == id::UINT8 ? 1 : t == id::UINT16 ? 2 : 4;
    }
    f.type = v.type().id();
    f.data = v.head();
    f.mask = v.null_mask();
    f.offset = v.offset();
    switch (f.type) {
    case id::STRING:
      if (v.size()) {
        cudf::strings_column_view s(v);
        f.data = s.chars_begin(c.stream);
        f.offsets = s.offsets().head();
        f.large = s.offsets().type().id() == id::INT64;
      }
      break;
    case id::DECIMAL32:
    case id::DECIMAL64:
    case id::DECIMAL128: f.scale = v.type().scale(); break;
    case id::FLOAT32:
    case id::FLOAT64:
    case id::INT8:
    case id::INT16:
    case id::INT32:
    case id::INT64:
    case id::BOOL8:
    case id::TIMESTAMP_DAYS:
    case id::TIMESTAMP_MICROSECONDS: break;
    default: CUDF_FAIL("Unsupported key type");
    }
  }
  return out;
}
} // namespace cudf_spark::ops::detail

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf_spark/data/batch_view.hpp>
#include <cudf_spark/exception_with_row_index.hpp>

#include <span>
#include <variant>

namespace cudf_spark
{

// Device byte range. Empty values can have a null pointer. Validity is independent.
struct Utf8View {
  char const* data;
  int32_t bytes;
};

// Borrowed STRING_VIEW input for engines that already have per-row device pointers.
// The mask starts at the same physical row as the views, before applying offset.
struct StringViews {
  Utf8View const* data;
  cudf::size_type size;
  cudf::bitmask_type const* validity = nullptr;
  cudf::size_type offset = 0;
};

// ColumnHandle may contain flat strings, a broadcast scalar, or dictionary indices.
// Keep borrowed storage alive until ctx.stream completes. Inactive rows yield null.
// All operands, including constants, must have the same logical row count.
using StringInput = std::variant<ColumnHandle, StringViews>;

ColumnHandle reverse_strings(StringInput const& input, ExecContext& ctx, ActiveRowMask active = {});
ColumnHandle utf8_length(StringInput const& input, ExecContext& ctx, ActiveRowMask active = {});
ColumnHandle concat(std::span<StringInput const> inputs, ExecContext& ctx,
                    ActiveRowMask active = {});
ColumnHandle substring_index(StringInput const& input, StringInput const& delimiter, int32_t count,
                             ExecContext& ctx, ActiveRowMask active = {});

// LIKE uses an ASCII escape. Malformed escapes yield null or throw in ANSI mode.
ColumnHandle like(StringInput const& input, StringInput const& pattern, ExecContext& ctx,
                  ActiveRowMask active = {}, char escape = '\\');

// Evaluate LIKE(substring_index(input, delimiter, count), pattern) without
// materializing intermediate strings. Errors are indexed by logical output row.
ColumnHandle substring_index_like(StringInput const& input, StringInput const& delimiter,
                                  int32_t count, StringInput const& pattern, ExecContext& ctx,
                                  ActiveRowMask active = {}, char escape = '\\');

}  // namespace cudf_spark

#ifdef __CUDACC__
namespace cudf_spark::row
{
// Spark's UTF8String first-byte table, clamped at the row boundary as in reverse_strings.cu.
__device__ inline int width(Utf8View s, int pos)
{
  auto b = static_cast<unsigned char>(s.data[pos]);
  int len = b < 0xc2 || b > 0xf4 ? 1 : b <= 0xdf ? 2 : b <= 0xef ? 3 : 4;
  return len < s.bytes - pos ? len : s.bytes - pos;
}

__device__ inline int length(Utf8View s)
{
  int n = 0;
  for (int i = 0; i < s.bytes; i += width(s, i)) ++n;
  return n;
}

__device__ inline void reverse(Utf8View s, char* dest)
{
  for (int i = 0; i < s.bytes;) {
    int len = width(s, i);
    for (int j = 0; j < len; ++j) dest[s.bytes - i - len + j] = s.data[i + j];
    i += len;
  }
}

__device__ inline bool equal_bytes(char const* a, char const* b, int n)
{
  for (int i = 0; i < n; ++i)
    if (a[i] != b[i])
      return false;
  return true;
}

// Spark counts overlapping matches, so visit every possible byte start.
// Move the signed count towards zero to avoid negating INT_MIN.
__device__ inline Utf8View substring_index(Utf8View s, Utf8View d, int count)
{
  if (!count || !d.bytes)
    return {s.data, 0};
  if (count > 0) {
    for (int i = 0; i <= s.bytes - d.bytes; ++i) {
      if (equal_bytes(s.data + i, d.data, d.bytes) && --count == 0)
        return {s.data, i};
    }
  } else {
    for (int i = s.bytes - d.bytes; i >= 0; --i) {
      if (equal_bytes(s.data + i, d.data, d.bytes) && ++count == 0)
        return {s.data + i + d.bytes, s.bytes - i - d.bytes};
    }
  }
  return s;
}

// Validate the entire pattern, including suffixes the matcher could skip.
__device__ inline bool valid_like(Utf8View p, char escape)
{
  // Use the same character boundaries as like(), even for malformed UTF-8.
  // An escape byte inside a multibyte token cannot quote the next token.
  for (int i = 0; i < p.bytes;) {
    if (p.data[i] != escape) {
      i += width(p, i);
      continue;
    }
    if (++i == p.bytes)
      return false;
    char c = p.data[i++];
    if (c != escape && c != '_' && c != '%')
      return false;
  }
  return true;
}

// Pattern must have passed valid_like. Only the most recent % needs backtracking.
__device__ inline bool like(Utf8View s, Utf8View p, char escape)
{
  int i = 0, j = 0, restart = -1, consumed = 0;
  while (i < s.bytes) {
    if (j < p.bytes) {
      bool escaped = p.data[j] == escape;
      if (escaped && ++j == p.bytes)
        return false;
      char c = p.data[j];
      if (!escaped && c == '%') {
        restart = ++j;
        consumed = i;
        continue;
      }
      int n = width(s, i);
      if (!escaped && c == '_') {
        i += n;
        ++j;
        continue;
      }
      if (n == width(p, j) && equal_bytes(s.data + i, p.data + j, n)) {
        i += n;
        j += n;
        continue;
      }
    }
    if (restart < 0 || consumed == s.bytes)
      return false;
    consumed += width(s, consumed);
    i = consumed;
    j = restart;
  }
  while (j < p.bytes && p.data[j] == '%' && escape != '%') ++j;
  return j == p.bytes;
}
}  // namespace cudf_spark::row
#endif

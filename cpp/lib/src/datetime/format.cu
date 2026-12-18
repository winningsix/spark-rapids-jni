// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include <cudf_spark/datetime.hpp>
#include "../strings/evaluate.cuh"

namespace cudf_spark
{
using namespace evaluate;
namespace
{
enum Field : uint8_t { YEAR, MONTH, DAY, HOUR, MINUTE, SECOND, FRACTION, AM_PM, OFFSET, LITERAL };
struct Token {
  Field field;
  char width_or_byte;
  uint8_t adjacent_digits = 0;
};

struct Pattern {
  rmm::device_uvector<Token> tokens;
  // Compile runs of field letters once per call as in parse_timestamp_with_format.cu.
  static std::vector<Token> compile(std::string_view fmt, bool parse)
  {
    std::vector<Token> result;
    constexpr std::string_view letters = "yMdHmsSaX";
    unsigned seen = 0;
    bool quoted = false;
    for (size_t i = 0; i < fmt.size();) {
      char c = fmt[i++];
      if (c == '\'') {
        if (i < fmt.size() && fmt[i] == c) {
          ++i;
          result.push_back({LITERAL, c});
        } else
          quoted = !quoted;
        continue;
      }
      if (quoted || !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'))) {
        result.push_back({LITERAL, c});
        continue;
      }
      auto index = letters.find(c);
      require(index != letters.npos, "Unsupported datetime field");
      auto field = static_cast<Field>(index);
      size_t start = i - 1;
      while (i < fmt.size() && fmt[i] == c) ++i;
      auto n = i - start;
      auto width = field == YEAR ? 4u : field == AM_PM ? 1u : 2u;
      if (field == OFFSET)
        require(parse && n <= 3, "Offsets are supported only for parsing X, XX or XXX");
      else
        require(field == FRACTION ? n <= 9 : n == width, "Unsupported datetime width");
      require(!parse || !(seen & (1u << index)), "Repeated datetime field");
      seen |= 1u << index;
      result.push_back({field, static_cast<char>(n)});
    }
    require(!quoted, "Unterminated datetime literal");
    if (parse) {
      constexpr unsigned date = (1u << YEAR) | (1u << MONTH) | (1u << DAY);
      bool period = seen & (1u << AM_PM);
      require(!period || !(seen & (1u << HOUR)), "Cannot parse AM/PM with an explicit hour");
      require((seen & date) == date || (period && !(seen & date)), "Incomplete datetime pattern");
      // Reserve adjacent numeric fields for compact patterns such as yyyyMMdd.
      // Each field occurs at most once, so at most 19 digits follow the year.
      uint8_t adjacent = 0;
      for (auto it = result.rbegin(); it != result.rend(); ++it) {
        if (it->field == YEAR) {
          it->adjacent_digits = adjacent;
          break;
        }
        adjacent = it->field >= AM_PM ? 0 : adjacent + it->width_or_byte;
      }
    }
    return result;
  }
  Pattern(std::vector<Token> const& parts, ExecContext& ctx)
      : tokens(parts.size(), ctx.stream, ctx.mr)
  {
    if (parts.empty())
      return;
    CUDF_CUDA_TRY(cudaMemcpyAsync(tokens.data(), parts.data(), parts.size() * sizeof(Token),
                                  cudaMemcpyHostToDevice, ctx.stream.get()));
    ctx.stream.sync();
  }
};

struct Format {
  Input col;
  Token const* tokens;
  size_t count;
  bool dates;
  __device__ Result<int64_t> operator()(int i, char* out) const
  {
    int k = col.position(i);
    if (k < 0)
      return {};
    int64_t us = dates ? 0 : col.get<int64_t>(k);
    int days = dates ? col.get<int>(k) : row::floor_div(us, row::day_us);
    int64_t time = row::within_day(us);
    int f[7];
    row::Calendar::to_date(days, f[YEAR], f[MONTH], f[DAY]);
    f[HOUR] = time / 3600000000LL;
    f[MINUTE] = time / 60000000 % 60;
    f[SECOND] = time / 1000000 % 60;
    f[FRACTION] = (time % 1000000) * 1000;
    int64_t pos = 0;
    for (size_t t = 0; t < count; ++t) {
      auto field = tokens[t].field;
      char c = tokens[t].width_or_byte;
      if (field == LITERAL) {
        if (out)
          out[pos] = c;
        ++pos;
        continue;
      }
      if (field == AM_PM) {
        if (out) {
          out[pos] = f[HOUR] < 12 ? 'A' : 'P';
          out[pos + 1] = 'M';
        }
        pos += 2;
        continue;
      }
      int v = f[field], width = c;
      if (field == YEAR) {
        // Spark yyyy is year-of-era.
        if (v <= 0)
          v = 1 - v;
        if (v >= 10000) {
          if (out)
            out[pos] = '+';
          ++pos;
          for (int a = v; a >= 10000; a /= 10) ++width;
        }
      }
      if (out) {
        if (field == FRACTION)
          for (int j = width; j < 9; ++j) v /= 10;
        for (int j = width - 1; j >= 0; --j) {
          out[pos + j] = '0' + v % 10;
          v /= 10;
        }
      }
      pos += width;
    }
    return {pos, true};
  }
};

// Each key owns a fixed-size slot. Its actual length can vary for extended years.
struct FormatKey : Format {
  char* chars;
  int stride;
  __device__ int operator()(int k) const
  {
    auto result = Format::operator()(k, chars + k * stride);
    return result.present ? static_cast<int>(result.value) : -1;
  }
};

struct FormattedKeys {
  char const* cache;
  int const* lengths;
  int stride;
  __device__ int size(int k) const { return lengths[k]; }
  __device__ char const* data(int k) const { return cache + k * stride; }
};

// Strict signed years from parse_timestamp_with_format.cu. A plus sign
// requires more than four digits. Unsigned years keep their fixed width.
__device__ bool read_year(Utf8View s, int& pos, int adjacent, int& year)
{
  bool negative = pos < s.bytes && s.data[pos] == '-';
  bool positive = pos < s.bytes && s.data[pos] == '+';
  int digits = 4;
  if (negative || positive) {
    ++pos;
    int run = 0;
    while (run < 19 + adjacent && run < s.bytes - pos && s.data[pos + run] >= '0' &&
           s.data[pos + run] <= '9')
      ++run;
    if (run - adjacent > digits)
      digits = run - adjacent;
    if (positive && digits == 4)
      return false;
  }
  if (digits > s.bytes - pos)
    return false;
  year = 0;
  for (int j = 0; j < digits; ++j) {
    int digit = s.data[pos++] - '0';
    if (digit < 0 || digit > 9)
      return false;
    year = year * 10 + digit;
    // No microsecond timestamp can reach year +/-300000. Stop early
    // to keep the accumulator in range even on a 19-digit input.
    if (year >= 300000)
      return false;
  }
  if (negative)
    year = -year;
  return !negative || year != 0;
}

struct Parse {
  Input col;
  Token const* tokens;
  size_t count;
  __device__ Result<int64_t> operator()(int i) const
  {
    auto s = col.string(i);
    if (s.bytes < 0)
      return {};
    constexpr Result<int64_t> invalid{0, false, true};
    // Time-only AM/PM patterns default to the epoch date, as in parse_timestamp_with_format.cu.
    int pos = 0, offset_seconds = 0, f[7] = {1970, 1, 1};
    for (size_t t = 0; t < count; ++t) {
      auto field = tokens[t].field;
      char c = tokens[t].width_or_byte;
      if (field == LITERAL) {
        if (pos == s.bytes || s.data[pos++] != c)
          return invalid;
        continue;
      }
      if (field == OFFSET) {
        if (!row::read_offset(s, pos, c, offset_seconds))
          return invalid;
        continue;
      }
      if (field == YEAR) {
        if (!read_year(s, pos, tokens[t].adjacent_digits, f[YEAR]))
          return invalid;
        continue;
      }
      if (field == AM_PM) {
        if (s.bytes - pos < 2)
          return invalid;
        auto first = s.data[pos] | 0x20;
        auto second = s.data[pos + 1] | 0x20;
        if (second != 'm' || (first != 'a' && first != 'p'))
          return invalid;
        f[HOUR] = first == 'p' ? 12 : 0;
        pos += 2;
        continue;
      }
      f[field] = 0;
      int digits = 0;
      while (digits < c && pos < s.bytes && s.data[pos] >= '0' && s.data[pos] <= '9') {
        f[field] = 10 * f[field] + (s.data[pos++] - '0');
        ++digits;
      }
      if (!digits || (field != FRACTION && digits != c))
        return invalid;
      if (field == FRACTION) {
        for (int j = digits; j < 6; ++j) f[field] *= 10;
        for (int j = digits; j > 6; --j) f[field] /= 10;
      }
    }
    if (pos != s.bytes || !row::Calendar::is_valid_month_day(f[YEAR], f[MONTH], f[DAY]) ||
        f[HOUR] >= 24 || f[MINUTE] >= 60 || f[SECOND] >= 60)
      return invalid;
    auto days = row::Calendar::to_epoch_day(f[YEAR], f[MONTH], f[DAY]);
    auto seconds = days * 86400 + (f[HOUR] * 60 + f[MINUTE]) * 60 + f[SECOND] - offset_seconds;
    // Spark checks the multiplication before adding fractional microseconds.
    constexpr int64_t scale = 1000000;
    if (seconds < INT64_MIN / scale || seconds > INT64_MAX / scale ||
        (seconds == INT64_MAX / scale && f[FRACTION] > INT64_MAX % scale))
      return invalid;
    return {seconds * scale + f[FRACTION], true};
  }
};
}  // namespace

ColumnHandle parse_timestamp(StringInput const& h, std::string_view fmt, ExecContext& ctx,
                             ActiveRowMask active)
{
  auto col = strings(h, ctx);
  auto parts = Pattern::compile(fmt, true);
  auto kind = LogicalKind::TIMESTAMP_NTZ;
  for (auto token : parts)
    if (token.field == OFFSET)
      kind = LogicalKind::TIMESTAMP_LTZ;
  Pattern p(parts, ctx);
  return by_key<int64_t>(kind, active, ctx,
                         Parse{col, p.tokens.data(), p.tokens.size()});
}

ColumnHandle date_format(ColumnHandle const& h, std::string_view fmt, ExecContext& ctx,
                         ActiveRowMask active)
{
  auto kind = h.logical_type().kind;
  require(kind == LogicalKind::DATE32 || kind == LogicalKind::TIMESTAMP_NTZ ||
              kind == LogicalKind::TIMESTAMP_LTZ,
          "Expected dates or timestamps");
  auto parts = Pattern::compile(fmt, false);
  Pattern p(parts, ctx);
  auto col = input(h, ctx);
  Format op{col, p.tokens.data(), p.tokens.size(), kind == LogicalKind::DATE32};
  if (col.cacheable() && !parts.empty()) {
    // Date32 years need at most seven digits plus the sign. Limit the
    // cache to the size of a decoded timestamp column even for long literals.
    size_t stride = 0;
    for (auto token : parts) {
      switch (token.field) {
        case YEAR:
          stride += 8;
          break;
        case LITERAL:
          ++stride;
          break;
        case AM_PM:
          stride += 2;
          break;
        default:
          stride += token.width_or_byte;
      }
    }
    if (stride <= size_t{INT32_MAX} / col.rows &&
        (stride + sizeof(int)) * col.keys + cache_padding <= sizeof(int64_t) * col.rows) {
      int width = static_cast<int>(stride);
      auto cache = make_cache(width * col.keys, ctx);
      auto lengths = cache_keys<int>(ctx, FormatKey{op, cache.data(), width});
      // Even the longest possible output fits in 32-bit offsets.
      return gather_strings(col, FormattedKeys{cache.data(), lengths.data(), width}, active, ctx,
                            thrust::plus<int>{});
    }
  }
  return variable(col.rows, active, ctx, op);
}
}  // namespace cudf_spark

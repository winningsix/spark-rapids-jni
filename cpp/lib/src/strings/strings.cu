// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include "evaluate.cuh"

namespace cudf_spark
{
using namespace evaluate;

namespace
{
struct Length {
  Input col;
  __device__ Result<int> operator()(int i) const
  {
    auto s = col.string(i);
    return {row::length(s), s.bytes >= 0};
  }
};

struct KeyRange {
  int begin, bytes;
};

struct ReverseKey {
  Input col;
  char* cache;
  __device__ KeyRange operator()(int k) const
  {
    auto s = col.string(k);
    if (s.bytes <= 0)
      return {0, s.bytes};
    // Reversal preserves the byte count, including malformed trailing sequences.
    int begin = s.data - static_cast<char const*>(col.values);
    row::reverse(s, cache + begin);
    return {begin, s.bytes};
  }
};

// A shared index slice selects a tuple of keys. Each key column keeps
// its own offset and validity, while the gather checks row validity once.
bool aligned(Input const& dict, Input const& arg)
{
  return arg.constant ||
         (arg.indices == dict.indices && arg.index_bytes == dict.index_bytes &&
          arg.index_offset == dict.index_offset && arg.index_mask == dict.index_mask &&
          arg.keys == dict.keys);
}

// Limit the Cartesian product to one entry per eight rows. Check in
// 64 bits before using 32-bit pair indices in the gather kernels.
struct KeyPairs {
  Input left, right;
  int rows = left.rows;

  bool cacheable() const
  {
    return left.cacheable() && right.cacheable() && int64_t{left.keys} * right.keys <= rows / 8;
  }

  __host__ __device__ int size() const { return left.keys * right.keys; }

  __device__ int key(int i) const
  {
    int a = left.key(i), b = right.key(i);
    return a < 0 || b < 0 ? -1 : a * right.keys + b;
  }
};

struct KeyTriples {
  Input first;
  KeyPairs rest;
  int rows = first.rows;

  bool cacheable() const
  {
    return first.cacheable() && rest.cacheable() && int64_t{first.keys} * rest.size() <= rows / 8;
  }

  __device__ int key(int i) const
  {
    int a = first.key(i), b = rest.key(i);
    return a < 0 || b < 0 ? -1 : a * rest.size() + b;
  }
};

struct ConcatPart {
  Input input;
  int group;
};

struct ConcatKey {
  char* cache;
  ConcatPart const* parts;
  size_t count;
  int constant_bytes, middle_bytes, last_bytes, width, depth;

  __device__ KeyRange operator()(int k) const
  {
    // Enumerate (a,b,c) with c varying fastest. Reserve whole buffers for
    // completed cycles, then sum each part's prefix within the current cycle.
    // Parent offsets leave unused gaps for sliced keys but never overlap.
    int ab = k / depth, a = ab / width, b = ab % width, c = k % depth;
    int index[]{a, b, c};
    int begin = k * constant_bytes + a * middle_bytes * depth + ab * last_bytes;
    for (size_t j = 0; j < count; ++j) {
      auto const& part = parts[j];
      if (part.input.constant)
        continue;
      auto offsets = static_cast<int const*>(part.input.offsets) + part.input.offset;
      if (part.group == 0)
        begin += width * depth * offsets[a] + (b * depth + c) * (offsets[a + 1] - offsets[a]);
      else if (part.group == 1)
        begin += depth * offsets[b] + c * (offsets[b + 1] - offsets[b]);
      else
        begin += offsets[c];
    }
    int pos = begin;
    for (size_t j = 0; j < count; ++j) {
      auto s = parts[j].input.string(index[parts[j].group]);
      if (s.bytes < 0)
        return {0, -1};
      for (int byte = 0; byte < s.bytes; ++byte) cache[pos++] = s.data[byte];
    }
    return {begin, pos - begin};
  }
};

struct CachedKeys {
  char const* cache;
  KeyRange const* ranges;
  __device__ int size(int k) const { return ranges[k].bytes; }
  __device__ char const* data(int k) const { return cache + ranges[k].begin; }
};

// Nonnegative sizes with an absorbing overflow sentinel keep the scan associative.
struct CheckedSum {
  __host__ __device__ int operator()(int a, int b) const
  {
    return a < 0 || b < 0 || a > INT32_MAX - b ? -1 : a + b;
  }
};

// Include the entire parent character buffer for sliced keys and pad
// the last word so packed loads never reach beyond the allocation.
bool fits_cache(Input col, int64_t bytes, int entries)
{
  return col.cacheable() && bytes >= 0 && bytes <= INT32_MAX &&
         bytes + cache_padding + sizeof(KeyRange) * entries <= sizeof(int64_t) * col.rows;
}

template <typename Op>
ColumnHandle transform_keys(Op op, int64_t bytes, ActiveRowMask active, ExecContext& ctx)
{
  auto cache = make_cache(bytes, ctx);
  op.cache = cache.data();
  auto ranges = cache_keys<KeyRange>(ctx, op);
  return gather_strings(op.col, CachedKeys{cache.data(), ranges.data()}, active, ctx,
                                 CheckedSum{});
}

struct Substring {
  Input col, delimiter;
  int count;
  __device__ Utf8View operator()(int i) const { return evaluate(i, i); }
  __device__ Utf8View evaluate(int i, int j) const
  {
    auto s = col.string(i), d = delimiter.string(j);
    if (s.bytes < 0 || d.bytes < 0)
      return {nullptr, -1};
    return row::substring_index(s, d, count);
  }
};

struct SubstringKey {
  Input col;
  Substring op;
  char* cache;
  __device__ KeyRange operator()(int k) const
  {
    // Constant text may yield overlapping slices. Have the key threads
    // copy the source once, independently of which delimiters are valid.
    if (op.col.constant && *op.col.constant) {
      auto src = static_cast<char const*>(op.col.values);
      for (int64_t j = k; j < op.col.bytes; j += col.keys) cache[j] = src[j];
    }
    auto s = op(k);
    if (s.bytes <= 0)
      return {0, s.bytes};
    int begin = s.data - static_cast<char const*>(op.col.values);
    if (!op.col.constant) {
      // Dictionary text has disjoint slices, so copy only the selected bytes.
      for (int j = 0; j < s.bytes; ++j) cache[begin + j] = s.data[j];
    }
    return {begin, s.bytes};
  }
};

__device__ Result<int64_t> copy_string(Utf8View s, char* out)
{
  if (out)
    for (int j = 0; j < s.bytes; ++j) out[j] = s.data[j];
  return {s.bytes, s.bytes >= 0};
}
}  // namespace

ColumnHandle utf8_length(StringInput const& h, ExecContext& ctx, ActiveRowMask active)
{
  return by_key<int>(LogicalKind::INT32, active, ctx, Length{strings(h, ctx)});
}

ColumnHandle reverse_strings(StringInput const& h, ExecContext& ctx, ActiveRowMask active)
{
  int64_t bytes = -1;
  auto col = strings(h, ctx, &bytes);
  if (fits_cache(col, bytes, col.keys))
    return transform_keys(ReverseKey{col, nullptr}, bytes, active, ctx);
  return variable(col.rows, active, ctx, [col] __device__(int i, char* out) -> Result<int64_t> {
    auto s = col.string(i);
    if (out)
      row::reverse(s, out);
    return {s.bytes, s.bytes >= 0};
  });
}

ColumnHandle concat(std::span<StringInput const> args, ExecContext& ctx, ActiveRowMask active)
{
  require(!args.empty(), "concat requires at least one input");
  std::vector<ConcatPart> host;
  // Each independent index slice adds one dimension. Repeated slices
  // reuse a dimension, and larger products use the per-row path.
  Input groups[3]{};
  int64_t bytes[3]{}, constants = 0;
  int count = 0;
  bool eligible = true;
  for (auto const& arg : args) {
    int64_t key_bytes = -1;
    auto col = strings(arg, ctx, &key_bytes);
    require(host.empty() || col.rows == host.front().input.rows, "Mismatched row counts");
    int group = 0;
    if (col.constant) {
      constants += col.bytes;
    } else if (key_bytes < 0) {
      eligible = false;
    } else if (eligible) {
      while (group < count && !aligned(groups[group], col)) ++group;
      if (group == 3) {
        eligible = false;
      } else {
        if (group == count)
          groups[count++] = col;
        bytes[group] += key_bytes;
      }
    }
    host.push_back({col, group});
  }
  auto const& left = groups[0];
  KeyPairs pairs{left, groups[1]};
  KeyTriples triples{left, {groups[1], groups[2]}};
  int width = count >= 2 ? groups[1].keys : 1;
  int depth = count == 3 ? groups[2].keys : 1;
  int entries = 0;
  int64_t total = -1;
  if (eligible && constants <= INT32_MAX && bytes[0] <= INT32_MAX && bytes[1] <= INT32_MAX &&
      bytes[2] <= INT32_MAX &&
      (count == 1 || (count == 2 && pairs.cacheable()) || (count == 3 && triples.cacheable()))) {
    entries = left.keys * width * depth;
    total = bytes[0] * width * depth + bytes[1] * left.keys * depth + bytes[2] * left.keys * width +
            constants * entries;
  }
  bool cache = fits_cache(left, total, entries);
  if (cache) {
    for (auto& part : host) part.input.indices = nullptr;
  }
  rmm::device_uvector<ConcatPart> device(host.size(), ctx.stream, ctx.mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(device.data(), host.data(), host.size() * sizeof(ConcatPart),
                                cudaMemcpyHostToDevice, ctx.stream.get()));
  if (cache) {
    auto chars = make_cache(total, ctx);
    ConcatKey op{chars.data(),
                 device.data(),
                 host.size(),
                 static_cast<int>(constants),
                 static_cast<int>(bytes[1]),
                 static_cast<int>(bytes[2]),
                 width,
                 depth};
    auto ranges = cache_keys<KeyRange>(ctx, op, entries);
    CachedKeys keys{chars.data(), ranges.data()};
    if (count == 3)
      return gather_strings(triples, keys, active, ctx, CheckedSum{});
    if (count == 2)
      return gather_strings(pairs, keys, active, ctx, CheckedSum{});
    return gather_strings(left, keys, active, ctx, CheckedSum{});
  }
  return variable(
      host.front().input.rows, active, ctx,
      [cols = device.data(), n = host.size()] __device__(int i, char* out) -> Result<int64_t> {
        int64_t size = 0;
        for (size_t j = 0; j < n; ++j) {
          auto s = cols[j].input.string(i);
          if (s.bytes < 0)
            return {};
          if (out)
            for (int b = 0; b < s.bytes; ++b) out[size + b] = s.data[b];
          size += s.bytes;
        }
        return {size, true};
      });
}

ColumnHandle substring_index(StringInput const& h, StringInput const& delim, int count,
                             ExecContext& ctx, ActiveRowMask active)
{
  int64_t bytes = -1;
  auto col = strings(h, ctx, &bytes), d = strings(delim, ctx);
  require(col.rows == d.rows, "Mismatched row counts");
  Substring op{col, d, count};
  auto dict = col.constant ? d : col;
  if (dict.cacheable() && aligned(dict, d)) {
    // Evaluate each key once and apply the index mask during the gather.
    op.col.indices = op.delimiter.indices = nullptr;
    if (col.constant)
      bytes = col.bytes;
    if (fits_cache(dict, bytes, dict.keys))
      return transform_keys(SubstringKey{dict, op, nullptr}, bytes, active, ctx);
    // Retain only the views when a padded copy would exceed the cache budget.
    auto cache = cache_keys<Utf8View>(ctx, op, dict.keys);
    return variable(dict.rows, active, ctx,
                    [dict, views = cache.data()] __device__(int i, char* out) -> Result<int64_t> {
                      int k = dict.key(i);
                      return k < 0 ? Result<int64_t>{} : copy_string(views[k], out);
                    });
  }
  KeyPairs pairs{col, d};
  if (pairs.cacheable() && fits_cache(col, bytes, pairs.size())) {
    // Multiple delimiters can select overlapping ranges of one text key.
    // Keep one padded copy of the source and only two integers per pair.
    auto cache = make_cache(bytes, ctx);
    if (bytes)
      CUDF_CUDA_TRY(cudaMemcpyAsync(cache.data(), col.values, bytes, cudaMemcpyDeviceToDevice,
                                    ctx.stream.get()));
    op.col.indices = op.delimiter.indices = nullptr;
    auto ranges = cache_keys<KeyRange>(
        ctx,
        [op] __device__(int pair) -> KeyRange {
          auto s = op.evaluate(pair / op.delimiter.keys, pair % op.delimiter.keys);
          int begin = s.bytes > 0 ? s.data - static_cast<char const*>(op.col.values) : 0;
          return {begin, s.bytes};
        },
        pairs.size());
    return gather_strings(pairs, CachedKeys{cache.data(), ranges.data()}, active, ctx,
                          CheckedSum{});
  }
  return variable(col.rows, active, ctx, [op] __device__(int i, char* out) -> Result<int64_t> {
    return copy_string(op(i), out);
  });
}

namespace
{
struct Match {
  Input col, pattern, delimiter;
  int count;
  char escape;
  bool slice;
  __device__ Result<bool> operator()(int i) const { return evaluate(i, i, i); }

  __device__ Result<bool> evaluate(int i, int pattern_index, int delimiter_index) const
  {
    auto s = col.string(i), p = pattern.string(pattern_index);
    if (s.bytes < 0 || p.bytes < 0)
      return {};
    if (slice) {
      auto d = delimiter.string(delimiter_index);
      if (d.bytes < 0)
        return {};
      s = row::substring_index(s, d, count);
    }
    if (!row::valid_like(p, escape))
      return {false, false, true};
    return {row::like(s, p, escape), true};
  }
};

ColumnHandle match(Match op, ExecContext& ctx, ActiveRowMask active)
{
  auto col = op.col;
  require(col.rows == op.pattern.rows && (!op.slice || col.rows == op.delimiter.rows),
          "Mismatched row counts");
  require(static_cast<unsigned char>(op.escape) < 128, "Escape must be ASCII");
  // The first varying operand supplies the primary indices. A second
  // index slice may select the pattern, the delimiter, or both.
  auto dict = !col.constant ? col : !op.pattern.constant ? op.pattern : op.delimiter;
  bool other_pattern = !aligned(dict, op.pattern);
  bool other_delimiter = op.slice && !aligned(dict, op.delimiter);
  if (other_pattern || other_delimiter) {
    KeyPairs pairs{dict, other_pattern ? op.pattern : op.delimiter};
    if (!pairs.cacheable())
      return fixed<bool>(col.rows, LogicalKind::BOOLEAN, active, ctx, op);
    if (other_delimiter && !aligned(pairs.right, op.delimiter)) {
      // Text, pattern and delimiter each have their own index slice. Bound
      // the pair count before multiplying again to avoid overflow.
      KeyTriples triples{op.delimiter, pairs};
      int stride = pairs.size();
      if (!triples.cacheable())
        return fixed<bool>(col.rows, LogicalKind::BOOLEAN, active, ctx, op);
      op.col.indices = op.pattern.indices = op.delimiter.indices = nullptr;
      auto cache = cache_keys<Result<bool>>(
          ctx,
          [op, stride] __device__(int k) {
            int pair = k % stride;
            return op.evaluate(pair / op.pattern.keys, pair % op.pattern.keys, k / stride);
          },
          stride * triples.first.keys);
      return fixed<bool>(col.rows, LogicalKind::BOOLEAN, active, ctx,
                         [triples, results = cache.data()] __device__(int i) -> Result<bool> {
                           int k = triples.key(i);
                           return k < 0 ? Result<bool>{} : results[k];
                         });
    }
    op.col.indices = op.pattern.indices = op.delimiter.indices = nullptr;
    auto cache = cache_keys<Result<bool>>(
        ctx,
        [op, other_pattern, other_delimiter, width = pairs.right.keys] __device__(int pair) {
          int a = pair / width, b = pair % width;
          return op.evaluate(a, other_pattern ? b : a, other_delimiter ? b : a);
        },
        pairs.size());
    return fixed<bool>(col.rows, LogicalKind::BOOLEAN, active, ctx,
                       [pairs, results = cache.data()] __device__(int i) -> Result<bool> {
                         int k = pairs.key(i);
                         return k < 0 ? Result<bool>{} : results[k];
                       });
  }
  if (!dict.cacheable())
    return fixed<bool>(col.rows, LogicalKind::BOOLEAN, active, ctx, op);

  op.col.indices = op.pattern.indices = op.delimiter.indices = nullptr;
  return gather_by_key<bool>(LogicalKind::BOOLEAN, active, ctx, dict, op);
}
}  // namespace

ColumnHandle like(StringInput const& h, StringInput const& pattern, ExecContext& ctx,
                  ActiveRowMask active, char escape)
{
  return match({strings(h, ctx), strings(pattern, ctx), {}, 0, escape, false}, ctx, active);
}

ColumnHandle substring_index_like(StringInput const& h, StringInput const& delimiter, int count,
                                  StringInput const& pattern, ExecContext& ctx,
                                  ActiveRowMask active, char escape)
{
  return match(
      {strings(h, ctx), strings(pattern, ctx), strings(delimiter, ctx), count, escape, true}, ctx,
      active);
}
}  // namespace cudf_spark

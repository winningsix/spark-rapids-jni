// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include <cudf_spark/datetime.hpp>
#include <cudf_spark/strings.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <cmath>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <iostream>
#include <gtest/gtest.h>

namespace
{
using namespace cudf_spark;
struct DateString : testing::Test {
  static void SetUpTestSuite()
  {
    // Use direct pinned allocations in this binary so full leak checks do not
    // count the process-lifetime host pool used by cuDF test comparisons.
    cudf::config_default_pinned_memory_resource({0});
  }
};
TEST_F(DateString, EmptyView)
{
  ExecContext ctx;
  TimeZoneTable zone{3600, {}, ctx};
  EXPECT_EQ(zone.initial_offset(), 3600);
  EXPECT_EQ(zone.size(), 0);
  ZoneTransition changes[]{{10000, 7200}, {90000, 3600}};
  TimeZoneTable dst{3600, changes, ctx};
  EXPECT_EQ(dst.size(), 2);
  changes[1].utc_seconds = 1000;
  EXPECT_THROW((TimeZoneTable{3600, changes, ctx}), std::invalid_argument);
  StringInput input = StringViews{nullptr, 0};
  EXPECT_EQ(std::get<StringViews>(input).size, 0);
}

using Strings = cudf::test::strings_column_wrapper;
template <class T>
using Numbers = cudf::test::fixed_width_column_wrapper<T>;
using Kind = LogicalKind;
using Error = cudf_spark_jni::exception_with_row_index;

ColumnHandle text(cudf::column_view v) { return ColumnHandle::from_flat({Kind::STRING}, v); }
ColumnHandle literal(std::string const& s, int n)
{
  return ColumnHandle::from_constant({Kind::STRING}, std::make_shared<cudf::string_scalar>(s), n);
}

template <class T>
std::vector<T> download(T const* ptr, size_t n, ExecContext& ctx)
{
  std::vector<T> v(n);
  CUDF_CUDA_TRY(
      cudaMemcpyAsync(v.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost, ctx.stream.get()));
  ctx.stream.sync();
  return v;
}

template <class T>
void expect_values(ColumnHandle const& h, std::vector<T> const& expected, ExecContext& ctx)
{
  ASSERT_EQ(h.size(), expected.size());
  EXPECT_EQ(download(static_cast<T const*>(h.flat_view().head()), h.size(), ctx), expected);
}

template <class F>
void expect_error(int index, F op)
{
  try {
    op();
    FAIL() << "Missing ANSI error";
  } catch (Error const& e) {
    EXPECT_EQ(e.get_row_index(), index);
  }
}

TEST_F(DateString, EmptyNativeDictionary)
{
  ExecContext ctx;
  auto empty = cudf::make_empty_column(cudf::type_id::DICTIONARY32);
  auto h = text(empty->view());
  EXPECT_EQ(like(h, literal("%", 0), ctx).size(), 0);
  EXPECT_EQ(substring_index(h, literal(".", 0), 1, ctx).size(), 0);
  EXPECT_EQ(parse_timestamp(h, "yyyy-MM-dd", ctx).size(), 0);
  auto seconds = ColumnHandle::from_flat({Kind::INT64}, empty->view());
  EXPECT_EQ(timestamp_seconds(seconds, ctx).size(), 0);
}

TEST_F(DateString, Utf8SliceAndConcat)
{
  ExecContext ctx;
  Strings raw{{"skip", "a🙂界", "foo.bar.baz", "", "null", "a%b"}, {1, 1, 1, 1, 0, 1}};
  auto h = text(cudf::slice(raw, {1, 6})[0]);
  Strings reversed{{"界🙂a", "zab.rab.oof", "", "", "b%a"}, {1, 1, 1, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(reverse_strings(h, ctx).flat_view(), reversed);
  expect_values<int>(utf8_length(h, ctx), {3, 11, 0, 0, 3}, ctx);
  Strings suffix{{"a🙂界", "bar.baz", "", "", "a%b"}, {1, 1, 1, 0, 1}};
  auto tail = substring_index(h, literal(".", 5), -2, ctx);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(tail.flat_view(), suffix);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      substring_index(h, literal(".", 5), INT32_MIN, ctx).flat_view(), h.flat_view());
  StringInput args[]{literal("[", 5), tail, literal("]", 5)};
  Strings joined{{"[a🙂界]", "[bar.baz]", "[]", "", "[a%b]"}, {1, 1, 1, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(concat(args, ctx).flat_view(), joined);
  Strings patterns{"a_界", "%o%.b_z", "%", "bad\\", "a\\%b"};
  Numbers<bool> ok{{true, true, true, false, true}, {1, 1, 1, 0, 1}};
  ctx.default_eval_mode = EvalMode::ANSI;
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(like(h, text(patterns), ctx).flat_view(), ok);
  auto empty = reverse_strings(StringViews{nullptr, 0}, ctx);
  EXPECT_EQ(empty.size(), 0);
  EXPECT_THROW(like(h, literal("%", 4), ctx), std::invalid_argument);
}

TEST_F(DateString, ViewsAndMalformedBytes)
{
  ExecContext ctx;
  std::string bytes = "x\xf0\x9f";
  rmm::device_buffer chars(bytes.data(), bytes.size(), ctx.stream, ctx.mr);
  Utf8View items[]{{nullptr, 0}, {static_cast<char const*>(chars.data()), 3}, {nullptr, 0}};
  rmm::device_buffer views(items, sizeof(items), ctx.stream, ctx.mr);
  StringViews v{static_cast<Utf8View const*>(views.data()), 2, nullptr, 1};
  expect_values<int>(utf8_length(v, ctx), {2, 0}, ctx);
  Strings expected{"\xf0\x9fx", ""};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(reverse_strings(v, ctx).flat_view(), expected);

  // The truncated two-byte sequence consumes the first backslash. The
  // remaining one is a dangling escape at the matcher's next boundary.
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(0, [&] { like(literal("\xc2\\x", 1), literal("\xc2\\\\", 1), ctx); });
}

TEST_F(DateString, MalformedLikeBoundaries)
{
  ExecContext ctx;
  // The second byte belongs to the malformed character. Only the following
  // byte can begin an escape or wildcard, including after % backtracking.
  Strings keys{"\xc2\\x", "a\xc2\\x"};
  Numbers<int> ids{{0, 1, 0, 1, 0, 1}, {1, 0, 1, 1, 1, 1}};
  auto dict = cudf::make_dictionary_column(keys, ids);
  auto h = text(dict->view());
  auto delim = literal(".", 6);
  Numbers<bool> expected{{true, false, true, true, true, true}, {1, 0, 1, 1, 1, 1}};
  auto valid = literal("%\xc2\\x", 6);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(substring_index_like(h, delim, 1, valid, ctx).flat_view(),
                                      expected);
  auto bad = literal("%\xc2\\\\", 6);
  Numbers<int> selected{{0, 0, 0, 0, 0, 0}, {0, 1, 0, 1, 1, 1}};
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), 6, false};
  for (auto mode : {EvalMode::LEGACY, EvalMode::TRY}) {
    ctx.default_eval_mode = mode;
    EXPECT_EQ(substring_index_like(h, delim, 1, bad, ctx, mask).flat_view().null_count(), 6);
  }
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(3, [&] { substring_index_like(h, delim, 1, bad, ctx, mask); });
}

TEST_F(DateString, DictionaryMasksAndErrors)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings keys{"skip", "abc.z", "界.z"};
  auto values = text(cudf::slice(keys, {1, 3})[0]);
  Numbers<int> idx{{7, 0, 1, 0, 1, 0, 1}, {1, 1, 0, 1, 1, 1, 1}};
  auto ids = cudf::slice(idx, {1, 7})[0];
  auto h =
      ColumnHandle::from_dictionary({Kind::STRING}, ids, std::make_shared<ColumnHandle>(values));
  auto pattern = literal("_", 6);
  auto delim = literal(".", 6);
  auto out = substring_index_like(h, delim, 1, pattern, ctx);
  Numbers<bool> expected{{false, false, false, true, false, true}, {1, 0, 1, 1, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.flat_view(), expected);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 1);
  Numbers<int> active{{1, 1, 1, 1, 1, 1}, {0, 1, 0, 1, 1, 1}};
  ActiveRowMask mask{cudf::column_view(active).null_mask(), 6, false};
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(3, [&] { like(h, literal("x\\q", 6), ctx, mask); });
  ctx.default_eval_mode = EvalMode::TRY;
  EXPECT_EQ(like(h, literal("x\\", 6), ctx, mask).flat_view().null_count(), 6);
  Strings plain{"abc.z", "界.z"};
  Numbers<int> plain_ids{0, 0, 1, 0, 1, 0, 1};
  auto dict = cudf::make_dictionary_column(plain, plain_ids);
  auto native = text(cudf::slice(dict->view(), {1, 7})[0]);
  expect_values<uint8_t>(substring_index_like(native, delim, 1, pattern, ctx), {0, 1, 0, 1, 0, 1},
                         ctx);
}

TEST_F(DateString, DictionaryLikeOperands)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  // The same sliced indices select independently sliced, nullable keys.
  Numbers<int16_t> raw{{0, 1, 2, 3, 0, 1, 2, 3, 0, 1}, {1, 1, 1, 1, 1, 1, 0, 1, 1, 1}};
  auto ids = cudf::slice(raw, {1, 9})[0];
  auto dictionary = [](cudf::column_view indices, cudf::column_view keys) {
    return ColumnHandle::from_dictionary({Kind::STRING}, indices,
                                         std::make_shared<ColumnHandle>(text(keys)));
  };
  Strings keys{{"skip", "界_", "%β", "bad!", "ignored"}, {1, 1, 1, 1, 0}};
  auto patterns = cudf::slice(keys, {1, 5})[0];
  auto p = dictionary(ids, patterns);
  auto value = literal("界α", 8);
  Numbers<bool> expected{{false, false, false, true, false, false, false, true},
                         {1, 0, 0, 1, 1, 0, 0, 1}};
  for (auto mode : {EvalMode::LEGACY, EvalMode::TRY}) {
    ctx.default_eval_mode = mode;
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(like(value, p, ctx, {}, '!').flat_view(), expected);
  }
  EXPECT_EQ(telemetry.dict_fastpath_hits, 2);
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(1, [&] { like(value, p, ctx, {}, '!'); });

  Strings inputs{"界α.z", "界β:z", "x", "y"};
  Strings delimiters{{"skip", "skip", ".", ":", ".", "."}, {1, 1, 1, 1, 0, 1}};
  auto h = dictionary(ids, inputs);
  auto d = dictionary(ids, cudf::slice(delimiters, {2, 6})[0]);
  // A null delimiter suppresses the otherwise invalid pattern.
  Numbers<bool> matches{{true, false, false, true, true, false, false, true},
                        {1, 0, 0, 1, 1, 0, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(substring_index_like(h, d, 1, p, ctx, {}, '!').flat_view(),
                                      matches);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 4);

  // Identical index storage with a different slice or validity is not aligned.
  auto shifted = dictionary(cudf::slice(raw, {2, 10})[0], patterns);
  expect_error(0, [&] { like(h, shifted, ctx, {}, '!'); });
  cudf::column_view unmasked(ids.type(), ids.size(), ids.head(), nullptr, 0, ids.offset());
  auto unmasked_values = dictionary(unmasked, inputs);
  Numbers<int> last{{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 1, 0, 0}};
  ActiveRowMask active{cudf::column_view(last).null_mask(), 8, false};
  EXPECT_EQ(like(unmasked_values, p, ctx, active, '!').flat_view().null_count(), 8);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 4);

  // Only the delimiter varies. The sliced key at index 2 is null.
  Numbers<bool> split{{false, false, true, true, false, false, true, true},
                      {1, 0, 1, 1, 1, 0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      substring_index_like(literal("界α.z", 8), d, 1, literal("界_", 8), ctx).flat_view(), split);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 5);
}

TEST_F(DateString, IndependentLikeDictionaries)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  constexpr int n = 96;
  Strings values{{"skip", "界.z", "x.z", "ignored"}, {1, 1, 1, 0}};
  Strings patterns{{"skip", "skip", "界", "bad!", "ignored"}, {1, 1, 1, 1, 0}};
  std::vector<int8_t> a(n + 1);
  std::vector<int16_t> b(n + 2);
  std::vector<uint8_t> valid_a(n + 1, 1), valid_b(n + 2, 1), active(n, 1);
  // Suppress invalid escapes with inactive rows, nulls and out-of-range indices.
  for (int i = 0; i < n; ++i) {
    a[i + 1] = i % 2;
    b[i + 2] = i % 8 != 0;
  }
  active[1] = 0;
  valid_a[2 + 1] = 0;
  valid_b[3 + 2] = 0;
  a[4 + 1] = 2;   // Null text key.
  a[5 + 1] = -1;  // Invalid text index.
  b[6 + 2] = 3;   // Invalid pattern index.
  b[7 + 2] = 2;   // Null pattern key.
  Numbers<int8_t> ids_a(a.begin(), a.end(), valid_a.begin());
  Numbers<int16_t> ids_b(b.begin(), b.end(), valid_b.begin());
  Numbers<int8_t> selected(a.begin(), a.begin() + n, active.begin());
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), n, false};
  auto dict = [](cudf::column_view ids, cudf::column_view keys, int offset) {
    return ColumnHandle::from_dictionary(
        {Kind::STRING}, cudf::slice(ids, {offset, offset + n})[0],
        std::make_shared<ColumnHandle>(text(cudf::slice(keys, {offset, offset + 3})[0])));
  };
  auto input = dict(ids_a, values, 1), pattern = dict(ids_b, patterns, 2);
  auto dot = literal(".", n);
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(9, [&] { like(input, pattern, ctx, mask, '!'); });
  expect_error(9, [&] { substring_index_like(input, dot, 1, pattern, ctx, mask, '!'); });
  for (auto mode : {EvalMode::TRY, EvalMode::LEGACY}) {
    ctx.default_eval_mode = mode;
    auto result = substring_index_like(input, dot, 1, pattern, ctx, mask, '!');
    EXPECT_EQ(result.flat_view().null_count(), n - n / 8);
    auto bits = download(result.flat_view().null_mask(), n / 32, ctx);
    EXPECT_EQ(bits, std::vector<cudf::bitmask_type>(n / 32, 0x01010101u));
    auto data = download(static_cast<uint8_t const*>(result.flat_view().head()), n, ctx);
    for (int i = 0; i < n; ++i) EXPECT_EQ(data[i], i % 8 == 0);
  }
  EXPECT_EQ(telemetry.dict_fastpath_hits, 4);
}

TEST_F(DateString, IndependentDelimiterDictionaries)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings inputs{{"pad", "a界界界x", "🙂界界y", "null"}, {1, 1, 1, 0}};
  Strings separators{{"pad", "pad", "界界", "🙂", "null"}, {1, 1, 1, 1, 0}};
  Strings patterns{"pad", "pad", "x", "bad!", "bad!"};
  // The cache threshold is eight rows for each of the nine possible pairs.
  for (int n : {71, 72, 73}) {
    std::vector<int16_t> a(n + 1);
    std::vector<int8_t> b(n + 2);
    std::vector<uint8_t> va(n + 1, 1), vb(n + 2, 1), active(n, 1);
    for (int i = 0; i < n; ++i) {
      a[i + 1] = i % 2;
      b[i + 2] = i % 3 == 0;
    }
    active[0] = 0;
    va[3 + 1] = 0;
    vb[6 + 2] = 0;
    a[9 + 1] = 2;
    b[12 + 2] = 2;
    a[15 + 1] = -1;
    b[18 + 2] = 3;
    Numbers<int16_t> ia(a.begin(), a.end(), va.begin());
    Numbers<int8_t> ib(b.begin(), b.end(), vb.begin());
    Numbers<int8_t> selected(b.begin(), b.begin() + n, active.begin());
    ActiveRowMask mask{cudf::column_view(selected).null_mask(), n, false};
    auto dict = [n](cudf::column_view ids, cudf::column_view keys, int start) {
      return ColumnHandle::from_dictionary(
          {Kind::STRING}, cudf::slice(ids, {start, start + n})[0],
          std::make_shared<ColumnHandle>(text(cudf::slice(keys, {start, start + 3})[0])));
    };
    auto input = dict(ia, inputs, 1), delim = dict(ib, separators, 2);
    auto pattern = dict(ib, patterns, 2);
    telemetry = {};
    ctx.default_eval_mode = EvalMode::ANSI;
    expect_error(21, [&] { substring_index_like(input, delim, -1, pattern, ctx, mask, '!'); });
    ctx.default_eval_mode = EvalMode::TRY;
    auto result = substring_index_like(input, delim, -1, pattern, ctx, mask, '!');
    auto suffix = substring_index(input, delim, -1, ctx, mask);
    EXPECT_EQ(telemetry.dict_fastpath_hits, n < 72 ? 0 : 3);
    std::vector<std::string> expected(n);
    std::vector<uint8_t> present(n, 1), hit(n), valid(n);
    for (int i = 0; i < n; ++i) {
      present[i] = i % 3 || i >= 21;
      expected[i] = i % 3 ? (i % 2 ? "y" : "x") : (i % 2 ? "界界y" : "a界界界x");
      valid[i] = i % 3 != 0;
      hit[i] = valid[i] && i % 2 == 0;
    }
    Strings strings(expected.begin(), expected.end(), present.begin());
    Numbers<bool> matches(hit.begin(), hit.end(), valid.begin());
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(suffix.flat_view(), strings);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.flat_view(), matches);
  }
}

TEST_F(DateString, ThreeIndependentDictionaries)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings inputs{"pad", "a界x", "b界y"};
  Strings separators{{"pad", "pad", "界", "b", "null"}, {1, 1, 1, 1, 0}};
  Strings patterns{"x", "bad!"};
  // Twelve possible triples, with at least eight rows per triple to cache.
  for (int n : {95, 96, 97}) {
    std::vector<int32_t> a(n + 1);
    std::vector<int16_t> b(n + 2);
    std::vector<int8_t> c(n);
    std::vector<uint8_t> active(n, 1), valid(n, 1), present(n), hit(n);
    for (int i = 0; i < n; ++i) {
      a[i + 1] = i % 2;
      b[i + 2] = i / 2 % 3;
      c[i] = i % 7 == 0;
      present[i] = !c[i] && b[i + 2] != 2;
      hit[i] = present[i] && !a[i + 1] && !b[i + 2];
    }
    active[0] = 0;
    valid[7] = 0;
    a[14 + 1] = -1;
    b[21 + 2] = 3;
    c[28] = 2;
    // Row 35 selects a null delimiter, suppressing the malformed pattern.
    Numbers<int32_t> ia(a.begin(), a.end());
    Numbers<int16_t> ib(b.begin(), b.end());
    Numbers<int8_t> ic(c.begin(), c.end(), valid.begin());
    Numbers<int8_t> selected(c.begin(), c.end(), active.begin());
    ActiveRowMask mask{cudf::column_view(selected).null_mask(), n, false};
    auto dict = [n](cudf::column_view ids, cudf::column_view keys, int start) {
      return ColumnHandle::from_dictionary(
          {Kind::STRING}, cudf::slice(ids, {start, start + n})[0],
          std::make_shared<ColumnHandle>(text(cudf::slice(keys, {start, keys.size()})[0])));
    };
    auto input = dict(ia, inputs, 1), delim = dict(ib, separators, 2);
    auto pattern = dict(ic, patterns, 0);
    auto evaluate = [&] { return substring_index_like(input, delim, -1, pattern, ctx, mask, '!'); };
    telemetry = {};
    ctx.default_eval_mode = EvalMode::ANSI;
    expect_error(42, evaluate);
    Numbers<bool> matches(hit.begin(), hit.end(), present.begin());
    for (auto mode : {EvalMode::TRY, EvalMode::LEGACY}) {
      ctx.default_eval_mode = mode;
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(evaluate().flat_view(), matches);
    }
    EXPECT_EQ(telemetry.dict_fastpath_hits, n < 96 ? 0 : 3);
  }
}

TEST_F(DateString, DictionaryReverse)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings raw{{"skip", "a🙂界", "", "null", "x\xf0\x9f", "tail"}, {1, 1, 1, 0, 1, 1}};
  auto keys = text(cudf::slice(raw, {1, 5})[0]);
  Numbers<int16_t> ids{{7, 0, 1, 2, 3, 0, 0, 3, 1, 2, 1, 0, 3},
                       {1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1}};
  auto indices = cudf::slice(ids, {1, 13})[0];
  auto dict = [&](ColumnHandle values) {
    return ColumnHandle::from_dictionary({Kind::STRING}, indices,
                                         std::make_shared<ColumnHandle>(values));
  };
  Numbers<int> selected{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1}};
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), 12, false};
  Strings expected{
      {"界🙂a", "", "", "\xf0\x9fx", "", "", "\xf0\x9fx", "", "", "", "界🙂a", "\xf0\x9fx"},
      {1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(reverse_strings(dict(keys), ctx, mask).flat_view(), expected);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 1);
  Strings empty{"", "", "", ""};
  auto out = reverse_strings(dict(text(empty)), ctx, mask);
  EXPECT_EQ(out.flat_view().null_count(), 2);
  EXPECT_EQ(cudf::strings_column_view(out.flat_view()).chars_size(ctx.stream), 0);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 2);

  // A large unused prefix in a sliced key column must not inflate the cache.
  Strings padded{{std::string(512, 'x'), "a🙂界", "", "null", "x\xf0\x9f"}, {1, 1, 1, 0, 1}};
  auto large = dict(text(cudf::slice(padded, {1, 5})[0]));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(reverse_strings(large, ctx, mask).flat_view(), expected);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 2);
}

TEST_F(DateString, DictionaryReverseOverflow)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  // Exactly 2^32 output bytes would wrap to zero in an unchecked 32-bit scan.
  Strings keys{std::string(65536, 'x')};
  std::vector<int> zeros(65536);
  Numbers<int> ids(zeros.begin(), zeros.end());
  auto dict = cudf::make_dictionary_column(keys, ids);
  EXPECT_THROW(reverse_strings(text(dict->view()), ctx), std::overflow_error);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 1);
}

TEST_F(DateString, DictionaryConcat)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings raw{{"skip", "a🙂", "", "null", "tail"}, {1, 1, 1, 0, 1}};
  auto keys = text(cudf::slice(raw, {1, 4})[0]);
  Numbers<int8_t> ids{{7, 0, 1, 2, 0, 0, 1, 1, 0, 0, 2, 1, 0},
                      {1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1}};
  auto dict = ColumnHandle::from_dictionary({Kind::STRING}, cudf::slice(ids, {1, 13})[0],
                                            std::make_shared<ColumnHandle>(keys));
  Numbers<int> selected{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1}};
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), 12, false};
  StringInput parts[]{literal("界", 12), dict, literal("", 12), literal("!", 12)};
  Strings expected{
      {"界a🙂!", "界!", "", "", "", "界!", "界!", "界a🙂!", "界a🙂!", "", "界!", "界a🙂!"},
      {1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(concat(parts, ctx, mask).flat_view(), expected);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 1);
  parts[3] = ColumnHandle::from_constant({Kind::STRING},
                                         std::make_shared<cudf::string_scalar>("!", false), 12);
  EXPECT_EQ(concat(parts, ctx, mask).flat_view().null_count(), 12);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 2);

  // Repeated dictionaries share both indices and key storage.
  parts[3] = dict;
  Strings repeated{
      {"界a🙂a🙂", "界", "", "", "", "界", "界", "界a🙂a🙂", "界a🙂a🙂", "", "界", "界a🙂a🙂"},
      {1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(concat(parts, ctx, mask).flat_view(), repeated);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 3);

  // Independently sliced keys have different offsets and validity.
  Strings other{{"pad", "pad", "β", "null", "!", "tail"}, {1, 1, 1, 0, 1, 1}};
  auto extra = std::make_shared<ColumnHandle>(text(cudf::slice(other, {2, 5})[0]));
  parts[3] = ColumnHandle::from_dictionary({Kind::STRING}, dict.dict_indices(), extra);
  Strings paired{{"界a🙂β", "", "", "", "", "", "", "界a🙂β", "界a🙂β", "", "", "界a🙂β"},
                 {1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(concat(parts, ctx, mask).flat_view(), paired);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 4);

  // A different slice of the same index buffer requires per-row lookup.
  parts[3] = ColumnHandle::from_dictionary({Kind::STRING}, cudf::slice(ids, {0, 12})[0], extra);
  Strings shifted{{"", "界β", "", "", "", "界β", "", "", "界a🙂β", "", "界!", ""},
                  {0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(concat(parts, ctx, mask).flat_view(), shifted);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 4);
}

TEST_F(DateString, IndependentDictionaryConcat)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings left{"pad", "", "α", "tail"};
  Strings right{{"pad", "pad", "🙂", "!", "null", "tail"}, {1, 1, 1, 1, 0, 1}};
  for (int n : {47, 48, 49}) {
    std::vector<int8_t> a(n + 1);
    std::vector<int16_t> b(n + 2);
    std::vector<uint8_t> va(n + 1, 1), vb(n + 2, 1), active(n, 1), present(n);
    std::vector<std::string> expected(n);
    for (int i = 0; i < n; ++i) {
      a[i + 1] = i % 2;
      b[i + 2] = i % 3;
      std::string x = i % 2 ? "α" : "", y = i % 3 ? "!" : "🙂";
      expected[i] = x + y + "界" + y + x;
      present[i] = i >= 7 && i % 3 != 2;
    }
    active[0] = 0;
    va[1 + 1] = 0;
    vb[3 + 2] = 0;
    a[4 + 1] = -1;
    b[6 + 2] = 3;
    Numbers<int8_t> ia(a.begin(), a.end(), va.begin());
    Numbers<int16_t> ib(b.begin(), b.end(), vb.begin());
    Numbers<int8_t> selected(a.begin(), a.begin() + n, active.begin());
    ActiveRowMask mask{cudf::column_view(selected).null_mask(), n, false};
    auto dict = [n](cudf::column_view ids, cudf::column_view keys, int start, int size) {
      return ColumnHandle::from_dictionary(
          {Kind::STRING}, cudf::slice(ids, {start, start + n})[0],
          std::make_shared<ColumnHandle>(text(cudf::slice(keys, {start, start + size})[0])));
    };
    auto x = dict(ia, left, 1, 2), y = dict(ib, right, 2, 3);
    StringInput args[]{x, y, literal("界", n), y, x};
    Strings target(expected.begin(), expected.end(), present.begin());
    telemetry = {};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(concat(args, ctx, mask).flat_view(), target);
    EXPECT_EQ(telemetry.dict_fastpath_hits, n < 48 ? 0 : 1);
  }
}

TEST_F(DateString, ThreeDictionaryConcat)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings keys{{"padding", "α", "🙂", "", "tail"}, {1, 1, 1, 0, 1}};
  std::string words[]{"α", "🙂", ""};
  for (int n : {95, 96, 97}) {
    std::vector<int8_t> a(n + 1);
    std::vector<int16_t> b(n + 2);
    std::vector<int> c(n + 3);
    std::vector<uint8_t> valid(n + 3, 1), active(n, 1), present(n);
    std::vector<std::string> expected(n);
    for (int i = 0; i < n; ++i) {
      int x = a[i + 1] = i % 2;
      int y = b[i + 2] = i / 2 % 2;
      int z = c[i + 3] = i / 4 % 3;
      expected[i] = words[x] + words[y] + ":" + words[z] + words[y] + words[z];
      present[i] = i >= 5 && z != 2;
    }
    active[0] = 0;
    a[1 + 1] = -1;
    b[2 + 2] = 2;
    c[3 + 3] = 3;
    valid[4 + 3] = 0;
    Numbers<int8_t> ia(a.begin(), a.end());
    Numbers<int16_t> ib(b.begin(), b.end());
    Numbers<int> ic(c.begin(), c.end(), valid.begin());
    Numbers<int8_t> selected(a.begin(), a.begin() + n, active.begin());
    ActiveRowMask mask{cudf::column_view(selected).null_mask(), n, false};
    auto dict = [&](cudf::column_view ids, int start, int size) {
      return ColumnHandle::from_dictionary(
          {Kind::STRING}, cudf::slice(ids, {start, start + n})[0],
          std::make_shared<ColumnHandle>(text(cudf::slice(keys, {1, 1 + size})[0])));
    };
    auto x = dict(ia, 1, 2), y = dict(ib, 2, 2), z = dict(ic, 3, 3);
    StringInput args[]{x, y, literal(":", n), z, y, z};
    Strings target(expected.begin(), expected.end(), present.begin());
    telemetry = {};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(concat(args, ctx, mask).flat_view(), target);
    EXPECT_EQ(telemetry.dict_fastpath_hits, n < 96 ? 0 : 1);

    // A fourth index buffer must not alias the first three in the cache.
    std::vector<int> extra(n + 1);
    Numbers<int> fourth(extra.begin(), extra.end());
    Strings empty{"padding", ""};
    auto w = ColumnHandle::from_dictionary(
        {Kind::STRING}, cudf::slice(fourth, {1, n + 1})[0],
        std::make_shared<ColumnHandle>(text(cudf::slice(empty, {1, 2})[0])));
    StringInput fallback[]{x, y, literal(":", n), z, y, z, w};
    telemetry = {};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(concat(fallback, ctx, mask).flat_view(), target);
    EXPECT_EQ(telemetry.dict_fastpath_hits, 0);
  }
}

TEST_F(DateString, DictionaryConcatOverflow)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings keys{""};
  std::vector<int> zeros(65536);
  Numbers<int> ids(zeros.begin(), zeros.end());
  auto dict = cudf::make_dictionary_column(keys, ids);
  StringInput parts[]{text(dict->view()), literal(std::string(65536, 'x'), 65536)};
  EXPECT_THROW(concat(parts, ctx), std::overflow_error);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 1);
}

TEST_F(DateString, DictionaryLength)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings keys{{"padding", "🙂界", "", "missing", "a\xf0\x9f"}, {1, 1, 1, 0, 1}};
  auto values = text(cudf::slice(keys, {1, 5})[0]);
  Numbers<int> indices{{7, 2, 0, 1, 3, 1, 3, 0, 1, 2}, {1, 1, 1, 1, 1, 0, 1, 1, 1, 1}};
  auto ids = cudf::slice(indices, {1, 10})[0];
  auto input =
      ColumnHandle::from_dictionary({Kind::STRING}, ids, std::make_shared<ColumnHandle>(values));
  Numbers<int> selected{{0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 0, 1, 1, 1}};
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), 9, false};
  Numbers<int> expected{{0, 2, 0, 2, 0, 0, 2, 0, 0}, {0, 1, 1, 1, 0, 0, 1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(utf8_length(input, ctx, mask).flat_view(), expected);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 1);
  EXPECT_EQ(telemetry.rows_out, 9);
}

TEST_F(DateString, DictionarySubstring)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings keys{{"pad", "a界b界🙂", "", "missing", "界"}, {1, 1, 1, 0, 1}};
  auto values = text(cudf::slice(keys, {1, 5})[0]);
  Numbers<int> ids{{7, 2, 0, 1, 3, 1, 3, 0, 0, 2}, {1, 1, 1, 1, 1, 0, 1, 1, 1, 1}};
  auto input = ColumnHandle::from_dictionary({Kind::STRING}, cudf::slice(ids, {1, 10})[0],
                                             std::make_shared<ColumnHandle>(values));
  Numbers<int> selected{{0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 0, 1, 1}};
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), 9, false};
  Strings expected{{"", "🙂", "", "", "", "", "", "🙂", ""}, {0, 1, 1, 1, 0, 1, 0, 1, 0}};
  auto out = substring_index(input, literal("界", 9), -1, ctx, mask);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.flat_view(), expected);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 1);
  // A large unused part of the parent column forces the view-only path.
  Strings padded{{std::string(512, 'x'), "a界b界🙂", "", "missing", "界"}, {1, 1, 1, 0, 1}};
  auto large = ColumnHandle::from_dictionary(
      {Kind::STRING}, cudf::slice(ids, {1, 10})[0],
      std::make_shared<ColumnHandle>(text(cudf::slice(padded, {1, 5})[0])));
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      substring_index(large, literal("界", 9), -1, ctx, mask).flat_view(), expected);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 2);
  auto missing = ColumnHandle::from_constant({Kind::STRING},
                                             std::make_shared<cudf::string_scalar>("界", false), 9);
  EXPECT_EQ(substring_index(input, missing, 1, ctx).flat_view().null_count(), 9);
  Strings varying{"", "a", "", "界", "", "", "b", "界", ""};
  Strings prefixes{{"", "", "", "", "", "", "a界", "a", ""}, {0, 1, 1, 1, 0, 1, 1, 1, 0}};
  auto rows = substring_index(input, text(varying), 1, ctx);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(rows.flat_view(), prefixes);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 3);
}

TEST_F(DateString, DictionarySubstringDelimiters)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Numbers<int> ids{{1, 0, 1, 2, 3, 0, 2, 1, 3, 0, 1}, {1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1}};
  auto dict = [&](Strings const& keys, int start, int index = 1) {
    auto values = text(cudf::slice(keys, {start, start + 4})[0]);
    return ColumnHandle::from_dictionary({Kind::STRING}, cudf::slice(ids, {index, index + 10})[0],
                                         std::make_shared<ColumnHandle>(values));
  };
  Strings keys{{"pad", "a界x界y", "b🙂c", "d", "e"}, {1, 1, 1, 1, 0}};
  Strings padded{{std::string(512, 'x'), "a界x界y", "b🙂c", "d", "e"}, {1, 1, 1, 1, 0}};
  Strings delimiters{{"", "", "界", "🙂", "d", ""}, {1, 1, 1, 1, 0, 1}};
  auto delim = dict(delimiters, 2);
  Numbers<int> selected{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 0, 1, 1, 1}};
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), 10, false};
  Strings expected{{"y", "c", "", "", "", "", "", "", "y", "c"}, {1, 1, 0, 0, 0, 0, 0, 0, 1, 1}};
  // Exercise both the packed cache and the view-only fallback.
  for (auto keys_ptr : {&keys, &padded}) {
    auto out = substring_index(dict(*keys_ptr, 1), delim, -1, ctx, mask);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.flat_view(), expected);
  }
  EXPECT_EQ(telemetry.dict_fastpath_hits, 2);
  auto shifted = substring_index(dict(keys, 1), dict(delimiters, 2, 0), -1, ctx, mask);
  Strings other{{"a界x界y", "b🙂c", "d", "", "", "", "", "", "", "b🙂c"},
                {1, 1, 1, 0, 0, 0, 0, 0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(shifted.flat_view(), other);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 2);
}

TEST_F(DateString, DictionarySubstringConstantText)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  Strings keys{{"pad", "界界", "🙂", "", "missing"}, {1, 1, 1, 1, 0}};
  Numbers<int16_t> ids{{3, 0, 1, 2, 3, 0, 1, 0, -1, 4, 1}, {1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1}};
  auto delim = ColumnHandle::from_dictionary(
      {Kind::STRING}, cudf::slice(ids, {1, 11})[0],
      std::make_shared<ColumnHandle>(text(cudf::slice(keys, {1, 5})[0])));
  Numbers<int> selected{{0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 0, 1, 1, 1}};
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), 10, false};
  // Overlapping matches produce different slices of the same source buffer.
  for (auto pad : {0, 100}) {
    auto input = literal(std::string(pad, 'x') + "🙂界界界🙂end", 10);
    auto out = substring_index(input, delim, -2, ctx, mask);
    Strings expected{{"界🙂end", "界界界🙂end", "", "", "", "界界界🙂end", "", "", "", "界界界🙂end"},
                     {1, 1, 1, 0, 0, 1, 0, 0, 0, 1}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.flat_view(), expected);
  }
  auto missing = ColumnHandle::from_constant(
      {Kind::STRING}, std::make_shared<cudf::string_scalar>("ignored", false), 10);
  EXPECT_EQ(substring_index(missing, delim, 1, ctx).flat_view().null_count(), 10);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 3);
}

TEST_F(DateString, DictionarySubstringOverflow)
{
  ExecContext ctx;
  // The suffix expands to exactly 2^32 bytes. Reject it before allocating
  // output, but a short prefix from the same dictionary must still succeed.
  Strings keys{"x界" + std::string(65536, 'y')};
  std::vector<int> zeros(65536);
  Numbers<int> ids(zeros.begin(), zeros.end());
  auto dict = cudf::make_dictionary_column(keys, ids);
  auto input = text(dict->view());
  auto delim = literal("界", input.size());
  EXPECT_THROW(substring_index(input, delim, -1, ctx), std::overflow_error);
  auto prefix = substring_index(input, delim, 1, ctx);
  EXPECT_EQ(prefix.flat_view().null_count(), 0);
  cudf::strings_column_view out(prefix.flat_view());
  ASSERT_EQ(out.chars_size(ctx.stream), input.size());
  EXPECT_EQ(download(out.chars_begin(ctx.stream), input.size(), ctx),
            std::vector<char>(input.size(), 'x'));
}

TEST_F(DateString, OverlappingDelimiters)
{
  ExecContext ctx;
  Strings raw{"pad", "ababa!", "x界界界y", "aaaa", "aba", ""};
  Strings delimiters{"aba", "界界", "aa", "aba", "aa"};
  auto values = text(cudf::slice(raw, {1, 6})[0]);
  auto delim = text(delimiters);
  Strings left{"ab", "x界", "a", "aba", ""};
  Strings right{"ba!", "界y", "a", "aba", ""};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(substring_index(values, delim, 2, ctx).flat_view(), left);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(substring_index(values, delim, -2, ctx).flat_view(), right);
  Numbers<bool> matches{false, true, false, false, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      substring_index_like(values, delim, -2, literal("界_", 5), ctx).flat_view(), matches);
}

TEST_F(DateString, CalendarAndZone)
{
  ExecContext ctx;
  auto fmt = "yyyy-MM-dd'T'HH:mm:ss.SSSSSS";
  Strings times{"1969-12-31T23:59:59.999999", "1970-01-01T00:00:00.000000",
                "2000-02-29T12:34:56.123456", "1900-02-29T00:00:00.000000"};
  auto ts = parse_timestamp(text(times), fmt, ctx);
  ASSERT_EQ(ts.flat_view().null_count(), 1);
  expect_values<int64_t>(ts, {-1, 0, 951827696123456LL, 0}, ctx);
  Strings formatted{{"1969-12-31", "1970-01-01", "2000-02-29", ""}, {1, 1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(date_format(ts, "yyyy-MM-dd", ctx).flat_view(), formatted);
  expect_values<int64_t>(date_trunc(ts, DateUnit::SECOND, ctx), {-1000000, 0, 951827696000000LL, 0},
                         ctx);
  Strings weeks{{"1969-12-29", "1969-12-29", "2000-02-28", ""}, {1, 1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(
      date_format(date_trunc(ts, DateUnit::WEEK, ctx), "yyyy-MM-dd", ctx).flat_view(), weeks);
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(3, [&] { parse_timestamp(text(times), fmt, ctx); });
  EXPECT_THROW(parse_timestamp(text(times), "yyyy-yyyy", ctx), std::invalid_argument);
  ZoneTransition changes[]{{0, 3600}, {7200, 0}};
  TimeZoneTable zone{0, changes, ctx};
  auto shifted = convert_timezone(ts, zone, false, ctx);
  expect_values<int64_t>(shifted, {-1, 3600000000LL, 951827696123456LL, 0}, ctx);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(convert_timezone(shifted, zone, true, ctx).flat_view(),
                                      ts.flat_view());
  Strings local{"1970-01-01 00:30", "1970-01-01 02:30", "1970-01-01 03:00"};
  auto local_ts = parse_timestamp(text(local), "yyyy-MM-dd HH:mm", ctx);
  expect_values<int64_t>(convert_timezone(local_ts, zone, true, ctx),
                         {1800000000LL, 5400000000LL, 10800000000LL}, ctx);
  Numbers<cudf::timestamp_D> dates{cudf::timestamp_D{cudf::duration_D{-141438}},
                                   cudf::timestamp_D{cudf::duration_D{-141430}},
                                   cudf::timestamp_D{cudf::duration_D{0}}};
  auto civil = ColumnHandle::from_flat({Kind::DATE32}, dates);
  auto julian = rebase_calendar(civil, true, ctx);
  expect_values<int>(julian, {-141428, -141427, 0}, ctx);
  expect_values<int>(rebase_calendar(julian, false, ctx), {-141438, -141427, 0}, ctx);
  expect_values<int>(date_trunc(civil, DateUnit::MONTH, ctx), {-141441, -141441, 0}, ctx);
}

template <class T>
void numeric(Kind kind, ExecContext& ctx)
{
  Numbers<T> values{9, -2, 3};
  auto h = ColumnHandle::from_flat({kind}, cudf::slice(values, {1, 3})[0]);
  expect_values<int64_t>(timestamp_seconds(h, ctx), {-2000000, 3000000}, ctx);
}
template <class T>
void decimal(uint8_t precision, ExecContext& ctx)
{
  cudf::test::fixed_point_column_wrapper<T> values{{123, -120, 0}, numeric::scale_type{-2}};
  LogicalType t{Kind::DECIMAL};
  t.precision = precision;
  t.scale = 2;
  expect_values<int64_t>(timestamp_seconds(ColumnHandle::from_flat(t, values), ctx),
                         {1230000, -1200000, 0}, ctx);
}

TEST_F(DateString, NumericSeconds)
{
  ExecContext ctx;
  numeric<int8_t>(Kind::INT8, ctx);
  numeric<int16_t>(Kind::INT16, ctx);
  numeric<int32_t>(Kind::INT32, ctx);
  numeric<int64_t>(Kind::INT64, ctx);
  numeric<float>(Kind::FLOAT32, ctx);
  numeric<double>(Kind::FLOAT64, ctx);
  decimal<int32_t>(9, ctx);
  decimal<int64_t>(18, ctx);
  decimal<__int128_t>(38, ctx);
  auto c = ColumnHandle::from_constant(
      {Kind::INT64}, std::make_shared<cudf::numeric_scalar<int64_t>>(INT64_MAX), 3);
  expect_values<int64_t>(timestamp_seconds(c, ctx), {-1000000, -1000000, -1000000}, ctx);
  ctx.default_eval_mode = EvalMode::TRY;
  EXPECT_EQ(timestamp_seconds(c, ctx).flat_view().null_count(), 3);
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(0, [&] { timestamp_seconds(c, ctx); });
}

TEST_F(DateString, DictionaryErrorOrder)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  // The first invalid key is unused. Key 2 occurs before key 1, and both
  // earlier occurrences of key 1 are masked or null.
  Strings keys{"bad", "2021-02-29", "2021-11-31", "1970-01-01"};
  Numbers<int> ids{{1, 1, 3, 2, 1, 3, 3, 3}, {1, 0, 1, 1, 1, 1, 1, 1}};
  Numbers<int> selected{{0, 0, 0, 0, 0, 0, 0, 0}, {0, 1, 1, 1, 1, 1, 1, 1}};
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), 8, false};
  auto h = ColumnHandle::from_dictionary({Kind::STRING}, ids,
                                         std::make_shared<ColumnHandle>(text(keys)));
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(3, [&] { parse_timestamp(h, "yyyy-MM-dd", ctx, mask); });
  EXPECT_EQ(telemetry.dict_fastpath_hits, 1);
  ctx.default_eval_mode = EvalMode::TRY;
  auto parsed = parse_timestamp(h, "yyyy-MM-dd", ctx, mask);
  EXPECT_EQ(parsed.flat_view().null_count(), 4);
  Strings expected{{"", "", "1970-01-01", "", "", "1970-01-01", "1970-01-01", "1970-01-01"},
                   {0, 0, 1, 0, 0, 1, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(date_format(parsed, "yyyy-MM-dd", ctx).flat_view(), expected);
}

TEST_F(DateString, ErrorReductionBoundaries)
{
  ExecContext ctx;
  ctx.default_eval_mode = EvalMode::ANSI;
  constexpr int n = 259;
  auto invalid = literal("1900-02-29", n);
  auto parse = [&](ActiveRowMask mask) {
    return parse_timestamp(invalid, "yyyy-MM-dd", ctx, mask);
  };
  // Include lane 31, consecutive warps, and a final block of just three rows.
  for (int first : {31, 32, 255, 256, 258, n}) {
    cudf::bitmask_type active[9]{};
    for (int i = first; i < n; ++i) active[i / 32] |= 1u << (i % 32);
    rmm::device_buffer bits(active, sizeof(active), ctx.stream, ctx.mr);
    ActiveRowMask mask{static_cast<cudf::bitmask_type const*>(bits.data()), n, false};
    if (first < n) {
      expect_error(first, [&] { parse(mask); });
    } else {
      EXPECT_EQ(parse(mask).flat_view().null_count(), n);
    }
  }
}

TEST_F(DateString, SignedYearsAndCheckedSeconds)
{
  ExecContext ctx;
  // Adjacent numeric fields must retain their digits even for a signed year.
  Strings compact{"pad", "-00010101000000", "00000101000000", "+100000101000000",
                  "+19700101000000", "100000101000000", "-00000101000000",
                  "+00000000000000019700101000000", "+000000000000000019700101000000",
                  "+99999999999999999990101000000"};
  auto input = text(cudf::slice(compact, {1, 10})[0]);
  ctx.default_eval_mode = EvalMode::TRY;
  auto parsed = parse_timestamp(input, "yyyyMMddHHmmss", ctx);
  Numbers<cudf::timestamp_us> expected{
      {cudf::timestamp_us{cudf::duration_us{-62198755200000000LL}},
       cudf::timestamp_us{cudf::duration_us{-62167219200000000LL}},
       cudf::timestamp_us{cudf::duration_us{253402300800000000LL}}, {}, {}, {}, {}, {}, {}},
      {1, 1, 1, 0, 0, 0, 1, 0, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(parsed.flat_view(), expected);
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(3, [&] { parse_timestamp(input, "yyyyMMddHHmmss", ctx); });

  // Checked multiplication rejects the entire second containing INT64_MIN.
  Strings bounds{"-290308-12-21 19:59:06.000000", "+294247-01-10 04:00:54.775807",
                 "-290308-12-21 19:59:05.999999", "+294247-01-10 04:00:54.775808"};
  auto fmt = "yyyy-MM-dd HH:mm:ss.SSSSSS";
  expect_error(2, [&] { parse_timestamp(text(bounds), fmt, ctx); });
  for (auto mode : {EvalMode::TRY, EvalMode::LEGACY}) {
    ctx.default_eval_mode = mode;
    auto result = parse_timestamp(text(bounds), fmt, ctx);
    EXPECT_EQ(result.flat_view().null_count(), 2);
    expect_values<int64_t>(result, {-9223372036854000000LL, INT64_MAX, 0, 0}, ctx);
  }
}

TEST_F(DateString, DictionaryDateFormat)
{
  ExecContext ctx;
  ExecTelemetry stats{};
  ctx.telemetry = &stats;
  using D = cudf::timestamp_D;
  Numbers<D> days{{D{}, D{cudf::duration_D{INT32_MIN}}, D{}, D{cudf::duration_D{INT32_MAX}}, D{}},
                  {1, 1, 0, 1, 1}};
  auto keys = ColumnHandle::from_flat({Kind::DATE32}, cudf::slice(days, {1, 5})[0]);
  Numbers<int> ids{{0, 0, 1, 2, 3, 2, 3, 0, 1, 2, 3, 0, 2, 3, 0, 3, 3, 0},
                   {1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1}};
  auto dict = ColumnHandle::from_dictionary(keys.logical_type(), cudf::slice(ids, {1, 18})[0],
                                            std::make_shared<ColumnHandle>(keys));
  auto result = date_format(dict, "yyyy'界'yyyy a", ctx);
  EXPECT_EQ(stats.dict_fastpath_hits, 1);
  auto lo = "+5877642界+5877642 AM", hi = "+5881580界+5881580 AM", epoch = "1970界1970 AM";
  Strings expected{
      {lo, "", hi, epoch, hi, epoch, lo, "", "", epoch, lo, hi, epoch, lo, epoch, epoch, lo},
      {1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.flat_view(), expected);
  auto empty = date_format(dict, "", ctx);
  EXPECT_EQ(empty.flat_view().null_count(), 3);
  EXPECT_EQ(cudf::strings_column_view(empty.flat_view()).chars_size(ctx.stream), 0);
  rmm::device_uvector<cudf::bitmask_type> inactive(1, ctx.stream, ctx.mr);
  inactive.set_element_to_zero_async(0, ctx.stream);
  auto masked = date_format(dict, "yyyy", ctx, {inactive.data(), dict.size(), false});
  EXPECT_EQ(masked.flat_view().null_count(), dict.size());
  EXPECT_EQ(cudf::strings_column_view(masked.flat_view()).chars_size(ctx.stream), 0);
  EXPECT_EQ(stats.dict_fastpath_hits, 2);
  // This literal exceeds the cache budget and must still preserve nulls.
  auto long_literal = date_format(dict, std::string(65, '.'), ctx);
  EXPECT_EQ(long_literal.flat_view().null_count(), 3);
  EXPECT_EQ(cudf::strings_column_view(long_literal.flat_view()).chars_size(ctx.stream), 65 * 14);
  EXPECT_EQ(stats.dict_fastpath_hits, 2);
  EXPECT_EQ(stats.rows_in, dict.size() * 4);

  // Four bytes per key makes the final packed load reach the cache padding.
  auto time = date_format(dict, "HHmm", ctx);
  EXPECT_EQ(stats.dict_fastpath_hits, 3);
  Strings times{{"0000", "", "0000", "0000", "0000", "0000", "0000", "", "", "0000", "0000", "0000",
                 "0000", "0000", "0000", "0000", "0000"},
                {1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(time.flat_view(), times);
}

TEST_F(DateString, AmPmWithoutHour)
{
  ExecContext ctx;
  Strings fields{{"AM", "pM", "am", "Pm", "XM", "P", " PM", "PM ", "", "AM"},
                 {1, 1, 1, 1, 1, 1, 1, 1, 1, 0}};
  auto input = text(fields);
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(4, [&] { parse_timestamp(input, "a", ctx); });
  for (auto fmt : {"aa", "a a", "a HH", "HH a", "yyyy a"})
    EXPECT_THROW(parse_timestamp(input, fmt, ctx), std::invalid_argument);
  constexpr int64_t noon = 43200000000LL;
  for (auto mode : {EvalMode::TRY, EvalMode::LEGACY}) {
    ctx.default_eval_mode = mode;
    auto output = parse_timestamp(input, "a", ctx);
    expect_values<int64_t>(output, {0, noon, 0, noon, 0, 0, 0, 0, 0, 0}, ctx);
    Strings expected{{"AM", "PM", "AM", "PM", "", "", "", "", "", ""},
                     {1, 1, 1, 1, 0, 0, 0, 0, 0, 0}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(date_format(output, "a", ctx).flat_view(), expected);
  }
  auto minutes = parse_timestamp(literal("11:11 pm", 2), "mm:ss a", ctx);
  expect_values<int64_t>(minutes, {noon + 671000000, noon + 671000000}, ctx);
  Strings compact{"+100000101PM", "-00010101am", "19691231Pm"};
  auto parsed = parse_timestamp(text(compact), "yyyyMMdda", ctx);
  Strings expected{"+10000-01-01 12 PM", "0002-01-01 00 AM", "1969-12-31 12 PM"};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(date_format(parsed, "yyyy-MM-dd HH a", ctx).flat_view(),
                                      expected);
}

TEST_F(DateString, ExplicitOffsets)
{
  ExecContext ctx;
  ctx.default_eval_mode = EvalMode::ANSI;
  Strings hours{"19700101Z",     "19700101z",   "19700101+18", "19700101-00",   "19700101-0530",
                "19700101+1801", "19700101-19", "19700101+0",  "19700101+01:00"};
  auto input = text(hours);
  expect_error(5, [&] { parse_timestamp(input, "yyyyMMddX", ctx); });
  for (auto pattern : {"yyyyMMddXXXX", "yyyyMMddX X"})
    EXPECT_THROW(parse_timestamp(input, pattern, ctx), std::invalid_argument);
  auto compact = parse_timestamp(literal("+0545 +100000101", 1), "XX yyyyMMdd", ctx);
  expect_values<int64_t>(compact, {253402280100000000LL}, ctx);
  auto quoted = parse_timestamp(literal("19700101X", 1), "yyyyMMdd'X'", ctx);
  EXPECT_EQ(quoted.logical_type().kind, Kind::TIMESTAMP_NTZ);
  Strings bounds{"+294247-01-10T22:00:54.775807+18:00", "-290308-12-21T01:59:06.000000-18:00",
                 "+294247-01-10T22:00:54.775808+18:00", "-290308-12-21T01:59:05.999999-18:00"};
  auto fmt = "yyyy-MM-dd'T'HH:mm:ss.SSSSSSXXX";
  expect_error(2, [&] { parse_timestamp(text(bounds), fmt, ctx); });
  for (auto mode : {EvalMode::TRY, EvalMode::LEGACY}) {
    ctx.default_eval_mode = mode;
    auto result = parse_timestamp(input, "yyyyMMddX", ctx);
    EXPECT_EQ(result.logical_type().kind, Kind::TIMESTAMP_LTZ);
    EXPECT_EQ(result.flat_view().null_count(), 4);
    expect_values<int64_t>(result, {0, 0, -64800000000LL, 0, 19800000000LL, 0, 0, 0, 0}, ctx);
    auto limits = parse_timestamp(text(bounds), fmt, ctx);
    EXPECT_EQ(limits.flat_view().null_count(), 2);
    expect_values<int64_t>(limits, {INT64_MAX, -9223372036854000000LL, 0, 0}, ctx);
    for (auto pattern : {"yyyyMMddXX", "yyyyMMddXXX"}) {
      Strings malformed{"19700101+00", "19700101-0060", "19700101-00:60", "19700101+18:01",
                        "19700101+",   "19700101-0a00", "19700101",       "19700101-00:00:01"};
      EXPECT_EQ(parse_timestamp(text(malformed), pattern, ctx).flat_view().null_count(), 8);
    }
  }
}

TEST_F(DateString, PrecisionAndOverflow)
{
  ExecContext ctx;
  Numbers<double> values{-0.0000019, 1.0000009, double(NAN), double(INFINITY), -double(INFINITY)};
  auto numbers = ColumnHandle::from_flat({Kind::FLOAT64}, values);
  auto us = timestamp_seconds(numbers, ctx);
  EXPECT_EQ(us.flat_view().null_count(), 3);
  expect_values<int64_t>(us, {-1, 1000000, 0, 0, 0}, ctx);
  LogicalType decimal_type{Kind::DECIMAL};
  decimal_type.precision = 38;
  decimal_type.scale = 7;
  cudf::test::fixed_point_column_wrapper<__int128_t> decimals{
      {static_cast<__int128_t>(INT64_MAX) * 10, 11, static_cast<__int128_t>(INT64_MIN) * 10,
       (static_cast<__int128_t>(INT64_MAX) + 1) * 10},
      numeric::scale_type{-7}};
  auto d = ColumnHandle::from_flat(decimal_type, decimals);
  ctx.default_eval_mode = EvalMode::TRY;
  auto converted = timestamp_seconds(d, ctx);
  EXPECT_EQ(converted.flat_view().null_count(), 2);
  expect_values<int64_t>(converted, {INT64_MAX, 0, INT64_MIN, 0}, ctx);
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(1, [&] { timestamp_seconds(d, ctx); });
  expect_error(2, [&] { date_trunc(converted, DateUnit::DAY, ctx); });
  TimeZoneTable plus{1, {}, ctx};
  expect_error(0, [&] { convert_timezone(converted, plus, false, ctx); });
}

TEST_F(DateString, DictionaryCalendar)
{
  ExecContext ctx;
  ExecTelemetry telemetry{};
  ctx.telemetry = &telemetry;
  // A masked overflow, a null index and a null key precede the first failing row.
  Numbers<int> ids{{9, 0, 0, 1, 2, 0, 3, 2, 0}, {1, 1, 0, 1, 1, 1, 1, 1, 1}};
  Numbers<int> selected{{0, 0, 0, 0, 0, 0, 0, 0}, {0, 1, 1, 1, 1, 1, 1, 1}};
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), 8, false};
  auto dictionary = [&](Kind kind, cudf::column_view keys) {
    auto values = ColumnHandle::from_flat({kind}, cudf::slice(keys, {1, 5})[0]);
    return ColumnHandle::from_dictionary(values.logical_type(), cudf::slice(ids, {1, 9})[0],
                                         std::make_shared<ColumnHandle>(values));
  };
  constexpr int64_t day = 86400000000LL;
  using D = cudf::timestamp_D;
  using US = cudf::timestamp_us;
  Numbers<D> dates{{{}, D{cudf::duration_D{INT32_MIN}}, {}, D{cudf::duration_D{-141438}}, {}},
                   {1, 1, 0, 1, 1}};
  Numbers<US> times{
      {{}, US{cudf::duration_us{INT64_MIN}}, {}, US{cudf::duration_us{-141438 * day + 1}}, {}},
      {1, 1, 0, 1, 1}};
  auto days = dictionary(Kind::DATE32, dates);
  auto stamps = dictionary(Kind::TIMESTAMP_NTZ, times);
  for (auto const& input : {days, stamps}) {
    ctx.default_eval_mode = EvalMode::ANSI;
    expect_error(4, [&] { date_trunc(input, DateUnit::MONTH, ctx, mask); });
    expect_error(4, [&] { rebase_calendar(input, true, ctx, mask); });
    ctx.default_eval_mode = EvalMode::TRY;
    auto month = date_trunc(input, DateUnit::MONTH, ctx, mask);
    auto julian = rebase_calendar(input, true, ctx, mask);
    EXPECT_EQ(month.flat_view().null_count(), 5);
    EXPECT_EQ(julian.flat_view().null_count(), 5);
    for (auto const& result : {month, julian}) {
      auto bits = download(result.flat_view().null_mask(), 1, ctx);
      EXPECT_EQ(bits.front() & 0xffu, 0b01101000u);
    }
    auto check = [&]<class T>(T first, T shifted) {
      expect_values<T>(month, {0, 0, 0, first, 0, 0, first, 0}, ctx);
      expect_values<T>(julian, {0, 0, 0, shifted, 0, 0, shifted, 0}, ctx);
    };
    if (input.logical_type().kind == Kind::DATE32)
      check(-141441, -141428);
    else
      check(-141441 * day, -141428 * day + 1);
  }
  EXPECT_EQ(telemetry.dict_fastpath_hits, 8);
}

TEST_F(DateString, DictionaryZoneOverflow)
{
  ExecContext ctx;
  ExecTelemetry telemetry;
  ctx.telemetry = &telemetry;
  TimeZoneTable zone{1, {}, ctx};
  using US = cudf::timestamp_us;
  Numbers<US> keys{{{}, US{cudf::duration_us{INT64_MAX}}, US{cudf::duration_us{INT64_MIN}}, {}, {}},
                   {1, 1, 1, 0, 1}};
  auto times = ColumnHandle::from_flat({Kind::TIMESTAMP_LTZ}, cudf::slice(keys, {1, 5})[0]);
  Numbers<int> ids{{9, 0, 0, 2, 3, 1, 0, 3, 1}, {1, 1, 0, 1, 1, 1, 1, 1, 1}};
  auto h = ColumnHandle::from_dictionary(times.logical_type(), cudf::slice(ids, {1, 9})[0],
                                         std::make_shared<ColumnHandle>(times));
  Numbers<int> selected{{0, 0, 0, 0, 0, 0, 0, 0}, {0, 1, 1, 1, 1, 1, 1, 1}};
  ActiveRowMask mask{cudf::column_view(selected).null_mask(), 8, false};
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(5, [&] { convert_timezone(h, zone, false, ctx, mask); });
  expect_error(4, [&] { convert_timezone(h, zone, true, ctx, mask); });
  ctx.default_eval_mode = EvalMode::TRY;
  auto out = convert_timezone(h, zone, false, ctx, mask);
  Numbers<US> expected{{{},
                        {},
                        {},
                        US{cudf::duration_us{1000000}},
                        US{cudf::duration_us{INT64_MIN + 1000000}},
                        {},
                        US{cudf::duration_us{1000000}},
                        US{cudf::duration_us{INT64_MIN + 1000000}}},
                       {0, 0, 0, 1, 1, 0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.flat_view(), expected);
  EXPECT_EQ(telemetry.dict_fastpath_hits, 3);
}

TEST_F(DateString, ConstantAndEmptyDelimiters)
{
  ExecContext ctx;
  auto h = literal("α::β::γ", 4);
  Strings delims{{"::", "", "α", "::"}, {1, 1, 1, 0}};
  Strings tail{{"γ", "", "::β::γ", ""}, {1, 1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(substring_index(h, text(delims), -1, ctx).flat_view(), tail);
  Strings empty{"", "", "", ""};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(substring_index(h, literal("::", 4), 0, ctx).flat_view(),
                                      empty);
  Strings patterns{"%::β%", "%::γ_", "%::%::%", "α%γ"};
  expect_values<uint8_t>(like(h, text(patterns), ctx), {1, 0, 1, 1}, ctx);
  EXPECT_THROW(utf8_length(h, ctx, {nullptr, 4, false}), std::invalid_argument);
}

// Enable timing explicitly to keep correctness checks independent of GPU load
// and sanitizer instrumentation. Compare synchronized medians after warmup.
template <class Baseline, class Fused>
void measure(char const* name, float minimum_speedup, Baseline baseline, Fused fused)
{
  if (!std::getenv("CUDF_SPARK_BENCHMARK"))
    return;
  rmm::mr::cuda_async_memory_resource pool;
  rmm::mr::statistics_resource_adaptor memory{pool};
  ExecContext ctx;
  ctx.mr = memory;
  cudaEvent_t start, stop;
  CUDF_CUDA_TRY(cudaEventCreate(&start));
  CUDF_CUDA_TRY(cudaEventCreate(&stop));
  struct Samples {
    std::vector<float> gpu;
    std::vector<double> host;
    int64_t peak = 0;
  } separate, combined;
  auto time = [&](auto op, Samples& samples) {
    ctx.stream.sync();
    memory.push_counters();
    {
      auto begin = std::chrono::steady_clock::now();
      CUDF_CUDA_TRY(cudaEventRecord(start, ctx.stream.get()));
      auto result = op(ctx);
      CUDF_CUDA_TRY(cudaEventRecord(stop, ctx.stream.get()));
      CUDF_CUDA_TRY(cudaEventSynchronize(stop));
      samples.host.push_back(
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
              .count());
      float ms;
      CUDF_CUDA_TRY(cudaEventElapsedTime(&ms, start, stop));
      samples.gpu.push_back(ms);
    }
    auto counter = memory.pop_counters().first;
    EXPECT_EQ(counter.value, 0);
    samples.peak = std::max(samples.peak, counter.peak);
  };
  for (int run = 0; run < 3; ++run) {
    baseline(ctx);
    fused(ctx);
  }
  for (int run = 0; run < 15; ++run) {
    if (run % 2)
      time(fused, combined);
    time(baseline, separate);
    if (!(run % 2))
      time(fused, combined);
  }
  CUDF_CUDA_TRY(cudaEventDestroy(start));
  CUDF_CUDA_TRY(cudaEventDestroy(stop));
  auto median = [](auto v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  auto ratio = median(separate.gpu) / median(combined.gpu);
  std::cout << name << " 10M rows, separate/fused CUDA ms " << median(separate.gpu) << "/"
            << median(combined.gpu) << ", wall ms " << median(separate.host) << "/"
            << median(combined.host) << ", peak device bytes " << separate.peak << "/"
            << combined.peak << ", speedup " << ratio << "x\n";
  EXPECT_GE(ratio, minimum_speedup);
  EXPECT_LT(combined.peak, separate.peak);
}

TEST_F(DateString, TenMillionRows)
{
  constexpr int n = 10000000, offset = 37;
  using Word = cudf::bitmask_type;
  ExecContext ctx;
  std::vector<int> indices(n + offset);
  std::vector<uint8_t> valid(n + offset);
  std::vector<Word> active(n / 32), expected(n / 32);
  int nulls = 0, first_error = n;
  for (int i = 0; i < n; ++i) {
    unsigned hash = static_cast<unsigned>(i) * 2654435761u;
    int key = hash >> 29;
    indices[i + offset] = key;
    valid[i + offset] = i % 19 != 0;
    if (i % 13 != 0)
      active[i / 32] |= 1u << (i % 32);
    if (i % 13 && i % 19) {
      expected[i / 32] |= 1u << (i % 32);
      if (key == 6 && i >= 1000003)
        first_error = std::min(first_error, i);
    } else
      ++nulls;
  }
  rmm::device_buffer bits(active.data(), active.size() * sizeof(Word), ctx.stream, ctx.mr);
  ActiveRowMask mask{static_cast<Word const*>(bits.data()), n, false};
  auto error_bits = active;
  for (int i = 0; i < 1000003; ++i) error_bits[i / 32] &= ~(1u << (i % 32));
  rmm::device_buffer errors(error_bits.data(), error_bits.size() * sizeof(Word), ctx.stream,
                            ctx.mr);
  ActiveRowMask selected{static_cast<Word const*>(errors.data()), n, false};
  Numbers<int> ids(indices.begin(), indices.end(), valid.begin());
  auto slice = cudf::slice(ids, {offset, n + offset})[0];
  auto dictionary = [&](ColumnHandle keys) {
    return ColumnHandle::from_dictionary(keys.logical_type(), slice,
                                         std::make_shared<ColumnHandle>(keys));
  };
  auto check_mask = [&](ColumnHandle const& out) {
    ASSERT_EQ(out.size(), n);
    ASSERT_EQ(out.flat_view().null_count(), nulls);
    auto words = download(out.flat_view().null_mask(), n / 32, ctx);
    ASSERT_TRUE(words == expected);
  };
  Strings keys{"α🙂.one", "a.b.c", "αx", "α_.z", ".leading", "α.z", "", "α界.終"};
  auto native = cudf::make_dictionary_column(keys, ids);
  auto values = text(cudf::slice(native->view(), {offset, n + offset})[0]);
  StringInput sep = literal(".", n), pat = literal("α_", n);
  auto prefix = [&](ExecContext& c) { return substring_index(values, sep, 1, c, mask); };
  auto separate = [&](ExecContext& c) { return like(prefix(c), pat, c, mask); };
  auto fused = [&](ExecContext& c) { return substring_index_like(values, sep, 1, pat, c, mask); };
  auto check_strings = [&](ColumnHandle const& result, std::span<std::string_view const> targets,
                           std::vector<int> const& row_keys) {
    check_mask(result);
    cudf::strings_column_view strings(result.flat_view());
    auto starts = download(strings.offsets().data<int>(), n + 1, ctx);
    ASSERT_EQ(starts[0], 0);
    auto chars = download(strings.chars_begin(ctx.stream), starts[n], ctx);
    size_t bad = 0, pos = 0;
    for (int i = 0; i < n; ++i) {
      if (i % 13 && i % 19) {
        auto v = targets[row_keys[i + offset]];
        if (pos + v.size() > chars.size() || !std::equal(v.begin(), v.end(), chars.begin() + pos))
          ++bad;
        pos += v.size();
      }
      if (starts[i + 1] != static_cast<int>(pos))
        ++bad;
    }
    ASSERT_EQ(bad, 0);
  };
  auto check_small = [&](ColumnHandle const& result, std::string_view const(&targets)[8]) {
    check_strings(result, targets, indices);
  };
  check_small(prefix(ctx), {"α🙂", "a", "αx", "α_", "", "α", "", "α界"});
  {
    auto lengths = utf8_length(values, ctx, mask);
    check_mask(lengths);
    auto data = download(lengths.flat_view().data<int>(), n, ctx);
    constexpr int counts[]{6, 5, 2, 4, 8, 3, 0, 4};
    int bad = 0;
    for (int i = 0; i < n; ++i)
      bad += data[i] != (i % 13 && i % 19 ? counts[indices[i + offset]] : 0);
    ASSERT_EQ(bad, 0);
    auto reversed = reverse_strings(values, ctx, mask);
    check_small(reversed, {"eno.🙂α", "c.b.a", "xα", "z._α", "gnidael.", "z.α", "", "終.界α"});
    StringInput args[]{values, literal("|", n), reversed};
    check_small(concat(args, ctx, mask), {"α🙂.one|eno.🙂α", "a.b.c|c.b.a", "αx|xα", "α_.z|z._α",
                                          ".leading|gnidael.", "α.z|z.α", "|", "α界.終|終.界α"});
  }
  {
    auto input = literal("α🙂.one|αx|α_.z|.leading|α.z|α界.終|αx", n);
    auto decoded = [&](ExecContext& c) {
      auto delimiters = cudf::dictionary::decode(cudf::dictionary_column_view(values.flat_view()),
                                                  c.stream, c.mr);
      return substring_index(input, text(delimiters->view()), -1, c, mask);
    };
    auto direct = [&](ExecContext& c) { return substring_index(input, values, -1, c, mask); };
    constexpr std::string_view suffixes[]{
        "|αx|α_.z|.leading|α.z|α界.終|αx", "α🙂.one|αx|α_.z|.leading|α.z|α界.終|αx", "",
        "|.leading|α.z|α界.終|αx", "|α.z|α界.終|αx", "|α界.終|αx", "", "|αx"};
    check_small(decoded(ctx), suffixes);
    check_small(direct(ctx), suffixes);
    measure("constant text substring_index", 4.9f, decoded, direct);
  }
  auto check_like = [&](ColumnHandle const& h) {
    check_mask(h);
    auto data = download(static_cast<uint8_t const*>(h.flat_view().head()), n, ctx);
    int bad = 0;
    for (int i = 0; i < n; ++i) {
      int k = indices[i + offset];
      bad += data[i] != (i % 13 && i % 19 && (k == 0 || k == 2 || k == 3 || k == 7));
    }
    ASSERT_EQ(bad, 0);
  };
  check_like(separate(ctx));
  check_like(fused(ctx));
  measure("substring_index + LIKE", 4.9f, separate, fused);

  // Force 32-bit dictionary indices. The high three bits still select the
  // same eight LIKE classes, but every suffix is distinct.
  constexpr int cardinality = 65536;
  std::vector<int> wide_ids(n + offset);
  for (int i = 0; i < n; ++i) wide_ids[i + offset] = (static_cast<unsigned>(i) * 2654435761u) >> 16;
  Numbers<int> wide_indices(wide_ids.begin(), wide_ids.end(), valid.begin());
  auto check_wide = [&](char const* name, char const* slice_name, std::string const& head,
                        std::string const& marker, std::string const& separator, int count) {
    std::vector<std::string> entries(cardinality);
    std::vector<std::string_view> suffixes(cardinality);
    constexpr char const* tags[]{"α🙂", "a", "αx", "α_", "", "α", "xy", "α終"};
    for (int k = 0; k < cardinality; ++k) {
      entries[k] = head + marker + tags[k >> 13] + separator + std::to_string(k);
      suffixes[k] = std::string_view(entries[k]).substr(head.size());
    }
    Strings wide_keys(entries.begin(), entries.end());
    auto dict = cudf::make_dictionary_column(wide_keys, wide_indices);
    ASSERT_EQ(cudf::dictionary_column_view(dict->view()).indices().type().id(),
              cudf::type_id::INT32);
    auto wide = text(cudf::slice(dict->view(), {offset, n + offset})[0]);
    StringInput delim = literal(separator, n),
                pattern = literal(marker + "α_" + separator + "%", n);
    auto suffix = [&](ExecContext& c) { return substring_index(wide, delim, count, c, mask); };
    auto staged = [&](ExecContext& c) { return like(suffix(c), pattern, c, mask); };
    auto combined = [&](ExecContext& c) {
      return substring_index_like(wide, delim, count, pattern, c, mask);
    };
    auto decoded_suffix = [&](ExecContext& c) {
      auto decoded =
          cudf::dictionary::decode(cudf::dictionary_column_view(wide.flat_view()), c.stream, c.mr);
      return substring_index(text(decoded->view()), delim, count, c, mask);
    };
    check_strings(decoded_suffix(ctx), suffixes, wide_ids);
    check_strings(suffix(ctx), suffixes, wide_ids);
    measure(slice_name, 4.9f, decoded_suffix, suffix);
    check_like(staged(ctx));
    check_like(combined(ctx));
    measure(name, 4.9f, staged, combined);
  };
  check_wide("wide dictionary suffix + LIKE", "wide dictionary substring_index", "head界middle界",
             "", "界", -2);
  // The first two matches overlap. Counting three from the right leaves
  // the last character of that run at the start of the suffix.
  check_wide("overlapping suffix + LIKE", "overlapping substring_index", "head界界", "界:", "界界",
             -3);

  {
    std::vector<std::string> entries(cardinality), reversed(cardinality);
    std::vector<std::string_view> targets(cardinality);
    for (int k = 0; k < cardinality; ++k) {
      auto digits = std::to_string(k);
      std::string padding(k % 17, 'x');
      entries[k] = padding + "α🙂:界:" + digits;
      std::reverse(digits.begin(), digits.end());
      reversed[k] = digits + ":界:🙂α" + padding;
      targets[k] = reversed[k];
    }
    Strings reverse_keys(entries.begin(), entries.end());
    auto dict = cudf::make_dictionary_column(reverse_keys, wide_indices);
    auto wide = text(cudf::slice(dict->view(), {offset, n + offset})[0]);
    cudf::dictionary_column_view encoded(wide.flat_view());
    ASSERT_EQ(encoded.indices().type().id(), cudf::type_id::INT32);
    auto staged = [&](ExecContext& c) {
      auto decoded = cudf::dictionary::decode(encoded, c.stream, c.mr);
      return reverse_strings(text(decoded->view()), c, mask);
    };
    auto direct = [&](ExecContext& c) { return reverse_strings(wide, c, mask); };
    check_strings(staged(ctx), targets, wide_ids);
    check_strings(direct(ctx), targets, wide_ids);
    measure("wide dictionary reverse", 4.9f, staged, direct);

    // Reuse the native indices for a second dictionary of patterns. Each
    // suffix must match its own digits, including the row's UTF-8 wildcard.
    std::vector<std::string> patterns(cardinality);
    for (int k = 0; k < cardinality; ++k) {
      int tag = k >> 13;
      bool hit = tag == 0 || tag == 2 || tag == 3 || tag == 7;
      patterns[k] = (hit ? "_:" : "x:") + std::to_string(k);
    }
    Strings pattern_keys(patterns.begin(), patterns.end());
    auto pattern =
        ColumnHandle::from_dictionary({Kind::STRING}, encoded.get_indices_annotated(),
                                      std::make_shared<ColumnHandle>(text(pattern_keys)));
    auto colon = literal(":", n);
    auto staged_match = [&](ExecContext& c) {
      return like(substring_index(wide, colon, -2, c, mask), pattern, c, mask);
    };
    auto direct_match = [&](ExecContext& c) {
      return substring_index_like(wide, colon, -2, pattern, c, mask);
    };
    check_like(staged_match(ctx));
    check_like(direct_match(ctx));
    measure("shared dictionary suffix + LIKE", 4.9f, staged_match, direct_match);

    // A separate pattern column cycles independently of the 65,536 text keys.
    Strings filters{"界:%", "_:1%", "%2", "_:%3", "%:____", "界:0", "x%", "%"};
    std::vector<int> filter_ids(n + offset);
    for (int i = 0; i < n; ++i) filter_ids[i + offset] = i % 8;
    Numbers<int> filter_indices(filter_ids.begin(), filter_ids.end(), valid.begin());
    auto filter_dict = cudf::make_dictionary_column(filters, filter_indices);
    auto filter = text(cudf::slice(filter_dict->view(), {offset, n + offset})[0]);
    auto staged_filter = [&](ExecContext& c) {
      return like(substring_index(wide, colon, -2, c, mask), filter, c, mask);
    };
    auto direct_filter = [&](ExecContext& c) {
      return substring_index_like(wide, colon, -2, filter, c, mask);
    };
    std::vector<std::string> digits(cardinality);
    for (int k = 0; k < cardinality; ++k) digits[k] = std::to_string(k);
    auto check_filter = [&](ColumnHandle const& out) {
      check_mask(out);
      auto data = download(static_cast<uint8_t const*>(out.flat_view().head()), n, ctx);
      int bad = 0;
      for (int i = 0; i < n; ++i) {
        int k = wide_ids[i + offset];
        auto const& number = digits[k];
        bool matches[]{true,
                       number.front() == '1',
                       number.back() == '2',
                       number.back() == '3',
                       number.size() == 4,
                       k == 0,
                       false,
                       true};
        bad += data[i] != (i % 13 && i % 19 && matches[i % 8]);
      }
      ASSERT_EQ(bad, 0);
    };
    check_filter(staged_filter(ctx));
    check_filter(direct_filter(ctx));
    measure("independent dictionary suffix + LIKE", 4.9f, staged_filter, direct_filter);

    // Four delimiters select different suffixes of each text key. The
    // patterns share only the delimiter indices, including their slice.
    {
      std::vector<std::string> tokens{":", "界", "🙂", "absent"};
      Strings token_keys(tokens.begin(), tokens.end());
      Strings rules{"1%", ":____", ":_:2%", "α%"};
      std::vector<int> token_ids(n + offset), pairs(n + offset);
      for (int i = 0; i < n; ++i) {
        token_ids[i + offset] = i % 4;
        pairs[i + offset] = 4 * wide_ids[i + offset] + i % 4;
      }
      Numbers<int> token_indices(token_ids.begin(), token_ids.end(), valid.begin());
      auto tokens_dict = cudf::make_dictionary_column(token_keys, token_indices);
      auto token = text(cudf::slice(tokens_dict->view(), {offset, n + offset})[0]);
      cudf::dictionary_column_view encoded_tokens(token.flat_view());
      auto rule =
          ColumnHandle::from_dictionary({Kind::STRING}, encoded_tokens.get_indices_annotated(),
                                        std::make_shared<ColumnHandle>(text(rules)));
      std::vector<std::string_view> slices(4 * cardinality);
      for (int k = 0; k < cardinality; ++k) {
        for (int t = 0; t < 4; ++t) {
          auto pos = entries[k].rfind(tokens[t]);
          slices[4 * k + t] = std::string_view(entries[k])
                                  .substr(pos == std::string::npos ? 0 : pos + tokens[t].size());
        }
      }
      auto decoded = [&](ExecContext& c) {
        auto a = cudf::dictionary::decode(encoded, c.stream, c.mr);
        auto b = cudf::dictionary::decode(encoded_tokens, c.stream, c.mr);
        return substring_index(text(a->view()), text(b->view()), -1, c, mask);
      };
      auto direct = [&](ExecContext& c) { return substring_index(wide, token, -1, c, mask); };
      check_strings(decoded(ctx), slices, pairs);
      check_strings(direct(ctx), slices, pairs);
      measure("independent delimiter substring_index", 4.9f, decoded, direct);
      auto staged_like = [&](ExecContext& c) { return like(direct(c), rule, c, mask); };
      auto fused_like = [&](ExecContext& c) {
        return substring_index_like(wide, token, -1, rule, c, mask);
      };
      auto check_rule = [&](ColumnHandle const& out) {
        check_mask(out);
        auto data = download(static_cast<uint8_t const*>(out.flat_view().head()), n, ctx);
        int bad = 0;
        for (int i = 0; i < n; ++i) {
          int k = wide_ids[i + offset];
          bool matches[]{digits[k].front() == '1', digits[k].size() == 4, digits[k].front() == '2',
                         k % 17 == 0};
          bad += data[i] != (i % 13 && i % 19 && matches[i % 4]);
        }
        ASSERT_EQ(bad, 0);
      };
      check_rule(staged_like(ctx));
      check_rule(fused_like(ctx));
      measure("independent delimiter suffix + LIKE", 4.9f, staged_like, fused_like);

      // The pattern changes independently of the delimiter and text.
      Strings searches{"%:1%", "%界:%"};
      std::vector<int8_t> search_ids(n + offset);
      for (int i = 0; i < n; ++i) search_ids[i + offset] = i / 4 % 2;
      Numbers<int8_t> search_indices(search_ids.begin(), search_ids.end(), valid.begin());
      auto search = ColumnHandle::from_dictionary(
          {Kind::STRING}, cudf::slice(search_indices, {offset, n + offset})[0],
          std::make_shared<ColumnHandle>(text(searches)));
      auto staged_search = [&](ExecContext& c) { return like(direct(c), search, c, mask); };
      auto fused_search = [&](ExecContext& c) {
        return substring_index_like(wide, token, -1, search, c, mask);
      };
      auto check_search = [&](ColumnHandle const& out) {
        check_mask(out);
        auto data = download(static_cast<uint8_t const*>(out.flat_view().head()), n, ctx);
        int bad = 0;
        for (int i = 0; i < n; ++i) {
          auto suffix = slices[pairs[i + offset]];
          bool found = suffix.find(i / 4 % 2 ? "界:" : ":1") != std::string_view::npos;
          bad += data[i] != (i % 13 && i % 19 && found);
        }
        ASSERT_EQ(bad, 0);
      };
      check_search(staged_search(ctx));
      check_search(fused_search(ctx));
      measure("three independent dictionaries suffix + LIKE", 4.9f, staged_search, fused_search);

      Strings malformed{"bad!", "%"};
      auto failures = ColumnHandle::from_dictionary(
          {Kind::STRING}, cudf::slice(search_indices, {offset, n + offset})[0],
          std::make_shared<ColumnHandle>(text(malformed)));
      ctx.default_eval_mode = EvalMode::ANSI;
      expect_error(1000003,
                   [&] { substring_index_like(wide, token, -1, failures, ctx, selected, '!'); });
      ctx.default_eval_mode = EvalMode::LEGACY;

      std::vector<std::string> joined(slices.size());
      for (int k = 0; k < cardinality; ++k) {
        for (int t = 0; t < 4; ++t) {
          joined[4 * k + t] = entries[k] + ":" + tokens[t];
          slices[4 * k + t] = joined[4 * k + t];
        }
      }
      auto join = [&](ColumnHandle const& a, ColumnHandle const& b, ExecContext& c) {
        StringInput args[]{a, colon, b};
        return concat(args, c, mask);
      };
      auto decoded_join = [&](ExecContext& c) {
        auto a = cudf::dictionary::decode(encoded, c.stream, c.mr);
        auto b = cudf::dictionary::decode(encoded_tokens, c.stream, c.mr);
        return join(text(a->view()), text(b->view()), c);
      };
      auto direct_join = [&](ExecContext& c) { return join(wide, token, c); };
      check_strings(decoded_join(ctx), slices, pairs);
      check_strings(direct_join(ctx), slices, pairs);
      measure("independent dictionary concat", 4.9f, decoded_join, direct_join);

      auto search_dict = cudf::make_dictionary_column(searches, search_indices);
      auto third = text(cudf::slice(search_dict->view(), {offset, n + offset})[0]);
      cudf::dictionary_column_view encoded_third(third.flat_view());
      std::vector<std::string> triples(2 * joined.size());
      slices.resize(triples.size());
      for (size_t k = 0; k < joined.size(); ++k) {
        triples[2 * k] = joined[k] + "%:1%";
        triples[2 * k + 1] = joined[k] + "%界:%";
      }
      for (size_t k = 0; k < triples.size(); ++k) slices[k] = triples[k];
      for (int i = offset; i < n + offset; ++i) pairs[i] = 2 * pairs[i] + search_ids[i];
      auto decoded_three = [&](ExecContext& c) {
        auto a = cudf::dictionary::decode(encoded, c.stream, c.mr);
        auto b = cudf::dictionary::decode(encoded_tokens, c.stream, c.mr);
        auto d = cudf::dictionary::decode(encoded_third, c.stream, c.mr);
        StringInput args[]{text(a->view()), colon, text(b->view()), text(d->view())};
        return concat(args, c, mask);
      };
      auto direct_three = [&](ExecContext& c) {
        StringInput args[]{wide, colon, token, third};
        return concat(args, c, mask);
      };
      check_strings(decoded_three(ctx), slices, pairs);
      check_strings(direct_three(ctx), slices, pairs);
      measure("three independent dictionaries concat", 4.9f, decoded_three, direct_three);
    }

    // Each delimiter includes the key's digits and starts on a UTF-8 boundary.
    std::vector<std::string> delimiters(cardinality);
    for (int k = 0; k < cardinality; ++k) {
      auto split = entries[k].find(k % 2 ? "🙂" : "界");
      delimiters[k] = entries[k].substr(split);
      targets[k] = std::string_view(entries[k]).substr(0, split);
    }
    Strings delimiter_keys(delimiters.begin(), delimiters.end());
    auto delimiter = ColumnHandle::from_dictionary(
        {Kind::STRING}, encoded.get_indices_annotated(),
        std::make_shared<ColumnHandle>(text(delimiter_keys)));
    auto delimiter_dict = cudf::make_dictionary_column(delimiter_keys, wide_indices);
    cudf::dictionary_column_view encoded_delimiters(
        cudf::slice(delimiter_dict->view(), {offset, n + offset})[0]);
    auto decoded_prefix = [&](ExecContext& c) {
      auto a = cudf::dictionary::decode(encoded, c.stream, c.mr);
      auto b = cudf::dictionary::decode(encoded_delimiters, c.stream, c.mr);
      return substring_index(text(a->view()), text(b->view()), 1, c, mask);
    };
    auto direct_prefix = [&](ExecContext& c) { return substring_index(wide, delimiter, 1, c, mask); };
    check_strings(decoded_prefix(ctx), targets, wide_ids);
    check_strings(direct_prefix(ctx), targets, wide_ids);
    measure("shared dictionary substring_index", 4.9f, decoded_prefix, direct_prefix);

    auto left = literal("界[", n), right = literal("]🙂", n);
    std::vector<std::string> joined(cardinality);
    for (int k = 0; k < cardinality; ++k) {
      joined[k] = "界[" + entries[k] + "]🙂";
      targets[k] = joined[k];
    }
    auto join = [&](ColumnHandle const& input, ExecContext& c) {
      StringInput args[]{left, input, right};
      return concat(args, c, mask);
    };
    auto decoded_concat = [&](ExecContext& c) {
      auto decoded = cudf::dictionary::decode(encoded, c.stream, c.mr);
      return join(text(decoded->view()), c);
    };
    auto direct_concat = [&](ExecContext& c) { return join(wide, c); };
    check_strings(decoded_concat(ctx), targets, wide_ids);
    check_strings(direct_concat(ctx), targets, wide_ids);
    measure("wide dictionary concat", 4.9f, decoded_concat, direct_concat);

    // Pair each key with its pattern using the same sliced index column.
    for (int k = 0; k < cardinality; ++k) {
      joined[k] = "界[" + entries[k] + ":" + patterns[k] + "]🙂";
      targets[k] = joined[k];
    }
    auto pattern_dict = cudf::make_dictionary_column(pattern_keys, wide_indices);
    cudf::dictionary_column_view encoded_patterns(
        cudf::slice(pattern_dict->view(), {offset, n + offset})[0]);
    auto join_pair = [&](ColumnHandle const& a, ColumnHandle const& b, ExecContext& c) {
      StringInput args[]{left, a, colon, b, right};
      return concat(args, c, mask);
    };
    auto decoded_pair = [&](ExecContext& c) {
      auto a = cudf::dictionary::decode(encoded, c.stream, c.mr);
      auto b = cudf::dictionary::decode(encoded_patterns, c.stream, c.mr);
      return join_pair(text(a->view()), text(b->view()), c);
    };
    auto direct_pair = [&](ExecContext& c) { return join_pair(wide, pattern, c); };
    check_strings(decoded_pair(ctx), targets, wide_ids);
    check_strings(direct_pair(ctx), targets, wide_ids);
    measure("shared dictionary concat", 4.9f, decoded_pair, direct_pair);
  }

  // Offset the first eligible failure well into the batch, with many competing
  // failures in other blocks. Earlier malformed rows must be masked out.
  Strings patterns{"%", "%", "%", "%", "%", "%", "\xc2\\\\", "%"};
  auto invalid = dictionary(text(patterns));
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(first_error, [&] { like(values, invalid, ctx, selected); });
  expect_error(first_error, [&] { substring_index_like(values, sep, 1, invalid, ctx, selected); });

  // Cache the malformed pattern together with its corresponding input.
  // Row selection, including the first ANSI error, still happens after lookup.
  auto shared_values = dictionary(text(keys));
  expect_error(first_error, [&] {
    substring_index_like(values, shared_values, -1, invalid, ctx, selected);
  });
  expect_error(first_error, [&] { like(shared_values, invalid, ctx, selected); });
  expect_error(first_error, [&] {
    substring_index_like(shared_values, sep, 1, invalid, ctx, selected);
  });

  // The same key fails in the date parser. An error cached for a dictionary
  // key must be reported at its first selected, non-null logical row.
  Strings date_keys{"1969-12-31", "1970-01-01", "1970-01-02", "1970-01-03",
                    "2000-02-29", "2000-03-01", "1900-02-29", "1900-03-01"};
  auto dates = dictionary(text(date_keys));
  expect_error(first_error, [&] { parse_timestamp(dates, "yyyy-MM-dd", ctx, selected); });
  // DECIMAL128 seconds scaled to tenths of a microsecond. Key 6 is one
  // microsecond above INT64_MAX, while both inclusive endpoints are valid.
  using Wide = __int128_t;
  constexpr Wide hi = INT64_MAX, lo = INT64_MIN;
  cudf::test::fixed_point_column_wrapper<Wide> decimal_keys{
      {lo * 10, hi * 10, -10, 0, 10, -12345670, (hi + 1) * 10, 12345670}, numeric::scale_type{-7}};
  LogicalType decimal_type{Kind::DECIMAL};
  decimal_type.precision = 38;
  decimal_type.scale = 7;
  auto seconds = dictionary(ColumnHandle::from_flat(decimal_type, decimal_keys));
  expect_error(first_error, [&] { timestamp_seconds(seconds, ctx, selected); });

  auto check_timestamps = [&](ColumnHandle const& out, int64_t const(&micros)[8], bool reject_six) {
    ASSERT_EQ(out.size(), n);
    auto data = download(static_cast<int64_t const*>(out.flat_view().head()), n, ctx);
    auto words = download(out.flat_view().null_mask(), n / 32, ctx);
    int mismatches = 0, missing = 0;
    for (int i = 0; i < n; ++i) {
      int key = indices[i + offset];
      bool present = i % 13 && i % 19 && !(reject_six && key == 6);
      missing += !present;
      mismatches += ((words[i / 32] >> (i % 32)) & 1u) != present;
      mismatches += data[i] != (present ? micros[key] : 0);
    }
    EXPECT_EQ(out.flat_view().null_count(), missing);
    EXPECT_EQ(mismatches, 0);
  };
  constexpr int64_t day_us = 86400000000LL;
  constexpr int64_t date_us[]{-day_us,        0, day_us,         2 * day_us, 11016 * day_us,
                              11017 * day_us, 0, -25508 * day_us};
  constexpr int64_t decimal_us[]{INT64_MIN, INT64_MAX, -1, 0, 1, -1234567, INT64_MIN, 1234567};
  ctx.default_eval_mode = EvalMode::TRY;
  check_timestamps(parse_timestamp(dates, "yyyy-MM-dd", ctx, mask), date_us, true);
  Strings extended{"-290308-12-21 19:59:06.000000", "+294247-01-10 04:00:54.775807",
                   "-0001-01-01 00:00:00.000000", "0000-01-01 00:00:00.000000",
                   "+10000-01-01 00:00:00.000000", "1969-12-31 23:59:59.999999",
                   "+294247-01-10 04:00:54.775808", "-290308-12-21 19:59:06.000001"};
  auto extended_dates = dictionary(text(extended));
  auto fmt = "yyyy-MM-dd HH:mm:ss.SSSSSS";
  check_timestamps(parse_timestamp(extended_dates, fmt, ctx, mask),
                   {-9223372036854000000LL, INT64_MAX, -62198755200000000LL,
                    -62167219200000000LL, 253402300800000000LL, -1, 0, -9223372036853999999LL},
                   true);
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(first_error, [&] { parse_timestamp(extended_dates, fmt, ctx, selected); });
  ctx.default_eval_mode = EvalMode::TRY;
  Strings periods{"19691231pm", "19700101AM", "19700101pM", "19700102Am",
                  "20000229PM", "20000301am", "19700101P",  "19000301Pm"};
  auto period_dict = cudf::make_dictionary_column(periods, ids);
  auto period_rows = text(cudf::slice(period_dict->view(), {offset, n + offset})[0]);
  check_timestamps(parse_timestamp(period_rows, "yyyyMMdda", ctx, mask),
                   {-day_us / 2, 0, day_us / 2, day_us, 11016 * day_us + day_us / 2, 11017 * day_us,
                    0, -25508 * day_us + day_us / 2},
                   true);
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(first_error, [&] { parse_timestamp(period_rows, "yyyyMMdda", ctx, selected); });
  ctx.default_eval_mode = EvalMode::TRY;
  Strings offsets{"19700101+01:00", "19700101Z",      "19700101-18:00", "19700102+18:00",
                  "19691231-00:01", "19700101+05:45", "19700101+18:01", "19700101z"};
  auto offset_dict = cudf::make_dictionary_column(offsets, ids);
  auto offset_rows = text(cudf::slice(offset_dict->view(), {offset, n + offset})[0]);
  check_timestamps(
      parse_timestamp(offset_rows, "yyyyMMddXXX", ctx, mask),
      {-3600000000LL, 0, 64800000000LL, 21600000000LL, -day_us + 60000000, -20700000000LL, 0, 0},
      true);
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(first_error, [&] { parse_timestamp(offset_rows, "yyyyMMddXXX", ctx, selected); });
  ctx.default_eval_mode = EvalMode::TRY;
  check_timestamps(timestamp_seconds(seconds, ctx, mask), decimal_us, true);
  ctx.default_eval_mode = EvalMode::LEGACY;
  check_timestamps(timestamp_seconds(seconds, ctx, mask), decimal_us, false);

  using US = cudf::timestamp_us;
  auto stamp = [](int64_t x) { return US{cudf::duration_us{x}}; };
  constexpr int64_t hour = 3600000000LL, day = 24 * hour;

  // October 5-14, 1582 collapse to October 15 in the hybrid calendar.
  // Retain the time of day even in the gap. Key 6 underflows during rebasing.
  Numbers<US> ancient{stamp(-141438 * day + 1),
                      stamp(-141437 * day),
                      stamp(-141427 * day - 1),
                      stamp(-141427 * day),
                      stamp(-1),
                      stamp(0),
                      stamp(INT64_MIN),
                      stamp(INT64_MAX)};
  auto civil = dictionary(ColumnHandle::from_flat({Kind::TIMESTAMP_NTZ}, ancient));
  ctx.default_eval_mode = EvalMode::ANSI;
  expect_error(first_error, [&] { rebase_calendar(civil, true, ctx, selected); });
  expect_error(first_error, [&] { date_trunc(civil, DateUnit::DAY, ctx, selected); });
  ctx.default_eval_mode = EvalMode::TRY;
  check_timestamps(
      rebase_calendar(civil, true, ctx, mask),
      {-141428 * day + 1, -141427 * day, -141426 * day - 1, -141427 * day, -1, 0, 0, INT64_MAX},
      true);
  check_timestamps(date_trunc(civil, DateUnit::DAY, ctx, mask),
                   {-141438 * day, -141437 * day, -141428 * day, -141427 * day, -day, 0, 0,
                    INT64_MAX / day * day},
                   true);
  ctx.default_eval_mode = EvalMode::LEGACY;

  // Forward and backward transitions at UTC midnight, with one microsecond
  // on either side of transitions and the local date boundary.
  Numbers<US> instants{stamp(-1),      stamp(0),   stamp(day - hour - 1), stamp(day - hour),
                       stamp(day - 1), stamp(day), stamp(-day - 1),       stamp(2 * day)};
  auto times = dictionary(ColumnHandle::from_flat({Kind::TIMESTAMP_LTZ}, instants));
  ZoneTransition transitions[]{{0, 3600}, {86400, 0}};
  TimeZoneTable zone(0, transitions, ctx);
  auto check_date = [&](ColumnHandle const& h, std::vector<int> const& row_keys,
                        std::span<int64_t const> targets) {
    check_mask(h);
    auto data = download(static_cast<int64_t const*>(h.flat_view().head()), n, ctx);
    int bad = 0;
    for (int i = 0; i < n; ++i)
      bad += data[i] != (i % 13 && i % 19 ? targets[row_keys[i + offset]] : 0);
    ASSERT_EQ(bad, 0);
  };
  auto check_zone = [&](char const* name, ColumnHandle const& input, TimeZoneTable const& table,
                        std::vector<int> const& row_keys, std::span<int64_t const> midnight) {
    auto staged = [&](ExecContext& c) {
      auto truncated =
          date_trunc(convert_timezone(input, table, false, c, mask), DateUnit::DAY, c, mask);
      return convert_timezone(truncated, table, true, c, mask);
    };
    auto combined = [&](ExecContext& c) {
      return date_trunc(input, DateUnit::DAY, table, c, mask);
    };
    check_date(staged(ctx), row_keys, midnight);
    check_date(combined(ctx), row_keys, midnight);
    measure(name, 2.5f, staged, combined);
  };
  constexpr int64_t midnight[]{-day, 0, 0, day - hour, day - hour, day - hour, -2 * day, 2 * day};
  check_zone("zoned day truncation", times, zone, indices, midnight);
  check_small(
      date_format(times, "yyyy-MM-dd HH:mm:ss.SSSSSS", ctx, mask),
      {"1969-12-31 23:59:59.999999", "1970-01-01 00:00:00.000000", "1970-01-01 22:59:59.999999",
       "1970-01-01 23:00:00.000000", "1970-01-01 23:59:59.999999", "1970-01-02 00:00:00.000000",
       "1969-12-30 23:59:59.999999", "1970-01-03 00:00:00.000000"});

  check_small(date_format(times, "HH:mm a", ctx, mask),
              {"23:59 PM", "00:00 AM", "22:59 PM", "23:00 PM", "23:59 PM", "00:00 AM", "23:59 PM",
               "00:00 AM"});

  // Alternate between +05:30 and +06:00. Spring skips midnight, while
  // autumn repeats it. The first occurrence starts the day in both cases.
  constexpr int base = 19800;
  std::vector<ZoneTransition> changes;
  std::vector<US> timestamps;
  std::vector<int64_t> starts;
  for (int j = 0; j < cardinality / 256; ++j) {
    bool overlap = j % 2;
    int64_t change = (j - 128LL) * 180 * 86400 - base;
    changes.push_back({change, overlap ? base : base + 1800});
    auto first = change * 1000000 - (overlap ? hour / 2 : 0);
    // Sample both possible UTC midnights at microsecond resolution.
    for (auto center : {change * 1000000 - hour / 2, change * 1000000}) {
      for (int delta = -64; delta < 64; ++delta) {
        timestamps.push_back(stamp(center + delta));
        starts.push_back(center + delta < first ? first - day : first);
      }
    }
  }
  TimeZoneTable seasonal(base, changes, ctx);
  Numbers<US> timestamp_keys(timestamps.begin(), timestamps.end());
  auto dict = cudf::make_dictionary_column(timestamp_keys, wide_indices);
  ASSERT_EQ(cudf::dictionary_column_view(dict->view()).indices().type().id(), cudf::type_id::INT32);
  auto wide_times = ColumnHandle::from_flat({Kind::TIMESTAMP_LTZ},
                                            cudf::slice(dict->view(), {offset, n + offset})[0]);
  check_zone("wide zoned day truncation", wide_times, seasonal, wide_ids, starts);

  // Derive expected strings independently, including fractions before the epoch.
  std::vector<int64_t> quarters(cardinality);
  std::vector<std::string> formatted(cardinality);
  std::vector<std::string_view> expected_dates(cardinality);
  for (int k = 0; k < cardinality; ++k) {
    auto us = timestamps[k].time_since_epoch().count();
    auto fraction = (us % 1000000 + 1000000) % 1000000;
    std::time_t seconds = (us - fraction) / 1000000;
    std::tm calendar{};
    ASSERT_NE(gmtime_r(&seconds, &calendar), nullptr);
    char date[32];
    ASSERT_NE(std::strftime(date, sizeof(date), "%Y-%m-%d %H:%M:%S.", &calendar), 0);
    formatted[k] = date + std::to_string(1000000 + fraction).substr(1);
    expected_dates[k] = formatted[k];
    calendar.tm_mon -= calendar.tm_mon % 3;
    calendar.tm_mday = 1;
    calendar.tm_hour = calendar.tm_min = calendar.tm_sec = 0;
    quarters[k] = timegm(&calendar) * 1000000LL;
  }
  auto decoded_times = [&](ExecContext& c) {
    auto decoded = cudf::dictionary::decode(cudf::dictionary_column_view(wide_times.flat_view()),
                                            c.stream, c.mr);
    return ColumnHandle::from_owned_column(wide_times.logical_type(), std::move(decoded));
  };
  auto decoded_quarter = [&](ExecContext& c) {
    return date_trunc(decoded_times(c), DateUnit::QUARTER, c, mask);
  };
  auto direct_quarter = [&](ExecContext& c) {
    return date_trunc(wide_times, DateUnit::QUARTER, c, mask);
  };
  check_date(decoded_quarter(ctx), wide_ids, quarters);
  check_date(direct_quarter(ctx), wide_ids, quarters);
  measure("wide dictionary quarter truncation", 2.5f, decoded_quarter, direct_quarter);

  auto decoded_format = [&](ExecContext& c) { return date_format(decoded_times(c), fmt, c, mask); };
  auto direct_format = [&](ExecContext& c) { return date_format(wide_times, fmt, c, mask); };
  check_strings(decoded_format(ctx), expected_dates, wide_ids);
  check_strings(direct_format(ctx), expected_dates, wide_ids);
  measure("wide dictionary date_format", 2.5f, decoded_format, direct_format);

  // Use the host UTC strings as local wall times at several fixed offsets.
  // Subtract the offsets independently of the device calendar and parser.
  constexpr char const* zones[]{"Z", "+05:45", "-03:30", "+18:00", "-00:01", "-18:00"};
  constexpr int minutes[]{0, 345, -210, 1080, -1, -1080};
  std::vector<int64_t> instants_us(cardinality);
  for (int k = 0; k < cardinality; ++k) {
    auto zone_id = k % std::size(zones);
    formatted[k] += zones[zone_id];
    instants_us[k] = timestamps[k].time_since_epoch().count() - minutes[zone_id] * 60000000LL;
  }
  Strings local_keys(formatted.begin(), formatted.end());
  auto locals = cudf::make_dictionary_column(local_keys, wide_indices);
  auto local = text(cudf::slice(locals->view(), {offset, n + offset})[0]);
  cudf::dictionary_column_view encoded(local.flat_view());
  ASSERT_EQ(encoded.indices().type().id(), cudf::type_id::INT32);
  auto offset_fmt = "yyyy-MM-dd HH:mm:ss.SSSSSSXXX";
  auto decoded_parse = [&](ExecContext& c) {
    auto decoded = cudf::dictionary::decode(encoded, c.stream, c.mr);
    return parse_timestamp(text(decoded->view()), offset_fmt, c, mask);
  };
  auto direct_parse = [&](ExecContext& c) { return parse_timestamp(local, offset_fmt, c, mask); };
  check_date(decoded_parse(ctx), wide_ids, instants_us);
  check_date(direct_parse(ctx), wide_ids, instants_us);
  measure("wide dictionary offset parsing", 2.5f, decoded_parse, direct_parse);
}
}  // namespace

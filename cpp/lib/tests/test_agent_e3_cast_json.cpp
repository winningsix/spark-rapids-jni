// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cudf_spark/json_eval.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <rmm/device_uvector.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/unary.hpp>
#include <cudf_test/memory_resource_utilities.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <cstdlib>
#include <rmm/cuda_device.hpp>
#include <bit>
#include <numeric>
#include <iostream>
#include <type_traits>
#include <gtest/gtest.h>

namespace cudf_spark_jni {
TEST(CastJson, RejectNonScalarBroadcast)
{
  EXPECT_THROW(ColumnHandle::constant(cudf::column_view{}, 10), std::invalid_argument);
}

namespace {
using id = cudf::type_id;
using strings = cudf::test::strings_column_wrapper;
template <typename T>
using column = cudf::test::fixed_width_column_wrapper<T>;
LogicalType type(id t)
{
  return {cudf::data_type{t}};
}
LogicalType dec(id t, int precision, int scale)
{
  return {cudf::data_type{t, -scale}, precision};
}

TEST(CastJson, SlicedDictionaryAndActiveMask)
{
  column<int64_t> data{{999, 128, 150, 127, -129, 8, 256}, {1, 1, 0, 1, 1, 1, 1}};
  auto dict = cudf::dictionary::encode(data);
  auto slice = cudf::slice(dict->view(), {1, 7}).front();
  column<uint32_t> bits{0b11111000u};
  ActiveRowMask mask{cudf::column_view(bits).data<uint32_t>(), 2};
  ColumnHandle input{slice};
  auto legacy = cast(input, type(id::INT8), EvalMode::LEGACY, mask);
  column<int8_t> wrapped{{0, 0, 127, 127, 8, 0}, {0, 0, 1, 1, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*legacy, wrapped);
  auto result = cast(input, type(id::INT8), EvalMode::TRY, mask);
  column<int8_t> expected{{0, 0, 127, 0, 8, 0}, {0, 0, 1, 0, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
  try {
    cast(input, type(id::INT8), EvalMode::ANSI, mask);
    FAIL();
  } catch (exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), 3);
  }
}

TEST(CastJson, NumericMatrix)
{
  strings source{"-7", "0", "83"};
  column<int32_t> expected{-7, 0, 83};
  std::vector<LogicalType> types{
      type(id::INT8),           type(id::INT16),           type(id::INT32),
      type(id::INT64),          type(id::FLOAT32),         type(id::FLOAT64),
      dec(id::DECIMAL32, 8, 2), dec(id::DECIMAL64, 16, 4), dec(id::DECIMAL128, 38, 12)};
  for (auto from : types) {
    auto data = cast(ColumnHandle{source}, from, EvalMode::ANSI);
    for (auto to : types) {
      auto result = cast(ColumnHandle{*data}, to, EvalMode::ANSI);
      auto ints = cast(ColumnHandle{*result}, type(id::INT32), EvalMode::ANSI);
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*ints, expected);
    }
  }
}

TEST(CastJson, DecimalRoundingAndPrecision)
{
  strings source{"0.005", "-1.005", "+9.994", "9.995", " -2e-5 ", "1e", "0E2147483648"};
  auto result = cast(ColumnHandle{source}, dec(id::DECIMAL32, 3, 2), EvalMode::TRY);
  auto text = cast(ColumnHandle{*result}, type(id::STRING));
  strings expected{{"0.01", "-1.01", "9.99", "", "0.00", "", ""}, {1, 1, 1, 0, 1, 0, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*text, expected);
  strings big{"99999999999999999999999999999999999999", "1e38", "-2.5"};
  auto large = cast(ColumnHandle{big}, dec(id::DECIMAL128, 38, 0));
  auto back = cast(ColumnHandle{*large}, type(id::STRING));
  strings formatted{{"99999999999999999999999999999999999999", "", "-3"}, {1, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*back, formatted);
}

TEST(CastJson, FloatingAndLegacy)
{
  strings source{"NaN", "-Inf", "+Infinity", "1.25f", "-0", "4.9E-324", "oops"};
  auto values = cast(ColumnHandle{source}, type(id::FLOAT64), EvalMode::TRY);
  auto ints = cast(ColumnHandle{*values}, type(id::INT32));
  column<int32_t> expected{{0, INT32_MIN, INT32_MAX, 1, 0, 0, 0}, {1, 1, 1, 1, 1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*ints, expected);
  auto as_text = cast(ColumnHandle{*values}, type(id::STRING));
  strings formatted{{"NaN", "-Infinity", "Infinity", "1.25", "-0.0", "4.9E-324", ""},
                    {1, 1, 1, 1, 1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*as_text, formatted);
  strings decimal_text{"-2.9", "128", "127", " -4 ", "7a"};
  auto legacy = cast(ColumnHandle{decimal_text}, type(id::INT8));
  column<int8_t> truncated{{-2, 0, 127, -4, 0}, {1, 0, 1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*legacy, truncated);
  auto strict = cast(ColumnHandle{decimal_text}, type(id::INT8), EvalMode::TRY);
  EXPECT_EQ(strict->null_count(), 3);
}

TEST(CastJson, DecimalAndJsonMidpoints)
{
  strings values{"1.000000059604644775390625", "1.000000059604644775390626",
                 "-1.000000178813934326171874"};
  auto decimals = cast(ColumnHandle{values}, dec(id::DECIMAL128, 25, 24), EvalMode::ANSI);
  auto floats = cast(ColumnHandle{*decimals}, type(id::FLOAT32), EvalMode::ANSI);
  auto actual = cudf::test::to_host<float>(*floats).first;
  ASSERT_EQ(actual.size(), 3u);
  EXPECT_EQ(actual[0], 1.0f);
  EXPECT_EQ(actual[1], 0x1.000002p0f);
  EXPECT_EQ(actual[2], -0x1.000002p0f);

  strings documents{R"({"x":1.00000000000000011102230246251565404236316680908203125})",
                    R"({"x":1.00000000000000011102230246251565404236316680908203126})"};
  strings expected{"1.0", "1.0000000000000002"};
  auto projected = get_json_object(ColumnHandle{documents}, "$.x");
  auto fields = json_tuple(ColumnHandle{documents}, {"x"});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*projected, expected);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*fields.at(0), expected);
}

TEST(CastJson, ViewsAndBroadcast)
{
  auto stream = cudf::get_default_stream();
  strings src{"42", R"({"a":1})"};
  auto chars = cudf::strings_column_view{src}.chars_begin(stream);
  std::vector<StringView> views{{}, {chars, 2}, {}, {chars + 2, 7}};
  rmm::device_uvector<StringView> device(views.size(), stream);
  CUDF_CUDA_TRY(cudaMemcpyAsync(device.data(), views.data(), views.size() * sizeof(StringView),
                                cudaMemcpyHostToDevice, stream.get()));
  ColumnHandle input{device.data(), 3, 1};
  auto result = cast(input, type(id::INT32));
  column<int32_t> expected{{42, 0, 0}, {1, 0, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
  auto json = get_json_object(input, "$.a");
  strings names{{"", "", "1"}, {0, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*json, names);
  auto one = cudf::slice(src, {1, 2}).front();
  auto broadcast = get_json_object(ColumnHandle::constant(one, 3), "$.a");
  strings ones{"1", "1", "1"};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*broadcast, ones);
}

TEST(CastJson, NestedJsonAndTuple)
{
  strings src{R"({"a":[{"x":"v"},{"x":"w"}],"k":0,"k":2,"k":null})",
              R"({"a":[{"x":"a\nb"}],"k":1E308})", "invalid", R"({"k":""})"};
  auto dict = cudf::dictionary::encode(src);
  ColumnHandle input{*dict};
  auto projected = get_json_object(input, "$.a[*].x");
  strings expected{{R"(["v","w"])", R"("a\nb")", "", ""}, {1, 1, 0, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*projected, expected);
  auto nested = get_json_object(input, "$.a[0].x");
  strings raw{{"v", "a\nb", "", ""}, {1, 1, 0, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*nested, raw);
  auto tuple = json_tuple(input, {"k", "absent", "k"});
  ASSERT_EQ(tuple.size(), 3u);
  strings last{{"2", "1.0E308", "", ""}, {1, 1, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*tuple[0], last);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*tuple[2], last);
  EXPECT_EQ(tuple[1]->null_count(), 4);
  EXPECT_EQ(get_json_object(input, "$..")->null_count(), 4);
}

TEST(CastJson, NullConstantAndSlicedStrings)
{
  strings src{{"discard", "2", "bad", "3", "4"}, {1, 1, 0, 1, 1}};
  auto slice = cudf::slice(src, {1, 4}).front();
  auto result = cast(ColumnHandle{slice}, type(id::INT16), EvalMode::ANSI);
  column<int16_t> expected{{2, 0, 3}, {1, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*result, expected);
  auto one = cudf::slice(src, {2, 3}).front();
  auto nulls = cast(ColumnHandle::constant(one, 33), type(id::INT64), EvalMode::ANSI);
  EXPECT_EQ(nulls->null_count(), 33);
  auto empty = cast(ColumnHandle::constant(one, 0), dec(id::DECIMAL64, 10, 4));
  EXPECT_EQ(empty->size(), 0);
  EXPECT_EQ(empty->type().scale(), -4);
}

#if __has_include(<cudf_spark/data/batch_view.hpp>)
TEST(CastJson, RuntimeHandles)
{
  namespace spark = cudf_spark;
  spark::LogicalType source{spark::LogicalKind::INT64};
  spark::LogicalType target{spark::LogicalKind::INT8};
  auto one = std::make_shared<cudf::numeric_scalar<int64_t>>(-4);
  auto constant = spark::ColumnHandle::from_constant(source, one, 3);
  auto repeated = spark::cast(constant, target, spark::EvalMode::ANSI);
  column<int8_t> expected{-4, -4, -4};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*repeated, expected);
  column<int64_t> keys{-4, 130};
  column<int32_t> indices{0, 1, 0};
  auto dictionary = spark::ColumnHandle::from_dictionary(
      source, indices,
      std::make_shared<spark::ColumnHandle>(spark::ColumnHandle::from_flat(source, keys)));
  auto actual = spark::cast(dictionary, target, spark::EvalMode::TRY);
  column<int8_t> nullable{{-4, 0, -4}, {1, 0, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(*actual, nullable);
}
#endif
constexpr int rows_10m = 10'000'000;

TEST(CastJsonScale, DictionaryParity)
{
  constexpr int n = rows_10m;
  constexpr int offset = 13;
  constexpr int64_t keys[]{INT64_MIN, -129, -128, -1, 0, 1, 127, 128, INT64_MAX};
  std::vector<int32_t> indices(n + offset);
  std::vector<bool> valid(n + offset);
  std::vector<uint32_t> bits((n + 36) / 32);
  int first = n;
  for (int j = 0; j < n + offset; ++j) {
    int i = j - offset;
    indices[j] = (unsigned(j) * 2654435761u) % std::size(keys);
    valid[j] = j % 31 != 0;
    if (i >= 0 && i % 17 && i >= 1003) {
      bits[(i + 5) / 32] |= 1u << ((i + 5) % 32);
      auto x = keys[indices[j]];
      if (valid[j] && (x < -128 || x > 127))
        first = std::min(first, i);
    }
  }
  column<int64_t> key_col(std::begin(keys), std::end(keys));
  column<int32_t> index_col(indices.begin(), indices.end(), valid.begin());
  column<uint32_t> mask_col(bits.begin(), bits.end());
  auto dict = cudf::make_dictionary_column(key_col, index_col);
  ColumnHandle input{cudf::slice(dict->view(), {offset, offset + n}).front()};
  ActiveRowMask active{cudf::column_view(mask_col).data<uint32_t>(), 5};
  for (auto mode : {EvalMode::TRY, EvalMode::LEGACY}) {
    auto out = cast(input, type(id::INT8), mode, active);
    auto [values, mask] = cudf::test::to_host<int8_t>(*out);
    int errors = 0, invalid = 0, nulls = 0;
    for (int i = 0; i < n; ++i) {
      auto x = keys[indices[i + offset]];
      bool ok = i >= 1003 && i % 17 && valid[i + offset] &&
                (mode == EvalMode::LEGACY || (x >= -128 && x <= 127));
      invalid += ok != bool((mask[i / 32] >> (i % 32)) & 1u);
      errors += ok && values[i] != static_cast<int8_t>(x);
      nulls += !ok;
    }
    EXPECT_EQ(errors, 0);
    EXPECT_EQ(invalid, 0);
    EXPECT_EQ(out->null_count(), nulls);
  }
  try {
    cast(input, type(id::INT8), EvalMode::ANSI, active);
    FAIL();
  } catch (exception_with_row_index const& e) {
    EXPECT_EQ(e.get_row_index(), first);
  }
}

struct measurement {
  float ms;
  int64_t peak;
};

template <typename Op>
measurement measure(Op fn)
{
  auto stream = cudf::get_default_stream();
  rmm::mr::statistics_resource_adaptor resource{cudf::get_current_device_resource_ref()};
  auto scoped = cudf::test::scoped_current_device_resource{resource};
  cudaEvent_t start, stop;
  CUDF_CUDA_TRY(cudaEventCreate(&start));
  CUDF_CUDA_TRY(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int rep = 0; rep < 25; ++rep) {
    CUDF_CUDA_TRY(cudaEventRecord(start, stream.get()));
    auto result = fn();
    CUDF_CUDA_TRY(cudaEventRecord(stop, stream.get()));
    CUDF_CUDA_TRY(cudaEventSynchronize(stop));
    float elapsed;
    CUDF_CUDA_TRY(cudaEventElapsedTime(&elapsed, start, stop));
    if (rep >= 4)
      times.push_back(elapsed);
  }
  CUDF_CUDA_TRY(cudaEventDestroy(start));
  CUDF_CUDA_TRY(cudaEventDestroy(stop));
  std::sort(times.begin(), times.end());
  return {times[times.size() / 2], resource.get_bytes_counter().peak};
}

// Opt in on a dedicated GPU. Keep timing assertions out of shared CI.
TEST(CastJsonScale, DictionaryBenchmark)
{
  if (!std::getenv("RUN_CAST_BENCHMARK"))
    GTEST_SKIP();
  std::vector<int32_t> indices(rows_10m);
  for (unsigned i = 0; i < indices.size(); ++i) indices[i] = (i * 2654435761u) >> 24;
  std::vector<int64_t> keys(256);
  std::iota(keys.begin(), keys.end(), -128);
  column<int64_t> key_col(keys.begin(), keys.end());
  column<int32_t> index_col(indices.begin(), indices.end());
  auto dict = cudf::make_dictionary_column(key_col, index_col);
  auto baseline = [&] {
    auto decoded = cudf::dictionary::decode(cudf::dictionary_column_view{*dict});
    return cudf::cast(*decoded, cudf::data_type{id::INT8});
  };
  ColumnHandle input{*dict};
  auto direct = [&] { return cast(input, type(id::INT8)); };
  auto expected = baseline();
  auto result = direct();
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*result, *expected);
  auto a = measure(baseline);
  auto b = measure(direct);
  std::cout << "decode + cast " << a.ms << " ms, " << a.peak << " bytes peak. Direct " << b.ms
            << " ms, " << b.peak << " bytes peak. Speedup " << a.ms / b.ms << "x\n";
  EXPECT_GE(a.ms / b.ms, 2.5);
  EXPECT_LT(b.peak, a.peak);
}

TEST(CastJsonScale, JsonParity)
{
  constexpr int n = rows_10m;
  std::vector<std::string> keys{"bad",
                                R"({"a":""})",
                                R"({"a":"\u00e9\n"})",
                                R"({"a":1,"a":null,"a":2})",
                                R"({"a":1e308})",
                                R"({"a":[1, 2]})",
                                R"({"a":null})",
                                "{}"};
  std::vector<std::string> first{"", "", "é\n", "1", "1.0E308", "[1,2]", "", ""};
  std::vector<int32_t> indices(n + 1);
  for (unsigned j = 0; j < indices.size(); ++j) indices[j] = (j * 2654435761u) >> 29;
  strings key_col(keys.begin(), keys.end());
  column<int32_t> index_col(indices.begin(), indices.end());
  auto dict = cudf::make_dictionary_column(key_col, index_col);
  ColumnHandle input{cudf::slice(dict->view(), {1, n + 1}).front()};
  auto check = [&](cudf::column_view result) {
    auto [values, mask] = cudf::test::to_host<std::string>(result);
    int invalid = 0, errors = 0;
    for (int i = 0; i < n; ++i) {
      auto k = indices[i + 1];
      bool ok = k >= 1 && k <= 5;
      invalid += ok != bool((mask[i / 32] >> (i % 32)) & 1u);
      errors += ok && values[i] != first[k];
    }
    EXPECT_EQ(invalid, 0);
    EXPECT_EQ(errors, 0);
  };
  check(*get_json_object(input, "$.a"));
  first[3] = "2";
  check(*json_tuple(input, {"a"})[0]);
  if (std::getenv("RUN_CAST_BENCHMARK")) {
    auto benchmark = [&](char const* label, auto project) {
      auto baseline = [&] {
        auto decoded = cudf::dictionary::decode(cudf::dictionary_column_view{input.values});
        return project(ColumnHandle{*decoded});
      };
      auto direct = [&] { return project(input); };
      check(*baseline());
      auto a = measure(baseline);
      auto b = measure(direct);
      std::cout << "decode + " << label << " " << a.ms << " ms, " << a.peak
                << " bytes peak. Direct " << b.ms << " ms, " << b.peak << " bytes peak. Speedup "
                << a.ms / b.ms << "x\n";
      EXPECT_GE(a.ms / b.ms, 2.5);
      EXPECT_LT(b.peak, a.peak);
    };
    benchmark("json_tuple", [](ColumnHandle const& in) {
      auto fields = json_tuple(in, {"a"});
      return std::move(fields.front());
    });
    first[3] = "1";
    benchmark("get_json_object", [](ColumnHandle const& in) { return get_json_object(in, "$.a"); });
  }
}

template <typename T>
void check_floating(cudf::column_view input, std::vector<int32_t> const& indices,
                    std::vector<std::string> const& keys)
{
  using bits = std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>;
  std::vector<bits> expected;
  for (auto const& key : keys) {
    T value;
    if constexpr (sizeof(T) == 4)
      value = std::strtof(key.c_str(), nullptr);
    else
      value = std::strtod(key.c_str(), nullptr);
    expected.push_back(std::bit_cast<bits>(value));
  }
  auto target = type(sizeof(T) == 4 ? id::FLOAT32 : id::FLOAT64);
  auto out = cast(ColumnHandle{input}, target, EvalMode::TRY);
  auto [values, mask] = cudf::test::to_host<T>(*out);
  ASSERT_EQ(values.size(), indices.size());
  ASSERT_FALSE(mask.empty());
  int invalid = 0;
  std::vector<int> errors(keys.size());
  for (size_t i = 0; i < indices.size(); ++i) {
    int k = indices[i];
    bool ok = !keys[k].empty();
    invalid += ok != bool((mask[i / 32] >> (i % 32)) & 1u);
    errors[k] += ok && std::bit_cast<bits>(T(values[i])) != expected[k];
  }
  EXPECT_EQ(invalid, 0);
  for (size_t k = 0; k < keys.size(); ++k) EXPECT_EQ(errors[k], 0) << keys[k];
}

TEST(CastJsonScale, FloatingParity)
{
  // Adjacent decimal inputs straddle binary midpoints. Rounding through double
  // first can change the last bit of a float.
  std::vector<std::string> keys{"",
                                "-0.0",
                                "1.000000059604644775390625",
                                "1.000000059604644775390626",
                                "-1.000000178813934326171874",
                                "1.00000000000000011102230246251565404236316680908203125",
                                "1.00000000000000011102230246251565404236316680908203126",
                                "9007199254740993",
                                "2.2250738585072014e-308",
                                "1.7976931348623157e308",
                                "-1.7976931348623159e308",
                                "2.4703282292062328e-324",
                                "7.006492321624086e-46",
                                "-1.1754943508222875e-38",
                                "3.4028235677973366e38",
                                "-1e-10000"};
  // 2^-p = 5^p * 10^-p is exactly halfway between zero and the least
  // subnormal. Vary the last digit, far beyond the retained significand.
  for (int p : {150, 1075}) {
    std::string digits = "1";
    for (int k = 0; k < p; ++k) {
      int carry = 0;
      for (auto it = digits.rbegin(); it != digits.rend(); ++it) {
        int x = 5 * (*it - '0') + carry;
        *it = '0' + x % 10;
        carry = x / 10;
      }
      if (carry)
        digits.insert(digits.begin(), '0' + carry);
    }
    for (char last : {'4', '5', '6'}) {
      digits.back() = last;
      keys.push_back(digits + "e-" + std::to_string(p));
    }
  }
  // Mix the boundary cases with long significands across the exponent range.
  auto const boundaries = keys.size();
  uint64_t state = 42;
  for (int power = -365; power <= 310; ++power) {
    for (int j = 0; j < 4; ++j) {
      state = state * 6364136223846793005ULL + 1;
      auto digits = std::to_string(state);
      if (j & 1)
        digits += std::to_string(~state);
      keys.push_back((j < 2 ? "" : "-") + digits + "e" + std::to_string(power));
    }
  }
  std::vector<int32_t> indices(rows_10m);
  for (unsigned i = 0; i < indices.size(); ++i) {
    auto hash = i * 2654435761u;
    indices[i] = i % 2 ? (hash >> 8) % boundaries : (hash >> 8) % keys.size();
  }
  strings key_col(keys.begin(), keys.end());
  column<int32_t> index_col(indices.begin(), indices.end());
  auto dict = cudf::make_dictionary_column(key_col, index_col);
  check_floating<float>(*dict, indices, keys);
  check_floating<double>(*dict, indices, keys);
}

TEST(CastJsonScale, DecimalParity)
{
  // Hand-derived unscaled cents exercise rounding, overflow, invalid input
  // and a value just below the upper bound of DECIMAL(38,2).
  constexpr int n = rows_10m;
  std::vector<std::string> keys{"-0.005",
                                "-1.2349",
                                "0",
                                "1.235",
                                "12e-3",
                                "999999999999999999999999999999999999.99",
                                "999999999999999999999999999999999999.995",
                                "bad"};
  __int128_t limit = 1;
  for (int i = 0; i < 38; ++i) limit *= 10;
  __int128_t expected[]{-1, -123, 0, 124, 1, limit - 1};
  std::vector<int32_t> indices(n);
  for (unsigned i = 0; i < indices.size(); ++i) indices[i] = (i * 2654435761u) >> 29;
  strings key_col(keys.begin(), keys.end());
  column<int32_t> index_col(indices.begin(), indices.end());
  auto dict = cudf::make_dictionary_column(key_col, index_col);
  auto result = cast(ColumnHandle{*dict}, dec(id::DECIMAL128, 38, 2), EvalMode::TRY);
  std::vector<__int128_t> values(n);
  auto stream = cudf::get_default_stream();
  CUDF_CUDA_TRY(cudaMemcpyAsync(values.data(), result->view().head(),
                                values.size() * sizeof(__int128_t), cudaMemcpyDeviceToHost,
                                stream.get()));
  stream.sync();
  auto mask = cudf::test::bitmask_to_host(*result);
  int invalid = 0, errors = 0;
  for (int i = 0; i < n; ++i) {
    int k = indices[i];
    bool ok = k < 6;
    invalid += ok != bool((mask[i / 32] >> (i % 32)) & 1u);
    errors += ok && values[i] != expected[k];
  }
  EXPECT_EQ(invalid, 0);
  EXPECT_EQ(errors, 0);
}

TEST(CastJson, UnusedDeepDictionaryKey)
{
  std::string deep = std::string(70, '[') + "0" + std::string(70, ']');
  strings keys{deep, R"({"a":3})"};
  column<int32_t> indices{0, 1, 1, 1, 1, 1, 1, 1, 1};
  auto dict = cudf::make_dictionary_column(keys, indices);
  auto result = get_json_object(ColumnHandle{cudf::slice(dict->view(), {1, 9}).front()}, "$.a");
  strings expected{"3", "3", "3", "3", "3", "3", "3", "3"};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(*result, expected);
}

TEST(CastJson, HighPrecisionFloatOnCallerStream)
{
  std::vector<std::string> values{"1.7976931348623157",
                                  "1.0000000000000002",
                                  "-9007199254740993e15",
                                  "9007199254740993e-19",
                                  "9007199254740995",
                                  "9999999999999999.5",
                                  "-1E-5000",
                                  "1E5000",
                                  "-0e99999"};
  strings src(values.begin(), values.end());
  cudf::get_default_stream().sync();
  auto stream = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  rmm::mr::statistics_resource_adaptor resource{cudf::get_current_device_resource_ref()};
  auto out = cast(ColumnHandle{src}, type(id::FLOAT64), EvalMode::ANSI, {}, {stream, resource});
  EXPECT_GT(resource.get_bytes_counter().peak, 0);
  auto host = cudf::test::to_host<double>(*out, stream).first;
  for (size_t i = 0; i < values.size(); ++i) {
    auto expected = std::strtod(values[i].c_str(), nullptr);
    EXPECT_EQ(std::bit_cast<uint64_t>(double(host[i])), std::bit_cast<uint64_t>(expected))
        << values[i];
  }
}
}  // namespace
}  // namespace cudf_spark_jni

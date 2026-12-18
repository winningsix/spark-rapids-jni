/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <chrono>
#include <cmath>
#include <cudf/contiguous_split.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/partitioning.hpp>
#include <cudf_spark/ops/shuffle_router.hpp>
#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <numeric>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
namespace cudf_spark::ops {
namespace {
struct Shuffle : cudf::test::BaseFixture {
  ExecContext c;
  using ints = cudf::test::fixed_width_column_wrapper<int>;
  using strings = cudf::test::strings_column_wrapper;
  ColumnHandle col(cudf::column_view v) { return ColumnHandle::from_flat({}, v); }
  std::vector<int> host(cudf::device_span<int const> v)
  {
    std::vector<int> h(v.size());
    CUDF_CUDA_TRY(cudaMemcpyAsync(h.data(), v.data(), v.size_bytes(), cudaMemcpyDeviceToHost,
                                  c.stream.get()));
    c.stream.sync();
    return h;
  }
  std::vector<int> hashes(cudf::column_view v)
  {
    auto d = ShuffleRouter::hashes({v.size(), {col(v)}}, 0, c);
    return host({d.data(), d.size()});
  }
};

TEST_F(Shuffle, WideSparkVectors)
{
  // Spark 3.5.5 Murmur3_x86_32, using BigInteger.toByteArray for precision >18.
  using decimal = cudf::test::fixed_point_column_wrapper<__int128_t>;
  constexpr __int128_t high = __int128_t(1) << 63;
  constexpr __int128_t factor = 10000000000000000000ULL;
  decimal d({0, 127, 128, -128, -129, -1, high, -high - 3, factor * factor - 1},
            numeric::scale_type{-2});
  EXPECT_EQ(hashes(d), (std::vector<int>{-783713497, 1185089389, -544401882, 775851899, -771458971,
                                         1398487324, 1479175736, -2983245, -817514053}));
  cudf::test::fixed_width_column_wrapper<int8_t> a{-7};
  cudf::test::fixed_width_column_wrapper<int16_t> b{-257};
  ints i{99}, skip({1}, {false});
  cudf::test::fixed_width_column_wrapper<int64_t> l{-5000000000LL};
  cudf::test::fixed_width_column_wrapper<float> f{-0.f};
  cudf::test::fixed_width_column_wrapper<double> g{-std::nan("7")};
  cudf::test::fixed_point_column_wrapper<int32_t> x({-123}, numeric::scale_type{-2});
  cudf::test::fixed_point_column_wrapper<int64_t> y({456}, numeric::scale_type{-2});
  decimal z({-high - 3}, numeric::scale_type{-2});
  strings s{"café"};
  LogicalType logical{LogicalKind::STRING};
  logical.prefer_string_view = true;
  BatchView batch(1, {col(a), col(b), col(i), col(skip), col(l), col(f), col(g), col(x), col(y),
                      col(z), ColumnHandle::from_flat(logical, s)});
  int keys[]{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  EXPECT_EQ(ShuffleRouter::hashes(batch, keys, c).element(0, c.stream), -849631116);
  EXPECT_THROW(ShuffleRouter::hash(batch, keys, 4097, c), cudf::logic_error);
}

TEST_F(Shuffle, CompositeBoundsAndSelection)
{
  strings a{"b", "a", "a", "b", "a"}, upper{"a", "b"};
  ints b({2, 3, 1, 0, 77}, {1, 1, 1, 1, 0}), limits{1, 0}, select{3, 1, 2, 2, 4};
  BatchView batch(5, {col(a), col(b)}, {{cudf::column_view(select).data<int>(), 5}, {}});
  int keys[]{0, 1};
  auto r = ShuffleRouter::range(batch, keys, BatchView(2, {col(upper), col(limits)}), c);
  EXPECT_EQ(r.offsets, (std::vector<int>{0, 3, 5, 5}));
  auto ids = host(r.partition(0).selection().indices);
  std::sort(ids.begin(), ids.end());
  EXPECT_EQ(ids, (std::vector<int>{2, 2, 4}));
  auto h = ShuffleRouter::hash(batch, keys, 4096, c);
  auto ref = ShuffleRouter::hashes(BatchView(5, {col(a), col(b)}), keys, c);
  ids = host(h.rows.selection().indices);
  for (int p = 0; p < 4096; ++p)
    for (int j = h.offsets[p]; j < h.offsets[p + 1]; ++j)
      EXPECT_EQ(ref.element(ids.at(j), c.stream) & 4095, p);
  std::sort(ids.begin(), ids.end());
  EXPECT_EQ(ids, (std::vector<int>{1, 2, 2, 3, 4}));
}

TEST_F(Shuffle, CompactChunks)
{
  for (size_t n : {1, 7, 8, 65537, 262151}) {
    std::vector<uint8_t> bytes(n);
    for (size_t j = 0; j < n; ++j) bytes[j] = uint8_t(j * j + 11 * j);
    cudf::packed_columns raw{std::make_unique<std::vector<uint8_t>>(),
                             std::make_unique<rmm::device_buffer>(bytes.data(), n, c.stream, c.mr)};
    auto frame = CompactPartitionFramer::encode(raw, c);
    EXPECT_EQ(frame.chunk_bytes.size(), (n + 65535) / 65536);
    auto decoded = frame.decode(c);
    std::vector<uint8_t> actual(n);
    CUDF_CUDA_TRY(cudaMemcpyAsync(actual.data(), decoded.gpu_data->data(), n,
                                  cudaMemcpyDeviceToHost, c.stream.get()));
    c.stream.sync();
    ASSERT_EQ(actual, bytes);
  }
}
TEST_F(Shuffle, SparkVectors)
{
  // Spark SQL hash() reference vectors from the native hash suite.
  ints k({0, 100, -100, INT_MIN, INT_MAX, 0}, {1, 1, 1, 1, 1, 0});
  EXPECT_EQ(hashes(k),
            (std::vector<int>{933211791, 751823303, -1080202046, 723455942, 133916647, 42}));
  strings s{"", "The quick brown fox", "jumps over the lazy dog.",
            "All work and no play makes Jack a dull boy",
            "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~\ud720\ud721"};
  auto expected = std::vector<int>{142593372, 1217302703, -715697185, -2061143941, -111635966};
  EXPECT_EQ(hashes(s), expected);
  auto d = cudf::dictionary::encode(s);
  EXPECT_EQ(hashes(d->view()), expected);
}
TEST_F(Shuffle, SelectionAndFraming)
{
  ints k({4, 0, 2, -1, 9}, {1, 0, 1, 1, 1});
  strings s({"four", "null", "two", "minus", "nine"}, {1, 1, 0, 1, 1});
  ints index{2, 1, 3, 2};
  BatchView b(5, {col(k), col(s)}, {{cudf::column_view(index).data<int>(), 4}, {}});
  int64_t limits[]{0, 2, 5};
  auto r = ShuffleRouter::range(b, 0, limits, c);
  EXPECT_EQ(r.offsets, (std::vector<int>{0, 2, 4, 4, 4}));
  EXPECT_EQ(r.partition(2).num_rows(), 0);
  EXPECT_EQ(host(r.partition(1).selection().indices), (std::vector<int>{2, 2}));
  auto compact = CompactPartitionFramer::encode(ContiguousChunkFramer::pack(r.partition(1), c), c);
  auto packed = compact.decode(c);
  auto v = cudf::unpack(packed);
  ints expected({2, 2}, {1, 1});
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expected, v.column(0));
  EXPECT_EQ(v.column(1).null_count(), 2);
  auto h = ShuffleRouter::hash(b, 0, 7, c);
  auto map = host(h.rows.selection().indices);
  auto ref = hashes(k);
  for (int p = 0; p < 7; ++p)
    for (int i = h.offsets[p]; i < h.offsets[p + 1]; ++i) EXPECT_EQ((ref[map[i]] % 7 + 7) % 7, p);
  std::sort(map.begin(), map.end());
  EXPECT_EQ(map, (std::vector<int>{1, 2, 2, 3}));
}

TEST_F(Shuffle, TileBoundaries)
{
  std::vector<int> data(10003);
  std::iota(data.begin(), data.end(), -5000);
  ints input(data.begin(), data.end());
  auto hashes_ref = hashes(input);
  for (int p : {1, 7, 128, 256, 257, 4095, 4096}) {
    auto r = ShuffleRouter::hash({static_cast<int>(data.size()), {col(input)}}, 0, p, c);
    auto ids = host(r.rows.selection().indices);
    ASSERT_EQ(r.offsets.back(), int(data.size()));
    for (int part = 0; part < p; ++part) {
      for (int i = r.offsets[part]; i < r.offsets[part + 1]; ++i)
        ASSERT_EQ((hashes_ref.at(ids[i]) % p + p) % p, part);
    }
    std::sort(ids.begin(), ids.end());
    for (int i = 0; i < int(ids.size()); ++i) ASSERT_EQ(ids[i], i);
  }
}

void benchmark(int p, std::vector<int> keys)
{
  using ints = Shuffle::ints;
  constexpr int n = 10000000;
  std::vector<int> data(n);
  std::iota(data.begin(), data.end(), 0);
  std::vector<std::unique_ptr<cudf::column>> owners;
  std::vector<ColumnHandle> handles;
  std::vector<cudf::column_view> views;
  for (int j = 0; j < 4; ++j) {
    if (keys.size() == 3 && j == 1) {
      cudf::test::fixed_width_column_wrapper<int64_t> input(data.begin(), data.end());
      owners.push_back(input.release());
    }
    else if (keys.size() == 3 && j == 2) {
      cudf::test::fixed_width_column_wrapper<double> input(data.begin(), data.end());
      owners.push_back(input.release());
    }
    else {
      ints input(data.begin(), data.end());
      owners.push_back(input.release());
    }
    views.push_back(owners.back()->view());
    handles.push_back(ColumnHandle::from_flat({}, views.back()));
    std::reverse(data.begin(), data.end());
  }
  BatchView b(n, handles);
  cudf::table_view table(views);
  rmm::mr::statistics_resource_adaptor stats{rmm::mr::cuda_async_memory_resource{}};
  ExecContext c;
  c.mr = stats;
  std::array<std::vector<double>, 2> times;
  int64_t peak[2]{};
  for (int i = 0; i < 14; ++i)
    for (int j = 0; j < 2; ++j) {
      int which = j ^ (i % 2);
      stats.push_counters();
      c.stream.sync();
      auto start = std::chrono::steady_clock::now();
      auto record = [&]() {
        c.stream.sync();
        double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                .count();
        if (i >= 3) times[which].push_back(ms);
      };
      if (which) {
        auto result = ShuffleRouter::hash(b, keys, p, c);
        record();
        ASSERT_EQ(result.offsets.back(), n);
      }
      else {
        auto result = cudf::hash_partition(table, keys, p, cudf::hash_id::HASH_MURMUR3, 42,
                                           c.stream, {stats, stats});
        record();
        ASSERT_EQ(result.first->num_rows(), n);
      }
      peak[which] = std::max(peak[which], stats.pop_counters().first.peak);
    }
  for (auto& x : times) std::sort(x.begin(), x.end());
  std::cout << "hash_partition ms " << times[0][5] << " peak " << peak[0] << " deferred split ms "
            << times[1][5] << " peak " << peak[1] << " speedup " << times[0][5] / times[1][5]
            << " savings " << 1. - double(peak[1]) / peak[0] << std::endl;
  if (keys.size() > 1) {
    EXPECT_GE(times[0][5] / times[1][5], 2.);
    EXPECT_LE(peak[1] * 2, peak[0]);
  }
}
TEST_F(Shuffle, DISABLED_Mixed10M)
{
  benchmark(4096, {0, 1, 2});
}
TEST_F(Shuffle, DISABLED_Split10M)
{
  benchmark(128, {0});
}
TEST_F(Shuffle, DISABLED_Multi10M)
{
  benchmark(4096, {0, 1});
}
} // namespace
} // namespace cudf_spark::ops

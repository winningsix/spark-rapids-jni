/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cudf_spark/ops/io_parquet.hpp>
#include <cudf/ast/expressions.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/parquet_footer.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/io/parquet_io_utils.hpp>
#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <chrono>
#include <fstream>
#include <array>
#include <bit>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <numeric>
#include <cstring>

#ifdef OPS_TEST_BROTLI
extern "C" int BrotliEncoderCompress(int, int, int, size_t, uint8_t const*, size_t*, uint8_t*);
#endif
namespace cudf_spark::ops
{
namespace
{
namespace io = cudf::io;
using codec = io::compression_type;
struct ParquetOps : cudf::test::BaseFixture {
  ExecContext c;
  using ints = cudf::test::fixed_width_column_wrapper<int>;
  using strings = cudf::test::strings_column_wrapper;
};

TEST_F(ParquetOps, RoundTrip)
{
  std::vector<codec> modes{codec::SNAPPY, codec::ZSTD};
#ifdef OPS_TEST_BROTLI
  modes.push_back(codec::BROTLI);
#endif
  for (auto mode : modes) {
    BrotliPageCodec callback;
#ifdef OPS_TEST_BROTLI
    if (mode == codec::BROTLI)
      callback = [](std::span<uint8_t const> page) {
        cudaPointerAttributes attr{};
        CUDF_CUDA_TRY(cudaPointerGetAttributes(&attr, page.data()));
        EXPECT_EQ(attr.type, cudaMemoryTypeHost);
        size_t n = page.size() * 2 + 1024;
        std::vector<uint8_t> out(n);
        CUDF_EXPECTS(BrotliEncoderCompress(4, 22, 0, page.size(), page.data(), &n, out.data()),
                     "Brotli encoding failed");
        out.resize(n);
        return out;
      };
#endif
    GpuParquetChunkedSink sink(mode, c, callback);
    ints k({3, -7, 42, 5}, {1, 1, 0, 1});
    strings v({"alpha", "", "beta", "omega"}, {1, 1, 1, 0});
    std::array<uint32_t, 4> raw{0x80000000, 0x7fc01234, 0x7f800000, 0x3f800000};
    auto values = std::bit_cast<std::array<float, 4>>(raw);
    cudf::test::fixed_width_column_wrapper<float> fp(values.begin(), values.end());
    sink.write(cudf::table_view{{k, v, fp}});
    auto bytes = sink.close();
    auto src = io::datasource::create(std::as_bytes(std::span{bytes}));
    auto footer = io::parquet::fetch_footer_to_host(*src);
    auto meta = io::parquet::experimental::read_parquet_footer_bytes(*footer);
    auto const& cols = meta.row_groups.at(0).columns;
    auto const& stats = cols.at(0).meta_data.statistics;
    EXPECT_EQ(stats.null_count, 1);
    int lo, hi;
    ASSERT_EQ(stats.min_value.value().size(), 4u);
    ASSERT_EQ(stats.max_value.value().size(), 4u);
    std::memcpy(&lo, stats.min_value->data(), 4);
    std::memcpy(&hi, stats.max_value->data(), 4);
    EXPECT_EQ(lo, -7);
    EXPECT_EQ(hi, 5);
    auto const& vals = cols.at(1).meta_data.statistics;
    EXPECT_EQ(vals.null_count, 1);
    EXPECT_TRUE(vals.min_value.value().empty());
    EXPECT_EQ(std::string(vals.max_value->begin(), vals.max_value->end()), "beta");
    auto opts = io::parquet_reader_options::builder(io::source_info{src.get()}).build();
    auto result = io::read_parquet(opts);
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(k, result.tbl->view().column(0));
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(v, result.tbl->view().column(1));
    std::array<uint32_t, 4> decoded;
    CUDF_CUDA_TRY(cudaMemcpyAsync(decoded.data(), result.tbl->view().column(2).data<float>(),
                                  sizeof(raw), cudaMemcpyDeviceToHost, c.stream.get()));
    c.stream.sync();
    EXPECT_EQ(decoded, raw);
  }
}

#ifdef OPS_BLOOM_FIXTURE
TEST_F(ParquetOps, BloomPruning)
{
  // Both probes are in the data range. Only the Bloom filter can exclude
  // the row group before decoding the string column.
  for (auto name : {"data_index_bloom_encoding_stats.parquet",
                    "data_index_bloom_encoding_with_length.parquet"}) {
    std::ifstream file(std::string{OPS_BLOOM_FIXTURE} + name, std::ios::binary);
    ASSERT_TRUE(file);
    std::vector<char> bytes((std::istreambuf_iterator<char>(file)),
                            std::istreambuf_iterator<char>());
    for (bool present : {false, true}) {
      auto source = io::datasource::create(std::as_bytes(std::span{bytes}));
      cudf::string_scalar text(present ? "Hello" : "not-in-this-file");
      cudf::ast::literal lit(text);
      cudf::ast::column_reference ref(0);
      cudf::ast::operation filter(cudf::ast::ast_operator::EQUAL, ref, lit);
      auto result = HybridParquetScan::read(*source, filter, c);
      EXPECT_EQ(result.row_groups.size(), size_t(present));
      EXPECT_EQ(result.matches, int(present));
    }
  }
}
#endif

TEST_F(ParquetOps, Selective)
{
  GpuParquetChunkedSink sink(codec::SNAPPY, c);
  ints a{1, 2, 3}, b{5, 6, 7};
  strings v{"five", "six", "seven"};
  sink.write(cudf::table_view{{a, v}});
  sink.write(cudf::table_view{{b, v}});
  auto bytes = sink.close();
  auto source = io::datasource::create(std::as_bytes(std::span{bytes}));
  cudf::numeric_scalar<int> six(6);
  cudf::ast::literal lit(six);
  cudf::ast::column_reference ref(0);
  cudf::ast::operation filter(cudf::ast::ast_operator::EQUAL, ref, lit);
  auto result = HybridParquetScan::read(*source, filter, c);
  EXPECT_EQ(result.row_groups, (std::vector<int>{1}));
  ASSERT_EQ(result.matches, 1);
  EXPECT_EQ(result.selection.owner->element(0, c.stream), 1);
  ASSERT_TRUE(result.payload);
  strings expected{"six"};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(expected, result.payload->view().column(0));
}

TEST_F(ParquetOps, DISABLED_Write10M)
{
  // Compare in-memory sinks with a prebuilt four-column INT32 table, Snappy, statistics
  // and 1M rows per group. CPU baseline uses pyarrow.parquet.write_table to BufferOutputStream.
  rmm::mr::cuda_async_memory_resource pool;
  ExecContext c;
  c.mr = pool;
  std::vector<int> data(10000000);
  std::iota(data.begin(), data.end(), 0);
  ints a(data.begin(), data.end()), b(data.begin(), data.end()), d(data.begin(), data.end()),
      e(data.begin(), data.end());
  cudf::table_view table{{a, b, d, e}};
  std::vector<double> times;
  size_t bytes = 0;
  c.stream.sync();
  for (int i = 0; i < 8; ++i) {
    auto start = std::chrono::steady_clock::now();
    GpuParquetChunkedSink sink(codec::SNAPPY, c);
    sink.write(table);
    auto result = sink.close();
    c.stream.sync();
    if (i)
      times.push_back(
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
              .count());
    bytes = result.size();
  }
  std::sort(times.begin(), times.end());
  std::cout << "Snappy median ms " << times[3] << " MB/s " << 160000 / times[3] << " output bytes "
            << bytes << std::endl;
}
}  // namespace
}  // namespace cudf_spark::ops

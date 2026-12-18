// SPDX-License-Identifier: Apache-2.0
#ifdef PARQUET_IO_BENCHMARK
#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <parquet/arrow/writer.h>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>
#include <iostream>
#endif
#include <cudf/io/experimental/parquet_footer.hpp>
#include <fstream>
#include <cstring>
#include <cudf_spark/ops/parquet_io.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/version_config.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <gtest/gtest.h>
#ifdef HAVE_KVIKIO
#include <kvikio/bounce_buffer.hpp>
#endif
#ifdef HAVE_BROTLI_ENCODER
#include <brotli/encode.h>
#endif

#include <atomic>
#include <filesystem>
#include <thread>

namespace cudf_spark
{
namespace
{
using Codec = cudf::io::compression_type;
using Kind = LogicalKind;
using Bytes = std::vector<uint8_t>;
using cudf::size_type;

struct ParquetIO : testing::Test {
#ifdef HAVE_KVIKIO
  static void TearDownTestSuite()
  {
    // Release the file reader's cached pinned buffers before CUDA context teardown.
    kvikio::CudaPinnedBounceBufferPool::instance().clear();
    kvikio::CudaPageAlignedPinnedBounceBufferPool::instance().clear();
  }
#endif
  ExecContext ctx;
  std::string path =
      (std::filesystem::temp_directory_path() /
       ("io-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
        ".parquet"))
          .string();
  void TearDown() override { std::filesystem::remove(path); }

  template <typename T>
  std::unique_ptr<cudf::column> numbers(std::vector<T> const& input, Kind kind = Kind::INT32)
  {
    auto col = cudf::make_numeric_column(LogicalType{kind}.to_physical_cudf_type(), input.size(),
                                         cudf::mask_state::UNALLOCATED, ctx.stream, ctx.mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(col->mutable_view().template data<T>(), input.data(),
                                  input.size() * sizeof(T), cudaMemcpyHostToDevice,
                                  ctx.stream.get()));
    ctx.stream.sync();
    return col;
  }

  ColumnHandle strings(std::vector<int32_t> const& offsets, std::string const& text,
                       int null_row = -1)
  {
    auto n = static_cast<size_type>(offsets.size() - 1);
    auto mask = cudf::create_null_mask(
        n, null_row < 0 ? cudf::mask_state::UNALLOCATED : cudf::mask_state::ALL_VALID, ctx.stream,
        ctx.mr);
    if (null_row >= 0) cudf::set_null_mask(mask.data(), null_row, null_row + 1, false, ctx.stream);
#if CUDF_VERSION_LT(27, 2, 0)
    rmm::device_buffer data(text.data(), text.size(), ctx.stream, ctx.mr);
#else
    cuda::device_buffer<char> data(ctx.stream, ctx.mr, text.size(), cuda::no_init);
    CUDF_CUDA_TRY(cudaMemcpyAsync(data.data(), text.data(), text.size(), cudaMemcpyHostToDevice,
                                  ctx.stream.get()));
#endif
    auto col = cudf::make_strings_column(n, numbers(offsets), std::move(data), null_row >= 0,
                                         std::move(mask));
    return ColumnHandle::from_owned_column({Kind::STRING}, std::move(col));
  }

  std::vector<ParquetField> schema{{"k", {Kind::INT32}, 1}, {"s", {Kind::STRING, true, true}, 2}};
  BatchView sample(std::vector<int> const& keys)
  {
    return BatchView(4, {ColumnHandle::from_owned_column({Kind::INT32}, numbers(keys)),
                         strings({0, 1, 1, 3, 4}, "abbc", 1)});
  }

  ParquetScanResult scan(int key, bool dictionary = false)
  {
    auto field = schema.at(1);
    field.dictionary = dictionary;
    cudf::numeric_scalar<int> value(key, true, ctx.stream, ctx.mr);
    cudf::ast::literal lit(value);
    cudf::ast::column_name_reference name("k");
    cudf::ast::operation filter(cudf::ast::ast_operator::EQUAL, name, lit);
    return HybridParquetScan{}.read(path, filter, {&field, 1}, ctx);
  }

  void roundtrip(Codec codec, BrotliPageEncoder encoder = {})
  {
    GpuParquetChunkedSink sink(path, schema, codec, ctx, std::move(encoder));
    sink.write(sample({-5, -1, -3, -2}));
    sink.write(sample({1, 4, 4, 7}));
    auto stats = sink.close();
    EXPECT_THROW((void)sink.close(), cudf::logic_error);
    ASSERT_EQ(stats.size(), 2);
    EXPECT_EQ(stats[0].lower, Bytes({251, 255, 255, 255}));
    EXPECT_EQ(stats[0].upper, Bytes({7, 0, 0, 0}));
    EXPECT_EQ(stats[1].field_id, 2);
    EXPECT_EQ(stats[1].values, 8);
    EXPECT_EQ(stats[1].nulls, 2);
    EXPECT_EQ(stats[1].lower, Bytes({'a'}));
    EXPECT_EQ(stats[1].upper, Bytes({'c'}));
    EXPECT_GT(stats[1].compressed_bytes, 0);
    auto result = scan(4);
    EXPECT_EQ(result.input_groups, 2);
    EXPECT_EQ(result.after_stats, 1);
    EXPECT_EQ(result.candidate_rows, 4);
    ASSERT_EQ(result.payload.num_rows(), 2);
    EXPECT_EQ(result.selection.owner->element(0, ctx.stream), 1);
    EXPECT_EQ(result.selection.owner->element(1, ctx.stream), 2);
    EXPECT_EQ(result.payload.columns()[0].flat_view().null_count(), 1);
    auto sv = result.string_views.at(0)->element(1, ctx.stream);
    ASSERT_EQ(sv.size_bytes(), 2);
    char chars[2];
    CUDF_CUDA_TRY(cudaMemcpy(chars, sv.data(), 2, cudaMemcpyDeviceToHost));
    EXPECT_EQ(std::string(chars, 2), "bb");
    auto dict = scan(4, true);
    auto const& h = dict.payload.columns()[0];
    ASSERT_EQ(h.encoding(), ColumnEncoding::DICTIONARY);
    EXPECT_EQ(h.dict_indices().null_count(), 1);
    EXPECT_EQ(h.dict_values().size(), 1);
    EXPECT_EQ(scan(9).payload.num_rows(), 0);
    EXPECT_EQ(scan(9, true).payload.columns()[0].encoding(), ColumnEncoding::DICTIONARY);
    EXPECT_EQ(scan(3).payload.num_rows(), 0);
  }
};

TEST_F(ParquetIO, Snappy)
{
  roundtrip(Codec::SNAPPY);
}
TEST_F(ParquetIO, Zstd)
{
  roundtrip(Codec::ZSTD);
}

#ifdef HAVE_BROTLI_ENCODER
TEST_F(ParquetIO, Brotli)
{
  std::atomic<int> pages{};
  auto caller = std::this_thread::get_id();
  roundtrip(Codec::BROTLI, [&](std::span<uint8_t const> page) {
    EXPECT_NE(caller, std::this_thread::get_id());
    cudaPointerAttributes attr{};
    CUDF_CUDA_TRY(cudaPointerGetAttributes(&attr, page.data()));
    EXPECT_EQ(attr.type, cudaMemoryTypeHost);
    ++pages;
    size_t n = BrotliEncoderMaxCompressedSize(page.size());
    Bytes bytes(n);
    if (!BrotliEncoderCompress(3, BROTLI_DEFAULT_WINDOW, BROTLI_MODE_GENERIC, page.size(),
                               page.data(), &n, bytes.data()))
      throw std::runtime_error("Compression failed");
    bytes.resize(n);
    return bytes;
  });
  EXPECT_GE(pages.load(), 4);
}
#endif

TEST_F(ParquetIO, Stats)
{
  GpuParquetChunkedSink sink(path, {{"d", {Kind::FLOAT64}, 1}, {"s", {Kind::STRING}, 2}},
                             Codec::SNAPPY, ctx);
  std::string text(5000, 'z');
  auto d = ColumnHandle::from_owned_column({Kind::FLOAT64},
                                           numbers<double>({NAN, -1.25, 0.5}, Kind::FLOAT64));
  sink.write(BatchView(3, {d, strings({0, 0, 0, 5000}, text)}));
  auto stats = sink.close();
  EXPECT_EQ(stats[0].nans, 1);
  ASSERT_TRUE(stats[0].lower && stats[0].upper);
  double lo, hi;
  std::memcpy(&lo, stats[0].lower->data(), sizeof(lo));
  std::memcpy(&hi, stats[0].upper->data(), sizeof(hi));
  EXPECT_EQ(lo, -1.25);
  EXPECT_EQ(hi, 0.5);
  EXPECT_EQ(stats[1].lower, Bytes{});
  EXPECT_EQ(stats[1].upper, Bytes(5000, 'z'));
}

TEST_F(ParquetIO, DictionarySinkAndSelection)
{
  {
    GpuParquetChunkedSink sink(path, schema, Codec::SNAPPY, ctx);
    sink.write(sample({1, 4, 4, 4}));
    (void)sink.close();
  }
  auto result = scan(4, true);
  auto sel = std::make_shared<rmm::device_uvector<size_type>>(2, ctx.stream, ctx.mr);
  sel->set_element(0, 2, ctx.stream);
  sel->set_element(1, 0, ctx.stream);
  GpuParquetChunkedSink sink(path, {schema[1]}, Codec::ZSTD, ctx);
  sink.write(result.payload.with_selection({{sel->data(), 2}, sel}));
  auto stats = sink.close();
  EXPECT_EQ(stats[0].values, 2);
  EXPECT_EQ(stats[0].nulls, 1);
  EXPECT_EQ(stats[0].lower, Bytes{'c'});
  EXPECT_EQ(stats[0].upper, Bytes{'c'});
}

TEST_F(ParquetIO, Bloom)
{
  namespace footer_io = cudf::io::parquet::experimental;
  GpuParquetChunkedSink sink(path, schema, Codec::SNAPPY, ctx);
  sink.write(sample({1, 3, 1, 3}));
  (void)sink.close();
  // Split-block filter for int32 keys 1 and 3 generated by Arrow, NDV 4, FPP 0.01.
  Bytes bloom{0x15, 0x40, 28, 28, 0,  0,  28, 28, 0,  0,   28, 28, 0,  0, 0, 36,
              0,    0,    0,  0,  0,  0,  12, 0,  64, 128, 0,  4,  2,  0, 0, 128,
              0,    0,    4,  0,  32, 64, 0,  0,  0,  64,  2,  0,  24, 0, 0};
  std::ifstream in(path, std::ios::binary);
  Bytes bytes((std::istreambuf_iterator<char>(in)), {});
  uint32_t length;
  std::memcpy(&length, bytes.data() + bytes.size() - 8, 4);
  bytes.resize(bytes.size() - 8);
  auto footer = footer_io::read_parquet_footer_bytes(std::span<uint8_t const>(bytes).last(length));
  bytes.resize(bytes.size() - length);
  auto& key = footer.row_groups.at(0).columns.at(0).meta_data;
  key.bloom_filter_offset = bytes.size();
  key.bloom_filter_length = bloom.size();
  auto encoded = footer_io::write_parquet_footer_bytes(footer);
  length = encoded.size();
  std::ofstream out(path, std::ios::binary);
  for (auto part : {&bytes, &bloom, &encoded})
    out.write(reinterpret_cast<char const*>(part->data()), part->size());
  out.write(reinterpret_cast<char const*>(&length), 4);
  out.write("PAR1", 4);
  out.close();
  auto miss = scan(2);
  EXPECT_EQ(miss.after_stats, 1);
  EXPECT_TRUE(miss.row_groups.empty());
  EXPECT_EQ(scan(1).payload.num_rows(), 2);
  EXPECT_EQ(scan(3).payload.num_rows(), 2);
}

TEST_F(ParquetIO, CallbackFailure)
{
  GpuParquetChunkedSink sink(path, schema, Codec::BROTLI, ctx,
                             [](auto) -> Bytes { throw std::runtime_error("Test failure"); });
  sink.write(sample({1, 2, 3, 4}));
  EXPECT_THROW((void)sink.close(), std::runtime_error);
}

TEST_F(ParquetIO, NoOrderedValues)
{
  GpuParquetChunkedSink sink(path, {{"d", {Kind::FLOAT64}, 1}, {"s", {Kind::STRING}, 2}},
                             Codec::ZSTD, ctx);
  auto d = ColumnHandle::from_owned_column({Kind::FLOAT64}, numbers<double>({NAN}, Kind::FLOAT64));
  sink.write(BatchView(1, {d, strings({0, 0}, "", 0)}));
  auto stats = sink.close();
  EXPECT_EQ(stats[0].nans, 1);
  EXPECT_EQ(stats[1].nulls, 1);
  for (auto const& col : stats) {
    EXPECT_FALSE(col.lower);
    EXPECT_FALSE(col.upper);
  }
}
#ifdef PARQUET_IO_BENCHMARK
// Run explicitly with --gtest_also_run_disabled_tests --gtest_filter=*TenMillion.
// Inputs are resident on the corresponding processor before timing. Include
// file open, encoding, statistics, compression and close on both paths.
struct TrackMemory {
  // Both readers use the same pool. Count live allocations above the pool.
  rmm::mr::statistics_resource_adaptor resource{
      rmm::mr::pool_memory_resource{rmm::mr::cuda_memory_resource{}, 0}};
  decltype(rmm::mr::set_current_device_resource(resource)) previous{
      rmm::mr::set_current_device_resource(resource)};
  ~TrackMemory() { rmm::mr::set_current_device_resource(std::move(previous)); }
};

TEST_F(ParquetIO, DISABLED_TenMillion)
{
  constexpr size_type n = 10'000'000, width = 32, group = 1'000'000;
  std::vector<int32_t> keys(n), offsets(n + 1);
  std::string text(size_t(n) * width, ' ');
  uint32_t seed = 1234567;
  for (int i = 0; i < n; ++i) {
    keys[i] = (i % group) / 100;
    offsets[i + 1] = (i + 1) * width;
    for (int j = 0; j < width; ++j) {
      seed ^= seed << 13;
      seed ^= seed >> 17;
      seed ^= seed << 5;
      text[i * width + j] = 'a' + seed % 26;
    }
  }
  auto input = BatchView(
      n, {ColumnHandle::from_owned_column({Kind::INT32}, numbers(keys)), strings(offsets, text)});
  auto host = arrow::Table::Make(
      arrow::schema({arrow::field("k", arrow::int32()), arrow::field("s", arrow::utf8())}),
      {std::make_shared<arrow::Int32Array>(n, arrow::Buffer::Wrap(keys)),
       std::make_shared<arrow::StringArray>(n, arrow::Buffer::Wrap(offsets),
                                            arrow::Buffer::Wrap(text.data(), text.size()))});
  auto median = [&](auto run) {
    std::vector<double> samples;
    for (int trial = 0; trial < 4; ++trial) {
      ctx.stream.sync();
      auto start = std::chrono::steady_clock::now();
      run();
      ctx.stream.sync();
      auto elapsed = std::chrono::steady_clock::now() - start;
      if (trial) samples.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
    }
    std::sort(samples.begin(), samples.end());
    return samples.at(1);
  };
  for (auto codec : {Codec::SNAPPY, Codec::ZSTD}) {
    bool snappy = codec == Codec::SNAPPY;
    auto props =
        parquet::WriterProperties::Builder()
            .compression(snappy ? parquet::Compression::SNAPPY : parquet::Compression::ZSTD)
            ->enable_write_page_index()
            ->build();
    auto cpu_ms = median([&] {
      auto file = arrow::io::FileOutputStream::Open(path).ValueOrDie();
      auto status =
          parquet::arrow::WriteTable(*host, arrow::default_memory_pool(), file, group, props);
      ASSERT_TRUE(status.ok()) << status.ToString();
      ASSERT_TRUE(file->Close().ok());
    });
    auto gpu_ms = median([&] {
      GpuParquetChunkedSink sink(path, schema, codec, ctx);
      sink.write(input);
      auto stats = sink.close();
      ASSERT_EQ(stats[1].values, n);
      ASSERT_EQ(stats[1].nulls, 0);
    });
    std::cout << (snappy ? "Snappy" : "ZSTD") << " Arrow_ms=" << cpu_ms << " GPU_ms=" << gpu_ms
              << " write_speedup=" << cpu_ms / gpu_ms << std::endl;
    EXPECT_GE(cpu_ms / gpu_ms, 4.);
    {
      auto file = arrow::io::ReadableFile::Open(path).ValueOrDie();
      auto reader = parquet::arrow::OpenFile(file, arrow::default_memory_pool()).ValueOrDie();
      auto actual = reader->ReadTable().ValueOrDie();
      ASSERT_TRUE(actual->Equals(*host));
    }

    TrackMemory track;
    ExecContext measured;
    cudf::numeric_scalar<int> value(1234, true, measured.stream, measured.mr);
    cudf::ast::literal lit(value);
    cudf::ast::column_name_reference name("k");
    cudf::ast::operation filter(cudf::ast::ast_operator::EQUAL, name, lit);
    auto options = cudf::io::parquet_reader_options::builder(cudf::io::source_info(path))
                       .column_names({"s"})
                       .filter(filter)
                       .build();
    auto hybrid = [&] { return HybridParquetScan{}.read(path, filter, {&schema[1], 1}, measured); };
    auto baseline = [&] { return cudf::io::read_parquet(options, measured.stream, measured.mr); };
    track.resource.push_counters();
    auto eager = median([&] {
      auto result = baseline();
      ASSERT_EQ(result.tbl->num_rows(), 1000);
    });
    auto peak = track.resource.pop_counters().first.peak;
    track.resource.push_counters();
    auto scan_time = median([&] {
      auto result = hybrid();
      ASSERT_EQ(result.payload.num_rows(), 1000);
    });
    auto active = track.resource.pop_counters().first.peak;
    auto reduction = 1. - double(active) / peak;
    std::cout << "cuDF_ms=" << eager << " hybrid_ms=" << scan_time
              << " speedup=" << eager / scan_time << " cuDF_peak=" << peak
              << " hybrid_peak=" << active << " reduction=" << reduction << std::endl;
    EXPECT_GE(eager / scan_time, 2.);
    EXPECT_GE(reduction, 0.4);
    auto reference = baseline();
    auto result = hybrid();
    ASSERT_EQ(result.candidate_rows, n);
    ASSERT_EQ(result.payload.num_rows(), 1000);
    auto selected = result.payload.columns()[0].flat_view();
    for (auto col : {selected, reference.tbl->view().column(0)}) {
      cudf::strings_column_view strings(col);
      ASSERT_EQ(strings.chars_size(ctx.stream), 1000 * width);
      std::string actual(1000 * width, ' ');
      CUDF_CUDA_TRY(cudaMemcpy(actual.data(), strings.chars_begin(ctx.stream), actual.size(),
                               cudaMemcpyDeviceToHost));
      for (int i = 0; i < 1000; ++i) {
        int row = (i / 100) * group + 123400 + i % 100;
        ASSERT_EQ(text.compare(row * width, width, actual, i * width, width), 0);
      }
    }
    std::vector<int32_t> ids(1000);
    CUDF_CUDA_TRY(cudaMemcpy(ids.data(), result.selection.indices.data(),
                             ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 1000; ++i) ASSERT_EQ(ids[i], (i / 100) * group + 123400 + i % 100);

    // Independently verify all offsets, characters and selection positions
    // with a dense predicate, outside the selective query timings.
    cudf::numeric_scalar<int> zero(0, true, measured.stream, measured.mr);
    cudf::ast::literal minimum(zero);
    cudf::ast::operation dense(cudf::ast::ast_operator::GREATER_EQUAL, name, minimum);
    auto all = HybridParquetScan{}.read(path, dense, {&schema[1], 1}, measured);
    ASSERT_EQ(all.payload.num_rows(), n);
    cudf::strings_column_view payload(all.payload.columns()[0].flat_view());
    ASSERT_EQ(payload.null_count(), 0);
    ASSERT_EQ(payload.chars_size(measured.stream), text.size());
    std::string chars(text.size(), ' ');
    std::vector<int32_t> actual_offsets(offsets.size());
    ids.resize(n);
    measured.stream.sync();
    CUDF_CUDA_TRY(cudaMemcpy(chars.data(), payload.chars_begin(measured.stream), chars.size(),
                             cudaMemcpyDeviceToHost));
    CUDF_CUDA_TRY(cudaMemcpy(actual_offsets.data(), payload.offsets().data<int32_t>(),
                             offsets.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDF_CUDA_TRY(cudaMemcpy(ids.data(), all.selection.indices.data(), n * sizeof(int32_t),
                             cudaMemcpyDeviceToHost));
    ASSERT_TRUE(chars == text);
    ASSERT_TRUE(actual_offsets == offsets);
    for (int i = 0; i < n; ++i) ASSERT_EQ(ids[i], i);
  }
}
#endif
#if defined(PARQUET_IO_BENCHMARK) && defined(HAVE_BROTLI_ENCODER)
TEST_F(ParquetIO, BrotliMultiplePages)
{
  constexpr int n = 100'000;
  std::vector<int> keys(n), offsets(n + 1);
  std::string chars;
  for (int i = 0; i < n; ++i) {
    keys[i] = i;
    chars += std::to_string(i % 100);
    offsets[i + 1] = chars.size();
  }
  auto batch = BatchView(
      n, {ColumnHandle::from_owned_column({Kind::INT32}, numbers(keys)), strings(offsets, chars)});
  GpuParquetChunkedSink sink(path, schema, Codec::BROTLI, ctx, [](std::span<uint8_t const> page) {
    size_t n = BrotliEncoderMaxCompressedSize(page.size());
    Bytes bytes(n);
    if (!BrotliEncoderCompress(3, BROTLI_DEFAULT_WINDOW, BROTLI_MODE_GENERIC, page.size(),
                               page.data(), &n, bytes.data()))
      throw std::runtime_error("Compression failed");
    bytes.resize(n);
    return bytes;
  });
  sink.write(batch);
  sink.write(batch);
  auto stats = sink.close();
  EXPECT_EQ(stats[1].values, n * 2);
  auto file = arrow::io::ReadableFile::Open(path).ValueOrDie();
  auto reader = parquet::arrow::OpenFile(file, arrow::default_memory_pool()).ValueOrDie();
  auto actual = reader->ReadTable().ValueOrDie()->CombineChunks().ValueOrDie();
  ASSERT_EQ(actual->num_rows(), 2 * n);
  auto ints = std::static_pointer_cast<arrow::Int32Array>(actual->column(0)->chunk(0));
  auto strings = std::static_pointer_cast<arrow::StringArray>(actual->column(1)->chunk(0));
  for (int i = 0; i < 2 * n; ++i) {
    ASSERT_EQ(ints->Value(i), i % n);
    ASSERT_EQ(strings->GetView(i), std::to_string(i % 100));
  }
}
#endif
}  // namespace
}  // namespace cudf_spark

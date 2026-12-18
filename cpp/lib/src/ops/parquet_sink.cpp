/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cudf/version_config.hpp>
#include <cudf_spark/ops/io_parquet.hpp>
#include <cudf/io/experimental/parquet_footer.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <compact_protocol_reader.hpp>
#include <compact_protocol_writer.hpp>
#include <cstring>
#include <cudf/utilities/traits.hpp>

namespace cudf_spark::ops
{
namespace
{
namespace io = cudf::io;
namespace pq = io::parquet;
using compression = io::compression_type;

// The native chunk writer does not expose a page encoder hook. Reframe its
// uncompressed V1 pages, retaining the statistics and schema from its footer.
std::vector<char> transcode(std::vector<char> const& input, BrotliPageCodec const& codec)
{
  uint32_t length;
  std::memcpy(&length, input.data() + input.size() - 8, 4);
  auto data = reinterpret_cast<uint8_t const*>(input.data());
  auto footer =
      pq::experimental::read_parquet_footer_bytes({data + input.size() - 8 - length, length});
  std::vector<uint8_t> out(data, data + 4);
  pq::detail::CompactProtocolWriter encoder(&out);
  std::unique_ptr<uint8_t, decltype(&cudaFreeHost)> pinned(nullptr, cudaFreeHost);
  size_t capacity = 0;
  for (auto& group : footer.row_groups) {
    group.file_offset = out.size();
    group.total_byte_size = 0;
    for (auto& col : group.columns) {
      auto& m = col.meta_data;
      auto pos = m.dictionary_page_offset ? m.dictionary_page_offset : m.data_page_offset;
      auto end = pos + m.total_compressed_size;
      int64_t start = out.size();
      col.file_offset = 0;
      m.codec = pq::Compression::BROTLI;
      m.total_uncompressed_size = 0;
      m.dictionary_page_offset = m.data_page_offset = 0;
      while (pos < end) {
        pq::detail::CompactProtocolReader decoder(data + pos, end - pos);
        pq::PageHeader page;
        decoder.read(&page);
        pos += decoder.bytecount();
        auto n = page.uncompressed_page_size;
        CUDF_EXPECTS(!decoder.overread() && n >= 0 && pos + n <= end, "Invalid page length");
        if (page.type == pq::PageType::DICTIONARY_PAGE)
          m.dictionary_page_offset = out.size();
        else {
          CUDF_EXPECTS(page.type == pq::PageType::DATA_PAGE, "Expected V1 data page");
          if (!m.data_page_offset) m.data_page_offset = out.size();
        }
        if (!pinned || capacity < size_t(n)) {
          capacity = std::max(1, n);
          uint8_t* p = nullptr;
          CUDF_CUDA_TRY(cudaMallocHost(&p, capacity));
          pinned.reset(p);
        }
        std::memcpy(pinned.get(), data + pos, n);
        auto bytes = codec({pinned.get(), size_t(n)});
        CUDF_EXPECTS(!bytes.empty() && bytes.size() <= INT_MAX, "Invalid Brotli page size");
        page.compressed_page_size = bytes.size();
        auto before = out.size();
        encoder.write(page);
        m.total_uncompressed_size += out.size() - before + n;
        out.insert(out.end(), bytes.begin(), bytes.end());
        pos += n;
      }
      m.total_compressed_size = out.size() - start;
      group.total_byte_size += m.total_uncompressed_size;
    }
    group.total_compressed_size = out.size() - *group.file_offset;
  }
  auto tail = pq::experimental::write_parquet_footer_bytes(footer);
  CUDF_EXPECTS(tail.size() <= UINT32_MAX, "Footer too large");
  out.insert(out.end(), tail.begin(), tail.end());
  for (int i = 0; i < 4; ++i) out.push_back(tail.size() >> (8 * i));
  out.insert(out.end(), {'P', 'A', 'R', '1'});
  return {out.begin(), out.end()};
}
}  // namespace
GpuParquetChunkedSink::GpuParquetChunkedSink(compression mode, ExecContext& c,
                                             BrotliPageCodec callback)
    : codec(std::move(callback))
{
  CUDF_EXPECTS(
      mode == compression::SNAPPY || mode == compression::ZSTD || mode == compression::BROTLI,
      "Unsupported page codec");
  CUDF_EXPECTS((mode == compression::BROTLI) == bool(codec),
               "Brotli requires a page callback exclusively");
  auto options = io::chunked_parquet_writer_options::builder(io::sink_info{&bytes})
                     .compression(codec ? compression::NONE : mode)
                     .stats_level(io::STATISTICS_ROWGROUP)
                     .row_group_size_rows(1000000)
                     .statistics_truncate_length(0)
                     .build();
#if CUDF_VERSION_LT(27, 2, 0)
  writer = std::make_unique<io::chunked_parquet_writer>(options, c.stream);
#else
  writer = std::make_unique<io::chunked_parquet_writer>(options, c.stream,
                                                        cudf::memory_resources{c.mr, c.mr});
#endif
}
void GpuParquetChunkedSink::write(cudf::table_view input)
{
  CUDF_EXPECTS(writer, "Sink closed");
  // Avoid repeatedly moving already written chunks as the host sink grows.
  if (bytes.capacity() < 1024) {
    size_t size = 0;
    for (auto col : input) {
      if (cudf::is_fixed_width(col.type())) size += cudf::size_of(col.type()) * col.size();
    }
    bytes.reserve(size + size / 100 + 1024);
  }
  writer->write(input);
}
std::vector<char> GpuParquetChunkedSink::close()
{
  CUDF_EXPECTS(writer, "Sink closed");
  writer->close();
  writer.reset();
  if (codec) return transcode(bytes, codec);
  return std::move(bytes);
}
}  // namespace cudf_spark::ops

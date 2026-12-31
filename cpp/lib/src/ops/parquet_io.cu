// SPDX-License-Identifier: Apache-2.0
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/experimental/parquet_footer.hpp>
#include <cudf/io/parquet_io_utils.hpp>
#include <cudf/replace.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf_spark/ops/parquet_io.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <limits>
#include <set>

namespace cudf_spark
{
namespace
{
namespace pq = cudf::io::parquet;
namespace exp_io = pq::experimental;
using cudf::size_type;
using cudf::type_id;
using Codec = cudf::io::compression_type;
using Bytes = std::vector<uint8_t>;

template <typename Offset>
__global__ void build_views(cudf::string_view* out, char const* chars, Offset const* offsets,
                            size_type n)
{
  int64_t const i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<int64_t>(n))
    out[i] = cudf::string_view(chars ? chars + offsets[i] : nullptr,
                               static_cast<size_type>(offsets[i + 1] - offsets[i]));
}

void set_payload(ParquetScanResult& result, std::span<ParquetField const> fields,
                 std::vector<std::unique_ptr<cudf::column>> columns, ExecContext& ctx)
{
  std::vector<ColumnHandle> handles;
  size_type n = result.selection.indices.size();
  result.string_views.resize(fields.size());
  for (size_t i = 0; i < fields.size(); ++i) {
    auto const& field = fields[i];
    auto type = field.type.to_physical_cudf_type();
    auto col = n ? std::move(columns.at(i)) : cudf::make_empty_column(type);
    CUDF_EXPECTS(col->type() == type && col->size() == n, "Payload schema mismatch");
    if (field.dictionary && !n) {
      auto keys = std::make_shared<ColumnHandle>(
          ColumnHandle::from_owned_column(field.type, std::move(col)));
      handles.push_back(ColumnHandle::from_dictionary(
          field.type, cudf::column_view(cudf::data_type{type_id::INT32}, 0, nullptr, nullptr, 0),
          keys));
    } else if (field.dictionary) {
      std::shared_ptr<cudf::column> owner = cudf::dictionary::encode(
          col->view(), cudf::data_type{type_id::INT32}, ctx.stream, ctx.mr);
      cudf::dictionary_column_view dict(owner->view());
      auto keys = std::make_shared<ColumnHandle>(
          ColumnHandle::from_flat(field.type, dict.keys(), {}, owner));
      handles.push_back(
          ColumnHandle::from_dictionary(field.type, dict.get_indices_annotated(), keys, {}, owner));
    } else {
      if (field.type.prefer_string_view && n) {
        cudf::strings_column_view strings(col->view());
        auto& views = result.string_views[i];
        views = std::make_shared<rmm::device_uvector<cudf::string_view>>(n, ctx.stream, ctx.mr);
        auto launch = [&]<typename Offset>() {
          build_views<<<(n - 1) / 256 + 1, 256, 0, ctx.stream.get()>>>(
              views->data(), strings.chars_begin(ctx.stream), strings.offsets().data<Offset>(), n);
        };
        if (strings.offsets().type().id() == type_id::INT64)
          launch.operator()<int64_t>();
        else
          launch.operator()<int32_t>();
        CUDF_CUDA_TRY(cudaPeekAtLastError());
      }
      handles.push_back(ColumnHandle::from_owned_column(field.type, std::move(col)));
    }
  }
  result.payload = BatchView(n, std::move(handles));
}
}  // namespace

ParquetScanResult HybridParquetScan::read(std::string const& path,
                                          cudf::ast::expression const& predicate,
                                          std::span<ParquetField const> payload,
                                          ExecContext& ctx) const
{
  CUDF_EXPECTS(!payload.empty(), "Expected payload columns");
  std::vector<std::string> names;
  for (auto const& f : payload) {
    CUDF_EXPECTS(
        (!f.dictionary && !f.type.prefer_string_view) || f.type.kind == LogicalKind::STRING,
        "Expected a string payload");
    names.push_back(f.name);
  }
  auto options = cudf::io::parquet_reader_options::builder()
                     .column_names(names)
                     .filter(predicate)
                     .use_pandas_metadata(false)
                     .build();
  auto src = cudf::io::datasource::create(path);
  auto footer = pq::fetch_footer_to_host(*src);
  exp_io::hybrid_scan_reader reader(*footer, options);
  auto const stream = ctx.stream;
  auto const mr = ctx.mr;
  auto constexpr policy = pq::io_submission_policy::SERIALIZE;
  ParquetScanResult result;
  auto& groups = result.row_groups;
  groups = reader.all_row_groups(options);
  result.input_groups = groups.size();
  if (!groups.empty()) groups = reader.filter_row_groups_with_stats(groups, options, stream);
  result.after_stats = groups.size();
  if (!groups.empty()) {
    auto ranges = reader.bloom_filters_byte_ranges(groups, options);
    if (!ranges.empty()) {
      auto [buffers, bits] = pq::fetch_bloom_filters_to_device(
          *src, std::span<pq::byte_range_info const>(ranges), policy, stream, mr);
      groups = reader.filter_row_groups_with_bloom_filters(bits, groups, options, stream);
    }
  }
  if (groups.empty()) {
    set_payload(result, payload, {}, ctx);
    return result;
  }
  result.candidate_rows = reader.total_rows_in_row_groups(groups);
  CUDF_EXPECTS(result.candidate_rows <= std::numeric_limits<size_type>::max(),
               "Scan exceeds batch limit",
               std::overflow_error);
  auto index = reader.page_index_byte_range();
  if (!index.is_empty()) {
    auto bytes = pq::fetch_page_index_to_host(*src, index);
    reader.setup_page_index(*bytes);
  }
  auto mask = index.is_empty()
                  ? reader.build_all_true_row_mask(groups, stream, mr)
                  : reader.build_row_mask_with_page_index_stats(groups, options, stream, mr);
  auto fetch = [&](std::span<pq::byte_range_info const> ranges) {
    return pq::fetch_byte_ranges_to_device_async(*src, ranges, policy, stream, mr);
  };
  {
    auto filter_ranges = reader.filter_column_chunks_byte_ranges(groups, options);
    auto [buffers, chunks, task] = fetch(filter_ranges);
    task.get();
    auto view = mask->mutable_view();
    auto filtered = reader.materialize_filter_columns(
        groups, chunks, view, exp_io::use_data_page_mask::YES, options, stream, mr);
  }

  // Selection is stable and relative to the candidate groups, including gaps
  // left by pruned pages. Keep the dense mask for libcudf's page decoder.
  auto indices = std::make_shared<rmm::device_uvector<size_type>>(mask->size(), stream, mr);
  auto first = thrust::make_counting_iterator<size_type>(0);
  auto end = thrust::copy_if(rmm::exec_policy(stream, mr), first, first + mask->size(),
                             mask->view().data<bool>(), indices->data(),
                             [] __device__(bool keep) { return keep; });
  auto selected = static_cast<size_t>(end - indices->data());
  indices->resize(selected, stream);
  // Sparse results can outlive the reader. Release the candidate-sized buffer.
  if (selected < indices->capacity() / 2) indices->shrink_to_fit(stream);
  result.selection = {{indices->data(), selected}, indices};
  if (result.selection.indices.empty()) {
    set_payload(result, payload, {}, ctx);
    return result;
  }
  // Read only selected pages when the file includes offset indexes. Partial
  // indexes are legal, so retain the chunk path for those files.
  std::vector<pq::byte_range_info> ranges;
  bool use_pages = !index.is_empty();
  if (use_pages) {
    try {
      ranges = reader.payload_pages_byte_ranges(groups, mask->view(), options, stream);
    } catch (cudf::logic_error const&) {
      use_pages = false;
    }
  }
  if (!use_pages) ranges = reader.payload_column_chunks_byte_ranges(groups, options);
  auto [buffers, chunks, task] = fetch(ranges);
  task.get();
  auto table = [&] {
    if (!use_pages)
      return reader.materialize_payload_columns(
          groups, chunks, mask->view(), exp_io::use_data_page_mask::YES, options, stream, mr);
    reader.setup_chunking_for_payload_pages(0, 0, groups, mask->view(), chunks, options, stream,
                                            mr);
    auto output = reader.materialize_payload_columns_chunk(mask->view());
    CUDF_EXPECTS(!reader.has_next_table_chunk(), "Payload exceeds batch limit");
    return output;
  }();
  CUDF_EXPECTS(table.metadata.schema_info.size() == names.size(),
               "Expected payload distinct from filters");
  for (size_t i = 0; i < names.size(); ++i)
    CUDF_EXPECTS(table.metadata.schema_info[i].name == names[i], "Unexpected payload order");
  set_payload(result, payload, table.tbl->release(), ctx);
  return result;
}

namespace
{
// These are V1 page headers emitted locally with row-group statistics only.
// Preserve their encoding and replace just the compact-protocol compressed size.
struct PageCursor {
  std::span<uint8_t const> bytes;
  size_t pos{};
  uint8_t byte()
  {
    CUDF_EXPECTS(pos < bytes.size(), "Incomplete page");
    return bytes[pos++];
  }
  uint32_t integer()
  {
    uint32_t value = 0;
    for (unsigned shift = 0; shift < 32; shift += 7) {
      auto b = byte();
      value |= uint32_t(b & 127) << shift;
      if (!(b & 128)) return value;
    }
    throw std::runtime_error("Oversized page integer");
  }
  void skip_fields(int depth = 0)
  {
    CUDF_EXPECTS(depth < 8, "Invalid page header");
    while (auto field = byte()) {
      if (!(field >> 4)) integer();
      switch (field & 15) {
        case 1:
        case 2:
          break;
        case 5:
          integer();
          break;
        case 12:
          skip_fields(depth + 1);
          break;
        default:
          throw std::runtime_error("Unexpected V1 page field");
      }
    }
  }
};

void write_bytes(std::ofstream& out, std::span<uint8_t const> bytes)
{
  out.write(reinterpret_cast<char const*>(bytes.data()), bytes.size());
}

void brotli_pages(std::string const& path, std::span<uint8_t const> input, pq::FileMetaData& footer,
                  BrotliPageEncoder const& encode)
{
  std::ofstream out;
  out.exceptions(std::ios::badbit | std::ios::failbit);
  out.open(path, std::ios::binary);
  out.write("PAR1", 4);
  for (auto& group : footer.row_groups) {
    auto const group_start = out.tellp();
    group.file_offset = group_start;
    group.total_byte_size = 0;
    for (auto& chunk : group.columns) {
      auto& md = chunk.meta_data;
      auto start = md.dictionary_page_offset ? md.dictionary_page_offset : md.data_page_offset;
      PageCursor cursor{input.subspan(start, md.total_compressed_size)};
      auto const output_start = out.tellp();
      md.codec = pq::Compression::BROTLI;
      chunk.file_offset = 0;
      md.total_uncompressed_size = 0;
      // Limit outstanding pinned pages. Drain in file order even if workers finish out of order.
      std::deque<std::future<std::pair<Bytes, size_t>>> pending;
      auto drain = [&] {
        auto [page, uncompressed] = pending.front().get();
        md.total_uncompressed_size += uncompressed;
        pending.pop_front();
        write_bytes(out, page);
      };
      auto const data_start = md.data_page_offset - start;
      while (cursor.pos < cursor.bytes.size()) {
        auto begin = cursor.pos;
        CUDF_EXPECTS(cursor.byte() == 0x15, "Expected page type");
        auto kind = cursor.integer() / 2;
        CUDF_EXPECTS(kind == 0 || kind == 2, "Expected V1 or dictionary page");
        if (kind == 2)
          md.dictionary_page_offset = output_start;
        else if (begin == static_cast<size_t>(data_start)) {
          while (!pending.empty()) drain();
          md.data_page_offset = out.tellp();
        }
        CUDF_EXPECTS(cursor.byte() == 0x15, "Expected page size");
        auto size = cursor.integer() / 2;
        CUDF_EXPECTS(cursor.byte() == 0x15, "Expected compressed size");
        auto before = cursor.pos;
        CUDF_EXPECTS(cursor.integer() / 2 == size, "Expected uncompressed page");
        auto after = cursor.pos;
        cursor.skip_fields();
        auto header_end = cursor.pos;
        CUDF_EXPECTS(size <= cursor.bytes.size() - header_end, "Invalid page size");
        uint8_t* pin{};
        CUDF_CUDA_TRY(cudaMallocHost(&pin, std::max(1u, size)));
        std::shared_ptr<uint8_t> owner(pin, cudaFreeHost);
        std::memcpy(pin, cursor.bytes.data() + header_end, size);
        cursor.pos += size;
        auto data = cursor.bytes;
        pending.push_back(std::async(std::launch::async, [=, &encode] {
          auto body = encode({owner.get(), size});
          CUDF_EXPECTS(!body.empty() && body.size() <= INT32_MAX, "Invalid compressed page");
          Bytes page(data.begin() + begin, data.begin() + before);
          auto length = static_cast<uint32_t>(body.size()) * 2;
          for (; length >= 128; length >>= 7) page.push_back(0x80 | (length & 127));
          page.push_back(length);
          page.insert(page.end(), data.begin() + after, data.begin() + header_end);
          page.insert(page.end(), body.begin(), body.end());
          auto uncompressed = page.size() - body.size() + size;
          return std::pair{std::move(page), uncompressed};
        }));

        if (pending.size() == 4) drain();
      }
      while (!pending.empty()) drain();
      md.total_compressed_size = out.tellp() - output_start;
      group.total_byte_size += md.total_uncompressed_size;
    }
    group.total_compressed_size = out.tellp() - group_start;
  }
  auto bytes = exp_io::write_parquet_footer_bytes(footer);
  write_bytes(out, bytes);
  CUDF_EXPECTS(bytes.size() <= UINT32_MAX, "Oversized footer");
  auto length = static_cast<uint32_t>(bytes.size());
  out.write(reinterpret_cast<char const*>(&length), 4);
  out.write("PAR1", 4);
  out.close();
}

template <typename T>
T read_value(Bytes const& v)
{
  T value;
  CUDF_EXPECTS(v.size() == sizeof(T), "Invalid statistics width");
  std::memcpy(&value, v.data(), sizeof(T));
  return value;
}

bool less_bound(pq::Type type, Bytes const& l, Bytes const& r)
{
  switch (type) {
    case pq::Type::INT32:
      return read_value<int32_t>(l) < read_value<int32_t>(r);
    case pq::Type::INT64:
      return read_value<int64_t>(l) < read_value<int64_t>(r);
    case pq::Type::FLOAT:
      return read_value<float>(l) < read_value<float>(r);
    case pq::Type::DOUBLE:
      return read_value<double>(l) < read_value<double>(r);
    case pq::Type::FIXED_LEN_BYTE_ARRAY:  // signed big-endian decimal
      if ((l.at(0) ^ r.at(0)) & 128) return l[0] & 128;
      [[fallthrough]];
    default:
      return l < r;
  }
}

// Parquet bounds may be absent for chunks containing NaNs. Compute the
// ordered extrema and NaN count in one pass, ignoring nulls and honoring -0.
struct FloatStats {
  double lo{INFINITY}, hi{-INFINITY};
  int64_t nans{};
};
struct MergeFloat {
  __host__ __device__ FloatStats operator()(FloatStats a, FloatStats b) const
  {
    return {(a.lo < b.lo || (a.lo == b.lo && signbit(a.lo))) ? a.lo : b.lo,
            (a.hi > b.hi || (a.hi == b.hi && !signbit(a.hi))) ? a.hi : b.hi, a.nans + b.nans};
  }
};

template <class T>
FloatStats float_stats(cudf::column_view col, ExecContext const& ctx)
{
  auto values = col.data<T>();
  auto valid = col.null_mask();
  auto offset = col.offset();
  auto first = thrust::make_counting_iterator<size_type>(0);
  return thrust::transform_reduce(
      rmm::exec_policy(ctx.stream, ctx.mr), first, first + col.size(),
      [=] __host__ __device__(size_type i) {
        if (valid && !cudf::bit_is_set(valid, offset + i)) return FloatStats{};
        double x = values[i];
        return isnan(x) ? FloatStats{INFINITY, -INFINITY, 1} : FloatStats{x, x, 0};
      },
      FloatStats{}, MergeFloat{});
}

template <class T>
Bytes plain(T value)
{
  Bytes bytes(sizeof(T));
  std::memcpy(bytes.data(), &value, sizeof(T));
  return bytes;
}
}  // namespace

struct GpuParquetChunkedSink::Impl {
  std::string path;
  std::vector<ParquetField> fields;
  ExecContext ctx;
  BrotliPageEncoder encoder;
  std::vector<char> raw;
  std::unique_ptr<cudf::io::chunked_parquet_writer> writer;
  std::vector<ParquetColumnStats> stats;
  std::vector<FloatStats> floats;
};

GpuParquetChunkedSink::GpuParquetChunkedSink(std::string path, std::vector<ParquetField> schema,
                                             Codec codec, ExecContext& ctx,
                                             BrotliPageEncoder encoder)
{
  CUDF_EXPECTS(codec == Codec::SNAPPY || codec == Codec::ZSTD || codec == Codec::BROTLI,
               "Unsupported codec");
  CUDF_EXPECTS((codec == Codec::BROTLI) == bool(encoder), "Brotli requires a page encoder");
  CUDF_EXPECTS(!schema.empty(), "Empty schema");
  impl_ = std::make_unique<Impl>();
  auto& s = *impl_;
  s.path = std::move(path);
  s.ctx = ctx;
  s.fields = std::move(schema);
  s.floats.resize(s.fields.size());
  s.encoder = std::move(encoder);
  cudf::io::table_input_metadata meta;
  std::set<int32_t> ids;
  std::set<std::string> names;
  for (auto const& f : s.fields) {
    CUDF_EXPECTS(f.field_id > 0 && ids.insert(f.field_id).second && !f.name.empty() &&
                     names.insert(f.name).second,
                 "Invalid or duplicate field");
    auto id = f.type.to_physical_cudf_type().id();
    CUDF_EXPECTS(id != type_id::EMPTY && id != type_id::LIST && id != type_id::STRUCT,
                 "Expected primitive field");
    auto& column = meta.column_metadata.emplace_back(f.name);
    column.set_parquet_field_id(f.field_id).set_nullability(f.type.nullable);
    if (f.type.kind == LogicalKind::DECIMAL) column.set_decimal_precision(f.type.precision);
    s.stats.emplace_back().field_id = f.field_id;
  }
  auto sink = s.encoder ? cudf::io::sink_info(&s.raw) : cudf::io::sink_info(s.path);
  auto options =
      cudf::io::chunked_parquet_writer_options::builder(sink)
          .metadata(meta)
          // Bound read amplification on sparse projections without splitting
          // narrow filter columns into thousands of tiny pages.
          .max_page_size_bytes(160 * 1024)
          .statistics_truncate_length(0)
          .write_v2_headers(false)
          .stats_level(s.encoder ? cudf::io::STATISTICS_ROWGROUP : cudf::io::STATISTICS_COLUMN)
          .compression(s.encoder ? Codec::NONE : codec)
          .build();
  s.writer = std::make_unique<cudf::io::chunked_parquet_writer>(options, ctx.stream);
}
GpuParquetChunkedSink::~GpuParquetChunkedSink() = default;

void GpuParquetChunkedSink::write(BatchView const& batch)
{
  auto& s = *impl_;
  CUDF_EXPECTS(s.writer && batch.columns().size() == s.fields.size(),
               "Closed writer or schema mismatch");
  std::vector<cudf::column_view> views;
  std::vector<std::unique_ptr<cudf::table>> decoded;
  auto gather = [&](cudf::table_view t, cudf::column_view map) {
    return cudf::gather(t, map, cudf::out_of_bounds_policy::NULLIFY, s.ctx.stream, s.ctx.mr);
  };
  for (auto const& h : batch.columns()) {
    auto const& field = s.fields[views.size()];
    CUDF_EXPECTS(h.size() == batch.physical_base_rows(), "Row count mismatch");
    if (h.encoding() == ColumnEncoding::DICTIONARY) {
      auto map = h.dict_indices();
      CUDF_EXPECTS(map.type().id() == type_id::INT32, "Expected 32-bit dictionary indices");
      std::unique_ptr<cudf::column> valid;
      if (map.has_nulls()) {
        cudf::numeric_scalar<int32_t> sentinel(h.dict_values().size(), true, s.ctx.stream,
                                               s.ctx.mr);
        valid = cudf::replace_nulls(map, sentinel, s.ctx.stream, s.ctx.mr);
        map = valid->view();
      }
      decoded.push_back(gather(cudf::table_view{{h.dict_values().flat_view()}}, map));
      views.push_back(decoded.back()->view().column(0));
    } else {
      CUDF_EXPECTS(h.encoding() == ColumnEncoding::FLAT, "Expected flat or dictionary input");
      views.push_back(h.flat_view());
    }
    CUDF_EXPECTS(views.back().type() == field.type.to_physical_cudf_type(), "Column type mismatch");
  }
  cudf::table_view table(views);
  if (!batch.selection().is_trivial()) {
    cudf::column_view map(cudf::data_type{type_id::INT32}, batch.num_rows(),
                          batch.selection().indices.data(), nullptr, 0);
    decoded.push_back(gather(table, map));
    table = decoded.back()->view();
  }
  auto floats = s.floats;
  for (size_type i = 0; i < table.num_columns(); ++i) {
    auto col = table.column(i);
    CUDF_EXPECTS(s.fields[i].type.nullable || !col.has_nulls(), "Null in required field");
    if (col.type().id() == type_id::FLOAT32)
      floats[i] = MergeFloat{}(floats[i], float_stats<float>(col, s.ctx));
    if (col.type().id() == type_id::FLOAT64)
      floats[i] = MergeFloat{}(floats[i], float_stats<double>(col, s.ctx));
  }
  s.writer->write(table);
  s.floats = std::move(floats);
}

std::vector<ParquetColumnStats> GpuParquetChunkedSink::close()
{
  auto& s = *impl_;
  CUDF_EXPECTS(s.writer != nullptr, "Already closed");
  auto blob = s.writer->close({s.path});
  s.writer.reset();
  CUDF_EXPECTS(blob && blob->size() >= 12, "Missing writer metadata");
  auto footer = exp_io::read_parquet_footer_bytes(std::span<uint8_t const>(*blob).subspan(4));
  if (s.encoder) {
    for (auto& group : footer.row_groups)
      for (auto& chunk : group.columns) chunk.file_path.clear();
    brotli_pages(s.path, {reinterpret_cast<uint8_t const*>(s.raw.data()), s.raw.size()}, footer,
                 s.encoder);
  }
  for (auto const& group : footer.row_groups) {
    for (size_t i = 0; i < s.stats.size(); ++i) {
      auto const& md = group.columns.at(i).meta_data;
      auto const& st = md.statistics;
      auto& sum = s.stats[i];
      sum.values += md.num_values;
      sum.nulls += st.null_count.value_or(0);
      sum.compressed_bytes += md.total_compressed_size;
      CUDF_EXPECTS(st.is_min_value_exact.value_or(true) && st.is_max_value_exact.value_or(true),
                   "Truncated statistics");
      if (st.min_value && (!sum.lower || less_bound(md.type, *st.min_value, *sum.lower)))
        sum.lower = st.min_value;
      if (st.max_value && (!sum.upper || less_bound(md.type, *sum.upper, *st.max_value)))
        sum.upper = st.max_value;
    }
  }
  for (size_t i = 0; i < s.stats.size(); ++i) {
    auto& sum = s.stats[i];
    auto const& fp = s.floats[i];
    sum.nans = fp.nans;
    if (s.fields[i].type.kind == LogicalKind::FLOAT32) {
      sum.lower = plain<float>(fp.lo);
      sum.upper = plain<float>(fp.hi);
    } else if (s.fields[i].type.kind == LogicalKind::FLOAT64) {
      sum.lower = plain(fp.lo);
      sum.upper = plain(fp.hi);
    }
    if (sum.nulls + sum.nans == sum.values) {
      sum.lower.reset();
      sum.upper.reset();
      continue;
    }
    CUDF_EXPECTS(sum.lower && sum.upper, "Missing bounds for ordered values");
    if (s.fields[i].type.kind == LogicalKind::DECIMAL) {
      auto physical = footer.row_groups.front().columns.at(i).meta_data.type;
      for (auto bound : {&*sum.lower, &*sum.upper}) {
        if (physical == pq::Type::INT32 || physical == pq::Type::INT64)
          std::reverse(bound->begin(), bound->end());
        while (bound->size() > 1 && bound->front() == ((*bound)[1] & 128 ? 255 : 0))
          bound->erase(bound->begin());
      }
    }
  }
  return std::move(s.stats);
}
}  // namespace cudf_spark

/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cudf_spark/ops/nested_parquet_sink.hpp>

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/orc.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/std/utility>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cudf_spark {

namespace {

using WireCell  = cuda::std::pair<char const*, int32_t>;
using WireCells = rmm::device_uvector<WireCell>;

__device__ uint64_t load_unaligned_u64(char const* ptr) noexcept
{
  uint64_t word = 0;
  std::memcpy(&word, ptr, sizeof(uint64_t));
  return word;
}

__device__ WireCell mark_corrupt(int32_t* error_flag) noexcept
{
  atomicExch(error_flag, 1);
  return WireCell{nullptr, 0};
}

__device__ WireCell decode_slot(WireCell block,
                                int32_t field_count,
                                int32_t field_idx,
                                int32_t fixed_width,
                                bool is_array,
                                int32_t* error_flag) noexcept
{
  if (block.first == nullptr) { return WireCell{nullptr, 0}; }
  char const* null_bits = block.first + (is_array ? 8 : 0);
  int64_t const stride  = (is_array && fixed_width > 0) ? fixed_width : 8;
  int64_t const header  = (is_array ? 8LL : 0LL) + ((static_cast<int64_t>(field_count) + 63LL) / 64LL) * 8LL;
  int64_t const end_hdr = header + static_cast<int64_t>(field_count) * stride;
  if (end_hdr > block.second) { return mark_corrupt(error_flag); }
  if (((static_cast<uint8_t>(null_bits[field_idx / 8]) >> (field_idx % 8)) & 1U) != 0U) {
    return WireCell{nullptr, 0};
  }
  char const* slot_ptr = block.first + header + static_cast<int64_t>(field_idx) * stride;
  if (fixed_width > 0) { return WireCell{slot_ptr, fixed_width}; }
  uint64_t const packed = load_unaligned_u64(slot_ptr);
  auto const rel_off    = static_cast<int64_t>(packed >> 32U);
  auto const byte_len   = static_cast<int64_t>(static_cast<uint32_t>(packed));
  if (rel_off < end_hdr || rel_off + byte_len > block.second) { return mark_corrupt(error_flag); }
  return WireCell{block.first + rel_off, static_cast<int32_t>(byte_len)};
}

JNI_KERNEL void extract_root_cells_kernel(int32_t num_rows,
                                          int32_t const* offsets,
                                          char const* chars,
                                          cudf::bitmask_type const* mask,
                                          WireCell* out_cells)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= num_rows) { return; }
  bool const valid =
    mask == nullptr || ((mask[static_cast<uint32_t>(idx) >> 5U] >> (idx & 31)) & 1U) != 0U;
  out_cells[idx] =
    valid ? WireCell{chars + offsets[idx], offsets[idx + 1] - offsets[idx]} : WireCell{nullptr, 0};
}

JNI_KERNEL void extract_struct_member_kernel(int32_t num_rows,
                                             WireCell const* parent_cells,
                                             int32_t num_fields,
                                             int32_t field_idx,
                                             int32_t fixed_width,
                                             WireCell* child_cells,
                                             int32_t* error_flag)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < num_rows) {
    child_cells[idx] =
      decode_slot(parent_cells[idx], num_fields, field_idx, fixed_width, false, error_flag);
  }
}

__device__ WireCell extract_array_region(WireCell row, int32_t map_side, int32_t* error_flag) noexcept
{
  if (row.first == nullptr || map_side == 0) { return row; }
  if (row.second < 24) { return mark_corrupt(error_flag); }
  uint64_t const key_bytes = load_unaligned_u64(row.first);
  if (key_bytes < 8ULL || key_bytes > static_cast<uint64_t>(row.second - 16)) {
    return mark_corrupt(error_flag);
  }
  auto const kb = static_cast<int32_t>(key_bytes);
  return map_side == 1 ? WireCell{row.first + 8, kb}
                       : WireCell{row.first + 8 + kb, row.second - 8 - kb};
}

JNI_KERNEL void extract_array_lengths_kernel(int32_t num_rows,
                                             WireCell const* rows,
                                             bool is_map,
                                             int64_t* out_counts,
                                             int32_t* error_flag)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx > num_rows) { return; }
  out_counts[idx] = 0;
  if (idx == num_rows || rows[idx].first == nullptr) { return; }
  WireCell const lhs = extract_array_region(rows[idx], is_map ? 1 : 0, error_flag);
  WireCell const rhs = is_map ? extract_array_region(rows[idx], 2, error_flag) : lhs;
  if (lhs.first == nullptr || rhs.first == nullptr || lhs.second < 8 || rhs.second < 8) {
    mark_corrupt(error_flag);
    return;
  }
  uint64_t const n_lhs = load_unaligned_u64(lhs.first);
  uint64_t const n_rhs = load_unaligned_u64(rhs.first);
  if (n_lhs != n_rhs || n_lhs > static_cast<uint64_t>(lhs.second - 8) ||
      n_rhs > static_cast<uint64_t>(rhs.second - 8)) {
    mark_corrupt(error_flag);
    return;
  }
  out_counts[idx] = static_cast<int64_t>(n_lhs);
}

JNI_KERNEL void extract_array_elements_kernel(int32_t num_rows,
                                              WireCell const* rows,
                                              int32_t const* offsets,
                                              int32_t map_side,
                                              int32_t fixed_width,
                                              WireCell* out_elements,
                                              int32_t* error_flag)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= num_rows) { return; }
  WireCell const arr  = extract_array_region(rows[idx], map_side, error_flag);
  int32_t const count = offsets[idx + 1] - offsets[idx];
  for (int32_t j = 0; j < count; ++j) {
    out_elements[offsets[idx] + j] = decode_slot(arr, count, j, fixed_width, true, error_flag);
  }
}

JNI_KERNEL void materialize_primitive_cells_kernel(int32_t num_rows,
                                                   WireCell const* rows,
                                                   int32_t fixed_width,
                                                   char* out_data,
                                                   cudf::bitmask_type* out_mask)
{
  int32_t const idx   = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  bool const valid    = (idx < num_rows) && (rows[idx].first != nullptr);
  uint32_t const bits = __ballot_sync(0xFFFF'FFFFU, valid);
  if (idx >= num_rows) { return; }
  if ((idx & 31) == 0) { out_mask[idx >> 5] = bits; }
  for (int32_t b = 0; b < fixed_width; ++b) {
    out_data[static_cast<int64_t>(idx) * fixed_width + b] = valid ? rows[idx].first[b] : '\0';
  }
}

int32_t fixed_slot_width(NestedTypeSpec const& spec)
{
  return spec.kind == NestedTypeSpec::Kind::PRIMITIVE
           ? static_cast<int32_t>(cudf::size_of(spec.leaf_type))
           : 0;
}

class UnsafeNestedDecoder {
 public:
  UnsafeNestedDecoder(cuda::stream_ref stream, cuda::mr::device_resource_ref mr)
    : stream_{stream},
      mr_{mr},
      scratch_mr_{cudf::get_current_device_resource_ref()},
      error_flag_{1, stream, scratch_mr_}
  {
    JNI_CUDA_TRY(cudaMemsetAsync(error_flag_.data(), 0, sizeof(int32_t), stream_.get()));
  }

  std::unique_ptr<cudf::column> decode(WireCells const& cells, NestedTypeSpec const& spec)
  {
    auto const num_rows = static_cast<int32_t>(cells.size());
    int32_t const grid  = num_rows / 256 + 1;

    if (spec.kind == NestedTypeSpec::Kind::STRING) {
      return cudf::make_strings_column(
        cudf::device_span<WireCell const>{cells.data(), cells.size()}, stream_, mr_);
    }

    auto mask = cudf::create_null_mask(num_rows, cudf::mask_state::UNINITIALIZED, stream_, mr_);
    // Zero full padded bitmask allocation so trailing padding words are initialized under initcheck!
    if (mask.size() > 0) {
      JNI_CUDA_TRY(
        cudaMemsetAsync(mask.data(), 0, mask.size() * sizeof(cudf::bitmask_type), stream_.get()));
    }

    int32_t const byte_width = fixed_slot_width(spec);
    auto data_col            = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT8},
                                              num_rows * byte_width,
                                              cudf::mask_state::UNALLOCATED,
                                              stream_,
                                              mr_);
    materialize_primitive_cells_kernel<<<grid, 256, 0, stream_.get()>>>(
      num_rows,
      cells.data(),
      byte_width,
      data_col->mutable_view().data<char>(),
      static_cast<cudf::bitmask_type*>(mask.data()));
    JNI_CHECK_CUDA(stream_.get());

    cudf::size_type const nulls =
      num_rows == 0
        ? 0
        : cudf::null_count(static_cast<cudf::bitmask_type const*>(mask.data()), 0, num_rows, stream_);

    if (spec.kind == NestedTypeSpec::Kind::PRIMITIVE) {
      auto contents = data_col->release();
      return std::make_unique<cudf::column>(
        spec.leaf_type, num_rows, std::move(*contents.data), std::move(mask), nulls);
    }

    if (spec.kind == NestedTypeSpec::Kind::STRUCT) {
      std::vector<std::unique_ptr<cudf::column>> children{};
      children.reserve(spec.children.size());
      auto const num_fields = static_cast<int32_t>(spec.children.size());
      for (int32_t f = 0; f < num_fields; ++f) {
        auto const& field_spec = spec.children[static_cast<std::size_t>(f)];
        WireCells sub_cells(static_cast<std::size_t>(num_rows), stream_, scratch_mr_);
        extract_struct_member_kernel<<<grid, 256, 0, stream_.get()>>>(num_rows,
                                                                      cells.data(),
                                                                      num_fields,
                                                                      f,
                                                                      fixed_slot_width(field_spec),
                                                                      sub_cells.data(),
                                                                      error_flag_.data());
        verify_no_corruption();
        children.push_back(decode(sub_cells, field_spec));
      }
      return cudf::make_structs_column(
        num_rows, std::move(children), nulls, std::move(mask), stream_, mr_);
    }

    bool const is_map = (spec.kind == NestedTypeSpec::Kind::MAP);
    JNI_EXPECTS(is_map || spec.kind == NestedTypeSpec::Kind::LIST,
                "Expected LIST or MAP NestedTypeSpec",
                std::invalid_argument);
    JNI_EXPECTS(spec.children.size() == (is_map ? 2ULL : 1ULL),
                "Invalid LIST/MAP child schema count",
                std::invalid_argument);
    JNI_EXPECTS(num_rows < std::numeric_limits<int32_t>::max(),
                "Nested array row count exceeds INT32_MAX",
                std::overflow_error);

    auto counts64 = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                              num_rows + 1,
                                              cudf::mask_state::UNALLOCATED,
                                              stream_,
                                              scratch_mr_);
    extract_array_lengths_kernel<<<grid, 256, 0, stream_.get()>>>(
      num_rows, cells.data(), is_map, counts64->mutable_view().data<int64_t>(), error_flag_.data());
    verify_no_corruption();

    auto scanned64 = cudf::scan(counts64->view(),
                                *cudf::make_sum_aggregation<cudf::scan_aggregation>(),
                                cudf::scan_type::EXCLUSIVE,
                                cudf::null_policy::EXCLUDE,
                                stream_,
                                scratch_mr_);
    int64_t total_elements = 0;
    JNI_CUDA_TRY(cudaMemcpyAsync(&total_elements,
                                 scanned64->view().data<int64_t>() + num_rows,
                                 sizeof(int64_t),
                                 cudaMemcpyDeviceToHost,
                                 stream_.get()));
    stream_.sync();
    JNI_EXPECTS(total_elements <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "Total nested array elements exceed INT32_MAX",
                std::overflow_error);

    auto offsets32 =
      cudf::cast(scanned64->view(), cudf::data_type{cudf::type_id::INT32}, stream_, mr_);
    auto const expand_side = [this, &cells, &offsets32, num_rows, grid, total_elements](
                               int32_t side, NestedTypeSpec const& child_spec) {
      WireCells elem_cells(static_cast<std::size_t>(total_elements), stream_, scratch_mr_);
      extract_array_elements_kernel<<<grid, 256, 0, stream_.get()>>>(
        num_rows,
        cells.data(),
        offsets32->view().data<int32_t>(),
        side,
        fixed_slot_width(child_spec),
        elem_cells.data(),
        error_flag_.data());
      verify_no_corruption();
      return decode(elem_cells, child_spec);
    };

    std::unique_ptr<cudf::column> child_col{};
    if (is_map) {
      std::vector<std::unique_ptr<cudf::column>> kv{};
      kv.push_back(expand_side(1, spec.children[0]));
      kv.push_back(expand_side(2, spec.children[1]));
      child_col = cudf::make_structs_column(
        static_cast<cudf::size_type>(total_elements),
        std::move(kv),
        0,
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream_, mr_),
        stream_,
        mr_);
    } else {
      child_col = expand_side(0, spec.children[0]);
    }
    return cudf::make_lists_column(
      num_rows, std::move(offsets32), std::move(child_col), nulls, std::move(mask));
  }

 private:
  void verify_no_corruption()
  {
    JNI_CHECK_CUDA(stream_.get());
    int32_t host_err = 0;
    JNI_CUDA_TRY(cudaMemcpyAsync(
      &host_err, error_flag_.data(), sizeof(int32_t), cudaMemcpyDeviceToHost, stream_.get()));
    stream_.sync();
    JNI_EXPECTS(host_err == 0, "Malformed nested binary record payload", std::invalid_argument);
  }

  cuda::stream_ref stream_;
  cuda::mr::device_resource_ref mr_;
  cuda::mr::device_resource_ref scratch_mr_;
  rmm::device_uvector<int32_t> error_flag_;
};

void assign_schema_names(cudf::io::table_input_metadata& meta,
                         std::vector<std::string> const& names)
{
  std::size_t const n = std::min(names.size(), meta.column_metadata.size());
  for (std::size_t i = 0; i < n; ++i) {
    meta.column_metadata[i].set_name(names[i]);
  }
}

}  // namespace

std::unique_ptr<cudf::column> decode_nested_unsafe_payload(cudf::column_view wire_column,
                                                           NestedTypeSpec const& spec,
                                                           cuda::stream_ref stream,
                                                           cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(wire_column.type().id() == cudf::type_id::STRING && wire_column.offset() == 0 &&
                (wire_column.size() == 0 ||
                 (wire_column.num_children() == 1 &&
                  wire_column.child(0).type().id() == cudf::type_id::INT32)),
              "decode_nested_unsafe_payload requires an offset-0 INT32-offset STRING column",
              std::invalid_argument);

  cudf::size_type const num_rows = wire_column.size();
  WireCells root_cells(
    static_cast<std::size_t>(num_rows), stream, cudf::get_current_device_resource_ref());
  if (num_rows > 0) {
    extract_root_cells_kernel<<<num_rows / 256 + 1, 256, 0, stream.get()>>>(
      num_rows,
      wire_column.child(0).data<int32_t>(),
      wire_column.head<char>(),
      wire_column.null_mask(),
      root_cells.data());
    JNI_CHECK_CUDA(stream.get());
  }
  UnsafeNestedDecoder decoder{stream, mr};
  return decoder.decode(root_cells, spec);
}

DeviceStagingDataSink::DeviceStagingDataSink(std::string const& output_path,
                                             std::size_t staging_bytes)
  : staging_capacity_{std::max<std::size_t>(65'536ULL, staging_bytes)}
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!output_path.empty(), "output_path must not be empty", std::invalid_argument);
  fd_ = ::open(output_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY | O_CLOEXEC, 0644);
  if (fd_ < 0) {
    throw std::runtime_error("Failed to open output sink file '" + output_path +
                             "': " + std::strerror(errno));
  }
}

DeviceStagingDataSink::DeviceStagingDataSink(std::vector<uint8_t>* target_buffer,
                                             std::size_t staging_bytes)
  : buffer_{target_buffer}, staging_capacity_{std::max<std::size_t>(65'536ULL, staging_bytes)}
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(target_buffer != nullptr, "target_buffer must not be null", std::invalid_argument);
}

DeviceStagingDataSink::~DeviceStagingDataSink()
{
  if (pinned_staging_ != nullptr) {
    cudaFreeHost(pinned_staging_);
    pinned_staging_ = nullptr;
  }
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

void DeviceStagingDataSink::append_raw(char const* src, std::size_t size)
{
  if (size == 0) { return; }
  if (buffer_ != nullptr) {
    auto const* u8 = reinterpret_cast<uint8_t const*>(src);
    buffer_->insert(buffer_->end(), u8, u8 + size);
  } else {
    std::size_t written = 0;
    while (written < size) {
      ssize_t const rc = ::write(fd_, src + written, size - written);
      if (rc < 0) {
        if (errno == EINTR) { continue; }
        throw std::runtime_error(std::string{"Sink write failed: "} + std::strerror(errno));
      }
      written += static_cast<std::size_t>(rc);
    }
  }
  total_written_ += size;
}

void DeviceStagingDataSink::host_write(void const* data, std::size_t size)
{
  ++host_write_calls_;
  append_raw(static_cast<char const*>(data), size);
}

void DeviceStagingDataSink::device_write(void const* gpu_data,
                                         std::size_t size,
                                         cuda::stream_ref stream)
{
  ++device_write_calls_;
  device_bytes_written_ += size;
  if (size == 0) { return; }

  if (pinned_staging_ == nullptr) {
    void* raw_pinned = nullptr;
    JNI_CUDA_TRY(cudaHostAlloc(&raw_pinned, staging_capacity_, cudaHostAllocPortable));
    pinned_staging_ = static_cast<char*>(raw_pinned);
  }

  auto const* dev_chars = static_cast<char const*>(gpu_data);
  std::size_t offset    = 0;
  while (offset < size) {
    std::size_t const chunk = std::min(staging_capacity_, size - offset);
    JNI_CUDA_TRY(cudaMemcpyAsync(
      pinned_staging_, dev_chars + offset, chunk, cudaMemcpyDeviceToHost, stream.get()));
    stream.sync();
    append_raw(pinned_staging_, chunk);
    offset += chunk;
  }
}

std::future<void> DeviceStagingDataSink::device_write_async(void const* gpu_data,
                                                            std::size_t size,
                                                            cuda::stream_ref stream)
{
  device_write(gpu_data, size, stream);
  std::promise<void> done{};
  done.set_value();
  return done.get_future();
}

void DeviceStagingDataSink::flush()
{
  if (fd_ >= 0) { ::fdatasync(fd_); }
}

std::size_t DeviceStagingDataSink::bytes_written() { return total_written_; }

struct NestedColumnarSink::Impl {
  std::unique_ptr<DeviceStagingDataSink> sink{};
  NestedSinkOptions options{};
  ExecContext& ctx;
  std::unique_ptr<cudf::io::chunked_parquet_writer> pq_writer{};
  std::unique_ptr<cudf::io::orc_chunked_writer> orc_writer{};
  uint64_t rows_written{0};
  uint64_t chunks_flushed{0};
  bool closed{false};

  Impl(std::unique_ptr<DeviceStagingDataSink> s, NestedSinkOptions const& opts, ExecContext& c)
    : sink{std::move(s)}, options{opts}, ctx{c}
  {
    JNI_EXPECTS(options.max_chunk_rows > 0, "max_chunk_rows must be positive", std::invalid_argument);
  }

  void ensure_writer(cudf::table_view sample)
  {
    if (pq_writer || orc_writer) { return; }
    cudf::io::table_input_metadata meta{sample};
    assign_schema_names(meta, options.column_names);

    if (options.format == NestedSinkFormat::PARQUET) {
      auto builder = cudf::io::chunked_parquet_writer_options::builder(
                       cudf::io::sink_info{static_cast<cudf::io::data_sink*>(sink.get())})
                       .compression(options.compression)
                       .metadata(std::move(meta));
      pq_writer = std::make_unique<cudf::io::chunked_parquet_writer>(builder.build(), ctx.stream);
    } else {
      auto builder = cudf::io::chunked_orc_writer_options::builder(
                       cudf::io::sink_info{static_cast<cudf::io::data_sink*>(sink.get())})
                       .compression(options.compression)
                       .metadata(std::move(meta));
      orc_writer = std::make_unique<cudf::io::orc_chunked_writer>(builder.build(), ctx.stream);
    }
  }

  void write_chunk(cudf::table_view chunk)
  {
    ensure_writer(chunk);
    if (pq_writer) {
      pq_writer->write(chunk);
    } else {
      orc_writer->write(chunk);
    }
    rows_written += static_cast<uint64_t>(chunk.num_rows());
    ++chunks_flushed;
  }
};

NestedColumnarSink::NestedColumnarSink(std::string const& output_path,
                                       NestedSinkOptions const& options,
                                       ExecContext& ctx)
  : impl_{std::make_unique<Impl>(std::make_unique<DeviceStagingDataSink>(output_path), options, ctx)}
{
}

NestedColumnarSink::NestedColumnarSink(std::vector<uint8_t>* output_buffer,
                                       NestedSinkOptions const& options,
                                       ExecContext& ctx)
  : impl_{
      std::make_unique<Impl>(std::make_unique<DeviceStagingDataSink>(output_buffer), options, ctx)}
{
}

NestedColumnarSink::~NestedColumnarSink() = default;

void NestedColumnarSink::write(cudf::table_view table)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!impl_->closed, "Cannot write to a closed NestedColumnarSink");
  cudf::size_type const total_rows = table.num_rows();
  if (total_rows <= impl_->options.max_chunk_rows) {
    impl_->write_chunk(table);
    return;
  }

  cudf::size_type const step = impl_->options.max_chunk_rows;
  for (cudf::size_type begin = 0; begin < total_rows; begin += step) {
    cudf::size_type const end = std::min(total_rows, begin + step);
    auto sliced               = cudf::slice(table, {begin, end}, impl_->ctx.stream);
    impl_->write_chunk(sliced.front());
  }
}

NestedSinkStats NestedColumnarSink::close()
{
  SRJ_FUNC_RANGE();
  if (!impl_->closed) {
    if (impl_->pq_writer) {
      impl_->pq_writer->close();
      impl_->pq_writer.reset();
    }
    if (impl_->orc_writer) {
      impl_->orc_writer->close();
      impl_->orc_writer.reset();
    }
    impl_->sink->flush();
    impl_->closed = true;
  }
  return NestedSinkStats{
    impl_->rows_written,
    impl_->chunks_flushed,
    static_cast<uint64_t>(impl_->sink->bytes_written()),
    impl_->sink->device_write_calls(),
    impl_->sink->device_bytes_written(),
    impl_->sink->host_write_calls(),
  };
}

}  // namespace cudf_spark

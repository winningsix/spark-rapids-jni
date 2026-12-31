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

#pragma once

#include <cudf_spark/runtime/exec_context.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/io/data_sink.hpp>
#include <cudf/io/types.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <vector>

namespace cudf_spark {

/**
 * @brief Target columnar file format for `NestedColumnarSink`.
 */
enum class NestedSinkFormat : uint8_t {
  PARQUET = 0,
  ORC     = 1,
};

/**
 * @brief Tree-structured logical schema for GPU decoding of binary-packed nested rows
 * (`STRUCT`, `LIST`, `MAP`, `STRING`, and fixed-width primitives).
 */
struct NestedTypeSpec {
  enum class Kind : uint8_t {
    PRIMITIVE = 0,
    STRING    = 1,
    STRUCT    = 2,
    LIST      = 3,
    MAP       = 4,
  };

  Kind kind{Kind::PRIMITIVE};
  cudf::data_type leaf_type{cudf::type_id::INT64};
  std::vector<std::string> field_names{};
  std::vector<NestedTypeSpec> children{};

  [[nodiscard]] static NestedTypeSpec primitive(cudf::data_type dt)
  {
    NestedTypeSpec s{};
    s.kind      = Kind::PRIMITIVE;
    s.leaf_type = dt;
    return s;
  }

  [[nodiscard]] static NestedTypeSpec string_type()
  {
    NestedTypeSpec s{};
    s.kind      = Kind::STRING;
    s.leaf_type = cudf::data_type{cudf::type_id::STRING};
    return s;
  }

  [[nodiscard]] static NestedTypeSpec struct_type(std::vector<std::string> names,
                                                  std::vector<NestedTypeSpec> fields)
  {
    NestedTypeSpec s{};
    s.kind        = Kind::STRUCT;
    s.field_names = std::move(names);
    s.children    = std::move(fields);
    return s;
  }

  [[nodiscard]] static NestedTypeSpec list_type(NestedTypeSpec element)
  {
    NestedTypeSpec s{};
    s.kind     = Kind::LIST;
    s.children = {std::move(element)};
    return s;
  }

  [[nodiscard]] static NestedTypeSpec map_type(NestedTypeSpec key, NestedTypeSpec value)
  {
    NestedTypeSpec s{};
    s.kind     = Kind::MAP;
    s.children = {std::move(key), std::move(value)};
    return s;
  }
};

/**
 * @brief Decode a binary-packed Spark `UnsafeRow` / `UnsafeArrayData` / `UnsafeMapData` column
 * (`STRING` wire column with `INT32` byte offsets) into a typed `cudf::column` (`STRUCT`, `LIST`,
 * `MAP`, `STRING`, or primitive) directly on the GPU with full bounds verification.
 *
 * @param wire_column Un-sliced `STRING` column holding variable-length binary nested records.
 * @param spec Target nested schema tree.
 * @param stream CUDA stream used for kernel launches and allocations.
 * @param mr Device memory resource used for the returned column.
 * @return Decoded `cudf::column`.
 * @throws std::invalid_argument if `wire_column` is not an offset-0 `STRING` column or contains
 * out-of-bounds nested offsets/headers.
 * @throws std::overflow_error if expanded array/map element counts exceed `INT32_MAX`.
 */
[[nodiscard]] std::unique_ptr<cudf::column> decode_nested_unsafe_payload(
  cudf::column_view wire_column,
  NestedTypeSpec const& spec,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Custom `cudf::io::data_sink` implementing `supports_device_write() == true` via reusable
 * pinned host bounce staging (`device_write` and `device_write_async`) to either a POSIX file or an
 * in-memory byte vector.
 */
class DeviceStagingDataSink final : public cudf::io::data_sink {
 public:
  /**
   * @brief Construct a file-backed `DeviceStagingDataSink`.
   *
   * @param output_path Destination filesystem path.
   * @param staging_bytes Reusable pinned bounce buffer capacity in bytes (default `16 MiB`).
   */
  explicit DeviceStagingDataSink(std::string const& output_path,
                                 std::size_t staging_bytes = 16'777'216ULL);

  /**
   * @brief Construct an in-memory buffer-backed `DeviceStagingDataSink`.
   *
   * @param target_buffer Non-null vector receiving encoded output bytes.
   * @param staging_bytes Reusable pinned bounce buffer capacity in bytes (default `16 MiB`).
   */
  explicit DeviceStagingDataSink(std::vector<uint8_t>* target_buffer,
                                 std::size_t staging_bytes = 16'777'216ULL);

  ~DeviceStagingDataSink() override;

  DeviceStagingDataSink(DeviceStagingDataSink const&)            = delete;
  DeviceStagingDataSink& operator=(DeviceStagingDataSink const&) = delete;

  void host_write(void const* data, std::size_t size) override;
  [[nodiscard]] bool supports_device_write() const override { return true; }
  [[nodiscard]] bool is_device_write_preferred(std::size_t size) const override
  {
    return size >= 4'096ULL;
  }
  void device_write(void const* gpu_data, std::size_t size, cuda::stream_ref stream) override;
  std::future<void> device_write_async(void const* gpu_data,
                                       std::size_t size,
                                       cuda::stream_ref stream) override;
  void flush() override;
  [[nodiscard]] std::size_t bytes_written() override;

  [[nodiscard]] uint64_t device_write_calls() const noexcept { return device_write_calls_; }
  [[nodiscard]] uint64_t device_bytes_written() const noexcept { return device_bytes_written_; }
  [[nodiscard]] uint64_t host_write_calls() const noexcept { return host_write_calls_; }

 private:
  void append_raw(char const* src, std::size_t size);

  int fd_{-1};
  std::vector<uint8_t>* buffer_{nullptr};
  char* pinned_staging_{nullptr};
  std::size_t staging_capacity_{0};
  std::size_t total_written_{0};
  uint64_t device_write_calls_{0};
  uint64_t device_bytes_written_{0};
  uint64_t host_write_calls_{0};
};

/**
 * @brief Options configuring `NestedColumnarSink` (`> 250K`-row chunked Parquet & ORC writer).
 */
struct NestedSinkOptions {
  NestedSinkFormat format{NestedSinkFormat::PARQUET};
  cudf::io::compression_type compression{cudf::io::compression_type::ZSTD};
  /// Maximum rows written per chunked call (`250'000` bounds wide/nested page encoder scratch!).
  cudf::size_type max_chunk_rows{250'000};
  /// Optional column names applied recursively at the top level.
  std::vector<std::string> column_names{};
};

/**
 * @brief Summary telemetry returned on `NestedColumnarSink::close()`.
 */
struct NestedSinkStats {
  uint64_t rows_written{0};
  uint64_t chunks_flushed{0};
  uint64_t bytes_written{0};
  uint64_t device_write_calls{0};
  uint64_t device_bytes_written{0};
  uint64_t host_write_calls{0};
};

/**
 * @brief Chunked wide & nested (`STRUCT` / `LIST` / `MAP`) Parquet and ORC writer backed by
 * `DeviceStagingDataSink` (`supports_device_write() == true`), slicing `> 250'000`-row tables into
 * bounded row-group/stripe batches to prevent encoder scratch VRAM spikes.
 */
class NestedColumnarSink {
 public:
  /**
   * @brief Construct a file-backed chunked Parquet or ORC nested writer.
   */
  NestedColumnarSink(std::string const& output_path,
                     NestedSinkOptions const& options,
                     ExecContext& ctx);

  /**
   * @brief Construct an in-memory buffer-backed chunked Parquet or ORC nested writer.
   */
  NestedColumnarSink(std::vector<uint8_t>* output_buffer,
                     NestedSinkOptions const& options,
                     ExecContext& ctx);

  ~NestedColumnarSink();

  NestedColumnarSink(NestedColumnarSink const&)            = delete;
  NestedColumnarSink& operator=(NestedColumnarSink const&) = delete;

  /**
   * @brief Stream a `cudf::table_view` (automatically slicing batches exceeding `max_chunk_rows`).
   */
  void write(cudf::table_view table);

  /**
   * @brief Finalize file footer, flush the underlying `DeviceStagingDataSink`, and return stats.
   */
  [[nodiscard]] NestedSinkStats close();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cudf_spark

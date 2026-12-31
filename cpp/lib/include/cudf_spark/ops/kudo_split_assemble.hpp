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

#include <cudf/column/column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cudf_spark {

/// Big-endian `"KUD0"` magic word stored at the beginning of every Kudo partition header.
inline constexpr uint32_t kKudoMagicNumber = 0x4B55'4430U;

/**
 * @brief Flattened pre-order column metadata entry for Kudo device split and assemble.
 *
 * For fixed-point decimal columns (`DECIMAL32`, `DECIMAL64`, `DECIMAL128`), `param` stores the
 * fixed-point scale; for all other types, `param` stores `num_children` (`1` for `LIST`, `0` for
 * `STRING` and fixed-width primitives, and field count for `STRUCT`).
 */
struct KudoColumnInfo {
  cudf::type_id type{cudf::type_id::EMPTY};
  cudf::size_type param{0};

  [[nodiscard]] bool is_fixed_point() const noexcept;
  [[nodiscard]] cudf::size_type num_children() const noexcept;
  [[nodiscard]] cudf::size_type scale() const noexcept;
};

/**
 * @brief Schema metadata for a flattened Kudo table hierarchy.
 */
struct KudoTableMetadata {
  std::vector<KudoColumnInfo> columns{};

  [[nodiscard]] static KudoTableMetadata from_table(cudf::table_view const& table);

  [[nodiscard]] static KudoTableMetadata from_flattened(std::span<int32_t const> num_children,
                                                        std::span<int32_t const> type_ids,
                                                        std::span<int32_t const> scales);
};

/**
 * @brief Result of splitting and serializing a `cudf::table_view` into Kudo `"KUD0"` device frames.
 */
struct KudoSplitResult {
  std::unique_ptr<rmm::device_buffer> partitions{};
  rmm::device_uvector<std::size_t> offsets{0, cudf::get_default_stream()};
  std::vector<std::size_t> host_offsets{};
  KudoTableMetadata metadata{};

  [[nodiscard]] std::size_t num_partitions() const noexcept
  {
    return host_offsets.size() > 1 ? host_offsets.size() - 1 : 0;
  }

  [[nodiscard]] cudf::device_span<uint8_t const> partition_frame(std::size_t index) const;
};

/**
 * @brief Slice descriptor within a `KudoAssembleResult::shared_buffer`.
 */
struct KudoBufferSlice {
  uint8_t* data{nullptr};
  std::size_t size{0};
  std::size_t offset{0};
};

/**
 * @brief Zero-copy reassembly result holding a single contiguous `shared_buffer` and top-level
 * `cudf::column_view`s referencing 64-byte-aligned slices within `shared_buffer`.
 */
struct KudoAssembleResult {
  rmm::device_buffer shared_buffer{};
  std::vector<KudoBufferSlice> buffer_slices{};
  std::vector<std::unique_ptr<cudf::column_view>> column_views{};

  [[nodiscard]] cudf::table_view view() const;
};

/**
 * @brief Split `input` at `splits` and serialize all partitions directly in device memory in Kudo
 * `"KUD0"` columnar wire format (supporting fixed-width, decimals, `STRING`, `LIST`, `STRUCT`,
 * nested combinations, nulls, and sliced `column_view::offset() > 0`).
 */
[[nodiscard]] KudoSplitResult kudo_split(
  cudf::table_view const& input,
  std::span<cudf::size_type const> splits,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Assemble Kudo `"KUD0"` partitions from a single contiguous device buffer + device offsets
 * span into one shared contiguous allocation + zero-copy `column_views`.
 */
[[nodiscard]] KudoAssembleResult kudo_assemble(
  KudoTableMetadata const& metadata,
  cudf::device_span<uint8_t const> partitions,
  cudf::device_span<std::size_t const> partition_offsets,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Assemble `frames` (disjoint device-resident Kudo `"KUD0"` packet buffers such as
 * `GpuKudoPackedColumn` / UCX streaming frames) directly in 1 pass into a single shared contiguous
 * `rmm::device_buffer` + zero-copy `column_views`, eliminating intermediate `mergedDev`
 * concatenation allocations and D2D copies.
 */
[[nodiscard]] KudoAssembleResult kudo_assemble_frames(
  KudoTableMetadata const& metadata,
  std::span<cudf::device_span<uint8_t const> const> frames,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark

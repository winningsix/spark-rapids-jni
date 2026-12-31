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

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace cudf_spark {

/**
 * @brief Descriptor for one Snappy-compressed Parquet V1 page (plain or RLE/bit-packed dictionary)
 * decoded by `decode_packed_pages` / `decode_packed_pages_with_scratch`.
 */
struct PackedPageDescriptor {
  void const* compressed_ptr{nullptr};
  std::size_t compressed_bytes{0};
  std::size_t uncompressed_bytes{0};
  /// Output column destination buffer (`nullptr` for dictionary value pages).
  void* dst_ptr{nullptr};
  /// Fixed-width element size in bytes (`4` or `8`).
  int32_t element_width{4};
  /// Number of values in this page (or number of dictionary entries when `dst_ptr == nullptr`).
  int32_t num_values{0};
  /// Index of preceding dictionary page in the batch (`-1` for plain pages).
  int32_t dict_page_index{-1};
};

/**
 * @brief Parameters for Spark-compatible V1/V2 GPU `HybridBloom` filter construction and probing.
 */
struct HybridBloomParams {
  /// Spark serialized Bloom filter format version (`1` or `2`).
  int32_t version{2};
  /// Number of Murmur3 hash probes per key (`1 .. 16`).
  int32_t num_hashes{7};
  /// Total bit capacity (rounded up to a multiple of `64` bits).
  int64_t num_bits{65'536};
  /// V2 Bloom Murmur3 seed (`0` for V1).
  int32_t seed{0};
  /// Spark `xxhash64` key seed (`42` in Spark SQL).
  int64_t xxhash_seed{42};
};

/**
 * @brief Verify or initialize nvCOMP Snappy batched decompression support.
 *
 * `cudf_spark_lib` links directly against nvCOMP so this succeeds out-of-the-box without a JVM;
 * an optional shared-object path is accepted for JNI compatibility.
 */
[[nodiscard]] bool init_packed_pages_nvcomp(char const* optional_library_path = nullptr) noexcept;

/**
 * @brief Compute required device scratch bytes to decode `pages` via
 * `decode_packed_pages_with_scratch`. Returns `0` if `pages` fails structural validation.
 */
[[nodiscard]] std::size_t packed_pages_required_scratch_bytes(
  std::span<PackedPageDescriptor const> pages,
  cuda::stream_ref stream = cudf::get_default_stream()) noexcept;

/**
 * @brief Batched GPU Snappy decompression, RLE definition-level validation, and 4-/8-byte plain or
 * dictionary page unpacking using caller-provided device scratch memory.
 */
[[nodiscard]] bool decode_packed_pages_with_scratch(
  std::span<PackedPageDescriptor const> pages,
  void* d_scratch,
  std::size_t scratch_capacity,
  cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Batched GPU Snappy decompression and Parquet V1 page unpacking allocating temporary
 * device scratch automatically on the current device resource.
 */
[[nodiscard]] bool decode_packed_pages(
  std::span<PackedPageDescriptor const> pages,
  cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Compress raw host chunks into Snappy device buffers using batched nvCOMP Snappy (used by
 * native Parquet page encoders and unit tests).
 */
[[nodiscard]] std::vector<rmm::device_buffer> compress_snappy_host_chunks(
  std::span<std::span<uint8_t const> const> raw_chunks,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Host-side RLE / bit-packed Parquet dictionary index expander (`BMI2` accelerated on
 * x86-64 with portable scalar fallback).
 */
[[nodiscard]] bool expand_rle_dictionary_ids(std::span<uint8_t const> page_bytes,
                                             std::span<uint8_t> out_ids,
                                             int32_t num_rows,
                                             int32_t base_offset,
                                             int32_t num_entries) noexcept;

/**
 * @brief Host-side RLE / bit-packed Parquet dictionary index expander with inline byte-remap LUT
 * (`SSSE3` + `BMI2` accelerated on x86-64 with portable scalar fallback).
 */
[[nodiscard]] bool expand_rle_dictionary_ids_remap(std::span<uint8_t const> page_bytes,
                                                   std::span<uint8_t> out_ids,
                                                   int32_t num_rows,
                                                   std::span<uint8_t const> remap_table) noexcept;

/**
 * @brief Vectorized `int4` GPU kernel initializing unit-stride string offsets `[0, 1, ..., rows]`.
 */
void init_unit_string_offsets(int32_t* d_offsets,
                              int32_t num_rows,
                              cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Vectorized GPU kernel translating 1-byte dictionary indices in `d_chars` in place while
 * populating unit-stride string offsets `[0, 1, ..., rows]` in `d_offsets`.
 */
void unpack_byte_dictionary_strings(uint8_t* d_chars,
                                    int32_t* d_offsets,
                                    int32_t num_rows,
                                    std::span<uint8_t const> dictionary,
                                    cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Derive optimal Spark `HybridBloom` bit size and hash probe count from broadcast build row
 * count and total GPU VRAM.
 */
[[nodiscard]] HybridBloomParams compute_hybrid_bloom_params(
  int64_t num_rows,
  std::size_t total_vram_bytes = std::size_t{32} << 30,
  int32_t version              = 2) noexcept;

/**
 * @brief Compute Spark-compatible `INT64` `xxhash64` column (`seed = 42` default) over fixed-width
 * or `STRING` columns, respecting `column_view::offset()`.
 */
[[nodiscard]] std::unique_ptr<cudf::column> compute_spark_xxhash64(
  cudf::column_view const& input,
  int64_t seed                     = 42,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Build a Spark V1/V2 big-endian serialized GPU `HybridBloom` filter in 1 fused pass over
 * `build_keys` (hashing non-null keys in registers without materializing intermediate columns).
 */
[[nodiscard]] rmm::device_buffer hybrid_bloom_build(
  cudf::column_view const& build_keys,
  HybridBloomParams const& params  = HybridBloomParams{},
  bool keys_are_prehashed          = false,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Insert precomputed `INT64` hashes into an existing Spark V1/V2 serialized Bloom buffer.
 */
void hybrid_bloom_put_hashes(cudf::device_span<uint8_t> bloom_buffer,
                             cudf::column_view const& int64_hashes,
                             cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Probe a Spark V1/V2 serialized GPU `HybridBloom` filter in 1 fused pass over `probe_keys`,
 * returning a non-nullable `BOOL8` column where `NULL` input rows evaluate to `false`.
 */
[[nodiscard]] std::unique_ptr<cudf::column> hybrid_bloom_probe(
  cudf::device_span<uint8_t const> bloom_buffer,
  cudf::column_view const& probe_keys,
  int64_t xxhash_seed              = 42,
  bool keys_are_prehashed          = false,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

/**
 * @brief Scatter compacted two-stage `HybridBloom` probe hits back onto original row ordinals where
 * `parent_mask` is `true` (`HybridBloom.expand`), returning a non-nullable `BOOL8` column.
 */
[[nodiscard]] std::unique_ptr<cudf::column> hybrid_bloom_expand_mask(
  cudf::column_view const& parent_mask,
  cudf::column_view const& compacted_hits,
  cuda::stream_ref stream          = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark

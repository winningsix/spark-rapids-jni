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

#include <cudf/contiguous_split.hpp>
#include <cudf/packed_types.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf_spark/ops/batch.hpp>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace cudf_spark::ops {
// Unordered within a partition. offsets includes the terminal row count.
// The input handles are retained. Borrowed columns must outlive all partitions.
struct RoutedBatch {
  BatchView rows;
  std::vector<int> offsets;
  BatchView partition(int index) const;
};

/**
 * @brief Telemetry recorded by 1-pass direct target-column-layout shuffle packing and fallback
 * multi-pass partitioning.
 */
struct DirectPackStats {
  bool used_direct_layout{false};
  uint32_t h2d_uploads{0};
  uint32_t d2h_downloads{0};
  uint64_t hash_route_us{0};
  uint64_t scatter_pack_us{0};
};

/**
 * @brief Result of partitioning and packing a `cudf::table_view` into per-partition
 * `cudf::packed_table` buffers.
 */
struct DirectPackedPartitions {
  std::vector<cudf::packed_table> partitions{};
  std::vector<int32_t> row_counts{};
  DirectPackStats stats{};
};

class ShuffleRouter {
public:
  static constexpr int kMaxDirectPackColumns    = 16;
  static constexpr int kMaxDirectPackPartitions = 1'024;
  static constexpr int kDefaultDirectMinRows    = 32'768;

  // Fold 1..16 fields in order. Null fields leave the current seed unchanged.
  static rmm::device_uvector<int> hashes(BatchView const&, std::span<int const>, ExecContext&);
  static RoutedBatch hash(BatchView const&, std::span<int const>, int partitions, ExecContext&);
  // Sorted inclusive bounds, one column per key in key order, nulls first.
  static RoutedBatch range(BatchView const&, std::span<int const>, BatchView const& bounds,
                           ExecContext&);
  // Hash a Spark scalar key with seed 42. Null leaves the seed unchanged.
  static rmm::device_uvector<int> hashes(BatchView const&, int key, ExecContext&);
  static RoutedBatch hash(BatchView const&, int key, int partitions, ExecContext&);
  // Ascending integral keys, inclusive upper bounds. Nulls first.
  static RoutedBatch range(BatchView const&, int key, std::span<int64_t const> bounds,
                           ExecContext&);

  /**
   * @brief Check whether `input` qualifies for 1-pass direct scatter into final packed cuDF column
   * layout (`2..1024` partitions, `1..16` non-null fixed-width 4- or 8-byte columns, and at least
   * `min_rows` rows).
   */
  [[nodiscard]] static bool can_direct_pack(cudf::table_view const& input,
                                            int partitions,
                                            int min_rows = kDefaultDirectMinRows) noexcept;

  /**
   * @brief Partition `input` by Spark Murmur3 (`seed = 42`) on `key_cols` and scatter directly
   * into final 64-byte-aligned `cudf::packed_table` column buffers in 1 pass when eligible,
   * automatically falling back to `pack_partitions_multipass` otherwise.
   */
  static DirectPackedPartitions pack_partitions_direct(cudf::table_view const& input,
                                                       std::span<int const> key_cols,
                                                       int partitions,
                                                       ExecContext& ctx,
                                                       int min_rows = kDefaultDirectMinRows);

  /**
   * @brief Partition `input` using precomputed 32-bit Spark hashes via 1-pass direct scatter into
   * final `cudf::packed_table` column buffers when eligible, falling back to multi-pass
   * `cudf::partition` + `cudf::contiguous_split` otherwise.
   */
  static DirectPackedPartitions pack_partitions_direct_prehashed(
    cudf::table_view const& input,
    cudf::device_span<int32_t const> hashes,
    int partitions,
    ExecContext& ctx,
    int min_rows = kDefaultDirectMinRows);

  /**
   * @brief Multi-pass baseline (`Murmur3 -> pmod -> cudf::partition -> cudf::contiguous_split`)
   * used as fallback for variable-width/nullable tables and A/B throughput comparison.
   */
  static DirectPackedPartitions pack_partitions_multipass(cudf::table_view const& input,
                                                          std::span<int const> key_cols,
                                                          int partitions,
                                                          ExecContext& ctx);
};

struct ContiguousChunkFramer {
  // Pack one partition into a single transferable device allocation and host
  // metadata.
  static cudf::packed_columns pack(BatchView const&, ExecContext&);
};

struct CompactPartitionFramer {
  std::vector<uint8_t> metadata;
  std::vector<char> payload;
  size_t raw_size;
  std::vector<uint32_t> chunk_bytes; // empty for legacy single-block LZ4
  static CompactPartitionFramer encode(cudf::packed_columns const&, ExecContext&);
  cudf::packed_columns decode(ExecContext&) const;
};

/**
 * @brief Batched multi-partition LZ4wire bundle using a single coalesced H2D descriptor upload and
 * single coalesced D2H status/length/mode readback across all `64 KiB` chunks of all partitions.
 */
struct CoalescedLz4PartitionBatch {
  struct PartitionEntry {
    std::vector<uint8_t> metadata{};
    std::size_t raw_size{0};
    uint32_t first_block{0};
    uint32_t block_count{0};
  };

  std::vector<PartitionEntry> partitions{};
  std::vector<uint32_t> block_compressed_bytes{};
  std::vector<uint32_t> block_transform_modes{};
  std::vector<uint8_t> payload{};
  uint32_t h2d_descriptor_uploads{0};
  uint32_t d2h_status_downloads{0};

  static CoalescedLz4PartitionBatch encode(std::span<cudf::packed_table const> buckets,
                                           ExecContext& ctx,
                                           bool enable_word_delta = true);

  std::vector<cudf::packed_columns> decode(ExecContext& ctx) const;
};

} // namespace cudf_spark::ops

namespace cudf_spark {
using DirectPackStats            = ops::DirectPackStats;
using DirectPackedPartitions     = ops::DirectPackedPartitions;
using CoalescedLz4PartitionBatch = ops::CoalescedLz4PartitionBatch;
} // namespace cudf_spark

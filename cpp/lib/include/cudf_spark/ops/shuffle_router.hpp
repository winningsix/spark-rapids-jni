/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cudf/packed_types.hpp>
#include <cudf_spark/ops/batch.hpp>

namespace cudf_spark::ops {
// Unordered within a partition. offsets includes the terminal row count.
// The input handles are retained. Borrowed columns must outlive all partitions.
struct RoutedBatch {
  BatchView rows;
  std::vector<int> offsets;
  BatchView partition(int index) const;
};

class ShuffleRouter {
public:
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
} // namespace cudf_spark::ops

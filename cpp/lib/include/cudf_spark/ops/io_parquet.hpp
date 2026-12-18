/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cudf_spark/ops/batch.hpp>
#include <cudf/io/parquet.hpp>
#include <functional>

namespace cudf_spark::ops
{
struct ScanResult {
  std::vector<int> row_groups;
  // Indices relative to the surviving row groups. A zero match count means no rows.
  SelectionVector selection;
  int matches = 0;
  std::unique_ptr<cudf::table> filters, payload;
};

struct HybridParquetScan {
  // Single source. Preserve separate filter and payload projections.
  static ScanResult read(cudf::io::datasource&, cudf::ast::expression const&, ExecContext&);
};

// The callback receives one uncompressed V1 page in pinned host memory.
// Return a complete Brotli stream for that page.
using BrotliPageCodec = std::function<std::vector<uint8_t>(std::span<uint8_t const>)>;

class GpuParquetChunkedSink
{
 public:
  GpuParquetChunkedSink(cudf::io::compression_type, ExecContext&, BrotliPageCodec = {});
  void write(cudf::table_view);
  std::vector<char> close();

 private:
  std::vector<char> bytes;
  BrotliPageCodec codec;
  std::unique_ptr<cudf::io::chunked_parquet_writer> writer;
};
}  // namespace cudf_spark::ops

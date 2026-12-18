// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf/ast/expressions.hpp>
#include <cudf/io/types.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf_spark/data/batch_view.hpp>

#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace cudf_spark
{

struct ParquetField {
  std::string name;
  LogicalType type;
  int32_t field_id;
  bool dictionary{false};  ///< Return a dictionary handle for this string payload.
};

struct ParquetScanResult {
  BatchView payload;          ///< Already compacted. Never reapply selection to this batch.
  SelectionVector selection;  ///< Positions within concatenated surviving row groups.
  std::vector<cudf::size_type> row_groups;
  int64_t input_groups{}, after_stats{}, candidate_rows{};
  // One entry per payload column. For prefer_string_view, borrows the payload's
  // chars buffer. The corresponding flat column holds the validity mask.
  std::vector<std::shared_ptr<rmm::device_uvector<cudf::string_view>>> string_views;
};

class HybridParquetScan
{
 public:
  /// Predicate uses named references. Projected primitive fields must be disjoint
  /// from filter columns. Use payload.num_rows() for the selected count, as an
  /// empty SelectionVector also denotes identity on an empty batch.
  [[nodiscard]] ParquetScanResult read(std::string const& path,
                                       cudf::ast::expression const& predicate,
                                       std::span<ParquetField const> payload,
                                       ExecContext& ctx) const;
};

struct ParquetColumnStats {
  int32_t field_id{};
  int64_t values{}, nulls{}, nans{}, compressed_bytes{};
  // Iceberg bounds (minimal signed big-endian decimals, otherwise Parquet plain bytes without
  // length). Empty optional denotes no ordered values.
  std::optional<std::vector<uint8_t>> lower, upper;
};

// Called on a worker thread for each V1 page body. The page resides in
// pinned host memory and is valid for the call. Return a Brotli frame.
// The encoder must support concurrent calls. Brotli stages the uncompressed file
// in host memory until close. Snappy and ZSTD stream directly to the destination.
using BrotliPageEncoder = std::function<std::vector<uint8_t>(std::span<uint8_t const>)>;

class GpuParquetChunkedSink
{
 public:
  GpuParquetChunkedSink(std::string path, std::vector<ParquetField> schema,
                        cudf::io::compression_type codec, ExecContext& ctx,
                        BrotliPageEncoder encoder = {});
  ~GpuParquetChunkedSink();
  void write(BatchView const& batch);
  /// Explicit close is required to finish the file and surface callback
  /// failures.
  [[nodiscard]] std::vector<ParquetColumnStats> close();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace cudf_spark

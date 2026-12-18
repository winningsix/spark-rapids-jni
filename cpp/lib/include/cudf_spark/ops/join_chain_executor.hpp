// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf/table/table.hpp>

#include <cudf_spark/data/batch_view.hpp>

#include <optional>
#include <span>
#include <vector>

namespace cudf_spark {

/** Join an earlier table (0 = initial probe, 1 = first build, ...) to a new build. */
struct JoinStep {
  size_t probe_table;
  cudf::size_type probe_key;
  BatchView build;
  cudf::size_type build_key;
};

struct SparkBloomFilter {
  // Spark V1 wire format, including the 12-byte big-endian header.
  rmm::device_uvector<uint8_t> bytes;
};

struct BuildSideFilterStats {
  // No bounds for an empty or all-null selected build.
  std::optional<int64_t> min_key;
  std::optional<int64_t> max_key;
  // Sorted exact set. Disengaged above 64 distinct non-null keys.
  std::optional<std::vector<int64_t>> small_in_values;
  SparkBloomFilter bloom;
};

/** Summarize selected, non-null INT32 or INT64 keys as Spark longs.
 * bloom_words counts 64-bit words. Synchronizes to return host statistics.
 */
BuildSideFilterStats build_side_filter_stats(BatchView const& build,
                                             cudf::size_type key,
                                             int32_t bloom_words = 16384,
                                             int32_t hashes      = 5,
                                             ExecContext ctx     = {});

class JoinChainExecutor {
 public:
  /** SQL inner equijoins on matching flat INT32 or INT64 keys. Nulls never
   * match. Output order is unspecified. One physical row map per input,
   * in input order, with multiplicity preserved. No payload copies.
   * Selection IDs must index the physical view. An empty selection means all rows.
   */
  using RowMaps = std::vector<rmm::device_uvector<cudf::size_type>>;
  [[nodiscard]] RowMaps execute(BatchView const& probe,
                                std::span<JoinStep const> steps,
                                ExecContext ctx = {}) const;

  /** Gather all flat columns once, in input order, using maps from execute(). */
  [[nodiscard]] std::unique_ptr<cudf::table> materialize(BatchView const& probe,
                                                         std::span<JoinStep const> steps,
                                                         RowMaps const& maps,
                                                         ExecContext ctx = {}) const;
};

}  // namespace cudf_spark

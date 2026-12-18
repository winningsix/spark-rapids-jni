/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <array>
#include <cudf_spark/ops/batch.hpp>
namespace cudf_spark::ops {
// Spark BloomFilter V1: 4 hashes over sign-extended integral keys, big-endian
// bit array.
struct SparkBloomFilter {
  static constexpr int words = 8192;
  unsigned bits[words];
};
struct BuildSideFilterStats {
  int minimum, maximum, non_nulls, overflow;
  // Open addressing. UINT64_MAX denotes empty. The low 32 bits hold signed
  // values. Ignore this set when overflow is set.
  unsigned long long small_in_values[32];
  SparkBloomFilter bloom;
};
using DeviceStats = rmm::device_uvector<BuildSideFilterStats>;
// Produce one device record asynchronously, ignoring null keys.
DeviceStats build_filter_stats(BatchView const&, int key, ExecContext&);

// For composite and non-INT32 keys the filter domain is Spark hash(key...).
// Rows with any null field are excluded. Join equality always checks the
// original fields.
DeviceStats build_filter_stats(BatchView const&, std::span<int const>, ExecContext&);

struct JoinKeys {
  std::vector<int> columns;
  JoinKeys(int key) : columns{key} {}
  JoinKeys(std::initializer_list<int> keys) : columns(keys) {}
  JoinKeys(std::vector<int> keys) : columns(std::move(keys)) {}
};
struct JoinStep {
  int probe_table; // 0 is the initial input, 1 the first build side, etc.
  JoinKeys probe_key;
  BatchView build;
  JoinKeys build_key;
};
struct JoinResult {
  int count;
  std::vector<BatchView> sources;
  std::shared_ptr<rmm::device_uvector<int>> row_ids;
  std::vector<DeviceStats> filters;
  // Physical row IDs. Empty results have count zero and no selection.
  SelectionVector selection(int table) const;
};

class JoinChain {
public:
  // Inner equijoins on matching typed key tuples. Payloads remain in their
  // original columns.
  static JoinResult run(BatchView const&, std::span<JoinStep const>, ExecContext&);
  static MemoryEstimate estimate(int probe_rows, int build_rows);
};
} // namespace cudf_spark::ops

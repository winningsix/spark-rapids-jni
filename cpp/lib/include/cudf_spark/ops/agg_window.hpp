/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cudf_spark/ops/batch.hpp>
namespace cudf_spark::ops {
struct PartialSum {
  int first, second; // inline INT32 values for scalar and pair callers
  int null_mask;     // low bit denotes the last key, includes rolled-up fields
  int grouping_id;   // low bits identify rolled-up suffix
  int64_t sum;
  int non_nulls;      // zero denotes a null sum
  int representative; // physical input row for full-precision keys
};
struct PartialSums {
  rmm::device_uvector<PartialSum> rows;
  int count;
};
struct AggWindow {
  // Composite groups retain keys by physical row. Keep the input columns alive.
  // Measures and scores are INT32. Rollup emits every prefix for each base
  // group.
  static PartialSums rollup(BatchView const&, std::span<int const>, int value, ExecContext&);
  static PartialSums pre_join(BatchView const&, std::span<int const>, int value, ExecContext&);
  static BatchView top_k(BatchView const&, std::span<int const>, int score, int k, ExecContext&);
  static MemoryEstimate rollup_estimate(int rows, int key_count);
  // INT32 inputs, INT64 sum. Expand each distinct pair once, before final
  // merging.
  static PartialSums rollup(BatchView const&, int first, int second, int value, ExecContext&);
  static PartialSums pre_join(BatchView const&, int foreign_key, int value, ExecContext&);
  // Partial ROW_NUMBER limit by descending score, nulls last. Break ties by
  // logical row position. Results retain the original physical columns.
  static BatchView top_k(BatchView const&, int group, int score, int k, ExecContext&);
  static MemoryEstimate aggregate_estimate(int rows, bool rollup);
  static MemoryEstimate window_estimate(int rows, int k);
};
} // namespace cudf_spark::ops

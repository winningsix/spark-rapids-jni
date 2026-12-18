/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf_spark/data/batch_view.hpp>

#include <cstdint>
#include <vector>

namespace cudf_spark::ops {

enum class PartialOp : uint8_t { PRE_EXPAND, PRE_JOIN, WINDOW_TOP_K };

/**
 * A local reduction over 1..8 flat nullable INT32 keys and one flat INT64 value.
 * max_groups is an upper bound on distinct tuples (including nulls). Exceeding
 * it fails the stage without publishing incomplete groups.
 *
 * PRE_EXPAND groups by the full base tuple before generating grouping sets.
 * PRE_JOIN retains all surrogate keys needed by subsequent joins. The caller
 * must establish that the measure is additive and grouping preserves join
 * predicates. Both return keys in projection order, nullable SUM (legacy
 * wrapping arithmetic) and INT64 COUNT(value). Group order is unspecified.
 *
 * WINDOW_TOP_K implements partial ROW_NUMBER <= k (1..100). Order by value
 * descending, nulls last, then logical input position ascending. Returns an
 * unordered selection in physical coordinates, preserving existing selections
 * and repeated rows. No tie expansion for RANK or DENSE_RANK.
 */
struct PartialStage {
  PartialOp op;
  std::vector<cudf::size_type> keys;
  cudf::size_type value;
  cudf::size_type max_groups;
  cudf::size_type k{0};
};

/// Exact device workspace request, excluding input, returned columns and allocator
/// metadata. Output bytes are an upper bound based on the supplied group limit.
struct ScratchEstimator {
  [[nodiscard]] MemoryEstimate operator()(PartialStage const& stage, cudf::size_type rows) const;
};

/// Run one stage on ctx.stream. Honors the context reservation hook.
[[nodiscard]] BatchView execute_partial(BatchView const& input,
                                        PartialStage const& stage,
                                        ExecContext& ctx);

}  // namespace cudf_spark::ops

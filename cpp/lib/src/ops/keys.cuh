/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cudf_spark/ops/batch.hpp>
#include <cudf/utilities/error.hpp>
namespace cudf_spark::ops::detail
{
struct IntColumn {
  int const* data;
  uint32_t const* valid;
  int offset;
  __device__ bool present(int row) const
  {
    auto bit = offset + row;
    return !valid || ((valid[bit / 32] >> (bit % 32)) & 1);
  }
};
inline IntColumn int_column(BatchView const& b, int i)
{
  CUDF_EXPECTS(i >= 0 && i < b.num_columns(), "Missing column");
  auto const& h = b.columns()[i];
  auto v = h.flat_view();
  CUDF_EXPECTS(h.encoding() == ColumnEncoding::FLAT && v.type().id() == cudf::type_id::INT32 &&
                   v.size() == b.physical_base_rows(),
               "Expected flat INT32");
  return {v.data<int>(), v.null_mask(), v.offset()};
}
constexpr int threads = 256;
inline int blocks(int n)
{
  return 1 + (n - 1) / threads;
}
__device__ inline int physical(int const* ids, int i)
{
  return ids ? ids[i] : i;
}
}  // namespace cudf_spark::ops::detail

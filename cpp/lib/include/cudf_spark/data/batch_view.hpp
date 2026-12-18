/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf_spark/data/column_handle.hpp>
#include <cudf_spark/runtime/exec_context.hpp>

#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace cudf_spark {

struct SelectionVector {
  cudf::device_span<cudf::size_type const> indices{};
  std::shared_ptr<rmm::device_uvector<cudf::size_type>> owner{};

  [[nodiscard]] bool is_trivial() const noexcept { return indices.empty(); }
  [[nodiscard]] cudf::size_type size(cudf::size_type base_rows) const noexcept
  {
    return indices.empty() ? base_rows : static_cast<cudf::size_type>(indices.size());
  }
};

struct ActiveRowMask {
  cudf::bitmask_type const* bitmask{nullptr};
  cudf::size_type num_rows{0};
  bool all_active{true};
};

class BatchView {
 public:
  BatchView() = default;

  BatchView(cudf::size_type base_rows,
            std::vector<ColumnHandle> columns,
            SelectionVector selection = {})
    : base_rows_{base_rows}, selection_{std::move(selection)}, columns_{std::move(columns)}
  {
  }

  [[nodiscard]] cudf::size_type num_rows() const noexcept { return selection_.size(base_rows_); }
  [[nodiscard]] cudf::size_type physical_base_rows() const noexcept { return base_rows_; }
  [[nodiscard]] double selectivity() const noexcept
  {
    return base_rows_ <= 0 ? 1.0
                           : static_cast<double>(num_rows()) / static_cast<double>(base_rows_);
  }

  [[nodiscard]] SelectionVector const& selection() const noexcept { return selection_; }
  [[nodiscard]] std::span<ColumnHandle const> columns() const noexcept { return columns_; }
  [[nodiscard]] cudf::size_type num_columns() const noexcept
  {
    return static_cast<cudf::size_type>(columns_.size());
  }

  [[nodiscard]] BatchView with_selection(SelectionVector next_sel) const
  {
    return BatchView{base_rows_, columns_, std::move(next_sel)};
  }

  [[nodiscard]] BatchView compact(ExecContext& ctx) const;

 private:
  cudf::size_type base_rows_{0};
  SelectionVector selection_{};
  std::vector<ColumnHandle> columns_{};
};

}  // namespace cudf_spark

/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cudf_spark/data/logical_type.hpp>
#include <cudf_spark/runtime/exec_context.hpp>

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/span.hpp>

#include <cstdint>
#include <memory>
#include <utility>

namespace cudf_spark {

enum class ColumnEncoding : uint8_t {
  FLAT       = 0,
  CONSTANT   = 1,
  DICTIONARY = 2,
  DEFERRED   = 3,
};

enum class TriState : int8_t {
  UNKNOWN   = -1,
  FALSE_VAL = 0,
  TRUE_VAL  = 1,
};

struct ColumnStatsCache {
  TriState known_no_nulls{TriState::UNKNOWN};
  int64_t cached_null_count{-1};
  int64_t cached_chars_bytes{-1};
};

class ColumnHandle;

class DeferredColumnLoader {
 public:
  virtual ~DeferredColumnLoader() = default;
  virtual ColumnHandle load(cudf::device_span<cudf::size_type const> sel, ExecContext& ctx) = 0;
};

class ColumnHandle {
 public:
  ColumnHandle() = default;

  static ColumnHandle from_flat(LogicalType type,
                                cudf::column_view view,
                                ColumnStatsCache stats       = {},
                                std::shared_ptr<void> owner  = nullptr)
  {
    ColumnHandle h;
    h.type_           = std::move(type);
    h.encoding_       = ColumnEncoding::FLAT;
    h.num_rows_       = view.size();
    h.stats_          = stats;
    h.view_           = view;
    h.lifetime_owner_ = std::move(owner);
    return h;
  }

  static ColumnHandle from_owned_column(LogicalType type,
                                        std::unique_ptr<cudf::column> col,
                                        ColumnStatsCache stats = {})
  {
    auto shared = std::shared_ptr<cudf::column>(std::move(col));
    auto view   = shared->view();
    return from_flat(std::move(type), view, stats, std::move(shared));
  }

  static ColumnHandle from_constant(LogicalType type,
                                    std::shared_ptr<cudf::scalar const> scalar,
                                    cudf::size_type num_rows)
  {
    ColumnHandle h;
    h.type_         = std::move(type);
    h.encoding_     = ColumnEncoding::CONSTANT;
    h.num_rows_     = num_rows;
    h.const_scalar_ = std::move(scalar);
    return h;
  }

  static ColumnHandle from_dictionary(LogicalType type,
                                      cudf::column_view indices,
                                      std::shared_ptr<ColumnHandle const> keys,
                                      ColumnStatsCache stats      = {},
                                      std::shared_ptr<void> owner = nullptr)
  {
    ColumnHandle h;
    h.type_           = std::move(type);
    h.encoding_       = ColumnEncoding::DICTIONARY;
    h.num_rows_       = indices.size();
    h.stats_          = stats;
    h.view_           = indices;
    h.dict_keys_      = std::move(keys);
    h.lifetime_owner_ = std::move(owner);
    return h;
  }

  static ColumnHandle from_deferred(LogicalType type,
                                    cudf::size_type num_rows,
                                    std::shared_ptr<DeferredColumnLoader> loader,
                                    ColumnStatsCache stats = {})
  {
    ColumnHandle h;
    h.type_     = std::move(type);
    h.encoding_ = ColumnEncoding::DEFERRED;
    h.num_rows_ = num_rows;
    h.stats_    = stats;
    h.deferred_ = std::move(loader);
    return h;
  }

  [[nodiscard]] LogicalType const& logical_type() const noexcept { return type_; }
  [[nodiscard]] ColumnEncoding encoding() const noexcept { return encoding_; }
  [[nodiscard]] cudf::size_type size() const noexcept { return num_rows_; }
  [[nodiscard]] ColumnStatsCache const& stats() const noexcept { return stats_; }

  [[nodiscard]] bool has_known_no_nulls() const noexcept
  {
    return stats_.known_no_nulls == TriState::TRUE_VAL || stats_.cached_null_count == 0;
  }

  [[nodiscard]] cudf::column_view flat_view() const noexcept { return view_; }
  [[nodiscard]] cudf::scalar const& constant_scalar() const { return *const_scalar_; }
  [[nodiscard]] cudf::column_view dict_indices() const noexcept { return view_; }
  [[nodiscard]] ColumnHandle const& dict_values() const { return *dict_keys_; }
  [[nodiscard]] DeferredColumnLoader* deferred_loader() const noexcept { return deferred_.get(); }
  [[nodiscard]] std::shared_ptr<void> const& lifetime_owner() const noexcept
  {
    return lifetime_owner_;
  }

  [[nodiscard]] ColumnHandle materialize_flat(
    cudf::device_span<cudf::size_type const> optional_sel, ExecContext& ctx) const;

 private:
  LogicalType type_{};
  ColumnEncoding encoding_{ColumnEncoding::FLAT};
  cudf::size_type num_rows_{0};
  ColumnStatsCache stats_{};
  cudf::column_view view_{};
  std::shared_ptr<void> lifetime_owner_{};
  std::shared_ptr<cudf::scalar const> const_scalar_{};
  std::shared_ptr<ColumnHandle const> dict_keys_{};
  std::shared_ptr<DeferredColumnLoader> deferred_{};
};

}  // namespace cudf_spark

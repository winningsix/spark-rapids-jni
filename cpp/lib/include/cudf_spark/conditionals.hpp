// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <span>
#include <stdexcept>

#if __has_include(<cudf_spark/data/batch_view.hpp>)
#include <cudf_spark/data/batch_view.hpp>
#endif

namespace cudf_spark::conditionals {

enum class Mode { LEGACY, ANSI, TRY };

/// The active bitmap starts at logical row zero, independent of input slices.
/// A null pointer enables all rows. Inactive rows always produce null.
struct Options {
  cudf::bitmask_type const* active{};
  Mode mode                         = Mode::LEGACY;
  cuda::stream_ref stream         = cudf::get_default_stream();
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref();
};

/// Borrowed input. Keep buffers and scalars alive until the stream completes.
/// Errors are an optional bitmap of deferred child failures, indexed by logical
/// row. LEGACY uses the supplied fallback value, TRY sees null, and ANSI throws
/// exception_with_row_index for the first active row that reads a failed child.
struct Input {
  explicit Input(cudf::column_view view);
  Input(cudf::scalar const& constant, cudf::size_type rows);
  Input(cudf::column_view indices, cudf::column_view keys);

  [[nodiscard]] cudf::data_type type() const { return scalar ? scalar->type() : values.type(); }

  cudf::column_view values{};
  cudf::column_view indices{};
  cudf::scalar const* scalar{};
  cudf::size_type size;
  cudf::bitmask_type const* errors{};
};

#if __has_include(<cudf_spark/data/batch_view.hpp>)
/// Adapt shared runtime handles without expanding constants or decoding dictionaries.
/// String inputs use views of the original UTF-8 buffers.
inline Input input(ColumnHandle const& column) {
  auto result = [&]() -> Input {
    switch (column.encoding()) {
      case ColumnEncoding::FLAT: return Input{column.flat_view()};
      case ColumnEncoding::CONSTANT: return Input{column.constant_scalar(), column.size()};
      case ColumnEncoding::DICTIONARY:
        if (column.dict_values().encoding() == ColumnEncoding::FLAT) {
          return Input{column.dict_indices(), column.dict_values().flat_view()};
        }
        break;
      default: break;
    }
    throw std::invalid_argument("Expected flat, constant or dictionary with flat keys");
  }();
  LogicalType const& type = column.logical_type();
  if (type.to_physical_cudf_type() != result.type()) {
    throw std::invalid_argument("Logical and physical input types disagree");
  }
  return result;
}

inline Options options(ExecContext const& ctx, ActiveRowMask mask, cudf::size_type rows) {
  if (!mask.all_active && (!mask.bitmask || mask.num_rows != rows)) {
    throw std::invalid_argument("Invalid active row mask");
  }
  auto mode = ctx.default_eval_mode == EvalMode::ANSI  ? Mode::ANSI
              : ctx.default_eval_mode == EvalMode::TRY ? Mode::TRY
                                                       : Mode::LEGACY;
  return {mask.all_active ? nullptr : mask.bitmask, mode, ctx.stream, ctx.mr};
}
#endif

enum class Predicate {
  EQUAL,
  NOT_EQUAL,
  LESS,
  LESS_EQUAL,
  GREATER,
  GREATER_EQUAL,
  EQUAL_NULL_SAFE
};
enum class Shift { LEFT, RIGHT, UNSIGNED_RIGHT };

/// Comparison and selection operands must already have the same resolved
/// Spark type (including decimal scale). Results are decoded flat columns.
std::unique_ptr<cudf::column> compare(Input const& lhs, Input const& rhs, Predicate op,
                                      Options options = {});
std::unique_ptr<cudf::column> is_nan(Input const& value, Options options = {});

/// Spark promotes bytes and shorts to INT32. Distances are signed integers
/// masked to the low five (INT32) or six (INT64) bits in every mode.
std::unique_ptr<cudf::column> shift(Input const& value, Input const& distance, Shift op,
                                    Options options = {});

/// The optional final value is ELSE. A null predicate behaves like false.
/// Only the first matching value is evaluated, even when that value is null.
std::unique_ptr<cudf::column> case_when(std::span<Input const> predicates,
                                        std::span<Input const> values, Options options = {});
std::unique_ptr<cudf::column> if_then(Input const& predicate, Input const& yes, Input const& no,
                                      Options options = {});
std::unique_ptr<cudf::column> coalesce(std::span<Input const> values, Options options = {});

/// SQL IN with three-valued logic. An empty list returns false, including for null.
std::unique_ptr<cudf::column> in_list(Input const& value, std::span<Input const> candidates,
                                      Options options = {});

}  // namespace cudf_spark::conditionals

#ifdef __CUDACC__
#include <cuda/std/cmath>
#include <cuda/std/type_traits>

namespace cudf_spark::conditionals::row {

template <typename T>
struct Cell {
  T value{};
  bool valid{};
};

template <typename T>
__device__ inline int order(T x, T y) {
  if constexpr (cuda::std::is_floating_point_v<T>) {
    bool const a = cuda::std::isnan(x);
    bool const b = cuda::std::isnan(y);
    if (a || b) { return int(a) - int(b); }
  }
  return int(x > y) - int(x < y);
}

template <typename T>
__device__ inline Cell<bool> compare(Cell<T> x, Cell<T> y, Predicate op) {
  if (!x.valid || !y.valid) {
    return op == Predicate::EQUAL_NULL_SAFE ? Cell<bool>{x.valid == y.valid, true} : Cell<bool>{};
  }
  auto const c = order(x.value, y.value);
  switch (op) {
    case Predicate::EQUAL:
    case Predicate::EQUAL_NULL_SAFE: return {c == 0, true};
    case Predicate::NOT_EQUAL: return {c != 0, true};
    case Predicate::LESS: return {c < 0, true};
    case Predicate::LESS_EQUAL: return {c <= 0, true};
    case Predicate::GREATER: return {c > 0, true};
    case Predicate::GREATER_EQUAL: return {c >= 0, true};
  }
  return {};
}

template <typename T>
__device__ inline T shift(T value, int32_t distance, Shift op) {
  static_assert(cuda::std::is_same_v<T, int32_t> || cuda::std::is_same_v<T, int64_t>);
  auto const bits = static_cast<cuda::std::make_unsigned_t<T>>(value);
  auto const n    = static_cast<unsigned>(distance) & (8 * sizeof(T) - 1);
  if (op == Shift::LEFT) { return static_cast<T>(bits << n); }
  if (op == Shift::UNSIGNED_RIGHT) { return static_cast<T>(bits >> n); }
  return value >> n;
}

// Lazy readers let fused callers avoid evaluating unselected expressions.
template <typename Test, typename Read>
__device__ inline auto case_when(int count, Test test, Read read) {
  for (int i = 0; i < count; ++i) {
    auto const p = test(i);
    if (p.valid && p.value) { return read(i); }
  }
  return read(count);
}

template <typename Read>
__device__ inline auto coalesce(int count, Read read) {
  for (int i = 0; i < count; ++i) {
    auto x = read(i);
    if (x.valid) { return x; }
  }
  return decltype(read(0)){};
}

template <typename T, typename Read>
__device__ inline Cell<bool> in_list(Cell<T> x, int count, Read read) {
  if (count == 0) { return {false, true}; }
  if (!x.valid) { return {}; }
  bool valid = true;
  for (int i = 0; i < count; ++i) {
    auto const y = read(i);
    if (!y.valid) {
      valid = false;
    } else if (order(x.value, y.value) == 0) {
      return {true, true};
    }
  }
  return {false, valid};
}

}  // namespace cudf_spark::conditionals::row
#endif

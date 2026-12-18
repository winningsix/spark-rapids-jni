// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf/column/column.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf_spark/exception_with_row_index.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

namespace cudf_spark_jni {

enum class EvalMode { LEGACY, ANSI, TRY };

/// Decimal scale follows libcudf (e.g. -2 for hundredths). Zero precision selects
/// the maximum Spark precision for that storage width (9, 18 or 38).
struct LogicalType {
  cudf::data_type type;
  int precision = 0;
};

/// Device bitset in logical row order. Missing bits pointer means all rows active.
struct ActiveRowMask {
  cudf::bitmask_type const* bits = nullptr;
  cudf::size_type offset = 0;
};

struct ExecContext {
  cuda::stream_ref stream = cudf::get_default_stream();
  cuda::mr::device_resource_ref mr = cudf::get_current_device_resource_ref();
};

/// Device-resident byte span. A null pointer denotes SQL null even for zero length.
struct StringView {
  char const* data;
  cudf::size_type bytes;
};

/// Non-owning input. Retain backing allocations until stream work completes.
/// For STRING_VIEW, input offset is measured in StringView entries.
struct ColumnHandle {
  enum class Encoding { FLAT, CONSTANT, DICTIONARY, STRING_VIEW };
  Encoding encoding;
  cudf::column_view values;
  cudf::size_type size;
  StringView const* strings = nullptr;
  cudf::column_view indices{};
  cudf::size_type offset = 0;

  explicit ColumnHandle(cudf::column_view const& input)
      : encoding(input.type().id() == cudf::type_id::DICTIONARY32 ? Encoding::DICTIONARY
                                                                  : Encoding::FLAT),
        values(input),
        size(input.size())
  {
  }

  ColumnHandle(StringView const* input, cudf::size_type count, cudf::size_type start = 0)
      : encoding(Encoding::STRING_VIEW), size(count), strings(input), offset(start)
  {
  }

  /// Broadcast a single (possibly sliced or null) row.
  static ColumnHandle constant(cudf::column_view const& input, cudf::size_type count)
  {
    if (input.size() != 1) {
      throw std::invalid_argument("Expected a single constant row");
    }
    ColumnHandle result(input);
    result.encoding = Encoding::CONSTANT;
    result.size = count;
    return result;
  }
};

/// Cast signed integers, floating point, fixed point and strings.
/// Inactive rows are null. ANSI failures report the first active zero-based
/// logical row relative to the slice. TRY returns null on failure.
std::unique_ptr<cudf::column> cast(ColumnHandle const& input, LogicalType target,
                                   EvalMode mode = EvalMode::LEGACY, ActiveRowMask active = {},
                                   ExecContext ctx = {});

}  // namespace cudf_spark_jni

// The standalone package can also be consumed without the batch runtime.
#if __has_include(<cudf_spark/data/batch_view.hpp>)
#include <cudf/column/column_factories.hpp>
#include <cudf_spark/data/batch_view.hpp>

namespace cudf_spark {
namespace cast_support {
template <typename F>
auto with_input(ColumnHandle const& input, ActiveRowMask active, ExecContext const& ctx, F fn)
{
  using View = cudf_spark_jni::ColumnHandle;
  if (!active.all_active && (active.num_rows != input.size() || !active.bitmask)) {
    throw std::invalid_argument("Invalid active row mask");
  }
  cudf_spark_jni::ActiveRowMask mask{active.all_active ? nullptr : active.bitmask};
  cudf_spark_jni::ExecContext context{ctx.stream, ctx.mr};
  switch (input.encoding()) {
    case ColumnEncoding::FLAT:
      return fn(View{input.flat_view()}, mask, context);
    case ColumnEncoding::CONSTANT: {
      auto one = cudf::make_column_from_scalar(input.constant_scalar(), 1, ctx.stream, ctx.mr);
      return fn(View::constant(one->view(), input.size()), mask, context);
    }
    case ColumnEncoding::DICTIONARY: {
      if (input.dict_values().encoding() != ColumnEncoding::FLAT) {
        throw std::invalid_argument("Expected flat dictionary keys");
      }
      View view{input.dict_values().flat_view()};
      view.encoding = View::Encoding::DICTIONARY;
      view.indices = input.dict_indices();
      view.size = input.size();
      return fn(view, mask, context);
    }
    default:
      throw std::invalid_argument("Materialize deferred columns before evaluation");
  }
}
}  // namespace cast_support

inline std::unique_ptr<cudf::column> cast(ColumnHandle const& input, LogicalType const& target,
                                          EvalMode mode, ActiveRowMask active = {},
                                          ExecContext const& ctx = {})
{
  return cast_support::with_input(
      input, active, ctx, [&](auto const& view, auto mask, auto context) {
        return cudf_spark_jni::cast(view, {target.to_physical_cudf_type(), target.precision},
                                    static_cast<cudf_spark_jni::EvalMode>(mode), mask, context);
      });
}
}  // namespace cudf_spark
#endif

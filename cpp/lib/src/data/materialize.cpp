/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/replace.hpp>
#include <cudf/table/table.hpp>

#include <cudf_spark/data/batch_view.hpp>

namespace cudf_spark {
namespace {
std::unique_ptr<cudf::column> take(cudf::column_view input, cudf::column_view map, ExecContext& ctx)
{
  auto table = cudf::gather(cudf::table_view{{input}},
                            map,
                            cudf::out_of_bounds_policy::NULLIFY,
                            cudf::negative_index_policy::NOT_ALLOWED,
                            ctx.stream,
                            ctx.mr);
  return std::move(table->release().front());
}
}  // namespace

ColumnHandle ColumnHandle::materialize_flat(cudf::device_span<cudf::size_type const> sel,
                                            ExecContext& ctx) const
{
  CUDF_EXPECTS(sel.size() <= INT32_MAX, "Selection exceeds column size limit");
  auto const rows = sel.empty() ? size() : static_cast<cudf::size_type>(sel.size());
  switch (encoding_) {
    case ColumnEncoding::FLAT:
      if (sel.empty()) return *this;
      return from_owned_column(type_, take(view_, cudf::column_view{sel}, ctx));
    case ColumnEncoding::CONSTANT:
      CUDF_EXPECTS(const_scalar_, "Missing constant");
      return from_owned_column(
        type_, cudf::make_column_from_scalar(*const_scalar_, rows, ctx.stream, ctx.mr));
    case ColumnEncoding::DICTIONARY: {
      CUDF_EXPECTS(dict_keys_ && view_.type().id() == cudf::type_id::INT32,
                   "Expected dictionary with INT32 indices");
      auto keys     = dict_keys_->materialize_flat({}, ctx);
      auto selected = sel.empty() ? nullptr : take(view_, cudf::column_view{sel}, ctx);
      auto map      = selected ? selected->view() : view_;
      // A null index must never read a key, even when its payload looks valid.
      if (map.has_nulls()) {
        cudf::numeric_scalar<int32_t> sentinel{keys.size(), true, ctx.stream, ctx.mr};
        selected = cudf::replace_nulls(map, sentinel, ctx.stream, ctx.mr);
        map      = selected->view();
      }
      return from_owned_column(type_, take(keys.flat_view(), map, ctx));
    }
    case ColumnEncoding::DEFERRED: {
      CUDF_EXPECTS(deferred_, "Missing loader");
      auto result = deferred_->load(sel, ctx);
      CUDF_EXPECTS(result.encoding() != ColumnEncoding::DEFERRED && result.size() == rows,
                   "Loader must resolve exactly the requested rows");
      if (ctx.telemetry && !sel.empty()) ++ctx.telemetry->deferred_gathers_saved;
      return result.materialize_flat({}, ctx);
    }
  }
  CUDF_FAIL("Unknown encoding");
}

BatchView BatchView::compact(ExecContext& ctx) const
{
  std::vector<ColumnHandle> output;
  output.reserve(columns_.size());
  for (auto const& col : columns_) {
    CUDF_EXPECTS(col.size() == base_rows_, "Batch column size mismatch");
    output.push_back(col.materialize_flat(selection_.indices, ctx));
  }
  if (ctx.telemetry) {
    ctx.telemetry->rows_in += base_rows_;
    ctx.telemetry->rows_out += num_rows();
  }
  return {num_rows(), std::move(output)};
}
}  // namespace cudf_spark

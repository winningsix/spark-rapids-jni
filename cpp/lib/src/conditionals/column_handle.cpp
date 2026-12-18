// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

#include <cudf_spark/conditionals.hpp>

#include <cudf/dictionary/dictionary_column_view.hpp>

namespace cudf_spark::conditionals {

Input::Input(cudf::column_view view) : values(view), size(view.size()) {
  if (view.type().id() == cudf::type_id::DICTIONARY32) {
    cudf::dictionary_column_view dict{view};
    indices = dict.get_indices_annotated();
    values  = dict.keys();
  }
}

Input::Input(cudf::scalar const& constant, cudf::size_type rows) : scalar(&constant), size(rows) {
  if (rows < 0) { throw std::invalid_argument("Negative broadcast size"); }
}

Input::Input(cudf::column_view ids, cudf::column_view keys)
    : values(keys), indices(ids), size(ids.size()) {
  if (ids.type().id() != cudf::type_id::INT32) {
    throw std::invalid_argument("Expected INT32 dictionary indices");
  }
}

}  // namespace cudf_spark::conditionals

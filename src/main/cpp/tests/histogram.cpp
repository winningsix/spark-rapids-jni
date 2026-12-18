/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "histogram.hpp"

#include <cudf_test/base_fixture.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>

namespace {
struct HistogramTest : cudf::test::BaseFixture {};

TEST_F(HistogramTest, EmptyInputPreservesValueAndFrequencyTypes)
{
  auto values      = cudf::make_empty_column(cudf::type_id::STRING);
  auto frequencies = cudf::make_empty_column(cudf::type_id::INT64);
  for (bool lists : {false, true}) {
    auto result = cudf_spark_jni::create_histogram_if_valid(*values, *frequencies, lists);
    ASSERT_EQ(result->size(), 0);
    auto entries = lists ? cudf::lists_column_view{result->view()}.child() : result->view();
    ASSERT_EQ(entries.type().id(), cudf::type_id::STRUCT);
    ASSERT_EQ(entries.num_children(), 2);
    EXPECT_EQ(entries.child(0).type(), values->type());
    EXPECT_EQ(entries.child(1).type(), frequencies->type());
  }
}
}  // namespace

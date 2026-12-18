/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cudf_spark/data/column_handle.hpp>

struct ArrowSchema;
struct ArrowDeviceArray;

namespace cudf_spark {
// Caller supplies empty output structs and releases both independently.
// Borrowed source buffers without a lifetime_owner must outlive all exported
// views.
void export_device(ColumnHandle const& source,
                   ArrowSchema& schema,
                   ArrowDeviceArray& array,
                   ExecContext& ctx);
// Consumes the array on success. The schema is borrowed for this call only.
// Finish work on borrowed device buffers before dropping the last handle.
ColumnHandle import_device(ArrowSchema const& schema, ArrowDeviceArray& array, ExecContext& ctx);
}  // namespace cudf_spark

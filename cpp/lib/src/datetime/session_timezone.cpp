/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_spark/expr/scalars.hpp>

#include <chrono>

namespace cudf_spark {
SessionTimeZone::SessionTimeZone(std::string_view name)
{
  using namespace std::chrono;
  auto zone          = locate_zone(name);
  sys_seconds cursor = sys_days{year{1} / January / 1};
  auto end           = sys_days{year{10000} / January / 1};
  while (cursor < end) {
    auto info      = zone->get_info(cursor);
    int64_t offset = duration_cast<microseconds>(info.offset).count();
    if (entries_.empty() || entries_.back().offset_micros != offset)
      entries_.push_back({duration_cast<microseconds>(cursor.time_since_epoch()).count(), offset});
    CUDF_EXPECTS(info.end > cursor, "Invalid zone transition");
    cursor = info.end;
  }
}
}  // namespace cudf_spark

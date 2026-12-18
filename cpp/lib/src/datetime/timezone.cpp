// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include <cudf_spark/datetime.hpp>
#include <cudf/utilities/error.hpp>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cudf_spark
{
TimeZoneTable::TimeZoneTable(int32_t initial, std::span<ZoneTransition const> transitions,
                             ExecContext& ctx)
    : initial_(initial), entries_(transitions.size(), ctx.stream, ctx.mr)
{
  constexpr int32_t limit = 18 * 3600;
  if (initial < -limit || initial > limit || transitions.size() > INT32_MAX) {
    throw std::invalid_argument("Invalid initial zone offset or transition count");
  }
  std::vector<Entry> host;
  host.reserve(transitions.size());
  auto previous = initial;
  for (auto [utc, after] : transitions) {
    if (utc < INT64_MIN + limit || utc > INT64_MAX - limit || after < -limit || after > limit)
      throw std::invalid_argument("Invalid zone transition");
    // Apply the earlier offset throughout a local overlap or gap, as in timezones.cu.
    auto local = utc + std::max(previous, after);
    if (!host.empty() && (host.back().utc_seconds >= utc || host.back().local_seconds >= local))
      throw std::invalid_argument("Unordered zone transitions");
    host.push_back({utc, local, after});
    previous = after;
  }
  if (!host.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(entries_.data(), host.data(), host.size() * sizeof(Entry),
                                  cudaMemcpyHostToDevice, ctx.stream.get()));
    ctx.stream.sync();
  }
}
}  // namespace cudf_spark

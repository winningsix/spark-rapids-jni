/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cudf_spark {

/**
 * @brief Device scratch and output memory footprint estimate in bytes.
 */
struct ScratchEstimate {
  std::size_t min_scratch_bytes{0};
  std::size_t optimal_scratch_bytes{0};
  std::size_t estimated_output_bytes{0};
};

/**
 * @brief Analytical scratch memory estimator modeling coexisting live device buffers across
 * decode, broadcast/hash join gather, projection, and partial aggregation stages.
 */
struct ScratchEstimator {
  static std::size_t add(std::size_t lhs, std::size_t rhs)
  {
    if (lhs > std::numeric_limits<std::size_t>::max() - rhs) {
      throw std::overflow_error("scratch byte count");
    }
    return lhs + rhs;
  }

  static std::size_t mul(std::size_t count, std::size_t width)
  {
    if (width != 0 && count > std::numeric_limits<std::size_t>::max() / width) {
      throw std::overflow_error("scratch row count");
    }
    return count * width;
  }

  static std::size_t aligned(std::size_t bytes) { return add(bytes, 255) & ~std::size_t{255}; }

  static std::size_t aligned_column(std::size_t rows, std::size_t width)
  {
    return add(aligned(mul(rows, width)), mul(add(rows, 511) / 512, 64));
  }

  static std::size_t column(std::size_t rows, std::size_t width)
  {
    return add(mul(rows, width), mul(add(rows, 511) / 512, 64));
  }

  struct Shape {
    bool join{false};
    bool aggregate{false};
    std::vector<std::size_t> projected{};
    std::vector<std::size_t> state{};
    std::size_t sets{1};
    std::vector<std::size_t> broadcast{};
  };

  static ScratchEstimate plan(Shape const& shape,
                              std::size_t bytes,
                              std::size_t rows,
                              std::size_t encoded)
  {
    auto const table_bytes = [bytes, rows](std::vector<std::size_t> const& widths) -> std::size_t {
      if (widths.empty()) { return bytes; }
      std::size_t total = 0;
      for (std::size_t const width : widths) {
        total = add(total, column(rows, width));
      }
      return total;
    };

    std::size_t stage  = add(encoded, add(bytes, bytes));
    std::size_t joined = bytes;
    if (shape.join) {
      std::size_t const gather_maps = mul(rows, 2 * sizeof(int32_t));
      if (!shape.broadcast.empty()) { joined = add(bytes, table_bytes(shape.broadcast)); }
      stage = std::max(stage, add(bytes, add(gather_maps, add(joined, joined))));
    }

    std::size_t output = joined;
    if (shape.aggregate) {
      std::size_t const projection = table_bytes(shape.projected);
      std::size_t const state_size = table_bytes(shape.state);
      std::size_t const slots      = mul(rows, sizeof(int32_t) + sizeof(uint32_t));
      if (!shape.broadcast.empty() && !shape.projected.empty()) {
        std::size_t const project_peak = add(add(joined, joined), projection);
        std::size_t const group_peak =
          add(joined, add(add(projection, projection), add(slots, state_size)));
        stage = std::max({stage, project_peak, group_peak});
      } else {
        stage = std::max(stage, add(add(bytes, projection), add(slots, add(state_size, state_size))));
      }
      output = mul(state_size, shape.sets);
    }

    stage = std::max<std::size_t>(stage, 1);
    return {stage, stage, output};
  }

  static ScratchEstimate estimate(std::size_t input,
                                  std::size_t rows  = 0,
                                  std::size_t wire  = 0,
                                  std::size_t tile  = 0,
                                  bool join         = false,
                                  bool aggregate    = false)
  {
    Shape const shape{join, aggregate};
    ScratchEstimate full = plan(shape, input, rows, wire);
    if (tile != 0 && tile < input) {
      auto const scale_part = [tile, input](std::size_t count) -> std::size_t {
        return add(mul(count, tile), input - 1) / input;
      };
      full.min_scratch_bytes =
        plan(shape, tile, scale_part(rows), scale_part(wire)).optimal_scratch_bytes;
    }
    return full;
  }
};

}  // namespace cudf_spark

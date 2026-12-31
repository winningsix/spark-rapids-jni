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
#include <span>
#include <stdexcept>
#include <vector>

namespace cudf_spark::parquet {

/**
 * @brief Normalized flat signed-integer Parquet ColumnIndex + OffsetIndex entry.
 *
 * File offsets include page headers. `min > max` denotes unknown bounds, and `-1` denotes unknown
 * null count.
 */
struct Page {
  int64_t offset{0};
  int64_t bytes{0};
  int64_t first_row{0};
  int64_t min{0};
  int64_t max{0};
  int64_t nulls{0};
};

enum class Op { eq, ne, lt, le, gt, ge, in, between, is_null };

/**
 * @brief Page-level min/max and null-count pruning predicate (`args` must be sorted for `Op::in`).
 */
struct Predicate {
  Op op{Op::eq};
  std::span<int64_t const> args{};

 private:
  friend class Plan;

  [[nodiscard]] bool may_match(Page const& page, int64_t page_rows) const
  {
    if (op == Op::is_null) { return page.nulls != 0; }
    if (page.nulls == page_rows) { return false; }
    if (page.min > page.max) { return true; }
    switch (op) {
      case Op::eq: return page.min <= args[0] && args[0] <= page.max;
      case Op::ne: return page.min != args[0] || page.max != args[0];
      case Op::lt: return page.min < args[0];
      case Op::le: return page.min <= args[0];
      case Op::gt: return page.max > args[0];
      case Op::ge: return page.max >= args[0];
      case Op::between: return page.min <= args[1] && args[0] <= page.max;
      case Op::in: {
        auto const iter = std::lower_bound(args.begin(), args.end(), page.min);
        return iter != args.end() && *iter <= page.max;
      }
      case Op::is_null: return page.nulls != 0;
      default: throw std::invalid_argument("unknown page predicate");
    }
  }
};

struct Range {
  uint64_t offset{0};
  uint64_t bytes{0};
};

/**
 * @brief Selected page directory entry in source row order, preserved across merged DMA ranges.
 */
struct Entry {
  uint64_t packed_offset{0};
  uint64_t first_row{0};
  uint32_t bytes{0};
  uint32_t ordinal{0};
};

/**
 * @brief Coalesced Parquet page pruning and contiguous DMA range plan.
 */
class Plan {
 public:
  void build(std::span<Page const> pages, int64_t total_rows, Predicate pred)
  {
    reset();
    validate_predicate(pred);
    if (total_rows < 0 || pages.size() > std::numeric_limits<uint32_t>::max() ||
        (pages.empty() != (total_rows == 0)) || (!pages.empty() && pages.front().first_row != 0)) {
      throw std::invalid_argument("invalid page count or first row");
    }
    if (total_rows > std::numeric_limits<int32_t>::max()) {
      throw std::overflow_error("coalesced Parquet page plan exceeds 32-bit cuDF row limit");
    }

    directory_.reserve(pages.size());
    int64_t prev_end = 0;
    for (std::size_t i = 0; i < pages.size(); ++i) {
      Page const& page      = pages[i];
      int64_t const next_row = (i + 1 == pages.size()) ? total_rows : pages[i + 1].first_row;
      if (!valid_page_bounds(page, prev_end, next_row, total_rows)) {
        reset();
        throw std::invalid_argument("invalid page index");
      }
      prev_end = page.offset + page.bytes;
      if (!pred.may_match(page, next_row - page.first_row)) { continue; }
      if (!ranges_.empty() &&
          ranges_.back().offset + ranges_.back().bytes == static_cast<uint64_t>(page.offset)) {
        ranges_.back().bytes += static_cast<uint64_t>(page.bytes);
      } else {
        ranges_.push_back({static_cast<uint64_t>(page.offset), static_cast<uint64_t>(page.bytes)});
      }
      directory_.push_back({bytes_,
                            static_cast<uint64_t>(page.first_row),
                            static_cast<uint32_t>(page.bytes),
                            static_cast<uint32_t>(i)});
      bytes_ += static_cast<uint64_t>(page.bytes);
    }
  }

  [[nodiscard]] std::span<Entry const> directory() const noexcept { return directory_; }
  [[nodiscard]] std::span<Range const> ranges() const noexcept { return ranges_; }
  [[nodiscard]] uint64_t bytes() const noexcept { return bytes_; }

 private:
  void reset() noexcept
  {
    directory_.clear();
    ranges_.clear();
    bytes_ = 0;
  }

  static void validate_predicate(Predicate const& pred)
  {
    if (pred.op < Op::eq || pred.op > Op::is_null) {
      throw std::invalid_argument("invalid page predicate");
    }
    if (pred.op == Op::in) {
      if (!std::is_sorted(pred.args.begin(), pred.args.end())) {
        throw std::invalid_argument("invalid page predicate");
      }
      return;
    }
    std::size_t expected_arity = 1;
    if (pred.op == Op::between) {
      expected_arity = 2;
    } else if (pred.op == Op::is_null) {
      expected_arity = 0;
    }
    if (pred.args.size() != expected_arity) {
      throw std::invalid_argument("invalid page predicate");
    }
  }

  [[nodiscard]] static bool valid_page_bounds(Page const& page,
                                              int64_t prev_end,
                                              int64_t next_row,
                                              int64_t total_rows) noexcept
  {
    return page.offset >= prev_end && page.bytes > 0 &&
           page.bytes <= std::numeric_limits<int32_t>::max() &&
           page.offset <= std::numeric_limits<int64_t>::max() - page.bytes &&
           next_row > page.first_row && next_row <= total_rows && page.nulls >= -1 &&
           page.nulls <= next_row - page.first_row;
  }

  std::vector<Entry> directory_{};
  std::vector<Range> ranges_{};
  uint64_t bytes_{0};
};

}  // namespace cudf_spark::parquet

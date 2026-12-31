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

#include <cudf/column/column.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace cudf_spark {

inline constexpr int32_t kExactAsciiSlots        = 32;
inline constexpr int32_t kExactGeneralSlots      = 512;
inline constexpr int32_t kExactGeneralMaxGroups  = 256;
inline constexpr int32_t kExactMaxTerms          = 8;
inline constexpr int32_t kExactMaxCols           = 8;
inline constexpr int32_t kExactMaxConsts         = 8;
inline constexpr int32_t kExactMaxProgOps        = 64;
inline constexpr int32_t kExactMaxKeys           = 4;
inline constexpr int32_t kExactRangeMaxTerms     = 8;
inline constexpr int32_t kExactPredicateMaxOps   = 63;

/**
 * @brief Descriptor flags for fused single-pass range conjunction and postfix predicate-tree
 * evaluation (`exact_filter_ranges` / `exact_filter_predicate_tree`).
 */
namespace exact_pred {
inline constexpr int64_t kBitmapFlag   = 16;
inline constexpr int64_t kFloatingFlag = 32;
inline constexpr int64_t kLess         = 64;
inline constexpr int64_t kEqual        = 128;
inline constexpr int64_t kGreater      = 256;
inline constexpr int64_t kRelations    = kLess | kEqual | kGreater;
inline constexpr int64_t kStringSet    = 512;
inline constexpr int64_t kPrefix       = 1'024;
inline constexpr int64_t kSuffix       = 2'048;
inline constexpr int64_t kNegate       = 4'096;
inline constexpr int64_t kIsNull       = 8'192;
inline constexpr int64_t kNullSafe     = 16'384;
inline constexpr int64_t kMaskedEqual  = 32'768;
inline constexpr int64_t kAndOp        = -1;
inline constexpr int64_t kOrOp         = -2;
}  // namespace exact_pred

/**
 * @brief Postfix arithmetic term program evaluated per row inside `ExactReduction` kernels.
 *
 * Opcodes:
 * - `[0, num_cols)`: push `cols[op][row]`
 * - `[100, 100 + num_consts)`: push `consts[op - 100]`
 * - `-1`: IEEE-754 round-to-nearest addition (`__dadd_rn`)
 * - `-2`: IEEE-754 round-to-nearest subtraction (`__dsub_rn`)
 * - `-3`: IEEE-754 round-to-nearest multiplication (`__dmul_rn`)
 * - `-5`: unary negation
 */
struct ExactTermProgram {
  double const* cols[kExactMaxCols]{};
  double consts[kExactMaxConsts]{};
  int32_t prog[kExactMaxProgOps]{};
  int32_t prog_off[kExactMaxTerms + 1]{};
  int32_t num_cols{0};
  int32_t num_consts{0};
  int32_t num_terms{0};

  [[nodiscard]] static std::optional<ExactTermProgram> parse(
    std::span<double const* const> col_ptrs,
    std::span<double const> constants,
    std::span<int32_t const> program,
    std::span<int32_t const> program_offsets) noexcept;

  [[nodiscard]] static std::optional<ExactTermProgram> identity_columns(
    std::span<double const* const> col_ptrs) noexcept;
};

/**
 * @brief Exact 90-bit signed radix-`2^30` accumulator (`high + mid * 2^-30 + low * 2^-60`) paired
 * with the standard IEEE-754 `double` partial sum.
 */
struct ExactTermAccumulator {
  int64_t high{0};
  int64_t mid{0};
  int64_t low{0};
  double fp_sum{0.0};

  [[nodiscard]] double exact_double() const noexcept;
};

/**
 * @brief Aggregated group output from `exact_reduce_ascii_groups` or `exact_reduce_general_groups`.
 */
struct ExactGroupEntry {
  /// Packed ASCII byte tag (`exact_reduce_ascii_groups`) or exemplar row index
  /// (`exact_reduce_general_groups`).
  uint64_t group_id{0};
  uint64_t count{0};
  std::vector<ExactTermAccumulator> terms{};
};

/**
 * @brief Grouping key physical representation kind for `exact_reduce_general_groups`.
 */
enum class ExactKeyKind : int32_t {
  INT32  = 1,
  INT64  = 2,
  STRING = 3,
};

/**
 * @brief Physical device pointers for a general grouping key column (`INT32`, `INT64`, `STRING`).
 */
struct ExactGeneralKeyDesc {
  ExactKeyKind kind{ExactKeyKind::INT32};
  void const* data_or_offsets{nullptr};
  void const* string_chars{nullptr};
};

/**
 * @brief 40-byte descriptor for a range conjunction or postfix predicate-tree instruction.
 */
struct RangeFilterDescriptor {
  int64_t data{0};
  int64_t validity{0};
  int64_t width_flags{0};
  int64_t lower{0};
  int64_t upper{0};
};

/**
 * @brief Required device scratch capacity in bytes for `exact_reduce_ascii_raw`.
 */
[[nodiscard]] std::size_t exact_reduce_ascii_scratch_bytes() noexcept;

/**
 * @brief Required device scratch capacity in bytes for `exact_reduce_general_raw`.
 */
[[nodiscard]] std::size_t exact_reduce_general_scratch_bytes() noexcept;

/**
 * @brief Required device scratch capacity in bytes for `exact_reduce_runs_raw` and
 * `exact_reduce_runs2_raw`.
 */
[[nodiscard]] std::size_t exact_reduce_runs_scratch_bytes() noexcept;

/**
 * @brief Warp-striped 90-bit exact reduction over up to 4 single-byte ASCII grouping keys (`<= 32`
 * groups), returning packed `[tag, count, (d0, d1, d2, double_bits) * num_terms, ...]` words or
 * `std::nullopt` if inputs exceed exact fast-path invariants.
 */
[[nodiscard]] std::optional<std::vector<int64_t>> exact_reduce_ascii_raw(
  int32_t num_rows,
  uint8_t const* mask_ptr,
  std::span<int32_t const* const> key_offsets,
  std::span<uint8_t const* const> key_chars,
  ExactTermProgram const& program,
  void* d_scratch              = nullptr,
  std::size_t scratch_capacity = 0,
  cuda::stream_ref stream      = cudf::get_default_stream());

/**
 * @brief Structured wrapper around `exact_reduce_ascii_raw`.
 */
[[nodiscard]] std::optional<std::vector<ExactGroupEntry>> exact_reduce_ascii_groups(
  int32_t num_rows,
  uint8_t const* mask_ptr,
  std::span<int32_t const* const> key_offsets,
  std::span<uint8_t const* const> key_chars,
  ExactTermProgram const& program,
  cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief General 90-bit exact hash reduction over up to 4 `INT32` / `INT64` / `STRING` grouping
 * keys (`<= 256` groups), returning packed `[exemplar_row, count, (d0, d1, d2, double_bits)...]`
 * words or `std::nullopt` when group cardinality exceeds `256` or term values require fallback.
 */
[[nodiscard]] std::optional<std::vector<int64_t>> exact_reduce_general_raw(
  int32_t num_rows,
  uint8_t const* mask_ptr,
  std::span<ExactGeneralKeyDesc const> keys,
  ExactTermProgram const& program,
  void* d_scratch              = nullptr,
  std::size_t scratch_capacity = 0,
  cuda::stream_ref stream      = cudf::get_default_stream());

/**
 * @brief High-level `cudf::table_view` entry point for general 90-bit exact grouped reduction
 * supporting sliced `column_view`s (`offset() > 0`).
 */
[[nodiscard]] std::optional<std::vector<ExactGroupEntry>> exact_reduce_general_table(
  cudf::table_view const& key_columns,
  cudf::table_view const& term_columns,
  cudf::column_view const* optional_mask = nullptr,
  cuda::stream_ref stream                = cudf::get_default_stream());

/**
 * @brief Ordered 1-key primary run exact reduction (`output == nullptr` counts & validates sorted
 * runs `<= 128` rows; non-null `output` writes `[key, count, count, high, mid, low, sum_bits]`
 * with column stride `stride`). Returns `0` on invalid/unsorted runs.
 */
[[nodiscard]] int32_t exact_reduce_runs_raw(int32_t num_rows,
                                            int64_t const* d_keys,
                                            double const* d_values,
                                            int64_t* d_output,
                                            int64_t stride,
                                            void* d_scratch              = nullptr,
                                            std::size_t scratch_capacity = 0,
                                            cuda::stream_ref stream      = cudf::get_default_stream());

/**
 * @brief Ordered 2-key primary run exact reduction where `d_keys0` is sorted (`<= 32` rows per
 * primary run) and distinct `(keys0, keys1)` pairs within each run are reduced exactly.
 */
[[nodiscard]] int32_t exact_reduce_runs2_raw(
  int32_t num_rows,
  int64_t const* d_keys0,
  int64_t const* d_keys1,
  double const* d_values,
  int64_t* d_output,
  int64_t stride,
  void* d_scratch              = nullptr,
  std::size_t scratch_capacity = 0,
  cuda::stream_ref stream      = cudf::get_default_stream());

/**
 * @brief Evaluate up to 8 conjunctive scalar range predicates in 1 pass into a caller-provided
 * `int8_t*` device mask.
 */
void exact_filter_ranges_raw(int32_t num_rows,
                             std::span<RangeFilterDescriptor const> descriptors,
                             int8_t* d_output_mask,
                             cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Evaluate a postfix boolean predicate tree (up to 63 instructions: `AND`, `OR`, `IS NULL`,
 * ranges, 64-bit bitmaps, bitwise masks, 2-column `< / = / > / <=>`, and `<= 16B` string
 * `IN` / `STARTSWITH` / `ENDSWITH`) in 1 pass into a caller-provided `int8_t*` device mask.
 */
void exact_filter_predicate_tree_raw(int32_t num_rows,
                                     std::span<RangeFilterDescriptor const> descriptors,
                                     int8_t* d_output_mask,
                                     cuda::stream_ref stream = cudf::get_default_stream());

/**
 * @brief Evaluate a postfix boolean predicate tree in 1 pass and return an owning `BOOL8`
 * `cudf::column`.
 */
[[nodiscard]] std::unique_ptr<cudf::column> exact_filter_predicate_tree(
  int32_t num_rows,
  std::span<RangeFilterDescriptor const> descriptors,
  cuda::stream_ref stream           = cudf::get_default_stream(),
  cuda::mr::device_resource_ref mr  = cudf::get_current_device_resource_ref());

}  // namespace cudf_spark

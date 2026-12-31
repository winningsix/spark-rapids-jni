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

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace cudf_spark {

/// Minimum target capacity (`8 MiB`) for a contiguous push-concatenation shuffle slab.
inline constexpr std::size_t kMinPushConcatSlabBytes = 8ULL * 1'048'576ULL;
/// Maximum target capacity (`256 MiB`) for a contiguous push-concatenation shuffle slab.
inline constexpr std::size_t kMaxPushConcatSlabBytes = 256ULL * 1'048'576ULL;
/// Default target capacity (`64 MiB`) for a contiguous push-concatenation shuffle slab.
inline constexpr std::size_t kDefaultPushConcatSlabBytes = 64ULL * 1'048'576ULL;
/// Byte width of the little-endian payload length prefix `[uint32_t payload_bytes | payload]`.
inline constexpr std::size_t kPushConcatFrameHeaderBytes = sizeof(uint32_t);

/**
 * @brief Contiguous slab of self-framed opaque compressed columnar blocks
 * `[uint32_t payload_bytes | payload]` with frame-boundary byte offsets and per-chunk row counts.
 */
struct PushConcatSlab {
  std::vector<uint8_t> data{};
  /// Prefix byte offsets of length `num_chunks() + 1` (`chunk_offsets[0] == 0`,
  /// `chunk_offsets.back() == data.size()`).
  std::vector<uint64_t> chunk_offsets{0};
  std::vector<uint32_t> chunk_rows{};
  uint64_t total_rows{0};

  [[nodiscard]] std::size_t num_chunks() const noexcept { return chunk_rows.size(); }
  [[nodiscard]] uint64_t total_bytes() const noexcept
  {
    return static_cast<uint64_t>(data.size());
  }

  /**
   * @brief Return a zero-copy view of the `chunk_index`-th compressed columnar payload after
   * verifying its 4-byte length header against `chunk_offsets`.
   *
   * @param chunk_index Zero-based chunk ordinal (`< num_chunks()`).
   * @return Read-only byte span of the unframed compressed payload.
   * @throws std::out_of_range if `chunk_index >= num_chunks()`.
   * @throws std::invalid_argument if the slab's frame header or offset table is corrupted.
   */
  [[nodiscard]] std::span<uint8_t const> chunk_payload(std::size_t chunk_index) const;
};

/**
 * @brief Host-bounded contiguous partition group produced by AQE single-stage or zipper-aligned
 * 2-side shuffled join coalescing.
 */
struct CoalescedPartitionGroup {
  int32_t host_id{0};
  int32_t start_partition{0};
  int32_t end_partition{0};
  uint64_t left_bytes{0};
  uint64_t right_bytes{0};

  [[nodiscard]] int32_t num_partitions() const noexcept { return end_partition - start_partition; }
  [[nodiscard]] uint64_t combined_bytes() const noexcept;
};

/**
 * @brief Frame-aligned `[start_byte, end_byte)` sub-slice of an oversized skewed partition slab.
 */
struct SlabByteSlice {
  uint64_t start_byte{0};
  uint64_t end_byte{0};
  std::size_t start_chunk{0};
  std::size_t end_chunk{0};

  [[nodiscard]] uint64_t byte_size() const noexcept { return end_byte - start_byte; }
  [[nodiscard]] std::size_t num_chunks() const noexcept { return end_chunk - start_chunk; }
};

/**
 * @brief Zero-deserialization push-concatenation slab builder that appends self-framed opaque
 * compressed columnar blocks `[uint32_t payload_bytes | payload]` into contiguous slabs
 * (`8 MiB .. 256 MiB`) while indexing `chunk_offsets` and `chunk_rows`.
 *
 * Not thread-safe; synchronize externally if multiple producer threads append into one builder.
 */
class PushConcatSlabBuilder {
 public:
  /**
   * @brief Construct a slab builder with target slab capacity clamped into `[8 MiB, 256 MiB]`.
   *
   * @param target_slab_bytes Requested target slab byte capacity (`> 0`).
   * @throws std::invalid_argument if `target_slab_bytes == 0`.
   */
  explicit PushConcatSlabBuilder(std::size_t target_slab_bytes = kDefaultPushConcatSlabBytes);

  /**
   * @brief Append one opaque compressed columnar block with zero row deserialization.
   *
   * Rolls over to a fresh contiguous slab before appending if the active slab already contains at
   * least one chunk and adding `[uint32_t payload_bytes | payload]` would exceed
   * `target_slab_bytes()`.
   *
   * @param payload Opaque compressed columnar block bytes.
   * @param num_rows Row count represented by `payload`.
   * @throws std::overflow_error if `payload.size() > UINT32_MAX`.
   */
  void append_block(std::span<uint8_t const> payload, uint32_t num_rows);

  /**
   * @brief Convenience `std::byte` entry point delegating to `append_block`.
   */
  void append_byte_block(std::span<std::byte const> payload, uint32_t num_rows);

  /**
   * @brief Seal the active slab (if non-empty) into `completed_slabs()` and reset the active slab.
   */
  void flush_active_slab();

  /**
   * @brief Seal any active slab, return all completed slabs by move, and reset the builder for
   * reuse.
   */
  [[nodiscard]] std::vector<PushConcatSlab> finish();

  [[nodiscard]] std::size_t target_slab_bytes() const noexcept { return target_slab_bytes_; }
  [[nodiscard]] uint64_t active_slab_bytes() const noexcept
  {
    return static_cast<uint64_t>(active_.data.size());
  }
  [[nodiscard]] uint64_t active_slab_rows() const noexcept { return active_.total_rows; }
  [[nodiscard]] std::span<uint64_t const> chunk_offsets() const noexcept
  {
    return active_.chunk_offsets;
  }
  [[nodiscard]] std::span<uint32_t const> chunk_rows() const noexcept { return active_.chunk_rows; }
  [[nodiscard]] std::span<PushConcatSlab const> completed_slabs() const noexcept
  {
    return completed_;
  }
  [[nodiscard]] uint64_t total_appended_bytes() const noexcept { return total_appended_bytes_; }
  [[nodiscard]] uint64_t total_appended_rows() const noexcept { return total_appended_rows_; }

  /**
   * @brief Parse self-framed `[uint32_t payload_bytes | payload]` blocks from any whole slab or
   * AQE `[start_byte, end_byte)` sub-slice into zero-copy payload spans.
   *
   * @param slab_slice Contiguous byte range aligned to frame boundaries.
   * @return Vector of zero-copy payload spans in sequential frame order.
   * @throws std::invalid_argument if `slab_slice` ends mid-header or mid-payload.
   */
  [[nodiscard]] static std::vector<std::span<uint8_t const>> decode_slab_frames(
    std::span<uint8_t const> slab_slice);

 private:
  std::size_t target_slab_bytes_{kDefaultPushConcatSlabBytes};
  PushConcatSlab active_{};
  std::vector<PushConcatSlab> completed_{};
  uint64_t total_appended_bytes_{0};
  uint64_t total_appended_rows_{0};
};

/**
 * @brief Host-locality-preserving AQE partition coalescer (single-stage and zipper-aligned 2-side
 * shuffled join) and frame-boundary skew sub-slice planner.
 */
class PushConcatAqePlanner {
 public:
  /**
   * @brief Map `partition_id` to its owning host using contiguous range assignment
   * (`[0 .. P/H - 1] -> host 0` when `H` divides `P`) so contiguous AQE partition coalescing
   * performs `0` remote reads.
   *
   * @param partition_id Zero-based partition ID (`0 <= partition_id < num_partitions`).
   * @param num_partitions Total partition count (`> 0`).
   * @param num_hosts Total shuffle host count (`> 0`).
   * @return Owning host ordinal in `[0, num_hosts)`.
   * @throws std::invalid_argument if `num_partitions <= 0`, `num_hosts <= 0`, or `partition_id` is
   * out of bounds.
   */
  [[nodiscard]] static int32_t assign_partition_owner_host(int32_t partition_id,
                                                           int32_t num_partitions,
                                                           int32_t num_hosts);

  /**
   * @brief Return the half-open contiguous partition range `[start_partition, end_partition)` owned
   * by `host_id`.
   */
  [[nodiscard]] static std::pair<int32_t, int32_t> host_partition_range(int32_t host_id,
                                                                        int32_t num_partitions,
                                                                        int32_t num_hosts);

  /**
   * @brief Compute host-bounded contiguous coalesced partition groups for either a single-input
   * shuffle stage (`right_part_bytes` empty) or a zipper-aligned 2-side shuffled join
   * (`right_part_bytes.size() == left_part_bytes.size()`).
   *
   * Groups never cross host ownership boundaries (`0` remote reads), share identical
   * `[start_partition, end_partition)` boundaries across left and right inputs on joins, and
   * isolate oversized skewed partitions (`> target_coalesce_bytes`) into single-partition groups.
   *
   * @param left_part_bytes Per-partition byte sizes for the primary/left shuffle input.
   * @param right_part_bytes Empty for single-input stages, or right-side per-partition byte sizes.
   * @param num_hosts Number of shuffle hosts (`> 0`).
   * @param target_coalesce_bytes Target coalesced group byte size (`> 0`).
   * @return Contiguous host-local partition groups covering `[0, left_part_bytes.size())`.
   * @throws std::invalid_argument on invalid `num_hosts`, zero `target_coalesce_bytes`, or
   * mismatched `right_part_bytes` length.
   * @throws std::overflow_error if `left_part_bytes.size() > INT32_MAX`.
   */
  [[nodiscard]] static std::vector<CoalescedPartitionGroup> plan_host_aligned_coalesce(
    std::span<uint64_t const> left_part_bytes,
    std::span<uint64_t const> right_part_bytes,
    int32_t num_hosts,
    uint64_t target_coalesce_bytes);

  /**
   * @brief Slice an oversized skewed partition slab along exact `[start_byte, end_byte)` frame
   * boundaries from `chunk_offsets` so every AQE skew sub-task reads self-contained frames.
   *
   * @param chunk_offsets Prefix frame byte offsets (`chunk_offsets[0] == 0`, monotonically
   * non-decreasing).
   * @param target_slice_bytes Target sub-slice byte budget (`> 0`).
   * @return Contiguous frame-aligned `[start_byte, end_byte)` slices covering all non-empty chunks.
   * @throws std::invalid_argument if `target_slice_bytes == 0`, `chunk_offsets[0] != 0`, or
   * `chunk_offsets` is non-monotonic.
   */
  [[nodiscard]] static std::vector<SlabByteSlice> plan_skew_chunk_slices(
    std::span<uint64_t const> chunk_offsets, uint64_t target_slice_bytes);
};

[[nodiscard]] inline int32_t assign_partition_owner_host(int32_t partition_id,
                                                         int32_t num_partitions,
                                                         int32_t num_hosts)
{
  return PushConcatAqePlanner::assign_partition_owner_host(partition_id, num_partitions, num_hosts);
}

[[nodiscard]] inline std::vector<CoalescedPartitionGroup> plan_host_aligned_coalesce(
  std::span<uint64_t const> left_part_bytes,
  std::span<uint64_t const> right_part_bytes,
  int32_t num_hosts,
  uint64_t target_coalesce_bytes)
{
  return PushConcatAqePlanner::plan_host_aligned_coalesce(
    left_part_bytes, right_part_bytes, num_hosts, target_coalesce_bytes);
}

[[nodiscard]] inline std::vector<SlabByteSlice> plan_skew_chunk_slices(
  std::span<uint64_t const> chunk_offsets, uint64_t target_slice_bytes)
{
  return PushConcatAqePlanner::plan_skew_chunk_slices(chunk_offsets, target_slice_bytes);
}

}  // namespace cudf_spark

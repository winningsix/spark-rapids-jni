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

#include <cudf_spark/ops/push_concat_slab.hpp>

#include "nvtx_ranges.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cudf_spark {

namespace {

uint64_t sat_add_u64(uint64_t lhs, uint64_t rhs) noexcept
{
  if (lhs > std::numeric_limits<uint64_t>::max() - rhs) {
    return std::numeric_limits<uint64_t>::max();
  }
  return lhs + rhs;
}

uint32_t read_u32_le(uint8_t const* ptr) noexcept
{
  uint32_t val = 0;
  std::memcpy(&val, ptr, sizeof(val));
  return val;
}

void write_u32_le(uint8_t* ptr, uint32_t val) noexcept { std::memcpy(ptr, &val, sizeof(val)); }

PushConcatSlab make_empty_active_slab()
{
  PushConcatSlab slab{};
  slab.chunk_offsets = {0};
  return slab;
}

}  // namespace

std::span<uint8_t const> PushConcatSlab::chunk_payload(std::size_t chunk_index) const
{
  SRJ_FUNC_RANGE();
  if (chunk_index >= num_chunks()) {
    throw std::out_of_range("chunk_index out of bounds in PushConcatSlab");
  }
  if (chunk_offsets.size() != num_chunks() + 1) {
    throw std::invalid_argument("corrupted chunk_offsets length in PushConcatSlab");
  }
  uint64_t const start_off = chunk_offsets[chunk_index];
  uint64_t const end_off   = chunk_offsets[chunk_index + 1];
  if (end_off < start_off + kPushConcatFrameHeaderBytes || end_off > data.size()) {
    throw std::invalid_argument("corrupted chunk byte bounds in PushConcatSlab");
  }
  uint32_t const payload_len = read_u32_le(data.data() + start_off);
  if (static_cast<uint64_t>(payload_len) + kPushConcatFrameHeaderBytes != end_off - start_off) {
    throw std::invalid_argument("frame payload header mismatch in PushConcatSlab");
  }
  return {data.data() + start_off + kPushConcatFrameHeaderBytes, payload_len};
}

uint64_t CoalescedPartitionGroup::combined_bytes() const noexcept
{
  return sat_add_u64(left_bytes, right_bytes);
}

PushConcatSlabBuilder::PushConcatSlabBuilder(std::size_t target_slab_bytes)
{
  SRJ_FUNC_RANGE();
  if (target_slab_bytes == 0) {
    throw std::invalid_argument("target_slab_bytes must be > 0");
  }
  target_slab_bytes_ =
    std::clamp(target_slab_bytes, kMinPushConcatSlabBytes, kMaxPushConcatSlabBytes);
  active_ = make_empty_active_slab();
}

void PushConcatSlabBuilder::append_block(std::span<uint8_t const> payload, uint32_t num_rows)
{
  SRJ_FUNC_RANGE();
  if (payload.size() > static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
    throw std::overflow_error("compressed block payload exceeds UINT32_MAX frame limit");
  }

  std::size_t const frame_bytes = kPushConcatFrameHeaderBytes + payload.size();
  if (!active_.chunk_rows.empty() && active_.data.size() + frame_bytes > target_slab_bytes_) {
    flush_active_slab();
  }
  if (active_.data.capacity() == 0) {
    active_.data.reserve(std::max(target_slab_bytes_, frame_bytes));
  }

  std::size_t const write_pos = active_.data.size();
  active_.data.resize(write_pos + frame_bytes);
  write_u32_le(active_.data.data() + write_pos, static_cast<uint32_t>(payload.size()));
  if (!payload.empty()) {
    std::memcpy(
      active_.data.data() + write_pos + kPushConcatFrameHeaderBytes, payload.data(), payload.size());
  }

  active_.chunk_offsets.push_back(static_cast<uint64_t>(active_.data.size()));
  active_.chunk_rows.push_back(num_rows);
  active_.total_rows    = sat_add_u64(active_.total_rows, num_rows);
  total_appended_bytes_ = sat_add_u64(total_appended_bytes_, static_cast<uint64_t>(frame_bytes));
  total_appended_rows_  = sat_add_u64(total_appended_rows_, num_rows);
}

void PushConcatSlabBuilder::append_byte_block(std::span<std::byte const> payload, uint32_t num_rows)
{
  SRJ_FUNC_RANGE();
  append_block({reinterpret_cast<uint8_t const*>(payload.data()), payload.size()}, num_rows);
}

void PushConcatSlabBuilder::flush_active_slab()
{
  SRJ_FUNC_RANGE();
  if (active_.chunk_rows.empty()) { return; }
  completed_.push_back(std::move(active_));
  active_ = make_empty_active_slab();
}

std::vector<PushConcatSlab> PushConcatSlabBuilder::finish()
{
  SRJ_FUNC_RANGE();
  flush_active_slab();
  std::vector<PushConcatSlab> result = std::move(completed_);
  completed_.clear();
  active_               = make_empty_active_slab();
  total_appended_bytes_ = 0;
  total_appended_rows_  = 0;
  return result;
}

std::vector<std::span<uint8_t const>> PushConcatSlabBuilder::decode_slab_frames(
  std::span<uint8_t const> slab_slice)
{
  SRJ_FUNC_RANGE();
  std::vector<std::span<uint8_t const>> frames{};
  std::size_t cursor = 0;
  while (cursor < slab_slice.size()) {
    if (slab_slice.size() - cursor < kPushConcatFrameHeaderBytes) {
      throw std::invalid_argument("truncated 4-byte frame header in slab slice");
    }
    uint32_t const payload_len = read_u32_le(slab_slice.data() + cursor);
    cursor += kPushConcatFrameHeaderBytes;
    if (slab_slice.size() - cursor < payload_len) {
      throw std::invalid_argument("truncated compressed frame payload in slab slice");
    }
    frames.emplace_back(slab_slice.data() + cursor, payload_len);
    cursor += payload_len;
  }
  return frames;
}

int32_t PushConcatAqePlanner::assign_partition_owner_host(int32_t partition_id,
                                                          int32_t num_partitions,
                                                          int32_t num_hosts)
{
  SRJ_FUNC_RANGE();
  if (num_partitions <= 0 || num_hosts <= 0 || partition_id < 0 || partition_id >= num_partitions) {
    throw std::invalid_argument("invalid partition_id, num_partitions, or num_hosts");
  }
  int32_t const base_per_host = num_partitions / num_hosts;
  int32_t const remainder     = num_partitions % num_hosts;
  int64_t const split_part    = static_cast<int64_t>(remainder) * (base_per_host + 1);
  if (static_cast<int64_t>(partition_id) < split_part) {
    return partition_id / (base_per_host + 1);
  }
  return remainder + static_cast<int32_t>((static_cast<int64_t>(partition_id) - split_part) /
                                          base_per_host);
}

std::pair<int32_t, int32_t> PushConcatAqePlanner::host_partition_range(int32_t host_id,
                                                                       int32_t num_partitions,
                                                                       int32_t num_hosts)
{
  SRJ_FUNC_RANGE();
  if (num_partitions <= 0 || num_hosts <= 0 || host_id < 0 || host_id >= num_hosts) {
    throw std::invalid_argument("invalid host_id, num_partitions, or num_hosts");
  }
  int32_t const base_per_host = num_partitions / num_hosts;
  int32_t const remainder     = num_partitions % num_hosts;
  int32_t const start_part    = host_id * base_per_host + std::min(host_id, remainder);
  int32_t const part_count    = base_per_host + (host_id < remainder ? 1 : 0);
  return {start_part, start_part + part_count};
}

std::vector<CoalescedPartitionGroup> PushConcatAqePlanner::plan_host_aligned_coalesce(
  std::span<uint64_t const> left_part_bytes,
  std::span<uint64_t const> right_part_bytes,
  int32_t num_hosts,
  uint64_t target_coalesce_bytes)
{
  SRJ_FUNC_RANGE();
  if (num_hosts <= 0 || target_coalesce_bytes == 0) {
    throw std::invalid_argument("num_hosts and target_coalesce_bytes must be > 0");
  }
  bool const is_zipper_join = !right_part_bytes.empty();
  if (is_zipper_join && right_part_bytes.size() != left_part_bytes.size()) {
    throw std::invalid_argument("right_part_bytes must be empty or match left_part_bytes length");
  }
  if (left_part_bytes.empty()) { return {}; }
  if (left_part_bytes.size() > static_cast<std::size_t>(std::numeric_limits<int32_t>::max())) {
    throw std::overflow_error("partition count exceeds INT32_MAX");
  }

  auto const num_partitions = static_cast<int32_t>(left_part_bytes.size());
  std::vector<CoalescedPartitionGroup> groups{};

  for (int32_t host_id = 0; host_id < num_hosts; ++host_id) {
    auto const [host_start, host_end] = host_partition_range(host_id, num_partitions, num_hosts);
    if (host_start >= host_end) { continue; }

    int32_t group_start   = host_start;
    uint64_t group_left   = 0;
    uint64_t group_right  = 0;
    uint64_t group_comb   = 0;

    for (int32_t part_id = host_start; part_id < host_end; ++part_id) {
      auto const part_idx    = static_cast<std::size_t>(part_id);
      uint64_t const l_bytes = left_part_bytes[part_idx];
      uint64_t const r_bytes = is_zipper_join ? right_part_bytes[part_idx] : 0ULL;
      uint64_t const p_comb  = sat_add_u64(l_bytes, r_bytes);

      if (part_id > group_start && sat_add_u64(group_comb, p_comb) > target_coalesce_bytes) {
        groups.push_back({host_id, group_start, part_id, group_left, group_right});
        group_start = part_id;
        group_left  = 0;
        group_right = 0;
        group_comb  = 0;
      }

      group_left  = sat_add_u64(group_left, l_bytes);
      group_right = sat_add_u64(group_right, r_bytes);
      group_comb  = sat_add_u64(group_left, group_right);
    }

    groups.push_back({host_id, group_start, host_end, group_left, group_right});
  }

  return groups;
}

std::vector<SlabByteSlice> PushConcatAqePlanner::plan_skew_chunk_slices(
  std::span<uint64_t const> chunk_offsets, uint64_t target_slice_bytes)
{
  SRJ_FUNC_RANGE();
  if (target_slice_bytes == 0) {
    throw std::invalid_argument("target_slice_bytes must be > 0");
  }
  if (chunk_offsets.empty()) { return {}; }
  if (chunk_offsets.front() != 0) {
    throw std::invalid_argument("chunk_offsets[0] must be 0");
  }
  for (std::size_t i = 0; i + 1 < chunk_offsets.size(); ++i) {
    if (chunk_offsets[i + 1] < chunk_offsets[i]) {
      throw std::invalid_argument("chunk_offsets must be monotonically non-decreasing");
    }
  }
  if (chunk_offsets.size() == 1 || chunk_offsets.back() == 0) { return {}; }

  std::size_t const num_chunks = chunk_offsets.size() - 1;
  std::vector<SlabByteSlice> slices{};
  std::size_t slice_start_chunk = 0;
  uint64_t slice_start_byte     = 0;

  for (std::size_t chunk_idx = 0; chunk_idx < num_chunks; ++chunk_idx) {
    uint64_t const cur_bytes       = chunk_offsets[chunk_idx] - slice_start_byte;
    uint64_t const candidate_bytes = chunk_offsets[chunk_idx + 1] - slice_start_byte;
    if (chunk_idx > slice_start_chunk && cur_bytes > 0 && candidate_bytes > target_slice_bytes) {
      slices.push_back({slice_start_byte, chunk_offsets[chunk_idx], slice_start_chunk, chunk_idx});
      slice_start_chunk = chunk_idx;
      slice_start_byte  = chunk_offsets[chunk_idx];
    }
  }

  if (chunk_offsets.back() > slice_start_byte) {
    slices.push_back({slice_start_byte, chunk_offsets.back(), slice_start_chunk, num_chunks});
  }
  return slices;
}

}  // namespace cudf_spark

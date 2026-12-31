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

#include <cudf_spark/column_codecs.hpp>
#include <cudf_spark/ops/push_concat_slab.hpp>
#include <cudf_spark/runtime/stream_dma.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/cudf_gtest.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

constexpr std::size_t kMiB = 1'048'576ULL;

}  // namespace

struct PushConcatSlabTest : public cudf::test::BaseFixture {};

TEST_F(PushConcatSlabTest, SlabFramingClampingRolloverAndZeroDeserialization)
{
  EXPECT_THROW(cudf_spark::PushConcatSlabBuilder{0}, std::invalid_argument);

  cudf_spark::PushConcatSlabBuilder min_clamped{1'024};
  EXPECT_EQ(min_clamped.target_slab_bytes(), cudf_spark::kMinPushConcatSlabBytes);

  cudf_spark::PushConcatSlabBuilder max_clamped{512ULL * kMiB};
  EXPECT_EQ(max_clamped.target_slab_bytes(), cudf_spark::kMaxPushConcatSlabBytes);

  cudf_spark::PushConcatSlabBuilder builder{8ULL * kMiB};
  std::size_t const block_bytes = 3ULL * kMiB;
  std::vector<uint8_t> block_a(block_bytes, 0x11U);
  std::vector<uint8_t> block_b(block_bytes, 0x22U);
  std::vector<uint8_t> block_c(block_bytes, 0x33U);
  std::vector<std::byte> block_d(block_bytes, std::byte{0x44});

  builder.append_block(block_a, 1'000);
  builder.append_block(block_b, 2'000);
  EXPECT_EQ(builder.completed_slabs().size(), 0U);
  ASSERT_EQ(builder.chunk_rows().size(), 2U);
  ASSERT_EQ(builder.chunk_offsets().size(), 3U);

  builder.append_block(block_c, 3'000);
  EXPECT_EQ(builder.completed_slabs().size(), 1U);
  builder.append_byte_block(block_d, 4'000);
  EXPECT_EQ(builder.total_appended_rows(), 10'000ULL);
  EXPECT_EQ(builder.total_appended_bytes(),
            4ULL * (block_bytes + cudf_spark::kPushConcatFrameHeaderBytes));

  auto const slabs = builder.finish();
  ASSERT_EQ(slabs.size(), 2U);
  EXPECT_EQ(slabs[0].num_chunks(), 2U);
  EXPECT_EQ(slabs[0].total_rows, 3'000ULL);
  EXPECT_EQ(slabs[1].num_chunks(), 2U);
  EXPECT_EQ(slabs[1].total_rows, 7'000ULL);

  auto const payload_0 = slabs[0].chunk_payload(0);
  auto const payload_1 = slabs[0].chunk_payload(1);
  auto const payload_2 = slabs[1].chunk_payload(0);
  auto const payload_3 = slabs[1].chunk_payload(1);
  EXPECT_EQ(payload_0.size(), block_bytes);
  EXPECT_EQ(payload_1.size(), block_bytes);
  EXPECT_EQ(payload_2.size(), block_bytes);
  EXPECT_EQ(payload_3.size(), block_bytes);
  EXPECT_EQ(payload_0.front(), 0x11U);
  EXPECT_EQ(payload_1.front(), 0x22U);
  EXPECT_EQ(payload_2.front(), 0x33U);
  EXPECT_EQ(payload_3.front(), 0x44U);
  EXPECT_THROW((void)slabs[0].chunk_payload(2), std::out_of_range);

  std::array<uint8_t, 3> const truncated_hdr{1, 2, 3};
  EXPECT_THROW((void)cudf_spark::PushConcatSlabBuilder::decode_slab_frames(truncated_hdr),
               std::invalid_argument);

  std::array<uint8_t, 6> const truncated_body{8, 0, 0, 0, 0xAA, 0xBB};
  EXPECT_THROW((void)cudf_spark::PushConcatSlabBuilder::decode_slab_frames(truncated_body),
               std::invalid_argument);
}

TEST_F(PushConcatSlabTest, ContiguousHostOwnershipZeroRemoteReads)
{
  constexpr int32_t kParts = 200;
  constexpr int32_t kHosts = 4;
  for (int32_t p = 0; p < kParts; ++p) {
    EXPECT_EQ(cudf_spark::assign_partition_owner_host(p, kParts, kHosts), p / 50);
  }

  for (int32_t num_parts : {1, 2, 10, 17, 64}) {
    for (int32_t num_hosts : {1, 3, 4, 5}) {
      int32_t prev_end = 0;
      for (int32_t h = 0; h < num_hosts; ++h) {
        auto const [start_p, end_p] =
          cudf_spark::PushConcatAqePlanner::host_partition_range(h, num_parts, num_hosts);
        EXPECT_EQ(start_p, prev_end);
        EXPECT_LE(end_p - start_p, (num_parts + num_hosts - 1) / num_hosts);
        for (int32_t p = start_p; p < end_p; ++p) {
          EXPECT_EQ(cudf_spark::assign_partition_owner_host(p, num_parts, num_hosts), h);
        }
        prev_end = end_p;
      }
      EXPECT_EQ(prev_end, num_parts);
    }
  }

  EXPECT_THROW((void)cudf_spark::assign_partition_owner_host(-1, 10, 2), std::invalid_argument);
  EXPECT_THROW((void)cudf_spark::assign_partition_owner_host(10, 10, 2), std::invalid_argument);
  EXPECT_THROW((void)cudf_spark::assign_partition_owner_host(0, 0, 2), std::invalid_argument);
  EXPECT_THROW((void)cudf_spark::assign_partition_owner_host(0, 10, 0), std::invalid_argument);
}

TEST_F(PushConcatSlabTest, HostAlignedSingleStageAndZipperJoinCoalescing)
{
  constexpr uint64_t kTarget = 128ULL * kMiB;
  constexpr int32_t kHosts   = 4;

  std::array<uint64_t, 12> const left_bytes{{
    40ULL * kMiB, 50ULL * kMiB, 60ULL * kMiB,
    0ULL,         300ULL * kMiB, 20ULL * kMiB,
    0ULL,         0ULL,          0ULL,
    30ULL * kMiB, 30ULL * kMiB,  30ULL * kMiB,
  }};
  std::array<uint64_t, 12> const right_bytes{{
    20ULL * kMiB, 10ULL * kMiB, 40ULL * kMiB,
    0ULL,         100ULL * kMiB, 30ULL * kMiB,
    0ULL,         0ULL,          0ULL,
    10ULL * kMiB, 10ULL * kMiB,  10ULL * kMiB,
  }};

  auto const single_groups =
    cudf_spark::plan_host_aligned_coalesce(left_bytes, {}, kHosts, kTarget);
  ASSERT_FALSE(single_groups.empty());

  int32_t cursor = 0;
  for (auto const& grp : single_groups) {
    EXPECT_EQ(grp.start_partition, cursor);
    EXPECT_GT(grp.end_partition, grp.start_partition);
    EXPECT_EQ(grp.right_bytes, 0ULL);
    uint64_t expected_left = 0;
    for (int32_t p = grp.start_partition; p < grp.end_partition; ++p) {
      EXPECT_EQ(
        cudf_spark::assign_partition_owner_host(p, static_cast<int32_t>(left_bytes.size()), kHosts),
        grp.host_id);
      expected_left += left_bytes[static_cast<std::size_t>(p)];
    }
    EXPECT_EQ(grp.left_bytes, expected_left);
    if (grp.combined_bytes() > kTarget) { EXPECT_EQ(grp.num_partitions(), 1); }
    cursor = grp.end_partition;
  }
  EXPECT_EQ(cursor, static_cast<int32_t>(left_bytes.size()));

  auto const join_groups =
    cudf_spark::plan_host_aligned_coalesce(left_bytes, right_bytes, kHosts, kTarget);
  ASSERT_FALSE(join_groups.empty());

  cursor = 0;
  bool saw_isolated_skew = false;
  for (auto const& grp : join_groups) {
    EXPECT_EQ(grp.start_partition, cursor);
    uint64_t expected_left  = 0;
    uint64_t expected_right = 0;
    for (int32_t p = grp.start_partition; p < grp.end_partition; ++p) {
      EXPECT_EQ(
        cudf_spark::assign_partition_owner_host(p, static_cast<int32_t>(left_bytes.size()), kHosts),
        grp.host_id);
      expected_left += left_bytes[static_cast<std::size_t>(p)];
      expected_right += right_bytes[static_cast<std::size_t>(p)];
    }
    EXPECT_EQ(grp.left_bytes, expected_left);
    EXPECT_EQ(grp.right_bytes, expected_right);
    if (grp.start_partition == 4) {
      EXPECT_EQ(grp.num_partitions(), 1);
      EXPECT_EQ(grp.combined_bytes(), 400ULL * kMiB);
      saw_isolated_skew = true;
    }
    if (grp.host_id == 2) {
      EXPECT_EQ(grp.start_partition, 6);
      EXPECT_EQ(grp.end_partition, 9);
      EXPECT_EQ(grp.combined_bytes(), 0ULL);
    }
    cursor = grp.end_partition;
  }
  EXPECT_EQ(cursor, static_cast<int32_t>(left_bytes.size()));
  EXPECT_TRUE(saw_isolated_skew);

  std::array<uint64_t, 2> const bad_right{1, 2};
  EXPECT_THROW((void)cudf_spark::plan_host_aligned_coalesce(left_bytes, bad_right, kHosts, kTarget),
               std::invalid_argument);
}

TEST_F(PushConcatSlabTest, SkewSubSliceFrameBoundaryPlanningAndGpuStreamDecode)
{
  auto stream               = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  constexpr uint32_t kRows  = 513;
  constexpr std::size_t kChunks = 12;

  cudf_spark::PushConcatSlabBuilder builder{16ULL * kMiB};
  std::vector<double> expected_all{};
  expected_all.reserve(kChunks * kRows);

  for (std::size_t c = 0; c < kChunks; ++c) {
    std::vector<double> chunk_vals(kRows);
    for (uint32_t r = 0; r < kRows; ++r) {
      chunk_vals[r] = (static_cast<int>(c * 100 + r) - 250) / 100.0;
    }
    expected_all.insert(expected_all.end(), chunk_vals.begin(), chunk_vals.end());
    cudf_spark::codec::Bytes const raw_bytes{reinterpret_cast<uint8_t const*>(chunk_vals.data()),
                                             chunk_vals.size() * sizeof(double)};
    auto const compressed =
      cudf_spark::codec::encode(raw_bytes, cudf_spark::codec::float64, kRows);
    ASSERT_FALSE(compressed.empty());
    builder.append_block(compressed, kRows);
  }

  auto const slabs = builder.finish();
  ASSERT_EQ(slabs.size(), 1U);
  auto const& slab = slabs[0];
  ASSERT_EQ(slab.num_chunks(), kChunks);

  uint64_t const target_slice_bytes = slab.total_bytes() / 3ULL;
  auto const slices = cudf_spark::plan_skew_chunk_slices(slab.chunk_offsets, target_slice_bytes);
  ASSERT_GE(slices.size(), 3U);

  uint64_t prev_byte  = 0;
  std::size_t prev_ck = 0;
  std::vector<double> decoded_all{};
  decoded_all.reserve(kChunks * kRows);

  for (auto const& slice : slices) {
    EXPECT_EQ(slice.start_byte, prev_byte);
    EXPECT_EQ(slice.start_chunk, prev_ck);
    EXPECT_GT(slice.byte_size(), 0ULL);
    EXPECT_GT(slice.num_chunks(), 0U);

    std::span<uint8_t const> const raw_slice{slab.data.data() + slice.start_byte,
                                             static_cast<std::size_t>(slice.byte_size())};
    auto const frames = cudf_spark::PushConcatSlabBuilder::decode_slab_frames(raw_slice);
    ASSERT_EQ(frames.size(), slice.num_chunks());

    rmm::device_uvector<uint8_t> d_slice(raw_slice.size(), stream);
    std::array<void*, 1> dsts{d_slice.data()};
    std::array<void const*, 1> srcs{raw_slice.data()};
    std::array<std::size_t, 1> sizes{raw_slice.size()};
    ASSERT_EQ(cudf_spark::batch_memcpy_async(
                dsts.data(), srcs.data(), sizes.data(), 1, cudaMemcpyHostToDevice, kRows, stream.get()),
              cudaSuccess);

    rmm::device_uvector<double> d_decoded(frames.size() * kRows, stream);
    EXPECT_EQ(cudaMemsetAsync(
                d_decoded.data(), 0, d_decoded.size() * sizeof(double), stream.get()),
              cudaSuccess);

    for (std::size_t f = 0; f < frames.size(); ++f) {
      auto const layout =
        cudf_spark::codec::inspect(frames[f], cudf_spark::codec::float64, kRows);
      std::ptrdiff_t const rel_off = frames[f].data() - raw_slice.data();
      ASSERT_EQ(cudf_spark::codec::decode(
                  layout,
                  d_slice.data() + rel_off,
                  reinterpret_cast<uint8_t*>(d_decoded.data() + f * kRows),
                  stream),
                cudaSuccess);
    }

    std::vector<double> h_slice_out(frames.size() * kRows);
    ASSERT_EQ(cudaMemcpyAsync(h_slice_out.data(),
                              d_decoded.data(),
                              h_slice_out.size() * sizeof(double),
                              cudaMemcpyDeviceToHost,
                              stream.get()),
              cudaSuccess);
    stream.sync();
    decoded_all.insert(decoded_all.end(), h_slice_out.begin(), h_slice_out.end());

    prev_byte = slice.end_byte;
    prev_ck   = slice.end_chunk;
  }

  EXPECT_EQ(prev_byte, slab.total_bytes());
  EXPECT_EQ(prev_ck, slab.num_chunks());
  ASSERT_EQ(decoded_all.size(), expected_all.size());
  EXPECT_EQ(std::memcmp(decoded_all.data(),
                        expected_all.data(),
                        expected_all.size() * sizeof(double)),
            0);

  std::array<uint64_t, 2> const bad_start{4, 16};
  EXPECT_THROW((void)cudf_spark::plan_skew_chunk_slices(bad_start, 8), std::invalid_argument);
  std::array<uint64_t, 3> const non_mono{0, 16, 12};
  EXPECT_THROW((void)cudf_spark::plan_skew_chunk_slices(non_mono, 8), std::invalid_argument);
  EXPECT_THROW((void)cudf_spark::plan_skew_chunk_slices(slab.chunk_offsets, 0),
               std::invalid_argument);
}

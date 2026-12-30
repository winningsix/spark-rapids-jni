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
#include <cudf_spark/dense_key_join.hpp>
#include <cudf_spark/memory_estimator.hpp>
#include <cudf_spark/parquet_page_coalesce.hpp>
#include <cudf_spark/parquet_page_upload.hpp>
#include <cudf_spark/streaming_pre_agg.hpp>

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/cudf_gtest.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

template <typename T>
rmm::device_uvector<T> make_device_vec(std::span<T const> host_vals, cuda::stream_ref stream)
{
  rmm::device_uvector<T> dev(host_vals.size(), stream);
  if (!host_vals.empty()) {
    EXPECT_EQ(cudaMemcpyAsync(dev.data(),
                              host_vals.data(),
                              host_vals.size_bytes(),
                              cudaMemcpyHostToDevice,
                              stream.get()),
              cudaSuccess);
  }
  return dev;
}

template <typename T>
rmm::device_uvector<T> make_zeroed_device_vec(std::size_t count, cuda::stream_ref stream)
{
  rmm::device_uvector<T> dev(count, stream);
  if (count > 0) {
    EXPECT_EQ(cudaMemsetAsync(dev.data(), 0, count * sizeof(T), stream.get()), cudaSuccess);
  }
  return dev;
}

template <typename T>
std::vector<T> copy_to_host(rmm::device_uvector<T> const& dev, cuda::stream_ref stream)
{
  std::vector<T> host(dev.size());
  if (!host.empty()) {
    EXPECT_EQ(
      cudaMemcpyAsync(
        host.data(), dev.data(), dev.size() * sizeof(T), cudaMemcpyDeviceToHost, stream.get()),
      cudaSuccess);
  }
  stream.sync();
  return host;
}

}  // namespace

struct StreamingPrimitivesTest : public cudf::test::BaseFixture {};

TEST_F(StreamingPrimitivesTest, ScratchEstimatorStagesTilingAndOverflow)
{
  EXPECT_EQ(cudf_spark::ScratchEstimator::aligned_column(1, 4), 320U);

  auto const tiled =
    cudf_spark::ScratchEstimator::estimate(64'000'000, 1'000'000, 16'000'000, 16'000'000, true, true);
  EXPECT_LT(tiled.min_scratch_bytes, tiled.optimal_scratch_bytes);
  EXPECT_GT(tiled.estimated_output_bytes, 0U);

  cudf_spark::ScratchEstimator::Shape shape{};
  shape.join      = true;
  shape.aggregate = true;
  shape.broadcast = {8, 8};
  shape.projected = {4, 8};
  shape.state     = {8, 8};
  shape.sets      = 2;
  auto const planned = cudf_spark::ScratchEstimator::plan(shape, 1'048'576, 32'768, 262'144);
  EXPECT_GT(planned.optimal_scratch_bytes, 1'048'576U);
  EXPECT_EQ(planned.estimated_output_bytes, 2 * cudf_spark::ScratchEstimator::column(32'768, 8) * 2);

  EXPECT_THROW(cudf_spark::ScratchEstimator::add(std::numeric_limits<std::size_t>::max(), 1),
               std::overflow_error);
  EXPECT_THROW(cudf_spark::ScratchEstimator::mul(std::numeric_limits<std::size_t>::max(), 2),
               std::overflow_error);
}

TEST_F(StreamingPrimitivesTest, ParquetPageCoalescePruningAndDeviceUpload)
{
  auto stream = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};

  std::array<cudf_spark::parquet::Page, 4> const pages{{
    {100, 64, 0, 10, 20, 0},
    {164, 48, 100, 21, 30, 2},
    {250, 32, 200, 100, 120, 100},
    {282, 40, 300, 35, 50, 0},
  }};
  std::array<int64_t, 2> const between_args{18, 40};
  cudf_spark::parquet::Plan plan{};
  plan.build(pages, 400, {cudf_spark::parquet::Op::between, between_args});

  ASSERT_EQ(plan.directory().size(), 3U);
  ASSERT_EQ(plan.ranges().size(), 2U);
  EXPECT_EQ(plan.ranges()[0].offset, 100ULL);
  EXPECT_EQ(plan.ranges()[0].bytes, 112ULL);
  EXPECT_EQ(plan.ranges()[1].offset, 282ULL);
  EXPECT_EQ(plan.ranges()[1].bytes, 40ULL);
  EXPECT_EQ(plan.bytes(), 152ULL);

  std::vector<std::byte> host_window(256);
  for (std::size_t i = 0; i < host_window.size(); ++i) {
    host_window[i] = static_cast<std::byte>((i * 7U + 3U) & 0xffU);
  }

  auto d_packed = make_zeroed_device_vec<std::byte>(plan.bytes(), stream);
  auto d_dir    = make_zeroed_device_vec<cudf_spark::parquet::Entry>(plan.directory().size(), stream);

  EXPECT_EQ(cudf_spark::parquet::upload(plan,
                                        host_window,
                                        /*file_offset=*/100,
                                        {d_packed.data(), d_packed.size()},
                                        {d_dir.data(), d_dir.size()},
                                        stream),
            cudaSuccess);

  auto const h_packed = copy_to_host(d_packed, stream);
  auto const h_dir    = copy_to_host(d_dir, stream);
  EXPECT_EQ(std::memcmp(h_packed.data(), host_window.data(), 112), 0);
  EXPECT_EQ(std::memcmp(h_packed.data() + 112, host_window.data() + 182, 40), 0);
  EXPECT_EQ(h_dir[0].ordinal, 0U);
  EXPECT_EQ(h_dir[1].ordinal, 1U);
  EXPECT_EQ(h_dir[2].ordinal, 3U);
  EXPECT_EQ(h_dir[2].packed_offset, 112ULL);
}

TEST_F(StreamingPrimitivesTest, DenseKeyJoinInspectBuildLookupAndProbe)
{
  auto stream         = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  constexpr int kRows = 513;

  std::vector<int> h_domain{9, -5, cudf_spark::dense_key_domain::max_span - 5};
  std::vector<int> h_fact(kRows, 1);
  h_fact[0]   = INT_MIN;
  h_fact[1]   = INT_MAX;
  h_fact[31]  = 9;
  h_fact[32]  = 9;
  h_fact[256] = -5;
  h_fact[512] = h_domain[2];

  std::vector<uint32_t> h_mask(17, UINT32_MAX);
  h_mask[1] &= ~1U;

  auto d_domain = make_device_vec<int>(h_domain, stream);
  auto d_fact   = make_device_vec<int>(h_fact, stream);
  auto d_mask   = make_device_vec<uint32_t>(h_mask, stream);
  auto d_output = make_zeroed_device_vec<int>(kRows, stream);
  auto d_lut    = make_zeroed_device_vec<int>(cudf_spark::dense_key_domain::max_span + 1, stream);
  auto d_result = make_zeroed_device_vec<int>(2, stream);
  auto d_info   = make_zeroed_device_vec<cudf_spark::dense_key_domain>(1, stream);
  auto d_missed = make_zeroed_device_vec<uint32_t>(1, stream);

  cudf_spark::dense_key_join join{};
  join.key_count    = 1;
  join.column_count = 1;
  join.keys[0]      = {d_fact.data(),
                       d_domain.data(),
                       d_mask.data(),
                       3,
                       d_lut.data(),
                       -5,
                       cudf_spark::dense_key_domain::max_span + 1};
  join.src[0]       = d_domain.data();
  join.dst[0]       = d_output.data();
  join.dim[0]       = 0;

  ASSERT_EQ(cudf_spark::inspect_domains(join, d_info.data(), stream), cudaSuccess);
  auto h_info = copy_to_host(d_info, stream);
  EXPECT_EQ(h_info[0].minimum, -5);
  EXPECT_EQ(h_info[0].slots(), cudf_spark::dense_key_domain::max_span + 1);

  ASSERT_EQ(cudf_spark::probe_domains(join, kRows, d_result.data(), stream), cudaSuccess);
  auto h_result = copy_to_host(d_result, stream);
  auto h_output = copy_to_host(d_output, stream);
  EXPECT_EQ(h_result[0], 0);
  ASSERT_EQ(h_result[1], 3);
  std::sort(h_output.begin(), h_output.begin() + 3);
  EXPECT_EQ(h_output[0], -5);
  EXPECT_EQ(h_output[1], 9);
  EXPECT_EQ(h_output[2], h_domain[2]);

  ASSERT_EQ(cudf_spark::build_dense_index(join.keys[0], d_result.data(), stream), cudaSuccess);
  EXPECT_EQ(copy_to_host(d_result, stream)[0], 0);

  ASSERT_EQ(
    cudf_spark::lookup_dense_index(join.keys[0], kRows, d_output.data(), d_missed.data(), stream),
    cudaSuccess);
  h_output          = copy_to_host(d_output, stream);
  auto h_missed     = copy_to_host(d_missed, stream);
  EXPECT_EQ(h_missed[0], static_cast<uint32_t>(kRows - 3));
  EXPECT_EQ(h_output[31], 0);
  EXPECT_EQ(h_output[32], -1);
  EXPECT_EQ(h_output[256], 1);
  EXPECT_EQ(h_output[512], 2);
  EXPECT_EQ(h_output[0], -1);
  EXPECT_EQ(h_output[1], -1);

  auto contiguous    = join.keys[0];
  contiguous.lookup  = nullptr;
  contiguous.minimum = 0;
  contiguous.extent  = 3;
  ASSERT_EQ(
    cudf_spark::lookup_dense_index(contiguous, kRows, d_output.data(), d_missed.data(), stream),
    cudaSuccess);
  h_output = copy_to_host(d_output, stream);
  h_missed = copy_to_host(d_missed, stream);
  EXPECT_EQ(h_missed[0], 6U);
  EXPECT_EQ(h_output[2], 1);
  EXPECT_EQ(h_output[512], -1);

  h_domain[2] = 9;
  EXPECT_EQ(cudaMemcpyAsync(
              d_domain.data(), h_domain.data(), h_domain.size() * sizeof(int), cudaMemcpyHostToDevice, stream.get()),
            cudaSuccess);
  ASSERT_EQ(cudf_spark::build_dense_index(join.keys[0], d_result.data(), stream), cudaSuccess);
  EXPECT_EQ(copy_to_host(d_result, stream)[0], 1);
  ASSERT_EQ(cudf_spark::probe_domains(join, kRows, d_result.data(), stream), cudaSuccess);
  EXPECT_EQ(copy_to_host(d_result, stream)[0], 1);

  h_domain[0] = INT_MIN;
  h_domain[2] = INT_MAX;
  EXPECT_EQ(cudaMemcpyAsync(
              d_domain.data(), h_domain.data(), h_domain.size() * sizeof(int), cudaMemcpyHostToDevice, stream.get()),
            cudaSuccess);
  ASSERT_EQ(cudf_spark::inspect_domains(join, d_info.data(), stream), cudaSuccess);
  EXPECT_EQ(copy_to_host(d_info, stream)[0].slots(), int64_t{1} << 32);
}

TEST_F(StreamingPrimitivesTest, StreamingPreAggregateCollisionsNullGroupsAndPassThrough)
{
  auto stream          = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};
  constexpr int kRows  = 513;
  constexpr int kWords = (kRows + 31) / 32;

  std::vector<int> h_keys(kRows, 7);
  h_keys[256] = 7 + cudf_spark::partial_batch::slots;

  std::vector<uint32_t> h_masks(static_cast<std::size_t>(kWords) * 5, UINT32_MAX);
  h_masks[0] &= ~(1U << 31U);
  h_masks[8] &= ~(1U << 1U);

  std::vector<int64_t> h_data(static_cast<std::size_t>(kRows) * 4);
  for (int j = 0; j < 4; ++j) {
    uint32_t* valid = h_masks.data() + (j + 1) * kWords;
    for (int null_row : {31, 32, 255, 257}) {
      valid[null_row / 32] &= ~(1U << (null_row % 32));
    }
    int64_t* values = h_data.data() + kRows * j;
    for (int i = 0; i < kRows; ++i) {
      values[i] = i - 100;
    }
  }

  auto d_keys    = make_device_vec<int>(h_keys, stream);
  auto d_masks   = make_device_vec<uint32_t>(h_masks, stream);
  auto d_data    = make_device_vec<int64_t>(h_data, stream);
  auto d_owners  = make_zeroed_device_vec<int>(cudf_spark::partial_batch::slots, stream);
  auto d_states  = make_zeroed_device_vec<cudf_spark::partial_state>(
    static_cast<std::size_t>(cudf_spark::partial_batch::slots) * 4, stream);
  auto d_indices = make_zeroed_device_vec<int>(kRows, stream);
  auto d_counts  = make_zeroed_device_vec<int>(2, stream);

  cudf_spark::partial_batch batch{};
  batch.key_count   = 1;
  batch.value_count = 4;
  batch.keys[0]     = {reinterpret_cast<uint8_t const*>(d_keys.data()), nullptr, d_masks.data(), false};
  for (int j = 0; j < 4; ++j) {
    batch.values[j] = {reinterpret_cast<uint8_t*>(d_data.data() + kRows * j),
                       d_masks.data() + (j + 1) * kWords,
                       true,
                       static_cast<cudf_spark::partial_op>(j)};
  }

  ASSERT_EQ(cudf_spark::streaming_pre_aggregate(
              batch, kRows, d_owners.data(), d_states.data(), d_indices.data(), d_counts.data(), stream),
            cudaSuccess);

  auto const h_counts  = copy_to_host(d_counts, stream);
  auto const h_indices = copy_to_host(d_indices, stream);
  h_masks              = copy_to_host(d_masks, stream);
  h_data               = copy_to_host(d_data, stream);

  EXPECT_GT(h_counts[1], 0);
  EXPECT_EQ(h_counts[0], 2 + h_counts[1]);

  int64_t total   = 0;
  int64_t count   = 0;
  int64_t lo      = INT64_MAX;
  int64_t hi      = INT64_MIN;
  int null_groups = 0;
  int other       = 0;
  for (int i = 0; i < h_counts[0]; ++i) {
    int const row       = h_indices[i];
    auto const is_valid = [&h_masks, row](int col_idx) -> bool {
      return (h_masks[col_idx * kWords + row / 32] & (1U << (row % 32))) != 0U;
    };
    EXPECT_TRUE(is_valid(4));
    if (!is_valid(0)) {
      ++null_groups;
      EXPECT_FALSE(is_valid(1));
      EXPECT_FALSE(is_valid(2));
      EXPECT_FALSE(is_valid(3));
      EXPECT_EQ(h_data[3 * kRows + row], 0);
    } else if (h_keys[row] != 7) {
      ++other;
      EXPECT_EQ(h_data[2 * kRows + row], 156);
      EXPECT_EQ(h_data[3 * kRows + row], 1);
    } else {
      if (is_valid(1)) { lo = std::min(lo, h_data[row]); }
      if (is_valid(2)) { hi = std::max(hi, h_data[kRows + row]); }
      if (is_valid(3)) { total += h_data[2 * kRows + row]; }
      count += h_data[3 * kRows + row];
    }
  }
  EXPECT_EQ(null_groups, 1);
  EXPECT_EQ(other, 1);
  EXPECT_EQ(count, 508);
  EXPECT_EQ(lo, -100);
  EXPECT_EQ(hi, 412);
  EXPECT_EQ(total, 513 * 156 - (31 + 32 + 255 + 256 + 257 - 500));
}

TEST_F(StreamingPrimitivesTest, ColumnCodecsFloatAlpStringOffsetsAndDeltaWords)
{
  auto stream = cuda::stream{cuda::device_ref{rmm::get_current_cuda_device().value()}};

  std::array<uint8_t, 8> const raw{0, 1, 2, 3, 4, 5, 6, 7};
  std::array<uint8_t, 8> split{};
  cudf_spark::codec::split_offsets(raw, split);
  EXPECT_EQ(split, (std::array<uint8_t, 8>{0, 4, 1, 5, 2, 6, 3, 7}));

  constexpr uint32_t kRows = 513;
  std::vector<double> values(kRows);
  for (uint32_t i = 0; i < kRows; ++i) {
    values[i] = (static_cast<int>(i) - 256) / 100.0;
  }
  cudf_spark::codec::Bytes const float_bytes{reinterpret_cast<uint8_t const*>(values.data()),
                                             values.size() * sizeof(double)};
  auto const encoded_floats =
    cudf_spark::codec::encode(float_bytes, cudf_spark::codec::float64, kRows);
  ASSERT_FALSE(encoded_floats.empty());
  auto const float_layout =
    cudf_spark::codec::inspect(encoded_floats, cudf_spark::codec::float64, kRows);
  EXPECT_EQ(float_layout.mode, cudf_spark::codec::cents);

  auto d_float_src = make_device_vec<uint8_t>(encoded_floats, stream);
  auto d_float_out = make_zeroed_device_vec<uint8_t>(float_bytes.size(), stream);
  ASSERT_EQ(cudf_spark::codec::decode(float_layout, d_float_src.data(), d_float_out.data(), stream),
            cudaSuccess);
  auto const h_float_out = copy_to_host(d_float_out, stream);
  EXPECT_EQ(std::memcmp(h_float_out.data(), float_bytes.data(), float_bytes.size()), 0);

  std::vector<uint32_t> str_offsets(kRows + 1, 0U);
  for (uint32_t i = 0; i < kRows; ++i) {
    str_offsets[i + 1] = str_offsets[i] + 5U + (i % 11U);
  }
  cudf_spark::codec::Bytes const str_bytes{reinterpret_cast<uint8_t const*>(str_offsets.data()),
                                           str_offsets.size() * sizeof(uint32_t)};
  auto const encoded_str =
    cudf_spark::codec::encode(str_bytes, cudf_spark::codec::string_offsets, kRows);
  ASSERT_FALSE(encoded_str.empty());
  auto const str_layout = cudf_spark::codec::inspect(
    encoded_str, cudf_spark::codec::string_offsets, kRows, str_offsets.back());

  auto d_str_src = make_device_vec<uint8_t>(encoded_str, stream);
  auto d_str_out = make_zeroed_device_vec<uint8_t>(str_bytes.size(), stream);
  ASSERT_EQ(cudf_spark::codec::decode(str_layout, d_str_src.data(), d_str_out.data(), stream),
            cudaSuccess);
  auto const h_str_out = copy_to_host(d_str_out, stream);
  EXPECT_EQ(std::memcmp(h_str_out.data(), str_bytes.data(), str_bytes.size()), 0);

  constexpr std::size_t kDeltaWords = 4'608;
  std::vector<uint32_t> h_interleaved(kDeltaWords);
  for (std::size_t i = 0; i < kDeltaWords; ++i) {
    h_interleaved[i] = (i % 2U == 0U) ? static_cast<uint32_t>(100'000U + i / 2U) : 0x0042'0000U;
  }
  auto d_words = make_device_vec<uint32_t>(h_interleaved, stream);
  std::array<uint32_t*, 1> const h_ptrs{d_words.data()};
  std::array<std::size_t, 1> const h_sizes{kDeltaWords * sizeof(uint32_t)};
  auto d_ptrs  = make_device_vec<uint32_t*>(h_ptrs, stream);
  auto d_sizes = make_device_vec<std::size_t>(h_sizes, stream);
  auto d_modes = make_zeroed_device_vec<uint32_t>(1, stream);

  ASSERT_EQ(cudf_spark::codec::delta_words(
              d_ptrs.data(), d_sizes.data(), d_modes.data(), 1, false, false, stream),
            cudaSuccess);
  EXPECT_EQ(copy_to_host(d_modes, stream)[0], 3U);

  ASSERT_EQ(cudf_spark::codec::delta_words(
              d_ptrs.data(), d_sizes.data(), d_modes.data(), 1, true, false, stream),
            cudaSuccess);
  EXPECT_EQ(copy_to_host(d_words, stream), h_interleaved);
}

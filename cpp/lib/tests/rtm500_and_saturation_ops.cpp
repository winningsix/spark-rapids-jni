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

#include <cudf_spark/dense_key_join.hpp>
#include <cudf_spark/ops/exact_reduction.hpp>
#include <cudf_spark/ops/join_chain_executor.hpp>
#include <cudf_spark/ops/kudo_split_assemble.hpp>
#include <cudf_spark/ops/packed_pages.hpp>
#include <cudf_spark/ops/shuffle_router.hpp>
#include <cudf_spark/parquet_page_coalesce.hpp>
#include <cudf_spark/parquet_page_upload.hpp>
#include <cudf_spark/plan/stage_plan_ir.hpp>
#include <cudf_spark/runtime/device_calibrator.hpp>
#include <cudf_spark/runtime/stream_dma.hpp>
#include <cudf_spark/spill/cucascade_pool.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/sorting.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/table_utilities.hpp>

#ifdef HAVE_KVIKIO
#include <kvikio/bounce_buffer.hpp>
#endif
#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" {
cudaError_t __real_cudaMemcpyBatchAsync(void* const* dsts,
                                        void const* const* srcs,
                                        std::size_t const* sizes,
                                        std::size_t count,
                                        cudaMemcpyAttributes* attrs,
                                        std::size_t* attrs_idxs,
                                        std::size_t num_attrs,
                                        cudaStream_t stream);

cudaError_t __real_cudaMemcpyBatchAsync_ptsz(void* const* dsts,
                                             void const* const* srcs,
                                             std::size_t const* sizes,
                                             std::size_t count,
                                             cudaMemcpyAttributes* attrs,
                                             std::size_t* attrs_idxs,
                                             std::size_t num_attrs,
                                             cudaStream_t stream);

static bool is_compute_sanitizer_attached() noexcept
{
  static bool const attached = []() {
    std::ifstream maps{"/proc/self/maps"};
    std::string line{};
    while (std::getline(maps, line)) {
      if (line.find("sanitizer") != std::string::npos) { return true; }
    }
    return false;
  }();
  return attached;
}

cudaError_t __wrap_cudaMemcpyBatchAsync(void* const* dsts,
                                        void const* const* srcs,
                                        std::size_t const* sizes,
                                        std::size_t count,
                                        cudaMemcpyAttributes* attrs,
                                        std::size_t* attrs_idxs,
                                        std::size_t num_attrs,
                                        cudaStream_t stream)
{
  if (!is_compute_sanitizer_attached()) {
    return __real_cudaMemcpyBatchAsync(
      dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, stream);
  }
  for (std::size_t i = 0; i < count; ++i) {
    cudaError_t const rc = cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDefault, stream);
    if (rc != cudaSuccess) { return rc; }
  }
  return cudaSuccess;
}

cudaError_t __wrap_cudaMemcpyBatchAsync_ptsz(void* const* dsts,
                                             void const* const* srcs,
                                             std::size_t const* sizes,
                                             std::size_t count,
                                             cudaMemcpyAttributes* attrs,
                                             std::size_t* attrs_idxs,
                                             std::size_t num_attrs,
                                             cudaStream_t stream)
{
  if (!is_compute_sanitizer_attached()) {
    return __real_cudaMemcpyBatchAsync_ptsz(
      dsts, srcs, sizes, count, attrs, attrs_idxs, num_attrs, stream);
  }
  for (std::size_t i = 0; i < count; ++i) {
    cudaError_t const rc = cudaMemcpyAsync(dsts[i], srcs[i], sizes[i], cudaMemcpyDefault, stream);
    if (rc != cudaSuccess) { return rc; }
  }
  return cudaSuccess;
}
}  // extern "C"

namespace {

constexpr std::size_t kMiB = 1'048'576ULL;
constexpr std::size_t kGiB = 1'073'741'824ULL;

struct ZeroInitInputMr final {
  cuda::mr::device_resource_ref upstream;
  explicit ZeroInitInputMr(cuda::mr::device_resource_ref u) : upstream(u) {}

  [[nodiscard]] void* allocate(cuda::stream_ref s,
                               std::size_t bytes,
                               std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    void* p = upstream.allocate(s, bytes, alignment);
    if (p != nullptr && bytes > 0ULL) { (void)cudaMemsetAsync(p, 0, bytes, s.get()); }
    return p;
  }

  void deallocate(cuda::stream_ref s,
                  void* p,
                  std::size_t bytes,
                  std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    upstream.deallocate(s, p, bytes, alignment);
  }

  [[nodiscard]] void* allocate_sync(std::size_t bytes,
                                    std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT)
  {
    void* p = upstream.allocate_sync(bytes, alignment);
    if (p != nullptr && bytes > 0ULL) { (void)cudaMemset(p, 0, bytes); }
    return p;
  }

  void deallocate_sync(void* p,
                       std::size_t bytes,
                       std::size_t alignment = rmm::CUDA_ALLOCATION_ALIGNMENT) noexcept
  {
    upstream.deallocate_sync(p, bytes, alignment);
  }

  friend constexpr void get_property(ZeroInitInputMr const&,
                                     cuda::mr::device_accessible) noexcept
  {
  }

  [[nodiscard]] bool operator==(ZeroInitInputMr const& o) const noexcept
  {
    return upstream == o.upstream;
  }
  [[nodiscard]] bool operator!=(ZeroInitInputMr const& o) const noexcept { return !(*this == o); }
};

struct Rtm500AndSaturationOpsTest : public cudf::test::BaseFixture {
  static void SetUpTestSuite()
  {
    cudf::set_kernel_pinned_copy_threshold(0);
    cudf::config_default_pinned_memory_resource(cudf::pinned_mr_options{0});
    static rmm::mr::pinned_host_memory_resource direct_pinned_mr{};
    cudf::set_pinned_memory_resource(direct_pinned_mr);
  }

  static void TearDownTestSuite()
  {
#ifdef HAVE_KVIKIO
    kvikio::CudaPinnedBounceBufferPool::instance().clear();
    kvikio::CudaPageAlignedPinnedBounceBufferPool::instance().clear();
#endif
  }
};

std::unique_ptr<cudf::table> sort_table_lexicographic(cudf::table_view tv)
{
  if (tv.num_rows() <= 1) { return std::make_unique<cudf::table>(tv); }
  return cudf::sort(tv);
}

void append_parquet_v1_def_prefix(std::vector<uint8_t>& buf, uint32_t num_rows)
{
  uint32_t run = num_rows * 2U;
  std::vector<uint8_t> varint;
  do {
    uint8_t b = static_cast<uint8_t>(run & 127U);
    run >>= 7U;
    if (run != 0U) { b |= 128U; }
    varint.push_back(b);
  } while (run != 0U);
  varint.push_back(1U);  // definition level = 1 (all present)
  uint32_t const prefix_len = static_cast<uint32_t>(varint.size());
  buf.push_back(static_cast<uint8_t>(prefix_len & 0xFFU));
  buf.push_back(static_cast<uint8_t>((prefix_len >> 8U) & 0xFFU));
  buf.push_back(static_cast<uint8_t>((prefix_len >> 16U) & 0xFFU));
  buf.push_back(static_cast<uint8_t>((prefix_len >> 24U) & 0xFFU));
  buf.insert(buf.end(), varint.begin(), varint.end());
}

std::vector<uint8_t> build_parquet_v1_plain_page(std::span<uint8_t const> values_bytes,
                                                 uint32_t num_rows)
{
  std::vector<uint8_t> out;
  append_parquet_v1_def_prefix(out, num_rows);
  out.insert(out.end(), values_bytes.begin(), values_bytes.end());
  return out;
}

std::vector<uint8_t> build_parquet_v1_dict_data_page(std::span<uint32_t const> indices,
                                                     uint8_t bit_width)
{
  constexpr std::size_t kTileRows = 63ULL * 8ULL;
  std::vector<uint8_t> out;
  append_parquet_v1_def_prefix(out, static_cast<uint32_t>(indices.size()));
  out.push_back(bit_width);

  std::size_t pos = 0ULL;
  while (pos < indices.size()) {
    std::size_t const tile_n  = std::min<std::size_t>(kTileRows, indices.size() - pos);
    std::size_t const groups  = (tile_n + 7ULL) / 8ULL;
    uint8_t const lit_header  = static_cast<uint8_t>(2ULL * groups + 1ULL);
    out.push_back(lit_header);

    std::size_t const group_bytes = groups * static_cast<std::size_t>(bit_width);
    std::vector<uint8_t> bitbuf(group_bytes, 0U);
    for (std::size_t i = 0ULL; i < tile_n; ++i) {
      uint32_t const val       = indices[pos + i];
      std::size_t const bitpos = i * static_cast<std::size_t>(bit_width);
      for (uint8_t b = 0U; b < bit_width; ++b) {
        if (((val >> b) & 1U) != 0U) {
          bitbuf[(bitpos + b) / 8ULL] |= static_cast<uint8_t>(1U << ((bitpos + b) % 8ULL));
        }
      }
    }
    out.insert(out.end(), bitbuf.begin(), bitbuf.end());
    pos += tile_n;
  }
  return out;
}

}  // namespace

TEST_F(Rtm500AndSaturationOpsTest, CalibratedSingleProcess8Stream549MiBAndCudaAsyncPool)
{
  cudf_spark::DeviceProfile profile_32g{};
  profile_32g.device_id          = 0;
  profile_32g.total_vram_bytes   = 32ULL * kGiB;
  profile_32g.free_vram_bytes    = 32ULL * kGiB;
  profile_32g.sm_count           = 84;
  profile_32g.async_engine_count = 2;
  profile_32g.host_ram_bytes     = 256ULL * kGiB;

  cudf_spark::populate_derived_budgets(profile_32g);
  EXPECT_GE(profile_32g.recommended_pool_bytes, 28ULL * kGiB);
  EXPECT_EQ(profile_32g.max_concurrent_permits, 8U);
  EXPECT_EQ(profile_32g.recommended_streams, 8U);
  EXPECT_EQ(profile_32g.max_admission_permits, 12U);
  EXPECT_TRUE(profile_32g.prefer_single_process);
  EXPECT_EQ(profile_32g.recommended_batch_bytes(1U), 549ULL * kMiB);
  EXPECT_EQ(profile_32g.recommended_decode_batch_bytes, 549ULL * kMiB);
  EXPECT_EQ(profile_32g.recommended_host_rx_pool_bytes, 5'120ULL * kMiB);

  auto const live_profile = cudf_spark::calibrate_device(0, 4ULL * kMiB);
  if (live_profile.supports_cuda_async_pool && !is_compute_sanitizer_attached()) {
    cudf_spark::CalibratedCudaAsyncPool async_pool{16ULL * kMiB, 128ULL * kMiB, 0};
    ASSERT_NE(async_pool.pool_handle(), nullptr);
    async_pool.reset_used_mem_high();

    std::array<cuda::stream, 8> streams{
      cuda::stream{cuda::device_ref{0}},
      cuda::stream{cuda::device_ref{0}},
      cuda::stream{cuda::device_ref{0}},
      cuda::stream{cuda::device_ref{0}},
      cuda::stream{cuda::device_ref{0}},
      cuda::stream{cuda::device_ref{0}},
      cuda::stream{cuda::device_ref{0}},
      cuda::stream{cuda::device_ref{0}},
    };
    {
      std::vector<rmm::device_buffer> bufs;
      bufs.reserve(streams.size());
      for (std::size_t idx = 0; idx < streams.size(); ++idx) {
        bufs.emplace_back(2ULL * kMiB, streams[idx], async_pool.resource_ref());
        ASSERT_EQ(
          cudaMemsetAsync(bufs.back().data(), static_cast<int>(idx + 1), 2ULL * kMiB, streams[idx].get()),
          cudaSuccess);
      }
      for (auto& st : streams) {
        st.sync();
      }
    }
    EXPECT_GE(async_pool.used_mem_high_bytes(), 8ULL * kMiB);
  }
}

TEST_F(Rtm500AndSaturationOpsTest, ShuffleDirect1PassParityBoundaryAndBatchedLz4)
{
  using cudf_spark::ops::CoalescedLz4PartitionBatch;
  using cudf_spark::ops::ShuffleRouter;

  // Test exact boundary 32'767 (multipass fallback) vs 32'768 (1-pass direct layout) + sliced input
  int32_t const base_offset = 13;
  for (int32_t nrows : {32'767, 32'768}) {
    int32_t const alloc_rows = nrows + base_offset;
    std::vector<int32_t> c0(static_cast<std::size_t>(alloc_rows));
    std::vector<int64_t> c1(static_cast<std::size_t>(alloc_rows));
    std::vector<double> c2(static_cast<std::size_t>(alloc_rows));
    for (int32_t i = 0; i < alloc_rows; ++i) {
      // Include negative values, extreme values, skew, and empty buckets (mod 17 skips buckets)
      c0[static_cast<std::size_t>(i)] =
        (i == base_offset)       ? std::numeric_limits<int32_t>::min()
        : (i == base_offset + 1) ? std::numeric_limits<int32_t>::max()
        : (i % 5 == 0)           ? -42
                                 : (i * 17 - 1'000);
      c1[static_cast<std::size_t>(i)] = static_cast<int64_t>(i) * -100'003LL;
      c2[static_cast<std::size_t>(i)] = static_cast<double>(i) * 0.5;
    }

    cudf::test::fixed_width_column_wrapper<int32_t> w0(c0.begin(), c0.end());
    cudf::test::fixed_width_column_wrapper<int64_t> w1(c1.begin(), c1.end());
    cudf::test::fixed_width_column_wrapper<double> w2(c2.begin(), c2.end());
    cudf::table_view full_tv{{w0, w1, w2}};
    auto const sliced_views = cudf::slice(full_tv, {base_offset, base_offset + nrows});
    cudf::table_view tv     = sliced_views.front();

    cudf_spark::ExecContext ctx{};
    int const key_cols[]{0, 1};
    int const nparts = 37;

    auto direct_res = ShuffleRouter::pack_partitions_direct(tv, key_cols, nparts, ctx);
    auto multi_res  = ShuffleRouter::pack_partitions_multipass(tv, key_cols, nparts, ctx);

    EXPECT_EQ(direct_res.stats.used_direct_layout, nrows >= 32'768);
    if (direct_res.stats.used_direct_layout) {
      EXPECT_EQ(direct_res.stats.h2d_uploads, 1U);
      EXPECT_EQ(direct_res.stats.d2h_downloads, 1U);
    }
    ASSERT_EQ(direct_res.row_counts, multi_res.row_counts);
    ASSERT_EQ(direct_res.partitions.size(), multi_res.partitions.size());

    for (std::size_t p = 0; p < direct_res.partitions.size(); ++p) {
      auto d_sorted = sort_table_lexicographic(cudf::unpack(direct_res.partitions[p].data));
      auto m_sorted = sort_table_lexicographic(cudf::unpack(multi_res.partitions[p].data));
      CUDF_TEST_EXPECT_TABLES_EQUAL(d_sorted->view(), m_sorted->view());
    }

    if (nrows == 32'768) {
      auto encoded = CoalescedLz4PartitionBatch::encode(direct_res.partitions, ctx, true);
      EXPECT_EQ(encoded.h2d_descriptor_uploads, 1U);
      EXPECT_EQ(encoded.d2h_status_downloads, 1U);
      auto decoded = encoded.decode(ctx);
      ASSERT_EQ(decoded.size(), direct_res.partitions.size());
      for (std::size_t p = 0; p < decoded.size(); ++p) {
        auto u1 = cudf::unpack(direct_res.partitions[p].data);
        auto u2 = cudf::unpack(decoded[p]);
        CUDF_TEST_EXPECT_TABLES_EQUAL(u1, u2);
      }
    }
  }

  // Nullable column automatically falls back to multipass cleanly
  std::vector<int32_t> vals(33'000, 7);
  std::vector<bool> valids(33'000, true);
  valids[10] = false;
  cudf::test::fixed_width_column_wrapper<int32_t> null_col(vals.begin(), vals.end(), valids.begin());
  cudf::table_view null_tv{{null_col}};
  EXPECT_FALSE(ShuffleRouter::can_direct_pack(null_tv, 16));
}

TEST_F(Rtm500AndSaturationOpsTest, ShuffleDirect1PassSpeedupBenchmark)
{
  using cudf_spark::ops::ShuffleRouter;

  bool const under_sanitizer = is_compute_sanitizer_attached();
  int32_t const num_rows     = under_sanitizer ? 65'536 : 1'048'576;
  int32_t const num_parts    = 64;
  int32_t const total_iters  = under_sanitizer ? 3 : 11;
  int32_t const warmup_iters = under_sanitizer ? 1 : 2;

  std::vector<int32_t> h0(static_cast<std::size_t>(num_rows));
  std::vector<int32_t> h1(static_cast<std::size_t>(num_rows));
  std::vector<int64_t> h2(static_cast<std::size_t>(num_rows));
  std::vector<int64_t> h3(static_cast<std::size_t>(num_rows));
  std::vector<double> h4(static_cast<std::size_t>(num_rows));
  std::vector<int32_t> h5(static_cast<std::size_t>(num_rows));
  for (int32_t i = 0; i < num_rows; ++i) {
    uint32_t const ui               = static_cast<uint32_t>(i);
    h0[static_cast<std::size_t>(i)] = static_cast<int32_t>(ui * 265'443'576U);
    h1[static_cast<std::size_t>(i)] = static_cast<int32_t>(ui ^ 0x5A5A'5A5AU);
    h2[static_cast<std::size_t>(i)] = static_cast<int64_t>(i) * 17LL;
    h3[static_cast<std::size_t>(i)] = static_cast<int64_t>(num_rows - i);
    h4[static_cast<std::size_t>(i)] = static_cast<double>(i) * 0.25;
    h5[static_cast<std::size_t>(i)] = i % 1'024;
  }

  cudf::test::fixed_width_column_wrapper<int32_t> c0(h0.begin(), h0.end());
  cudf::test::fixed_width_column_wrapper<int32_t> c1(h1.begin(), h1.end());
  cudf::test::fixed_width_column_wrapper<int64_t> c2(h2.begin(), h2.end());
  cudf::test::fixed_width_column_wrapper<int64_t> c3(h3.begin(), h3.end());
  cudf::test::fixed_width_column_wrapper<double> c4(h4.begin(), h4.end());
  cudf::test::fixed_width_column_wrapper<int32_t> c5(h5.begin(), h5.end());
  cudf::table_view tv{{c0, c1, c2, c3, c4, c5}};

  int const keys[]{0, 1};
  cudf_spark::ExecContext ctx{};
  std::unique_ptr<rmm::mr::cuda_async_memory_resource> async_mr;
  if (!under_sanitizer) {
    async_mr = std::make_unique<rmm::mr::cuda_async_memory_resource>();
    ctx.mr   = cuda::mr::device_resource_ref{*async_mr};
  }
  std::vector<double> direct_ms;
  std::vector<double> multipass_ms;

  for (int32_t iter = 0; iter < warmup_iters + total_iters; ++iter) {
    for (int32_t arm = 0; arm < 2; ++arm) {
      bool const run_direct = ((iter + arm) % 2 == 0);
      ctx.stream.sync();
      auto const t0 = std::chrono::steady_clock::now();
      auto res      = run_direct ? ShuffleRouter::pack_partitions_direct(tv, keys, num_parts, ctx)
                                 : ShuffleRouter::pack_partitions_multipass(tv, keys, num_parts, ctx);
      ctx.stream.sync();
      double const elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      int32_t const sum_rows =
        std::accumulate(res.row_counts.begin(), res.row_counts.end(), int32_t{0});
      ASSERT_EQ(sum_rows, num_rows);
      if (run_direct) { ASSERT_TRUE(res.stats.used_direct_layout); }
      if (iter >= warmup_iters) {
        if (run_direct) {
          direct_ms.push_back(elapsed);
        } else {
          multipass_ms.push_back(elapsed);
        }
      }
    }
  }

  std::sort(direct_ms.begin(), direct_ms.end());
  std::sort(multipass_ms.begin(), multipass_ms.end());
  double const med_direct = direct_ms[direct_ms.size() / 2];
  double const med_multi  = multipass_ms[multipass_ms.size() / 2];
  double const speedup    = med_multi / std::max(med_direct, 1.0e-6);

  std::cout << "[SHUFFLE_1PASS_BENCH] rows=" << num_rows << " parts=" << num_parts
            << " direct_median_ms=" << med_direct << " multipass_median_ms=" << med_multi
            << " speedup_x=" << speedup << std::endl;

  if (!under_sanitizer) {
    EXPECT_GT(speedup, 1.25);
    if (char const* metrics_path = std::getenv("CUDF_SPARK_PASS2_METRICS_OUT");
        metrics_path != nullptr && metrics_path[0] != '\0') {
      std::ofstream out{metrics_path};
      out << "{\n"
          << "  \"benchmark_rows\": " << num_rows << ",\n"
          << "  \"benchmark_partitions\": " << num_parts << ",\n"
          << "  \"direct_1pass_median_ms\": " << med_direct << ",\n"
          << "  \"legacy_multipass_median_ms\": " << med_multi << ",\n"
          << "  \"one_pass_shuffle_speedup_x\": " << speedup << "\n"
          << "}\n";
    }
  }
}

TEST_F(Rtm500AndSaturationOpsTest, ExactReductionAsciiGeneralRunsAndPredicateTree)
{
  // 1. Exact 90-bit ASCII grouped reduction with postfix expression & cancellation proof
  int32_t const n = 1'024;
  std::vector<uint8_t> h_k0(static_cast<std::size_t>(n));
  std::vector<uint8_t> h_mask(static_cast<std::size_t>(n), 1U);
  std::vector<double> h_price(static_cast<std::size_t>(n));
  std::vector<double> h_disc(static_cast<std::size_t>(n), 0.25);
  for (int32_t i = 0; i < n; ++i) {
    h_k0[static_cast<std::size_t>(i)] = (i % 2 == 0) ? 'A' : 'F';
    // Alternate +1e8, 0.125, -1e8 to prove 90-bit exact digit accumulation!
    int32_t const g_idx = i / 2;
    if (g_idx % 3 == 0) {
      h_price[static_cast<std::size_t>(i)] = 100'000'000.0;
    } else if (g_idx % 3 == 1) {
      h_price[static_cast<std::size_t>(i)] = 0.125;
    } else {
      h_price[static_cast<std::size_t>(i)] = -100'000'000.0;
    }
  }
  h_mask[1] = 0U;  // Mask out row 1 ('F', +1e8)

  auto stream = cudf::get_default_stream();
  rmm::device_buffer d_k0(h_k0.data(), h_k0.size(), stream);
  rmm::device_buffer d_mask(h_mask.data(), h_mask.size(), stream);
  cudf::test::fixed_width_column_wrapper<double> w_price(h_price.begin(), h_price.end());
  cudf::test::fixed_width_column_wrapper<double> w_disc(h_disc.begin(), h_disc.end());

  // Postfix term 0: price (op 0); term 1: price * (1.0 - disc) -> [0, 100, 1, -2, -3]
  double const* col_ptrs[]{cudf::column_view{w_price}.data<double>(),
                           cudf::column_view{w_disc}.data<double>()};
  double const consts[]{1.0};
  int32_t const prog[]{0, 0, 100, 1, -2, -3};
  int32_t const prog_off[]{0, 1, 6};

  auto const tp = cudf_spark::ExactTermProgram::parse(col_ptrs, consts, prog, prog_off);
  ASSERT_TRUE(tp.has_value());

  int32_t const* key_offs[]{nullptr};
  uint8_t const* key_chrs[]{static_cast<uint8_t const*>(d_k0.data())};
  auto const ascii_groups = cudf_spark::exact_reduce_ascii_groups(
    n, static_cast<uint8_t const*>(d_mask.data()), key_offs, key_chrs, *tp, stream);
  ASSERT_TRUE(ascii_groups.has_value());
  ASSERT_EQ(ascii_groups->size(), 2ULL);

  double expected_a_t0 = 0.0;
  double expected_f_t0 = 0.0;
  for (int32_t i = 0; i < n; ++i) {
    if (h_mask[static_cast<std::size_t>(i)] == 0U) { continue; }
    if (h_k0[static_cast<std::size_t>(i)] == 'A') {
      expected_a_t0 += h_price[static_cast<std::size_t>(i)];
    } else {
      expected_f_t0 += h_price[static_cast<std::size_t>(i)];
    }
  }
  for (auto const& grp : *ascii_groups) {
    if (grp.group_id == ((1ULL << 8U) | 'A')) {
      EXPECT_EQ(grp.count, 512ULL);
      EXPECT_DOUBLE_EQ(grp.terms[0].exact_double(), expected_a_t0);
      EXPECT_DOUBLE_EQ(grp.terms[1].exact_double(), expected_a_t0 * 0.75);
    } else if (grp.group_id == ((1ULL << 8U) | 'F')) {
      EXPECT_EQ(grp.count, 511ULL);
      EXPECT_DOUBLE_EQ(grp.terms[0].exact_double(), expected_f_t0);
      EXPECT_DOUBLE_EQ(grp.terms[1].exact_double(), expected_f_t0 * 0.75);
    } else {
      FAIL() << "Unexpected ASCII tag: " << grp.group_id;
    }
  }

  // 2. General multi-key (INT32, INT64, STRING) exact reduction with sliced columns + >256 fallback
  cudf::test::fixed_width_column_wrapper<int32_t> gk0{99, 1, 2, 1, 2, 1};
  cudf::test::fixed_width_column_wrapper<int64_t> gk1{99, 10, 20, 10, 20, 30};
  cudf::test::strings_column_wrapper gk2{"skip", "us-west", "eu-central", "us-west", "eu-central", "ap-east"};
  cudf::test::fixed_width_column_wrapper<double> gv0{0.0, 10.5, 20.25, 4.5, 9.75, 100.125};

  auto gk_sliced = cudf::slice(cudf::table_view{{gk0, gk1, gk2}}, {1, 6});
  auto gv_sliced = cudf::slice(cudf::table_view{{gv0}}, {1, 6});
  auto const gen_groups =
    cudf_spark::exact_reduce_general_table(gk_sliced.front(), gv_sliced.front(), nullptr, stream);
  ASSERT_TRUE(gen_groups.has_value());
  ASSERT_EQ(gen_groups->size(), 3ULL);

  double total_gen = 0.0;
  uint64_t total_cnt = 0;
  for (auto const& grp : *gen_groups) {
    total_cnt += grp.count;
    total_gen += grp.terms[0].exact_double();
  }
  EXPECT_EQ(total_cnt, 5ULL);
  EXPECT_DOUBLE_EQ(total_gen, 145.125);

  // Verify >256 distinct groups returns std::nullopt cleanly
  std::vector<int32_t> many_k(300);
  std::iota(many_k.begin(), many_k.end(), 0);
  std::vector<double> many_v(300, 1.0);
  cudf::test::fixed_width_column_wrapper<int32_t> w_many_k(many_k.begin(), many_k.end());
  cudf::test::fixed_width_column_wrapper<double> w_many_v(many_v.begin(), many_v.end());
  EXPECT_FALSE(
    cudf_spark::exact_reduce_general_table(cudf::table_view{{w_many_k}}, cudf::table_view{{w_many_v}})
      .has_value());

  // 3. Sorted 1-key and 2-key primary runs
  cudf::test::fixed_width_column_wrapper<int64_t> r_k0{10, 10, 20, 30, 30, 30};
  cudf::test::fixed_width_column_wrapper<int64_t> r_k1{1, 2, 1, 5, 5, 6};
  cudf::test::fixed_width_column_wrapper<double> r_v{1.5, 2.5, 4.0, 0.25, 0.75, 3.0};
  rmm::device_buffer r_out(8ULL * 8ULL * sizeof(int64_t), stream);

  int32_t const runs1_cnt = cudf_spark::exact_reduce_runs_raw(
    6,
    cudf::column_view{r_k0}.data<int64_t>(),
    cudf::column_view{r_v}.data<double>(),
    static_cast<int64_t*>(r_out.data()),
    8,
    nullptr,
    0,
    stream);
  EXPECT_EQ(runs1_cnt, 3);

  int32_t const runs2_cnt = cudf_spark::exact_reduce_runs2_raw(
    6,
    cudf::column_view{r_k0}.data<int64_t>(),
    cudf::column_view{r_k1}.data<int64_t>(),
    cudf::column_view{r_v}.data<double>(),
    static_cast<int64_t*>(r_out.data()),
    8,
    nullptr,
    0,
    stream);
  EXPECT_EQ(runs2_cnt, 5);

  // 4. Fused postfix predicate tree: (k0 in [10, 20] AND str STARTSWITH "us") OR k0 == 30
  cudf::test::strings_column_wrapper p_str{"us-east", "eu-west", "us-west", "ap-south", "eu-north", "us-central"};
  cudf::strings_column_view p_scv{cudf::column_view{p_str}};
  uint64_t prefix_lo = uint64_t{'u'} | (uint64_t{'s'} << 8U);

  std::vector<cudf_spark::RangeFilterDescriptor> tree{
    // Leaf 1: r_k0 in [10, 20]
    {.data        = reinterpret_cast<int64_t>(cudf::column_view{r_k0}.data<int64_t>()),
     .validity    = 0,
     .width_flags = 8,
     .lower       = 10,
     .upper       = 20},
    // Leaf 2: p_str STARTSWITH "us" (2 descriptors: header + 2-byte literal)
    {.data        = reinterpret_cast<int64_t>(p_scv.offsets().data<int32_t>()),
     .validity    = 0,
     .width_flags = cudf_spark::exact_pred::kStringSet | cudf_spark::exact_pred::kPrefix,
     .lower       = reinterpret_cast<int64_t>(p_scv.chars_begin(stream)),
     .upper       = 1},
    {.data = 0, .validity = 0, .width_flags = 2, .lower = static_cast<int64_t>(prefix_lo), .upper = 0},
    // AND
    {.data = 0, .validity = 0, .width_flags = cudf_spark::exact_pred::kAndOp, .lower = 0, .upper = 0},
    // Leaf 3: r_k0 in [30, 30]
    {.data        = reinterpret_cast<int64_t>(cudf::column_view{r_k0}.data<int64_t>()),
     .validity    = 0,
     .width_flags = 8,
     .lower       = 30,
     .upper       = 30},
    // OR
    {.data = 0, .validity = 0, .width_flags = cudf_spark::exact_pred::kOrOp, .lower = 0, .upper = 0},
  };

  auto pred_mask = cudf_spark::exact_filter_predicate_tree(6, tree, stream);
  cudf::test::fixed_width_column_wrapper<bool> expected_mask{true, false, true, true, true, true};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(pred_mask->view(), expected_mask);
}

TEST_F(Rtm500AndSaturationOpsTest, PackedPagesSnappyDecodeRleExpandAndHybridBloom)
{
  ASSERT_TRUE(cudf_spark::init_packed_pages_nvcomp());
  auto stream = cudf::get_default_stream();

  // 1. PackedPages multi-tile plain (INT64) + 3-bit dictionary (INT32, 600 rows > 504 tile)
  std::vector<int32_t> dict_entries{100, 200, 300, 400, 500, 600};
  std::vector<uint8_t> raw_dict_bytes(dict_entries.size() * sizeof(int32_t));
  std::memcpy(raw_dict_bytes.data(), dict_entries.data(), raw_dict_bytes.size());

  int32_t const dict_rows = 600;
  std::vector<uint32_t> dict_idx(static_cast<std::size_t>(dict_rows));
  std::vector<int32_t> expected_i32(static_cast<std::size_t>(dict_rows));
  for (int32_t i = 0; i < dict_rows; ++i) {
    uint32_t const ix                       = static_cast<uint32_t>((i * 5 + 3) % dict_entries.size());
    dict_idx[static_cast<std::size_t>(i)]   = ix;
    expected_i32[static_cast<std::size_t>(i)] = dict_entries[ix];
  }
  auto const raw_dict_data_page = build_parquet_v1_dict_data_page(dict_idx, 3U);

  int32_t const plain_rows = 520;
  std::vector<int64_t> expected_i64(static_cast<std::size_t>(plain_rows));
  for (int32_t i = 0; i < plain_rows; ++i) {
    expected_i64[static_cast<std::size_t>(i)] = static_cast<int64_t>(i) * 1'000'003LL - 50'000LL;
  }
  auto const raw_plain_page = build_parquet_v1_plain_page(
    std::span<uint8_t const>{reinterpret_cast<uint8_t const*>(expected_i64.data()),
                             expected_i64.size() * sizeof(int64_t)},
    static_cast<uint32_t>(plain_rows));

  std::vector<std::span<uint8_t const>> raw_chunks{
    raw_dict_bytes,
    raw_dict_data_page,
    raw_plain_page,
  };
  auto comp_bufs = cudf_spark::compress_snappy_host_chunks(raw_chunks, stream);
  ASSERT_EQ(comp_bufs.size(), 3ULL);

  auto out_i32 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, dict_rows, cudf::mask_state::UNALLOCATED, stream);
  auto out_i64 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, plain_rows, cudf::mask_state::UNALLOCATED, stream);

  std::vector<cudf_spark::PackedPageDescriptor> pages{
    // Page 0: INT32 dictionary page (dst_ptr == nullptr)
    {.compressed_ptr     = comp_bufs[0].data(),
     .compressed_bytes   = comp_bufs[0].size(),
     .uncompressed_bytes = raw_dict_bytes.size(),
     .dst_ptr            = nullptr,
     .element_width      = 4,
     .num_values         = static_cast<int32_t>(dict_entries.size()),
     .dict_page_index    = -1},
    // Page 1: INT32 3-bit dictionary data page referencing Page 0
    {.compressed_ptr     = comp_bufs[1].data(),
     .compressed_bytes   = comp_bufs[1].size(),
     .uncompressed_bytes = raw_dict_data_page.size(),
     .dst_ptr            = out_i32->mutable_view().data<int32_t>(),
     .element_width      = 4,
     .num_values         = dict_rows,
     .dict_page_index    = 0},
    // Page 2: INT64 plain page
    {.compressed_ptr     = comp_bufs[2].data(),
     .compressed_bytes   = comp_bufs[2].size(),
     .uncompressed_bytes = raw_plain_page.size(),
     .dst_ptr            = out_i64->mutable_view().data<int64_t>(),
     .element_width      = 8,
     .num_values         = plain_rows,
     .dict_page_index    = -1},
  };

  ASSERT_TRUE(cudf_spark::decode_packed_pages(pages, stream));
  cudf::test::fixed_width_column_wrapper<int32_t> exp_i32_col(expected_i32.begin(), expected_i32.end());
  cudf::test::fixed_width_column_wrapper<int64_t> exp_i64_col(expected_i64.begin(), expected_i64.end());
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(out_i32->view(), exp_i32_col);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(out_i64->view(), exp_i64_col);

  // 2. Host BMI2/SSSE3 RLE dictionary expand + GPU byte-dictionary string unpack
  std::vector<uint32_t> small_ids{0, 1, 2, 3, 1, 0, 2, 3, 2, 1};
  auto const small_rle_page = build_parquet_v1_dict_data_page(small_ids, 2U);
  std::vector<uint8_t> expanded_ids(small_ids.size());
  ASSERT_TRUE(cudf_spark::expand_rle_dictionary_ids(
    small_rle_page, expanded_ids, static_cast<int32_t>(small_ids.size()), 0, 4));
  for (std::size_t i = 0; i < small_ids.size(); ++i) {
    EXPECT_EQ(expanded_ids[i], static_cast<uint8_t>(small_ids[i]));
  }

  std::array<uint8_t, 4> const remap{10U, 20U, 30U, 40U};
  std::vector<uint8_t> remapped_ids(small_ids.size());
  ASSERT_TRUE(cudf_spark::expand_rle_dictionary_ids_remap(
    small_rle_page, remapped_ids, static_cast<int32_t>(small_ids.size()), remap));
  for (std::size_t i = 0; i < small_ids.size(); ++i) {
    EXPECT_EQ(remapped_ids[i], remap[small_ids[i]]);
  }

  rmm::device_buffer d_chars(expanded_ids.data(), expanded_ids.size(), stream);
  rmm::device_buffer d_offs((expanded_ids.size() + 1ULL) * sizeof(int32_t), stream);
  std::array<uint8_t, 4> const ascii_dict{'N', 'R', 'A', 'F'};
  cudf_spark::unpack_byte_dictionary_strings(
    static_cast<uint8_t*>(d_chars.data()),
    static_cast<int32_t*>(d_offs.data()),
    static_cast<int32_t>(small_ids.size()),
    ascii_dict,
    stream);
  stream.sync();
  std::vector<uint8_t> h_chars(small_ids.size());
  ASSERT_EQ(
    cudaMemcpy(h_chars.data(), d_chars.data(), h_chars.size(), cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(h_chars[0], 'N');
  EXPECT_EQ(h_chars[1], 'R');
  EXPECT_EQ(h_chars[2], 'A');
  EXPECT_EQ(h_chars[3], 'F');

  // 3. GPU HybridBloom V1 & V2 fused build, probe (with sliced nullable STRINGs), and mask expand
  std::vector<std::string> b_strs{"skip", "key_alpha", "key_beta", "key_gamma", "null_slot"};
  std::vector<bool> b_valid{true, true, true, true, false};
  cudf::test::strings_column_wrapper w_build_str(b_strs.begin(), b_strs.end(), b_valid.begin());
  auto const build_sliced = cudf::slice(cudf::column_view{w_build_str}, {1, 5}).front();

  std::vector<std::string> p_strs{"skip", "key_gamma", "absent_key_1", "key_alpha", "null_probe", "absent_key_2"};
  std::vector<bool> p_valid{true, true, true, true, false, true};
  cudf::test::strings_column_wrapper w_probe_str(p_strs.begin(), p_strs.end(), p_valid.begin());
  auto const probe_sliced = cudf::slice(cudf::column_view{w_probe_str}, {1, 6}).front();

  for (int32_t ver : {1, 2}) {
    auto const params = cudf_spark::compute_hybrid_bloom_params(1'024, 32ULL * kGiB, ver);
    auto bloom_buf    = cudf_spark::hybrid_bloom_build(build_sliced, params, false, stream);
    cudf::device_span<uint8_t const> bloom_span{
      static_cast<uint8_t const*>(bloom_buf.data()), bloom_buf.size()};
    auto hits = cudf_spark::hybrid_bloom_probe(bloom_span, probe_sliced, 42, false, stream);
    cudf::test::fixed_width_column_wrapper<bool> exp_hits{true, false, true, false, false};
    CUDF_TEST_EXPECT_COLUMNS_EQUAL(hits->view(), exp_hits);
  }

  cudf::test::fixed_width_column_wrapper<bool> parent_mask{true, false, true, false, true, true};
  cudf::test::fixed_width_column_wrapper<bool> compact_hits{true, false, true, false};
  auto expanded_mask =
    cudf_spark::hybrid_bloom_expand_mask(parent_mask, compact_hits, stream);
  cudf::test::fixed_width_column_wrapper<bool> exp_expanded{true, false, false, false, true, false};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(expanded_mask->view(), exp_expanded);
}

TEST_F(Rtm500AndSaturationOpsTest, KudoDeviceSplitAndMultiFrameZeroCopyAssemble)
{
  using LCW = cudf::test::lists_column_wrapper<int64_t>;
  auto stream = cudf::get_default_stream();

  auto prev_ref = cudf::get_current_device_resource_ref();
  ZeroInitInputMr zero_input_mr{prev_ref};
  auto prev_any = cudf::set_current_device_resource(cuda::mr::device_resource_ref{zero_input_mr});

  // Build rich nested schema: INT32 (nullable), DECIMAL64, STRING (nullable), LIST<INT64>, STRUCT<INT32, STRING>
  cudf::test::fixed_width_column_wrapper<int32_t> col_int(
    {999, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100},
    {true, true, false, true, true, false, true, true, true, false, true});
  cudf::test::fixed_point_column_wrapper<int64_t> col_dec(
    {0, 125, -250, 375, 500, -625, 750, 875, -1'000, 1'125, 1'250}, numeric::scale_type{-2});
  cudf::test::strings_column_wrapper col_str(
    {"drop", "one", "", "three_utf8_é", "four", "null_s", "six", "seven", "eight", "", "ten"},
    {true, true, true, true, true, false, true, true, true, true, true});
  LCW col_list{
    {0},
    {1, 2},
    {},
    {3, 4, 5},
    {6},
    {7, 8},
    {},
    {9},
    {10, 11, 12},
    {13},
    {14, 15},
  };
  cudf::test::fixed_width_column_wrapper<int32_t> st_f0{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  cudf::test::strings_column_wrapper st_f1{"x", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j"};
  std::vector<bool> st_valids{
    true, true, true, false, true, true, true, false, true, true, true};
  cudf::test::structs_column_wrapper col_struct({st_f0, st_f1}, st_valids.begin());
  stream.sync();
  (void)cudf::set_current_device_resource(std::move(prev_any));

  // Slice off row 0 so every root column has non-zero offset = 1 (10 logical rows)
  cudf::table_view full_tv{{col_int, col_dec, col_str, col_list, col_struct}};
  auto const sliced_tvs = cudf::slice(full_tv, {1, 11});
  cudf::table_view src_tv = sliced_tvs.front();

  // Split into 5 partitions including an empty interior partition [3, 3):
  // P0=[0,3), P1=[3,3), P2=[3,7), P3=[7,9), P4=[9,10)
  std::vector<cudf::size_type> const splits{3, 3, 7, 9};
  auto split_res = cudf_spark::kudo_split(src_tv, splits, stream);
  ASSERT_EQ(split_res.num_partitions(), 5ULL);

  // 1. Contiguous kudo_assemble round-trip
  cudf::device_span<uint8_t const> all_bytes{
    static_cast<uint8_t const*>(split_res.partitions->data()), split_res.partitions->size()};
  cudf::device_span<std::size_t const> all_offs{
    split_res.offsets.data(), split_res.offsets.size()};
  auto full_assembled = cudf_spark::kudo_assemble(split_res.metadata, all_bytes, all_offs, stream);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(src_tv, full_assembled.view());

  // 2. Disjoint multi-frame zero-copy assemble on permuted subset {P3, P1(empty), P0, P4}
  //    using statistics_resource_adaptor to verify exact single-allocation output_mr accounting!
  rmm::mr::statistics_resource_adaptor out_mr{cudf::get_current_device_resource_ref()};

  std::vector<rmm::device_buffer> disjoint_allocs;
  std::vector<cudf::device_span<uint8_t const>> frame_spans;
  for (std::size_t p_idx : {3ULL, 1ULL, 0ULL, 4ULL}) {
    auto orig_span = split_res.partition_frame(p_idx);
    rmm::device_buffer copy_buf(orig_span.size(), stream);
    if (orig_span.size() > 0ULL) {
      ASSERT_EQ(cudaMemsetAsync(copy_buf.data(), 0, orig_span.size(), stream.get()), cudaSuccess);
      ASSERT_EQ(
        cudaMemcpyAsync(
          copy_buf.data(), orig_span.data(), orig_span.size(), cudaMemcpyDeviceToDevice, stream.get()),
        cudaSuccess);
    }
    disjoint_allocs.push_back(std::move(copy_buf));
    frame_spans.emplace_back(
      static_cast<uint8_t const*>(disjoint_allocs.back().data()), disjoint_allocs.back().size());
  }

  auto permuted_assembled = cudf_spark::kudo_assemble_frames(
    split_res.metadata,
    frame_spans,
    stream,
    cuda::mr::device_resource_ref{out_mr});

  EXPECT_EQ(out_mr.get_bytes_counter().value,
            static_cast<int64_t>(permuted_assembled.shared_buffer.size()));
  EXPECT_EQ(out_mr.get_bytes_counter().total,
            static_cast<int64_t>(permuted_assembled.shared_buffer.size()));

  // Expected rows: P3=[7,9), P0=[0,3), P4=[9,10) -> indices {7, 8, 0, 1, 2, 9} of src_tv
  cudf::test::fixed_width_column_wrapper<int32_t> gather_map{7, 8, 0, 1, 2, 9};
  auto expected_permuted = cudf::gather(src_tv, gather_map);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(expected_permuted->view(), permuted_assembled.view());
}

TEST_F(Rtm500AndSaturationOpsTest, DenseCoalesce76FilesAndHighFanoutJoinXid13Regression)
{
  auto stream = cudf::get_default_stream();

  // 1. Verify bounded >64-segment H2D batch_memcpy_async & parquet::upload with >16 KiB chunks!
  {
    constexpr std::size_t kNumRanges = 80ULL;
    constexpr std::size_t kSegBytes  = 20'480ULL;  // > 16 KiB to exercise general >64-segment path!
    std::vector<std::byte> host_file(kNumRanges * kSegBytes * 2ULL, std::byte{0});
    std::vector<cudf_spark::parquet::Page> pages;
    pages.reserve(kNumRanges * 2ULL);
    int64_t row_cursor = 0;
    for (std::size_t i = 0ULL; i < kNumRanges * 2ULL; ++i) {
      bool const matching = (i % 2ULL == 0ULL);
      if (matching) {
        std::memset(host_file.data() + i * kSegBytes, static_cast<int>((i / 2ULL) + 1ULL), kSegBytes);
      }
      pages.push_back(cudf_spark::parquet::Page{
        .offset    = static_cast<int64_t>(i * kSegBytes),
        .bytes     = static_cast<int64_t>(kSegBytes),
        .first_row = row_cursor,
        .min       = matching ? 10 : 1'000,
        .max       = matching ? 20 : 2'000,
        .nulls     = 0,
      });
      row_cursor += 512;
    }

    int64_t const eq_target[]{15};
    cudf_spark::parquet::Plan plan{};
    plan.build(pages, row_cursor, cudf_spark::parquet::Predicate{cudf_spark::parquet::Op::eq, eq_target});
    ASSERT_EQ(plan.ranges().size(), kNumRanges);  // 80 non-adjacent ranges (>64)!

    auto non_blocking = cuda::stream{cuda::device_ref{0}};
    rmm::device_buffer d_packed(plan.bytes(), non_blocking);
    rmm::device_buffer d_dir(plan.directory().size_bytes(), non_blocking);
    ASSERT_EQ(
      cudf_spark::parquet::upload(
        plan,
        std::span<std::byte const>{host_file.data(), host_file.size()},
        0ULL,
        std::span<std::byte>{static_cast<std::byte*>(d_packed.data()), d_packed.size()},
        std::span<cudf_spark::parquet::Entry>{
          static_cast<cudf_spark::parquet::Entry*>(d_dir.data()), plan.directory().size()},
        non_blocking),
      cudaSuccess);
    non_blocking.sync();

    std::vector<uint8_t> check_byte(1, 0U);
    ASSERT_EQ(cudaMemcpy(check_byte.data(),
                         static_cast<uint8_t const*>(d_packed.data()) + (kNumRanges - 1ULL) * kSegBytes,
                         1ULL,
                         cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_EQ(check_byte[0], static_cast<uint8_t>(kNumRanges));

    // Verify >INT32_MAX row count in parquet::Plan::build throws std::overflow_error cleanly
    std::array<cudf_spark::parquet::Page, 1> huge_page{{
      {.offset = 0, .bytes = 1'024, .first_row = 0, .min = 0, .max = 100, .nulls = 0},
    }};
    EXPECT_THROW(
      plan.build(huge_page,
                 static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 100LL,
                 cudf_spark::parquet::Predicate{cudf_spark::parquet::Op::eq, eq_target}),
      std::overflow_error);
  }

  // 2. Verify dense_key_join::probe_domains immediately aborts without OOB / Xid-13 when duplicate
  //    build keys exist, and JoinChainExecutor::materialize rejects OOB gather indices!
  {
    cudf::test::fixed_width_column_wrapper<int32_t> dup_build_keys{5, 6, 5, 7};
    cudf::test::fixed_width_column_wrapper<int32_t> dup_build_vals{10, 20, 30, 40};
    cudf::test::fixed_width_column_wrapper<int32_t> fact_keys{5, 6, 7, 5, 6};
    rmm::device_buffer lookup_buf(8ULL * sizeof(int32_t), stream);
    rmm::device_buffer out_col0(5ULL * sizeof(int32_t), stream);
    rmm::device_buffer out_col1(5ULL * sizeof(int32_t), stream);
    rmm::device_buffer result_words(2ULL * sizeof(int32_t), stream);

    cudf_spark::dense_key_join dj{};
    dj.key_count      = 1;
    dj.column_count   = 2;
    dj.keys[0].values = cudf::column_view{fact_keys}.data<int32_t>();
    dj.keys[0].domain = cudf::column_view{dup_build_keys}.data<int32_t>();
    dj.keys[0].rows   = 4;
    dj.keys[0].lookup = static_cast<int32_t*>(lookup_buf.data());
    dj.keys[0].minimum = 5;
    dj.keys[0].extent  = 3;
    dj.src[0]         = cudf::column_view{fact_keys}.data<int32_t>();
    dj.dst[0]         = static_cast<int32_t*>(out_col0.data());
    dj.dim[0]         = -1;
    dj.src[1]         = cudf::column_view{dup_build_vals}.data<int32_t>();
    dj.dst[1]         = static_cast<int32_t*>(out_col1.data());
    dj.dim[1]         = 0;

    ASSERT_EQ(
      cudf_spark::probe_domains(dj, 5, static_cast<int32_t*>(result_words.data()), stream),
      cudaSuccess);
    int32_t host_res[2]{0, 0};
    ASSERT_EQ(
      cudaMemcpy(host_res, result_words.data(), sizeof(host_res), cudaMemcpyDeviceToHost),
      cudaSuccess);
    EXPECT_EQ(host_res[0], 1);  // duplicate key flagged
    EXPECT_EQ(host_res[1], 0);  // probe_kernel safely skipped!

    // Verify JoinChainExecutor::materialize rejects OOB row map instead of triggering Xid-13
    cudf_spark::LogicalType lt_i32{cudf_spark::LogicalKind::INT32};
    cudf_spark::BatchView probe_bv{
      4, {cudf_spark::ColumnHandle::from_flat(lt_i32, cudf::column_view{dup_build_keys})}};
    cudf_spark::JoinChainExecutor::RowMaps bad_maps;
    bad_maps.emplace_back(2, stream);
    int32_t const bad_idx[2]{0, 99};  // 99 >= physical_base_rows (4)!
    ASSERT_EQ(
      cudaMemcpyAsync(bad_maps[0].data(), bad_idx, sizeof(bad_idx), cudaMemcpyHostToDevice, stream.get()),
      cudaSuccess);
    stream.sync();
    cudf_spark::JoinChainExecutor jce{};
    cudf_spark::ExecContext exec_ctx{};
    EXPECT_THROW((void)jce.materialize(probe_bv, {}, bad_maps, exec_ctx), std::out_of_range);
  }

  // 3. 76-File Dense-Coalesce (< 8 MiB RLE/dict Parquet -> 4,180,000 decoded rows across 6 cols!)
  //    + High-Fanout Join + Aggregate through CuCascadeSpillPool & StagePlanExecutor!
  std::string tmp_tmpl =
    (std::filesystem::temp_directory_path() / "cudf_spark_76file_xid13_XXXXXX").string();
  char* created_dir = ::mkdtemp(tmp_tmpl.data());
  ASSERT_NE(created_dir, nullptr);
  std::filesystem::path const work_dir{created_dir};

  struct DirCleanup {
    std::filesystem::path dir;
    ~DirCleanup()
    {
      std::error_code ec{};
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{work_dir};

  constexpr std::size_t kFileCount  = 76ULL;
  constexpr int32_t kRowsPerFile    = 55'000;  // 76 * 55,000 = 4,180,000 rows (> 4,140,625)!
  constexpr int64_t kExpectedRows   = static_cast<int64_t>(kFileCount) * kRowsPerFile;

  // Create 4 distinct RLE/dictionary-friendly 6-column Parquet templates and copy across 76
  // files so total compressed bytes stay < 8 MiB while expanding to 4,180,000 rows!
  std::vector<std::string> template_paths(4);
  for (int32_t t = 0; t < 4; ++t) {
    std::vector<int32_t> col_key(static_cast<std::size_t>(kRowsPerFile));
    std::vector<int32_t> col_rle(static_cast<std::size_t>(kRowsPerFile), 100 + t);
    std::vector<int64_t> col_metric(static_cast<std::size_t>(kRowsPerFile), 1LL);
    std::vector<double> col_measure(static_cast<std::size_t>(kRowsPerFile), 2.5);
    std::vector<std::string> col_cat(static_cast<std::size_t>(kRowsPerFile));
    std::vector<int32_t> col_flag(static_cast<std::size_t>(kRowsPerFile), 7);

    for (int32_t r = 0; r < kRowsPerFile; ++r) {
      // Constant runs of 2,750 rows compress >50x via Parquet RLE/dictionary!
      int32_t const bucket                 = (r / 2'750) % 8;
      col_key[static_cast<std::size_t>(r)] = bucket;
      col_cat[static_cast<std::size_t>(r)] = (bucket % 2 == 0) ? "SEGMENT_ALPHA" : "SEGMENT_BRAVO";
    }

    cudf::test::fixed_width_column_wrapper<int32_t> w_k(col_key.begin(), col_key.end());
    cudf::test::fixed_width_column_wrapper<int32_t> w_r(col_rle.begin(), col_rle.end());
    cudf::test::fixed_width_column_wrapper<int64_t> w_m(col_metric.begin(), col_metric.end());
    cudf::test::fixed_width_column_wrapper<double> w_d(col_measure.begin(), col_measure.end());
    cudf::test::strings_column_wrapper w_c(col_cat.begin(), col_cat.end());
    cudf::test::fixed_width_column_wrapper<int32_t> w_f(col_flag.begin(), col_flag.end());

    cudf::table_view tv{{w_k, w_r, w_m, w_d, w_c, w_f}};
    cudf::io::table_input_metadata meta{tv};
    meta.column_metadata[0].set_name("k");
    meta.column_metadata[1].set_name("rle_id");
    meta.column_metadata[2].set_name("metric");
    meta.column_metadata[3].set_name("measure");
    meta.column_metadata[4].set_name("category");
    meta.column_metadata[5].set_name("flag");

    std::string const tpath = (work_dir / ("tmpl_" + std::to_string(t) + ".parquet")).string();
    auto sink_opts = cudf::io::parquet_writer_options::builder(cudf::io::sink_info{tpath}, tv)
                       .metadata(std::move(meta))
                       .compression(cudf::io::compression_type::ZSTD)
                       .build();
    cudf::io::write_parquet(sink_opts, stream);
    template_paths[static_cast<std::size_t>(t)] = tpath;
  }
  stream.sync();

  std::vector<std::string> file_paths;
  file_paths.reserve(kFileCount);
  std::size_t total_compressed_bytes = 0ULL;
  for (std::size_t f = 0ULL; f < kFileCount; ++f) {
    auto const dst = work_dir / ("part_" + std::to_string(f) + ".parquet");
    std::filesystem::copy_file(template_paths[f % 4ULL], dst);
    total_compressed_bytes += std::filesystem::file_size(dst);
    file_paths.push_back(dst.string());
  }

  // Verify compressed wire footprint < 8 MiB while logical rows = 4,180,000 (> 4.15M)!
  EXPECT_LT(total_compressed_bytes, 8ULL * kMiB);
  ASSERT_EQ(file_paths.size(), 76ULL);

  // Build duplicate-key (fanout = 3x -> 12,540,000 joined rows!) dimension table for keys 0..7
  std::vector<int32_t> b_keys;
  std::vector<int64_t> b_weights;
  for (int32_t k = 0; k < 8; ++k) {
    for (int32_t rep = 0; rep < 3; ++rep) {
      b_keys.push_back(k);
      b_weights.push_back(10LL);
    }
  }
  cudf::test::fixed_width_column_wrapper<int32_t> w_bkeys(b_keys.begin(), b_keys.end());
  cudf::test::fixed_width_column_wrapper<int64_t> w_bweights(b_weights.begin(), b_weights.end());
  cudf::table_view build_tv{{w_bkeys, w_bweights}};

  // Construct StagePlan: PARQUET_SCAN (76 files, 6 cols) -> HASH_JOIN (3x fanout = 12.54M rows!)
  // -> AGGREGATE (GROUP BY k, SUM(metric), SUM(b_weight))
  auto scan_node           = std::make_shared<cudf_spark::StagePlanNode>();
  scan_node->kind          = cudf_spark::StagePlanNodeKind::PARQUET_SCAN;
  scan_node->parquet_paths = file_paths;

  auto build_node        = std::make_shared<cudf_spark::StagePlanNode>();
  build_node->kind       = cudf_spark::StagePlanNodeKind::TABLE_INPUT;
  build_node->input_slot = 0;

  auto join_node               = std::make_shared<cudf_spark::StagePlanNode>();
  join_node->kind              = cudf_spark::StagePlanNodeKind::HASH_JOIN;
  join_node->join_kind         = cudf_spark::OutOfCoreJoinKind::INNER;
  join_node->left_keys         = {0};
  join_node->right_keys        = {0};
  join_node->allow_dense_lut   = true;  // duplicate build keys must cleanly fall back without Xid-13!
  join_node->inputs            = {scan_node, build_node};

  cudf_spark::StagePlanNode agg_root{};
  agg_root.kind       = cudf_spark::StagePlanNodeKind::AGGREGATE;
  agg_root.group_keys = {0};
  agg_root.aggregates = {
    {cudf_spark::OutOfCoreAggKind::COUNT_ALL, 2},
    {cudf_spark::OutOfCoreAggKind::SUM, 7},
  };
  agg_root.inputs = {join_node};

  std::filesystem::path const spill_dir = work_dir / "spill";
  std::filesystem::create_directories(spill_dir);
  cudf_spark::CuCascadePoolConfig pool_cfg{};
  pool_cfg.device_id          = 0;
  pool_cfg.gpu_capacity_bytes = 512ULL * kMiB;
  pool_cfg.host_capacity_bytes = 512ULL * kMiB;
  pool_cfg.disk_capacity_bytes = 1'024ULL * kMiB;
  pool_cfg.concurrent_slots   = 2;
  pool_cfg.spill_directory    = spill_dir.string();

  cudf_spark::CuCascadeSpillPool spill_pool{pool_cfg};
  cudf_spark::ExecContext exec_ctx{};
  std::array<cudf::table_view, 1> ext_inputs{build_tv};

  auto stage_res =
    cudf_spark::StagePlanExecutor::execute(agg_root, ext_inputs, exec_ctx, &spill_pool, 128ULL * kMiB);
  ASSERT_NE(stage_res.output_table, nullptr);
  EXPECT_EQ(stage_res.metrics.rows_in,
            static_cast<uint64_t>(kExpectedRows) + static_cast<uint64_t>(build_tv.num_rows()));
  ASSERT_EQ(stage_res.output_table->num_rows(), 8);

  auto sorted_agg = sort_table_lexicographic(stage_res.output_table->view());
  std::vector<int64_t> counts_host(8);
  std::vector<int64_t> sums_host(8);
  ASSERT_EQ(cudaMemcpy(counts_host.data(),
                       sorted_agg->view().column(1).data<int64_t>(),
                       8ULL * sizeof(int64_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);
  ASSERT_EQ(cudaMemcpy(sums_host.data(),
                       sorted_agg->view().column(2).data<int64_t>(),
                       8ULL * sizeof(int64_t),
                       cudaMemcpyDeviceToHost),
            cudaSuccess);

  int64_t const total_joined_rows =
    std::accumulate(counts_host.begin(), counts_host.end(), int64_t{0});
  int64_t const total_weight_sum =
    std::accumulate(sums_host.begin(), sums_host.end(), int64_t{0});
  EXPECT_EQ(total_joined_rows, kExpectedRows * 3LL);     // 12,540,000 joined rows!
  EXPECT_EQ(total_weight_sum, kExpectedRows * 3LL * 10LL);

  auto const snapshot = spill_pool.snapshot();
  EXPECT_EQ(snapshot.live_batches, 0ULL);
  EXPECT_EQ(snapshot.active_reservations, 0ULL);
  EXPECT_EQ(snapshot.disk_charged, 0ULL);
}


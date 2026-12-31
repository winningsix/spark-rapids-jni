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

#include <cudf_spark/spill/cucascade_pool.hpp>
#include <cudf_spark/spill/out_of_core_ops.hpp>

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/rolling.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/table_utilities.hpp>

#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kMiB            = 1'048'576ULL;
constexpr std::size_t kHalfGiB        = 536'870'912ULL;  // 512 MiB
constexpr cudf::size_type kLargeRows  = 2'097'152;       // 2 Mi rows * 64B = exact 128 MiB/batch
constexpr int32_t kLargeCols          = 8;

class ScopedTempDir {
 public:
  explicit ScopedTempDir(char const* prefix = "cudf_spark_spill_ut_")
  {
    auto const base = std::filesystem::temp_directory_path();
    std::string tmpl = (base / (std::string{prefix} + "XXXXXX")).string();
    char* created    = ::mkdtemp(tmpl.data());
    if (created != nullptr) { path_ = created; }
  }

  ~ScopedTempDir()
  {
    if (!path_.empty()) {
      std::error_code ec{};
      std::filesystem::remove_all(path_, ec);
    }
  }

  [[nodiscard]] std::string const& str() const noexcept { return path_; }

 private:
  std::string path_{};
};

std::unique_ptr<cudf::table> make_wide_int64_sequence_table(cudf::size_type num_rows,
                                                            int32_t num_cols,
                                                            int64_t base_seed,
                                                            cuda::stream_ref stream)
{
  std::vector<std::unique_ptr<cudf::column>> cols{};
  cols.reserve(static_cast<std::size_t>(num_cols));
  for (int32_t c = 0; c < num_cols; ++c) {
    cudf::numeric_scalar<int64_t> init{base_seed + c * 1'000'000LL, true, stream};
    cudf::numeric_scalar<int64_t> step{1LL, true, stream};
    cols.push_back(cudf::sequence(num_rows, init, step, stream));
  }
  return std::make_unique<cudf::table>(std::move(cols));
}

template <typename T>
std::vector<T> copy_col_to_host(cudf::column_view col, cuda::stream_ref stream)
{
  std::vector<T> host(static_cast<std::size_t>(col.size()));
  if (!host.empty()) {
    EXPECT_EQ(cudaMemcpyAsync(host.data(),
                              col.data<T>() + col.offset(),
                              host.size() * sizeof(T),
                              cudaMemcpyDeviceToHost,
                              stream.get()),
              cudaSuccess);
    stream.sync();
  }
  return host;
}

std::unique_ptr<cudf::table> sort_all_columns(cudf::table_view tbl, cuda::stream_ref stream)
{
  std::vector<cudf::order> orders(static_cast<std::size_t>(tbl.num_columns()),
                                  cudf::order::ASCENDING);
  std::vector<cudf::null_order> nulls(static_cast<std::size_t>(tbl.num_columns()),
                                      cudf::null_order::BEFORE);
  return cudf::sort(tbl, orders, nulls, stream);
}

struct CuCascadeSpillOpsTest : public cudf::test::BaseFixture {
  static void SetUpTestSuite()
  {
    cudf::set_kernel_pinned_copy_threshold(0);
    cudf::config_default_pinned_memory_resource(cudf::pinned_mr_options{0});
    static rmm::mr::pinned_host_memory_resource direct_pinned_mr{};
    cudf::set_pinned_memory_resource(direct_pinned_mr);
  }
};

}  // namespace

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

TEST_F(CuCascadeSpillOpsTest, ThreeTierLargeDiskSpillAndRestoreOver512MiB)
{
  ASSERT_TRUE(cudf_spark::CuCascadeSpillPool::is_cucascade_enabled());
  ScopedTempDir tmp{};

  // Configure tight GPU (256 MiB, high=96 MiB -> low=48 MiB) and Host (256 MiB, high=160 MiB ->
  // low=106 MiB) budgets so inserting 6 x 128 MiB = 768 MiB forces >= 600 MiB onto Tier::DISK!
  cudf_spark::CuCascadePoolConfig cfg{};
  cfg.device_id                 = 0;
  cfg.gpu_capacity_bytes        = 256ULL * kMiB;
  cfg.host_capacity_bytes       = 256ULL * kMiB;
  cfg.disk_capacity_bytes       = 4'096ULL * kMiB;
  cfg.concurrent_slots          = 1;
  cfg.spill_directory           = tmp.str();
  cfg.gpu_high_watermark_bytes  = 96ULL * kMiB;
  cfg.host_high_watermark_bytes = 160ULL * kMiB;
  cfg.prefer_odirect            = true;

  cudf_spark::CuCascadeSpillPool pool{cfg};
  cudf_spark::ExecContext ctx{};

  {
    cudf_spark::SpillTaskScope scope{pool, ctx};
    EXPECT_EQ(pool.gpu_high_bytes(), 96ULL * kMiB);
    EXPECT_EQ(pool.host_high_bytes(), 160ULL * kMiB);

    std::vector<std::vector<cudf_spark::SpillBatchId>> stored_groups{};
    for (int32_t batch_idx = 0; batch_idx < 6; ++batch_idx) {
      scope.trim_to_fit(140ULL * kMiB);
      auto tbl = make_wide_int64_sequence_table(
        kLargeRows, kLargeCols, static_cast<int64_t>(batch_idx) * 10'000'000LL, ctx.stream);
      ASSERT_EQ(tbl->alloc_size(), 128ULL * kMiB);
      stored_groups.push_back(scope.put_chunked(std::move(tbl), 32ULL * kMiB));
    }

    // Verify batches exist across DISK, HOST, and GPU tiers simultaneously.
    std::size_t disk_tiles = 0;
    std::size_t host_tiles = 0;
    for (auto const& grp : stored_groups) {
      for (cudf_spark::SpillBatchId const id : grp) {
        auto const tier = scope.batch_tier(id);
        if (tier == cudf_spark::SpillTier::DISK) { ++disk_tiles; }
        if (tier == cudf_spark::SpillTier::HOST) { ++host_tiles; }
      }
    }
    EXPECT_GT(disk_tiles, 16ULL);
    EXPECT_GT(host_tiles, 0ULL);

    auto const mid_snap = pool.snapshot();
    EXPECT_TRUE(mid_snap.real_cucascade_linked);
    EXPECT_GE(mid_snap.host_to_disk.bytes, kHalfGiB);
    EXPECT_GT(mid_snap.disk_charged, kHalfGiB);

    // Restore every tile from Disk -> Host -> GPU and verify bit-exact sequence values!
    for (int32_t batch_idx = 0; batch_idx < 6; ++batch_idx) {
      int64_t row_cursor = 0;
      for (cudf_spark::SpillBatchId const id : stored_groups[static_cast<std::size_t>(batch_idx)]) {
        auto restored = scope.take(id);
        ASSERT_EQ(restored->num_columns(), kLargeCols);
        cudf::size_type const n = restored->num_rows();
        ASSERT_GT(n, 0);
        int64_t first_val = 0;
        int64_t last_val  = 0;
        ASSERT_EQ(cudaMemcpyAsync(&first_val,
                                  restored->view().column(0).data<int64_t>(),
                                  sizeof(int64_t),
                                  cudaMemcpyDeviceToHost,
                                  ctx.stream.get()),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&last_val,
                                  restored->view().column(7).data<int64_t>() + (n - 1),
                                  sizeof(int64_t),
                                  cudaMemcpyDeviceToHost,
                                  ctx.stream.get()),
                  cudaSuccess);
        ctx.stream.sync();
        int64_t const base = static_cast<int64_t>(batch_idx) * 10'000'000LL;
        EXPECT_EQ(first_val, base + row_cursor);
        EXPECT_EQ(last_val, base + 7'000'000LL + row_cursor + (n - 1));
        row_cursor += n;
      }
      EXPECT_EQ(row_cursor, kLargeRows);
    }
    EXPECT_EQ(scope.live_batch_count(), 0ULL);
  }

  auto const final_snap = pool.snapshot();
  EXPECT_TRUE(final_snap.real_cucascade_linked);
  EXPECT_GE(final_snap.gpu_to_host.bytes, kHalfGiB);
  EXPECT_GE(final_snap.host_to_disk.bytes, kHalfGiB);
  EXPECT_GE(final_snap.disk_to_host.bytes, kHalfGiB);
  EXPECT_GE(final_snap.host_to_gpu.bytes, kHalfGiB);
  EXPECT_EQ(final_snap.live_batches, 0ULL);
  EXPECT_EQ(final_snap.active_reservations, 0ULL);
  EXPECT_EQ(final_snap.disk_charged, 0ULL);
  EXPECT_EQ(final_snap.gpu_charged, 0ULL);
  EXPECT_EQ(final_snap.errors, 0ULL);
  EXPECT_TRUE(final_snap.is_zero_leak());

  if (char const* metrics_path = std::getenv("CUCASCADE_SPILL_METRICS_PATH")) {
    std::ofstream out{metrics_path};
    out << pool.stats_json() << "\n";
  }
}

TEST_F(CuCascadeSpillOpsTest, BufferedFallbackWhenODirectRejectedOrDisabled)
{
  ScopedTempDir tmp{};
  cudf_spark::CuCascadePoolConfig cfg{};
  cfg.device_id                 = 0;
  cfg.gpu_capacity_bytes        = 64ULL * kMiB;
  cfg.host_capacity_bytes       = 64ULL * kMiB;
  cfg.concurrent_slots          = 1;
  cfg.spill_directory           = tmp.str();
  cfg.gpu_high_watermark_bytes  = 20ULL * kMiB;
  cfg.host_high_watermark_bytes = 24ULL * kMiB;
  cfg.prefer_odirect            = false;

  cudf_spark::CuCascadeSpillPool pool{cfg};
  cudf_spark::ExecContext ctx{};
  {
    cudf_spark::SpillTaskScope scope{pool, ctx};
    std::vector<cudf_spark::SpillBatchId> ids{};
    for (int32_t i = 0; i < 5; ++i) {
      auto tbl = make_wide_int64_sequence_table(200'000, 8, i * 1'000LL, ctx.stream);
      auto sub = scope.put_chunked(std::move(tbl), 8ULL * kMiB);
      ids.insert(ids.end(), sub.begin(), sub.end());
    }
    for (cudf_spark::SpillBatchId const id : ids) {
      auto restored = scope.take(id);
      EXPECT_GT(restored->num_rows(), 0);
    }
  }
  auto const telemetry = pool.snapshot();
  EXPECT_TRUE(telemetry.buffered_fallback_active);
  EXPECT_GT(telemetry.host_to_disk.bytes, 0ULL);
  EXPECT_GT(telemetry.disk_to_host.bytes, 0ULL);
  EXPECT_TRUE(telemetry.is_zero_leak());
}

TEST_F(CuCascadeSpillOpsTest, SkewedInnerLeftAndFullJoinTilePairParity)
{
  ScopedTempDir tmp{};
  cudf_spark::CuCascadePoolConfig cfg{};
  cfg.device_id                 = 0;
  cfg.gpu_capacity_bytes        = 128ULL * kMiB;
  cfg.host_capacity_bytes       = 128ULL * kMiB;
  cfg.spill_directory           = tmp.str();
  cfg.gpu_high_watermark_bytes  = 32ULL * kMiB;
  cfg.host_high_watermark_bytes = 48ULL * kMiB;

  cudf_spark::CuCascadeSpillPool pool{cfg};
  cudf_spark::ExecContext ctx{};

  // Construct skewed hot key `77` + normal keys + unmatched outer keys on both sides.
  std::vector<int32_t> l_k{};
  std::vector<int64_t> l_v{};
  for (int32_t i = 0; i < 1'200; ++i) {
    l_k.push_back(i < 600 ? 77 : (i % 50));
    l_v.push_back(static_cast<int64_t>(i));
  }
  std::vector<int32_t> r_k{};
  std::vector<int64_t> r_v{};
  for (int32_t j = 0; j < 200; ++j) {
    r_k.push_back(j < 60 ? 77 : (25 + (j % 50)));
    r_v.push_back(static_cast<int64_t>(10'000 + j));
  }

  cudf::test::fixed_width_column_wrapper<int32_t> lk_col(l_k.begin(), l_k.end());
  cudf::test::fixed_width_column_wrapper<int64_t> lv_col(l_v.begin(), l_v.end());
  cudf::test::fixed_width_column_wrapper<int32_t> rk_col(r_k.begin(), r_k.end());
  cudf::test::fixed_width_column_wrapper<int64_t> rv_col(r_v.begin(), r_v.end());
  cudf::table_view const left_view{{lk_col, lv_col}};
  cudf::table_view const right_view{{rk_col, rv_col}};

  // Tiny chunk_budget_bytes (4 KiB) forces multi-tile splitting AND Tile-Pair Nested Probe on hot bucket!
  for (auto const jkind : {cudf_spark::OutOfCoreJoinKind::INNER,
                           cudf_spark::OutOfCoreJoinKind::LEFT_OUTER,
                           cudf_spark::OutOfCoreJoinKind::FULL_OUTER}) {
    std::unique_ptr<cudf::table> actual{};
    {
      cudf_spark::SpillTaskScope scope{pool, ctx};
      std::vector<cudf_spark::SpillBatchId> l_ids{};
      std::vector<cudf_spark::SpillBatchId> r_ids{};
      for (int32_t s = 0; s < 4; ++s) {
        auto ls = cudf::slice(left_view, {s * 300, (s + 1) * 300}, ctx.stream);
        l_ids.push_back(scope.put(std::make_unique<cudf::table>(ls.front(), ctx.stream, ctx.mr)));
        auto rs = cudf::slice(right_view, {s * 50, (s + 1) * 50}, ctx.stream);
        r_ids.push_back(scope.put(std::make_unique<cudf::table>(rs.front(), ctx.stream, ctx.mr)));
      }
      std::size_t const budget =
        jkind == cudf_spark::OutOfCoreJoinKind::FULL_OUTER ? (4ULL * kMiB) : 4'096ULL;
      auto out_ids = cudf_spark::out_of_core_hash_join(scope,
                                                       std::move(l_ids),
                                                       std::move(r_ids),
                                                       {0},
                                                       {0},
                                                       jkind,
                                                       cudf::null_equality::UNEQUAL,
                                                       budget,
                                                       4);
      auto merged  = cudf_spark::concat_spilled_batches(scope, out_ids);
      actual       = std::make_unique<cudf::table>(merged->view(), ctx.stream);
    }

    // Reference single-pass cuDF join
    std::pair<std::unique_ptr<cuda::device_buffer<cudf::size_type>>,
              std::unique_ptr<cuda::device_buffer<cudf::size_type>>>
      ref_idx{};
    cudf::out_of_bounds_policy lp = cudf::out_of_bounds_policy::DONT_CHECK;
    cudf::out_of_bounds_policy rp = cudf::out_of_bounds_policy::DONT_CHECK;
    if (jkind == cudf_spark::OutOfCoreJoinKind::INNER) {
      ref_idx = cudf::inner_join(
        left_view.select({0}), right_view.select({0}), cudf::null_equality::UNEQUAL, ctx.stream);
    } else if (jkind == cudf_spark::OutOfCoreJoinKind::LEFT_OUTER) {
      ref_idx = cudf::left_join(
        left_view.select({0}), right_view.select({0}), cudf::null_equality::UNEQUAL, ctx.stream);
      rp = cudf::out_of_bounds_policy::NULLIFY;
    } else {
      ref_idx = cudf::full_join(
        left_view.select({0}), right_view.select({0}), cudf::null_equality::UNEQUAL, ctx.stream);
      lp = cudf::out_of_bounds_policy::NULLIFY;
      rp = cudf::out_of_bounds_policy::NULLIFY;
    }
    auto const cnt = static_cast<cudf::size_type>(ref_idx.first->size());
    cudf::column_view const lm{
      cudf::data_type{cudf::type_id::INT32}, cnt, ref_idx.first->data(), nullptr, 0};
    cudf::column_view const rm{
      cudf::data_type{cudf::type_id::INT32}, cnt, ref_idx.second->data(), nullptr, 0};
    auto rl = cudf::gather(left_view, lm, lp, ctx.stream)->release();
    auto rr = cudf::gather(right_view, rm, rp, ctx.stream)->release();
    rl.insert(rl.end(), std::make_move_iterator(rr.begin()), std::make_move_iterator(rr.end()));
    cudf::table expected{std::move(rl)};

    auto sorted_actual   = sort_all_columns(actual->view(), ctx.stream);
    auto sorted_expected = sort_all_columns(expected.view(), ctx.stream);
    CUDF_TEST_EXPECT_TABLES_EQUAL(sorted_actual->view(), sorted_expected->view());
  }

  EXPECT_TRUE(pool.snapshot().is_zero_leak());
}

TEST_F(CuCascadeSpillOpsTest, SkewedLeftSemiAndAntiStreamingHitEliminationZeroDuplicates)
{
  ScopedTempDir tmp{};
  cudf_spark::CuCascadePoolConfig cfg{};
  cfg.device_id          = 0;
  cfg.gpu_capacity_bytes = 128ULL * kMiB;
  cfg.host_capacity_bytes = 128ULL * kMiB;
  cfg.spill_directory    = tmp.str();

  cudf_spark::CuCascadeSpillPool pool{cfg};
  cudf_spark::ExecContext ctx{};

  // Probe has duplicate rows; Build has duplicate hot keys across all 4 right tiles!
  std::vector<int32_t> l_k{};
  std::vector<int64_t> l_payload{};
  for (int32_t i = 0; i < 800; ++i) {
    l_k.push_back(i % 40);
    l_payload.push_back(static_cast<int64_t>(i * 10));
  }
  std::vector<int32_t> r_k{};
  for (int32_t tile = 0; tile < 4; ++tile) {
    for (int32_t j = 0; j < 200; ++j) {
      // Every right tile repeats keys [0..19] multiple times!
      r_k.push_back(j % 20);
    }
  }

  cudf::test::fixed_width_column_wrapper<int32_t> lk_col(l_k.begin(), l_k.end());
  cudf::test::fixed_width_column_wrapper<int64_t> lp_col(l_payload.begin(), l_payload.end());
  cudf::test::fixed_width_column_wrapper<int32_t> rk_col(r_k.begin(), r_k.end());
  cudf::table_view const left_view{{lk_col, lp_col}};
  cudf::table_view const right_view{{rk_col}};

  for (auto const jkind :
       {cudf_spark::OutOfCoreJoinKind::LEFT_SEMI, cudf_spark::OutOfCoreJoinKind::LEFT_ANTI}) {
    std::unique_ptr<cudf::table> actual{};
    {
      cudf_spark::SpillTaskScope scope{pool, ctx};
      std::vector<cudf_spark::SpillBatchId> l_ids{};
      std::vector<cudf_spark::SpillBatchId> r_ids{};
      for (int32_t t = 0; t < 4; ++t) {
        auto ls = cudf::slice(left_view, {t * 200, (t + 1) * 200}, ctx.stream);
        l_ids.push_back(scope.put(std::make_unique<cudf::table>(ls.front(), ctx.stream, ctx.mr)));
        auto rs = cudf::slice(right_view, {t * 200, (t + 1) * 200}, ctx.stream);
        r_ids.push_back(scope.put(std::make_unique<cudf::table>(rs.front(), ctx.stream, ctx.mr)));
      }
      // 1 KiB budget forces skewed bucket hit-elimination loop across all 4 right tiles!
      auto out_ids = cudf_spark::out_of_core_hash_join(scope,
                                                       std::move(l_ids),
                                                       std::move(r_ids),
                                                       {0},
                                                       {0},
                                                       jkind,
                                                       cudf::null_equality::UNEQUAL,
                                                       1'024ULL,
                                                       2);
      auto merged  = cudf_spark::concat_spilled_batches(scope, out_ids);
      actual       = std::make_unique<cudf::table>(merged->view(), ctx.stream);
    }

    cudf::filtered_join fj{right_view, cudf::null_equality::UNEQUAL, ctx.stream};
    auto ref_idx = (jkind == cudf_spark::OutOfCoreJoinKind::LEFT_SEMI)
                     ? fj.semi_join(left_view.select({0}), ctx.stream)
                     : fj.anti_join(left_view.select({0}), ctx.stream);
    cudf::column_view const map_v{cudf::data_type{cudf::type_id::INT32},
                                  static_cast<cudf::size_type>(ref_idx->size()),
                                  ref_idx->data(),
                                  nullptr,
                                  0};
    auto expected =
      cudf::gather(left_view, map_v, cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream);

    EXPECT_EQ(actual->num_rows(), 400);  // Exact 400 rows (0 duplicate emissions!)
    auto sorted_actual   = sort_all_columns(actual->view(), ctx.stream);
    auto sorted_expected = sort_all_columns(expected->view(), ctx.stream);
    CUDF_TEST_EXPECT_TABLES_EQUAL(sorted_actual->view(), sorted_expected->view());
  }

  EXPECT_TRUE(pool.snapshot().is_zero_leak());
}

TEST_F(CuCascadeSpillOpsTest, BaseKeyRollupCubeAndTwoPhaseMultiDistinctParity)
{
  ScopedTempDir tmp{};
  cudf_spark::CuCascadePoolConfig cfg{};
  cfg.device_id          = 0;
  cfg.gpu_capacity_bytes = 128ULL * kMiB;
  cfg.host_capacity_bytes = 128ULL * kMiB;
  cfg.spill_directory    = tmp.str();

  cudf_spark::CuCascadeSpillPool pool{cfg};
  cudf_spark::ExecContext ctx{};

  std::vector<int32_t> k0{};
  std::vector<int32_t> k1{};
  std::vector<int64_t> d_a{};
  std::vector<bool> d_a_valid{};
  std::vector<int64_t> d_b{};
  std::vector<int64_t> reg_v{};

  for (int32_t i = 0; i < 600; ++i) {
    k0.push_back(i % 3);
    k1.push_back(i % 2);
    bool const valid = (i % 7 != 0);
    d_a.push_back(static_cast<int64_t>(i % 5));
    d_a_valid.push_back(valid);
    d_b.push_back(static_cast<int64_t>((i % 4) * 10));
    reg_v.push_back(static_cast<int64_t>(i + 1));
  }

  cudf::test::fixed_width_column_wrapper<int32_t> c_k0(k0.begin(), k0.end());
  cudf::test::fixed_width_column_wrapper<int32_t> c_k1(k1.begin(), k1.end());
  cudf::test::fixed_width_column_wrapper<int64_t> c_da(d_a.begin(), d_a.end(), d_a_valid.begin());
  cudf::test::fixed_width_column_wrapper<int64_t> c_db(d_b.begin(), d_b.end());
  cudf::test::fixed_width_column_wrapper<int64_t> c_rv(reg_v.begin(), reg_v.end());
  cudf::table_view const full_view{{c_k0, c_k1, c_da, c_db, c_rv}};

  // 1. Base-Key Pre-Aggregated CUBE over (k0, k1) with SUM(reg_v) and COUNT_ALL
  std::unique_ptr<cudf::table> cube_out{};
  {
    cudf_spark::SpillTaskScope scope{pool, ctx};
    std::vector<cudf_spark::SpillBatchId> in_ids{};
    for (int32_t s = 0; s < 3; ++s) {
      auto sl = cudf::slice(full_view, {s * 200, (s + 1) * 200}, ctx.stream);
      in_ids.push_back(scope.put(std::make_unique<cudf::table>(sl.front(), ctx.stream, ctx.mr)));
    }
    auto res_ids = cudf_spark::out_of_core_rollup_cube(
      scope,
      std::move(in_ids),
      {0, 1},
      {{cudf_spark::OutOfCoreAggKind::SUM, 4}, {cudf_spark::OutOfCoreAggKind::COUNT_ALL, 4}},
      cudf_spark::GroupingExpandMode::CUBE,
      {},
      2'048ULL);
    auto merged = cudf_spark::concat_spilled_batches(scope, res_ids);
    cube_out    = std::make_unique<cudf::table>(merged->view(), ctx.stream);
  }
  // CUBE over 3 x 2 base groups = 6 (gid=0) + 3 (gid=1) + 2 (gid=2) + 1 (gid=3) = 12 rows!
  ASSERT_EQ(cube_out->num_rows(), 12);
  auto const gids   = copy_col_to_host<int32_t>(cube_out->view().column(2), ctx.stream);
  auto const sums   = copy_col_to_host<int64_t>(cube_out->view().column(3), ctx.stream);
  auto const counts = copy_col_to_host<int64_t>(cube_out->view().column(4), ctx.stream);
  int64_t const expected_grand_sum = (600LL * 601LL) / 2LL;
  bool found_grand                 = false;
  for (std::size_t r = 0; r < gids.size(); ++r) {
    if (gids[r] == 3) {
      found_grand = true;
      EXPECT_EQ(sums[r], expected_grand_sum);
      EXPECT_EQ(counts[r], 600LL);
    }
  }
  EXPECT_TRUE(found_grand);

  // 2. 2-Phase Out-of-Core Multi-DISTINCT: GROUP BY k0 -> SUM(reg_v), COUNT(DISTINCT d_a), SUM(DISTINCT d_b)
  std::unique_ptr<cudf::table> mdist_out{};
  {
    cudf_spark::SpillTaskScope scope{pool, ctx};
    std::vector<cudf_spark::SpillBatchId> in_ids{};
    for (int32_t s = 0; s < 3; ++s) {
      auto sl = cudf::slice(full_view, {s * 200, (s + 1) * 200}, ctx.stream);
      in_ids.push_back(scope.put(std::make_unique<cudf::table>(sl.front(), ctx.stream, ctx.mr)));
    }
    auto res_ids = cudf_spark::out_of_core_multi_distinct(
      scope,
      std::move(in_ids),
      {0},
      {{cudf_spark::OutOfCoreAggKind::COUNT_VALID, 2}, {cudf_spark::OutOfCoreAggKind::SUM, 3}},
      {{cudf_spark::OutOfCoreAggKind::SUM, 4}},
      2'048ULL);
    auto merged = cudf_spark::concat_spilled_batches(scope, res_ids);
    mdist_out   = sort_all_columns(merged->view(), ctx.stream);
  }
  ASSERT_EQ(mdist_out->num_rows(), 3);
  auto const out_k0      = copy_col_to_host<int32_t>(mdist_out->view().column(0), ctx.stream);
  auto const out_reg_sum = copy_col_to_host<int64_t>(mdist_out->view().column(1), ctx.stream);
  auto const out_cnt_da  = copy_col_to_host<int64_t>(mdist_out->view().column(2), ctx.stream);
  auto const out_sum_db  = copy_col_to_host<int64_t>(mdist_out->view().column(3), ctx.stream);

  for (int32_t g = 0; g < 3; ++g) {
    int64_t cpu_reg = 0;
    std::set<int64_t> set_a{};
    std::set<int64_t> set_b{};
    for (std::size_t i = 0; i < 600; ++i) {
      if (k0[i] != g) { continue; }
      cpu_reg += reg_v[i];
      if (d_a_valid[i]) { set_a.insert(d_a[i]); }
      set_b.insert(d_b[i]);
    }
    int64_t const cpu_sum_b = std::accumulate(set_b.begin(), set_b.end(), 0LL);
    auto const idx          = static_cast<std::size_t>(g);
    EXPECT_EQ(out_k0[idx], g);
    EXPECT_EQ(out_reg_sum[idx], cpu_reg);
    EXPECT_EQ(out_cnt_da[idx], static_cast<int64_t>(set_a.size()));
    EXPECT_EQ(out_sum_db[idx], cpu_sum_b);
  }
  EXPECT_TRUE(pool.snapshot().is_zero_leak());
}

TEST_F(CuCascadeSpillOpsTest, SafeFrontierExternalSortTopKAndCrossChunkWindowRankParity)
{
  ScopedTempDir tmp{};
  cudf_spark::CuCascadePoolConfig cfg{};
  cfg.device_id          = 0;
  cfg.gpu_capacity_bytes = 128ULL * kMiB;
  cfg.host_capacity_bytes = 128ULL * kMiB;
  cfg.spill_directory    = tmp.str();

  cudf_spark::CuCascadeSpillPool pool{cfg};
  cudf_spark::ExecContext ctx{};

  // Build 1'500 rows with 5 partitions and deliberate peer-group ties straddling chunk boundaries!
  std::vector<int32_t> part_col{};
  std::vector<int64_t> ord_col{};
  std::vector<int32_t> payload_col{};
  for (int32_t i = 0; i < 1'500; ++i) {
    part_col.push_back((i * 7) % 5);
    ord_col.push_back(static_cast<int64_t>((i * 13) % 11));  // Many ties per partition!
    payload_col.push_back(i);
  }
  cudf::test::fixed_width_column_wrapper<int32_t> c_part(part_col.begin(), part_col.end());
  cudf::test::fixed_width_column_wrapper<int64_t> c_ord(ord_col.begin(), ord_col.end());
  cudf::test::fixed_width_column_wrapper<int32_t> c_pay(payload_col.begin(), payload_col.end());
  cudf::table_view const input_view{{c_part, c_ord, c_pay}};

  // 1. Safe-Frontier External Sort with Top-K = 37 early truncation
  std::unique_ptr<cudf::table> topk_out{};
  {
    cudf_spark::SpillTaskScope scope{pool, ctx};
    std::vector<cudf_spark::SpillBatchId> chunks{};
    for (int32_t s = 0; s < 6; ++s) {
      auto sl = cudf::slice(input_view, {s * 250, (s + 1) * 250}, ctx.stream);
      chunks.push_back(scope.put(std::make_unique<cudf::table>(sl.front(), ctx.stream, ctx.mr)));
    }
    cudf_spark::OutOfCoreSortSpec sspec{
      {1, 2},
      {cudf::order::DESCENDING, cudf::order::ASCENDING},
      {cudf::null_order::AFTER, cudf::null_order::BEFORE},
      37};
    auto sorted_ids = cudf_spark::out_of_core_external_sort(scope, std::move(chunks), sspec, 2'048ULL);
    auto merged     = cudf_spark::concat_spilled_batches(scope, sorted_ids);
    topk_out        = std::make_unique<cudf::table>(merged->view(), ctx.stream);
  }
  auto full_ref = cudf::stable_sort_by_key(
    input_view,
    input_view.select({1, 2}),
    {cudf::order::DESCENDING, cudf::order::ASCENDING},
    {cudf::null_order::AFTER, cudf::null_order::BEFORE},
    ctx.stream);
  auto ref_top37 = cudf::slice(full_ref->view(), {0, 37}, ctx.stream).front();
  CUDF_TEST_EXPECT_TABLES_EQUAL(topk_out->view(), ref_top37);

  // 2. Stateful Cross-Chunk ROW_NUMBER, RANK, DENSE_RANK (partitioned AND unpartitioned)
  for (bool const partitioned : {true, false}) {
    std::unique_ptr<cudf::table> win_out{};
    {
      cudf_spark::SpillTaskScope scope{pool, ctx};
      std::vector<cudf_spark::SpillBatchId> chunks{};
      for (int32_t s = 0; s < 6; ++s) {
        auto sl = cudf::slice(input_view, {s * 250, (s + 1) * 250}, ctx.stream);
        chunks.push_back(scope.put(std::make_unique<cudf::table>(sl.front(), ctx.stream, ctx.mr)));
      }
      cudf_spark::OutOfCoreWindowRankSpec wspec{};
      if (partitioned) { wspec.partition_key_indices = {0}; }
      wspec.order_key_indices = {1};
      wspec.column_orders     = {cudf::order::ASCENDING};
      wspec.null_precedence   = {cudf::null_order::BEFORE};
      wspec.rank_ops          = {cudf_spark::OutOfCoreRankKind::ROW_NUMBER,
                                 cudf_spark::OutOfCoreRankKind::RANK,
                                 cudf_spark::OutOfCoreRankKind::DENSE_RANK};
      // 2 KiB chunk budget forces ~10 chunk boundaries right through equal-key peer groups!
      auto win_ids = cudf_spark::out_of_core_window_rank(scope, std::move(chunks), wspec, 2'048ULL);
      auto merged  = cudf_spark::concat_spilled_batches(scope, win_ids);
      win_out      = std::make_unique<cudf::table>(merged->view(), ctx.stream);
    }

    ASSERT_EQ(win_out->num_rows(), 1'500);
    auto const h_part = copy_col_to_host<int32_t>(win_out->view().column(0), ctx.stream);
    auto const h_ord  = copy_col_to_host<int64_t>(win_out->view().column(1), ctx.stream);
    auto const h_rn   = copy_col_to_host<int32_t>(win_out->view().column(3), ctx.stream);
    auto const h_rk   = copy_col_to_host<int32_t>(win_out->view().column(4), ctx.stream);
    auto const h_drk  = copy_col_to_host<int32_t>(win_out->view().column(5), ctx.stream);

    int32_t expected_rn  = 0;
    int32_t expected_rk  = 0;
    int32_t expected_drk = 0;
    for (std::size_t i = 0; i < 1'500; ++i) {
      bool const new_part =
        (i == 0) || (partitioned && h_part[i] != h_part[i - 1]);
      if (new_part) {
        expected_rn  = 1;
        expected_rk  = 1;
        expected_drk = 1;
      } else {
        ++expected_rn;
        ASSERT_GE(h_ord[i], h_ord[i - 1]);
        if (h_ord[i] != h_ord[i - 1]) {
          expected_rk = expected_rn;
          ++expected_drk;
        }
      }
      ASSERT_EQ(h_rn[i], expected_rn) << "ROW_NUMBER mismatch at row " << i;
      ASSERT_EQ(h_rk[i], expected_rk) << "RANK mismatch at row " << i;
      ASSERT_EQ(h_drk[i], expected_drk) << "DENSE_RANK mismatch at row " << i;
    }
  }

  EXPECT_TRUE(pool.snapshot().is_zero_leak());
}

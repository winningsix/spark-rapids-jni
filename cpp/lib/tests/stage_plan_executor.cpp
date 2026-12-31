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

#include <cudf_spark/ops/nested_parquet_sink.hpp>
#include <cudf_spark/ops/partial_rank.hpp>
#include <cudf_spark/plan/stage_plan_ir.hpp>
#include <cudf_spark/spill/cucascade_pool.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/orc.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/sorting.hpp>
#include <cudf/utilities/pinned_memory.hpp>
#include <cudf/utilities/span.hpp>
#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>
#include <cudf_test/cudf_gtest.hpp>
#include <cudf_test/table_utilities.hpp>

#ifdef HAVE_KVIKIO
#include <kvikio/bounce_buffer.hpp>
#endif
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <dlfcn.h>
#include <unistd.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::size_t kMiB = 1'048'576ULL;

class TempTestDir {
 public:
  TempTestDir()
  {
    auto const base = std::filesystem::temp_directory_path();
    std::string tmpl = (base / "cudf_spark_stage_ut_XXXXXX").string();
    if (char* p = ::mkdtemp(tmpl.data())) { dir_ = p; }
  }
  ~TempTestDir()
  {
    if (!dir_.empty()) {
      std::error_code ec{};
      std::filesystem::remove_all(dir_, ec);
    }
  }
  [[nodiscard]] std::string const& str() const noexcept { return dir_; }

 private:
  std::string dir_{};
};

// Build a valid binary Spark UnsafeRow with 2 fields: `(int64_t id, string tag)`
std::string pack_unsafe_struct_row(int64_t id, std::string const& tag, bool tag_null)
{
  // Header: 8-byte null bitset (2 fields -> 1 word) + 2 * 8-byte slots = 24 bytes
  std::string buf(24, '\0');
  uint64_t null_bits = tag_null ? (1ULL << 1U) : 0ULL;
  std::memcpy(buf.data(), &null_bits, 8);
  std::memcpy(buf.data() + 8, &id, 8);
  if (!tag_null) {
    uint64_t const rel_off = 24ULL;
    auto const len         = static_cast<uint64_t>(tag.size());
    uint64_t const packed  = (rel_off << 32U) | (len & 0xFFFF'FFFFULL);
    std::memcpy(buf.data() + 16, &packed, 8);
    std::size_t const padded = ((tag.size() + 7ULL) / 8ULL) * 8ULL;
    buf.append(tag);
    buf.append(padded - tag.size(), '\0');
  }
  return buf;
}

struct StagePlanExecutorTest : public cudf::test::BaseFixture {
  static void SetUpTestSuite()
  {
    ::setenv("KVIKIO_COMPAT_MODE", "ON", 0);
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

TEST_F(StagePlanExecutorTest, BinaryAndJsonStagePlanRoundTripParity)
{
  auto scan_left        = std::make_shared<cudf_spark::StagePlanNode>();
  scan_left->kind       = cudf_spark::StagePlanNodeKind::TABLE_INPUT;
  scan_left->input_slot = 0;

  auto filter         = std::make_shared<cudf_spark::StagePlanNode>();
  filter->kind        = cudf_spark::StagePlanNodeKind::SUBSTRAIT_FILTER;
  filter->inputs      = {scan_left};
  filter->filter_expr = cudf_spark::StageScalarExpr::binary(
    cudf_spark::StageScalarExpr::Kind::GE,
    cudf_spark::StageScalarExpr::col(0),
    cudf_spark::StageScalarExpr::lit_i64(10, cudf::type_id::INT32));

  auto project           = std::make_shared<cudf_spark::StagePlanNode>();
  project->kind          = cudf_spark::StagePlanNodeKind::SUBSTRAIT_PROJECT;
  project->inputs        = {filter};
  project->project_exprs = {
    cudf_spark::StageScalarExpr::col(0),
    cudf_spark::StageScalarExpr::binary(cudf_spark::StageScalarExpr::Kind::MUL,
                                        cudf_spark::StageScalarExpr::col(1),
                                        cudf_spark::StageScalarExpr::lit_i64(2)),
  };

  auto scan_right        = std::make_shared<cudf_spark::StagePlanNode>();
  scan_right->kind       = cudf_spark::StagePlanNodeKind::TABLE_INPUT;
  scan_right->input_slot = 1;

  auto join             = std::make_shared<cudf_spark::StagePlanNode>();
  join->kind            = cudf_spark::StagePlanNodeKind::HASH_JOIN;
  join->inputs          = {project, scan_right};
  join->left_keys       = {0};
  join->right_keys      = {0};
  join->allow_dense_lut = true;

  auto agg        = std::make_shared<cudf_spark::StagePlanNode>();
  agg->kind       = cudf_spark::StagePlanNodeKind::AGGREGATE;
  agg->inputs     = {join};
  agg->group_keys = {3};
  agg->aggregates = {{cudf_spark::OutOfCoreAggKind::SUM, 1}};

  auto sort           = std::make_shared<cudf_spark::StagePlanNode>();
  sort->kind          = cudf_spark::StagePlanNodeKind::EXTERNAL_SORT;
  sort->inputs        = {agg};
  sort->order_keys    = {0};
  sort->column_orders = {cudf::order::ASCENDING};

  auto const bin_bytes = cudf_spark::serialize_stage_plan_binary(*sort);
  auto const json_str  = cudf_spark::serialize_stage_plan_json(*sort);
  ASSERT_GT(bin_bytes.size(), 16ULL);
  ASSERT_GT(json_str.size(), 64ULL);

  cudf::test::fixed_width_column_wrapper<int32_t> lk{5, 10, 11, 12, 13, 10, 11};
  cudf::test::fixed_width_column_wrapper<int64_t> lv{100, 10, 20, 30, 40, 5, 15};
  cudf::test::fixed_width_column_wrapper<int32_t> rk{10, 11, 12, 13};
  cudf::test::fixed_width_column_wrapper<int32_t> rg{0, 0, 1, 1};
  cudf::table_view const left_v{{lk, lv}};
  cudf::table_view const right_v{{rk, rg}};
  std::vector<cudf::table_view> const inputs{left_v, right_v};

  TempTestDir tmp{};
  cudf_spark::CuCascadePoolConfig pcfg{};
  pcfg.gpu_capacity_bytes  = 128ULL * kMiB;
  pcfg.host_capacity_bytes = 128ULL * kMiB;
  pcfg.spill_directory     = tmp.str();
  cudf_spark::CuCascadeSpillPool pool{pcfg};
  cudf_spark::ExecContext ctx{};

  auto res_bin  = cudf_spark::StagePlanExecutor::execute_binary(bin_bytes, inputs, ctx, &pool);
  auto res_json = cudf_spark::StagePlanExecutor::execute_json(json_str, inputs, ctx, &pool);

  ASSERT_NE(res_bin.output_table, nullptr);
  ASSERT_NE(res_json.output_table, nullptr);
  CUDF_TEST_EXPECT_TABLES_EQUAL(res_bin.output_table->view(), res_json.output_table->view());
  EXPECT_EQ(res_bin.metrics.last_join_engine, cudf_spark::JoinEngineChoice::DENSE_KEY_LUT);

  // Verify exact arithmetic:
  // Filtered rows (lk >= 10): (10,10), (11,20), (12,30), (13,40), (10,5), (11,15)
  // Multiplied by 2: grp 0 -> 2*(10+20+5+15) = 100; grp 1 -> 2*(30+40) = 140
  cudf::test::fixed_width_column_wrapper<int32_t> exp_g{0, 1};
  cudf::test::fixed_width_column_wrapper<int64_t> exp_s{100, 140};
  CUDF_TEST_EXPECT_TABLES_EQUAL(res_bin.output_table->view(), cudf::table_view{{exp_g, exp_s}});
  EXPECT_TRUE(pool.snapshot().is_zero_leak());
}

TEST_F(StagePlanExecutorTest, AutoSelectsDenseLutVsCucoVsOutOfCoreAndPreAgg)
{
  TempTestDir tmp{};
  cudf_spark::CuCascadePoolConfig pcfg{};
  pcfg.gpu_capacity_bytes  = 128ULL * kMiB;
  pcfg.host_capacity_bytes = 128ULL * kMiB;
  pcfg.spill_directory     = tmp.str();
  cudf_spark::CuCascadeSpillPool pool{pcfg};
  cudf_spark::ExecContext ctx{};

  std::vector<int32_t> fk(1'024);
  std::vector<int64_t> measure(1'024);
  for (int32_t i = 0; i < 1'024; ++i) {
    fk[static_cast<std::size_t>(i)]      = 500 + (i % 8);
    measure[static_cast<std::size_t>(i)] = static_cast<int64_t>(i);
  }
  cudf::test::fixed_width_column_wrapper<int32_t> c_fk(fk.begin(), fk.end());
  cudf::test::fixed_width_column_wrapper<int64_t> c_m(measure.begin(), measure.end());
  cudf::table_view const fact{{c_fk, c_m}};

  // Unique bounded INT32 build -> DENSE_KEY_LUT
  cudf::test::fixed_width_column_wrapper<int32_t> dim_unique{500, 501, 502, 503, 504, 505, 506, 507};
  // Duplicate INT32 build -> automatically declines DENSE_KEY_LUT and uses CUCO_HASH!
  cudf::test::fixed_width_column_wrapper<int32_t> dim_dup{500, 500, 501, 502};

  auto left_in        = std::make_shared<cudf_spark::StagePlanNode>();
  left_in->kind       = cudf_spark::StagePlanNodeKind::TABLE_INPUT;
  left_in->input_slot = 0;
  auto right_in        = std::make_shared<cudf_spark::StagePlanNode>();
  right_in->kind       = cudf_spark::StagePlanNodeKind::TABLE_INPUT;
  right_in->input_slot = 1;

  cudf_spark::StagePlanNode join{};
  join.kind       = cudf_spark::StagePlanNodeKind::HASH_JOIN;
  join.inputs     = {left_in, right_in};
  join.left_keys  = {0};
  join.right_keys = {0};

  std::vector<cudf::table_view> const u_inputs{fact, cudf::table_view{{dim_unique}}};
  auto r1 = cudf_spark::StagePlanExecutor::execute(join, u_inputs, ctx, &pool);
  EXPECT_EQ(r1.metrics.last_join_engine, cudf_spark::JoinEngineChoice::DENSE_KEY_LUT);
  EXPECT_EQ(r1.output_table->num_rows(), 1'024);

  std::vector<cudf::table_view> const d_inputs{fact, cudf::table_view{{dim_dup}}};
  auto r2 = cudf_spark::StagePlanExecutor::execute(join, d_inputs, ctx, &pool);
  EXPECT_EQ(r2.metrics.last_join_engine, cudf_spark::JoinEngineChoice::CUCO_HASH);
  EXPECT_EQ(r2.output_table->num_rows(), 128 * 2 + 128 * 2);  // key 500 x2 + 501 + 502 = 512

  // Tight in_core_budget_bytes (1 KiB) -> automatically escalates to OUT_OF_CORE_CUCASCADE!
  auto r3 = cudf_spark::StagePlanExecutor::execute(join, u_inputs, ctx, &pool, 1'024ULL);
  EXPECT_EQ(r3.metrics.last_join_engine, cudf_spark::JoinEngineChoice::OUT_OF_CORE_CUCASCADE);
  EXPECT_EQ(r3.output_table->num_rows(), 1'024);

  // Aggregate: STREAMING_PRE_AGG vs OUT_OF_CORE_CUCASCADE
  cudf_spark::StagePlanNode agg{};
  agg.kind       = cudf_spark::StagePlanNodeKind::AGGREGATE;
  agg.inputs     = {left_in};
  agg.group_keys = {0};
  agg.aggregates = {{cudf_spark::OutOfCoreAggKind::SUM, 1}};
  std::vector<cudf::table_view> const s_inputs{fact};

  auto a1 = cudf_spark::StagePlanExecutor::execute(agg, s_inputs, ctx, &pool);
  EXPECT_EQ(a1.metrics.last_agg_engine, cudf_spark::AggEngineChoice::STREAMING_PRE_AGG);
  auto a2 = cudf_spark::StagePlanExecutor::execute(agg, s_inputs, ctx, &pool, 1'024ULL);
  EXPECT_EQ(a2.metrics.last_agg_engine, cudf_spark::AggEngineChoice::OUT_OF_CORE_CUCASCADE);

  auto sa1 = cudf::sort(a1.output_table->view(),
                        {cudf::order::ASCENDING, cudf::order::ASCENDING},
                        {},
                        ctx.stream);
  auto sa2 = cudf::sort(a2.output_table->view(),
                        {cudf::order::ASCENDING, cudf::order::ASCENDING},
                        {},
                        ctx.stream);
  CUDF_TEST_EXPECT_TABLES_EQUAL(sa1->view(), sa2->view());
  EXPECT_TRUE(pool.snapshot().is_zero_leak());
}

TEST_F(StagePlanExecutorTest, PartialRankDenseRankAndSingletonListGather)
{
  cudf_spark::ExecContext ctx{};

  // Cyclic strictly-unique key rotation check: {30, 40, 50, 10, 20} has exactly 1 drop!
  cudf::test::fixed_width_column_wrapper<int64_t> cyclic_ok{30, 40, 50, 10, 20};
  cudf::test::fixed_width_column_wrapper<int64_t> cyclic_dup{30, 40, 10, 40, 20};
  EXPECT_TRUE(cudf_spark::has_unique_cyclic_key(cyclic_ok, ctx.stream));
  EXPECT_FALSE(cudf_spark::has_unique_cyclic_key(cyclic_dup, ctx.stream));

  // PartialRankMerge + DenseRank via StagePlanExecutor
  std::vector<int64_t> pk{};
  std::vector<int64_t> sk{};
  for (int32_t i = 0; i < 600; ++i) {
    pk.push_back(1'000 + (i % 50));
    sk.push_back(static_cast<int64_t>(600 - i));
  }
  cudf::test::fixed_width_column_wrapper<int64_t> c_pk(pk.begin(), pk.end());
  cudf::test::fixed_width_column_wrapper<int64_t> c_sk(sk.begin(), sk.end());
  cudf::table_view const tv{{c_pk, c_sk}};
  std::vector<cudf::table_view> const ins{tv};

  auto in_node  = std::make_shared<cudf_spark::StagePlanNode>();
  in_node->kind = cudf_spark::StagePlanNodeKind::TABLE_INPUT;

  cudf_spark::StagePlanNode pr{};
  pr.kind          = cudf_spark::StagePlanNodeKind::PARTIAL_RANK_MERGE;
  pr.inputs        = {in_node};
  pr.group_keys    = {0};
  pr.order_keys    = {1};
  pr.column_orders = {cudf::order::ASCENDING};
  pr.sort_winners  = true;

  cudf_spark::StagePlanNode dr{};
  dr.kind           = cudf_spark::StagePlanNodeKind::DENSE_RANK;
  dr.inputs         = {in_node};
  dr.group_keys     = {0};
  dr.order_keys     = {1};
  dr.column_orders  = {cudf::order::ASCENDING};
  dr.dense_low_key  = 1'000;
  dr.dense_high_key = 1'049;

  auto pr_res = cudf_spark::StagePlanExecutor::execute(pr, ins, ctx);
  auto dr_res = cudf_spark::StagePlanExecutor::execute(dr, ins, ctx);
  EXPECT_EQ(pr_res.metrics.partial_rank_fastpath_hits, 1U);
  EXPECT_EQ(dr_res.metrics.dense_rank_fastpath_hits, 1U);
  ASSERT_EQ(pr_res.output_table->num_rows(), 50);
  CUDF_TEST_EXPECT_TABLES_EQUAL(pr_res.output_table->view(), dr_res.output_table->view());

  // compact_rank_sources bitmask + offset compaction
  cudf::test::fixed_width_column_wrapper<int32_t> raw_idx{5, 210, 215};
  cudf::column mutable_idx{raw_idx, ctx.stream};
  uint32_t const active_mask =
    cudf_spark::compact_rank_sources(mutable_idx.mutable_view(), {100, 100, 100}, ctx.stream);
  EXPECT_EQ(active_mask, 0b101U);  // Sources 0 and 2 active; source 1 (100 rows) skipped!
  cudf::test::fixed_width_column_wrapper<int32_t> compacted_expected{5, 110, 115};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(mutable_idx.view(), compacted_expected);
}

TEST_F(StagePlanExecutorTest, UnsafeNestedDecodeShuffleSinkAndChunked300KNestedParquetOrcSink)
{
  TempTestDir tmp{};
  cudf_spark::ExecContext ctx{};

  // 1. GPU decode of binary Spark UnsafeRow `(int64_t id, string tag)`
  std::vector<std::string> wire_rows{
    pack_unsafe_struct_row(42, "alpha", false),
    pack_unsafe_struct_row(-99, "", true),
    pack_unsafe_struct_row(777, "omega_payload", false),
  };
  cudf::test::strings_column_wrapper wire_col(wire_rows.begin(), wire_rows.end());
  auto schema = cudf_spark::NestedTypeSpec::struct_type(
    {"id", "tag"},
    {cudf_spark::NestedTypeSpec::primitive(cudf::data_type{cudf::type_id::INT64}),
     cudf_spark::NestedTypeSpec::string_type()});
  auto decoded = cudf_spark::decode_nested_unsafe_payload(wire_col, schema, ctx.stream);
  ASSERT_EQ(decoded->type().id(), cudf::type_id::STRUCT);
  ASSERT_EQ(decoded->size(), 3);
  cudf::test::fixed_width_column_wrapper<int64_t> exp_ids{42, -99, 777};
  cudf::test::strings_column_wrapper exp_tags({"alpha", "", "omega_payload"}, {true, false, true});
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(decoded->view().child(0), exp_ids);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(decoded->view().child(1), exp_tags);

  // 2. PushConcatShuffleSink via StagePlanExecutor
  cudf::numeric_scalar<int32_t> init0{0, true, ctx.stream};
  cudf::numeric_scalar<int32_t> step1{1, true, ctx.stream};
  auto k300k = cudf::sequence(300'000, init0, step1, ctx.stream);
  auto v300k = cudf::sequence(300'000, cudf::numeric_scalar<int64_t>{100, true, ctx.stream},
                              cudf::numeric_scalar<int64_t>{2, true, ctx.stream}, ctx.stream);

  // Build a nested STRUCT<a: INT32, b: INT64> column + singleton LIST<INT32> column at 300'000 rows!
  std::vector<std::unique_ptr<cudf::column>> struct_fields{};
  struct_fields.push_back(std::make_unique<cudf::column>(k300k->view(), ctx.stream));
  struct_fields.push_back(std::make_unique<cudf::column>(v300k->view(), ctx.stream));
  auto nested_struct = cudf::make_structs_column(
    300'000,
    std::move(struct_fields),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, ctx.stream),
    ctx.stream);

  auto list_offsets = cudf::sequence(300'001, init0, step1, ctx.stream);
  auto list_vals    = std::make_unique<cudf::column>(k300k->view(), ctx.stream);
  auto nested_list  = cudf::make_lists_column(
    300'000,
    std::move(list_offsets),
    std::move(list_vals),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, ctx.stream));

  cudf::table_view const wide_nested_300k{
    {k300k->view(), v300k->view(), nested_struct->view(), nested_list->view()}};
  std::vector<cudf::table_view> const stage_in{wide_nested_300k};

  auto in_node  = std::make_shared<cudf_spark::StagePlanNode>();
  in_node->kind = cudf_spark::StagePlanNodeKind::TABLE_INPUT;

  cudf_spark::StagePlanNode shuf_sink{};
  shuf_sink.kind               = cudf_spark::StagePlanNodeKind::PUSH_CONCAT_SHUFFLE_SINK;
  shuf_sink.inputs             = {in_node};
  shuf_sink.group_keys         = {0};
  shuf_sink.shuffle_partitions = 4;
  auto shuf_res                = cudf_spark::StagePlanExecutor::execute(shuf_sink, stage_in, ctx);
  ASSERT_EQ(shuf_res.shuffle_partition_slabs.size(), 4ULL);
  uint64_t total_shuf_rows = 0;
  for (auto const& part_slabs : shuf_res.shuffle_partition_slabs) {
    for (auto const& slab : part_slabs) {
      total_shuf_rows += slab.total_rows;
      auto frames = cudf_spark::PushConcatSlabBuilder::decode_slab_frames(slab.data);
      EXPECT_EQ(frames.size(), slab.num_chunks());
    }
  }
  EXPECT_EQ(total_shuf_rows, 300'000ULL);

  // 3. Chunked >250K-row (300,000 rows -> 2 chunks!) Nested Parquet & ORC Sink with supports_device_write()!
  std::string const pq_path  = tmp.str() + "/nested_300k.parquet";
  std::string const orc_path = tmp.str() + "/nested_300k.orc";

  cudf_spark::StagePlanNode pq_sink{};
  pq_sink.kind                        = cudf_spark::StagePlanNodeKind::NESTED_PARQUET_SINK;
  pq_sink.inputs                      = {in_node};
  pq_sink.sink_path                   = pq_path;
  pq_sink.sink_options.format         = cudf_spark::NestedSinkFormat::PARQUET;
  pq_sink.sink_options.max_chunk_rows = 250'000;
  pq_sink.sink_options.column_names   = {"id", "val", "pair_struct", "id_list"};

  auto pq_res = cudf_spark::StagePlanExecutor::execute(pq_sink, stage_in, ctx);
  EXPECT_EQ(pq_res.nested_sink_stats.rows_written, 300'000ULL);
  EXPECT_EQ(pq_res.nested_sink_stats.chunks_flushed, 2ULL);
  EXPECT_GT(pq_res.nested_sink_stats.bytes_written, 100'000ULL);
  EXPECT_GT(pq_res.nested_sink_stats.device_write_calls, 0ULL);

  cudf_spark::StagePlanNode orc_sink = pq_sink;
  orc_sink.sink_path                 = orc_path;
  orc_sink.sink_options.format       = cudf_spark::NestedSinkFormat::ORC;
  auto orc_res = cudf_spark::StagePlanExecutor::execute(orc_sink, stage_in, ctx);
  EXPECT_EQ(orc_res.nested_sink_stats.rows_written, 300'000ULL);
  EXPECT_EQ(orc_res.nested_sink_stats.chunks_flushed, 2ULL);
  EXPECT_GT(orc_res.nested_sink_stats.bytes_written, 4'096ULL);

  std::ifstream orc_in{orc_path, std::ios::binary | std::ios::ate};
  ASSERT_TRUE(orc_in.good());
  auto const orc_len = static_cast<std::size_t>(orc_in.tellg());
  orc_in.seekg(0, std::ios::beg);
  std::vector<std::byte> orc_bytes(orc_len);
  orc_in.read(reinterpret_cast<char*>(orc_bytes.data()), static_cast<std::streamsize>(orc_len));
  auto orc_back = cudf::io::read_orc(
    cudf::io::orc_reader_options::builder(
      cudf::io::source_info{cudf::host_span<std::byte const>{orc_bytes.data(), orc_bytes.size()}})
      .build(),
    ctx.stream);
  ASSERT_EQ(orc_back.tbl->num_rows(), 300'000);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(orc_back.tbl->view(), wide_nested_300k);

  // Read back the 300K nested Parquet file via StagePlanExecutor::PARQUET_SCAN and verify parity!
  cudf_spark::StagePlanNode pq_scan{};
  pq_scan.kind          = cudf_spark::StagePlanNodeKind::PARQUET_SCAN;
  pq_scan.parquet_paths = {pq_path};
  auto scan_res         = cudf_spark::StagePlanExecutor::execute(pq_scan, {}, ctx);
  ASSERT_NE(scan_res.output_table, nullptr);
  ASSERT_EQ(scan_res.output_table->num_rows(), 300'000);
  CUDF_TEST_EXPECT_TABLES_EQUIVALENT(scan_res.output_table->view(), wide_nested_300k);
}

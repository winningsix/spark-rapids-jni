/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "program.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cuda/std/functional>
#include <thrust/transform_scan.h>

#include <cudf_spark/exception_with_row_index.hpp>

namespace cudf_spark::expr {
namespace {
// Reuse one mapped result per submitting thread. All counters are written
// by a single warp after evaluation, so high null density does not cause
// per-row traffic to mapped host memory.
struct HostCounts {
  int* values{};
  HostCounts()
  {
    CUDF_CUDA_TRY(cudaHostAlloc(
      &values, (max_fields + 1) * sizeof(int), cudaHostAllocPortable | cudaHostAllocMapped));
  }
  HostCounts(HostCounts const&)            = delete;
  HostCounts& operator=(HostCounts const&) = delete;
  ~HostCounts() { cudaFreeHost(values); }
};
__global__ void publish(int const* counts, int size, int* host)
{
  if (threadIdx.x < size) host[threadIdx.x] = counts[threadIdx.x];
}

__global__ void interpret(Plan plan, Launch l, int work)
{
  int i   = blockIdx.x * blockDim.x + threadIdx.x;
  int row = l.keys ? (i < work ? i : -1) : selected(l, i);
  Value v[max_nodes];
  if (row >= 0)
    for (int j = 0; j < plan.count; ++j)
      v[j] = step(plan.nodes[j], v, l, row);
  for (int j = 0; j < plan.outputs; ++j) {
    int id     = plan.roots[j];
    auto value = row >= 0 ? v[id] : Value{};
    if (l.keys) {
      if (row >= 0) l.keys[size_t(i) * plan.outputs + j] = value;
    } else
      emit(l, i, row, j, plan.nodes[id].type, value);
  }
}

// Only selected references to failing keys participate in the ANSI minimum.
// Null indices use an extra synthetic null key, so is_null and CASE still work.
__global__ void expand(Plan plan, Launch l, int key_count)
{
  int i   = blockIdx.x * blockDim.x + threadIdx.x;
  int row = selected(l, i);
  int key = key_count;
  if (row >= 0) {
    int pos = l.indices.offset + row;
    if (test(l.indices.mask, pos)) {
      int k = static_cast<int const*>(l.indices.data)[pos];
      if (k >= 0 && k < key_count) key = k;
    }
  }
  for (int j = 0; j < plan.outputs; ++j)
    emit(l, i, row, j, plan.nodes[plan.roots[j]].type, l.keys[size_t(key) * plan.outputs + j]);
}
Column describe(cudf::column_view c) { return {c.head(), c.null_mask(), c.offset(), c.size()}; }
}  // namespace

LogicalType logical(int type)
{
  constexpr LogicalKind kinds[] = {LogicalKind::BOOLEAN,
                                   LogicalKind::INT8,
                                   LogicalKind::INT16,
                                   LogicalKind::INT32,
                                   LogicalKind::INT64,
                                   LogicalKind::FLOAT32,
                                   LogicalKind::FLOAT64,
                                   LogicalKind::STRING,
                                   LogicalKind::DATE32,
                                   LogicalKind::TIMESTAMP_NTZ,
                                   LogicalKind::TIMESTAMP_LTZ};
  if (type > TimestampTZ)
    return {LogicalKind::DECIMAL,
            true,
            false,
            static_cast<uint8_t>(type >> 8),
            static_cast<int8_t>((type & 255) - 38)};
  return {kinds[type]};
}
BatchView execute(CompiledExpression const& compiled,
                  BatchView const& batch,
                  ExecContext& ctx,
                  ActiveRowMask active)
{
  CUDF_EXPECTS(compiled.program, "Missing expression program");
  auto const& p    = *compiled.program;
  auto const& plan = p.plan;
  CUDF_EXPECTS(
    active.all_active || (active.num_rows == batch.physical_base_rows() && active.bitmask),
    "Invalid active mask");
  CUDF_EXPECTS(batch.columns().size() >= p.fields.size(), "Missing input fields");
  for (size_t i = 0; i < p.fields.size(); ++i) {
    auto const& input = batch.columns()[i];
    auto expected     = logical(p.fields[i]);
    CUDF_EXPECTS(input.logical_type().kind == expected.kind &&
                   (expected.kind != LogicalKind::DECIMAL ||
                    (expected.precision == input.logical_type().precision &&
                     expected.scale == input.logical_type().scale)) &&
                   input.size() == batch.physical_base_rows(),
                 "Input schema mismatch");
  }
  if (p.projections) return project(p, batch, ctx, active);
  Launch l{};
  l.rows      = batch.num_rows();
  l.physical  = batch.physical_base_rows();
  l.active    = active.all_active ? nullptr : active.bitmask;
  l.selection = batch.selection().indices.data();
  if (batch.selection().is_trivial()) l.selection = nullptr;
  int field = -1;
  bool used[max_fields]{};
  for (int i = 0; i < plan.count; ++i)
    if (plan.nodes[i].kind == Input) {
      int f   = plan.nodes[i].a;
      used[f] = true;
      if (field == -1)
        field = f;
      else if (field != f)
        field = -2;
    }
  bool dict = field >= 0 && batch.columns()[field].encoding() == ColumnEncoding::DICTIONARY;
  std::vector<ColumnHandle> keep;
  int work = l.rows;
  for (size_t i = 0; i < p.fields.size(); ++i)
    if (used[i]) {
      auto const& col = batch.columns()[i];
      if (dict) {
        CUDF_EXPECTS(col.dict_indices().type().id() == cudf::type_id::INT32,
                     "Expected INT32 dictionary");
        l.indices = describe(col.dict_indices());
        keep.push_back(col.dict_values().materialize_flat({}, ctx));
        CUDF_EXPECTS(keep.back().size() < INT32_MAX, "Too many keys");
        work = keep.back().size() + 1;
      } else
        keep.push_back(col.materialize_flat({}, ctx));
      auto view = keep.back().flat_view();
      CUDF_EXPECTS(view.type() == logical(p.fields[i]).to_physical_cudf_type(),
                   "Storage type mismatch");
      l.inputs[i] = describe(view);
    }
  // Dense legacy expressions over non-null inputs cannot create nulls.
  // Avoid allocating validity buffers or synchronizing for this common case.
  bool nullable = dict || l.active || l.selection;
  for (int i = 0; i < plan.count; ++i) {
    auto const& n = plan.nodes[i];
    nullable |= (n.kind == Input && l.inputs[n.a].mask) || (n.kind == Literal && !n.a) ||
                n.mode == Try || n.op == Div || n.op == Rem || n.type > Text;
  }
  auto state      = nullable ? cudf::mask_state::UNINITIALIZED : cudf::mask_state::UNALLOCATED;
  int const count = (nullable ? plan.outputs : 0) + (p.ansi ? 1 : 0);
  rmm::device_uvector<int> counters(count, ctx.stream, ctx.mr);
  if (nullable) {
    l.nulls = counters.data();
    CUDF_CUDA_TRY(cudaMemsetAsync(l.nulls, 0, plan.outputs * sizeof(int), ctx.stream.get()));
  }
  if (p.ansi) {
    l.error      = counters.data() + count - 1;
    int sentinel = INT32_MAX;
    counters.set_element_async(count - 1, sentinel, ctx.stream);
  }
  std::vector<std::unique_ptr<cudf::column>> results;
  for (int j = 0; j < plan.outputs; ++j) {
    auto type = logical(plan.nodes[plan.roots[j]].type);
    results.push_back(cudf::make_fixed_width_column(
      type.to_physical_cudf_type(), l.rows, state, ctx.stream, ctx.mr));
    auto v      = results.back()->mutable_view();
    l.output[j] = v.head();
    l.masks[j]  = v.null_mask();
  }
  if (l.rows) {
    rmm::device_uvector<Value> keys(dict ? size_t(work) * plan.outputs : 0, ctx.stream, ctx.mr);
    if (dict) l.keys = keys.data();
    int grid = 1 + (work - 1) / 256;
    if (p.module) {
      void* args[] = {&l, &work};
      CUDF_EXPECTS(cuLaunchKernel(
                     p.module->kernel, grid, 1, 1, 256, 1, 1, 0, ctx.stream.get(), args, nullptr) ==
                     CUDA_SUCCESS,
                   "Cannot launch specialized evaluator");
    } else
      interpret<<<grid, 256, 0, ctx.stream.get()>>>(plan, l, work);
    if (dict) expand<<<1 + (l.rows - 1) / 256, 256, 0, ctx.stream.get()>>>(plan, l, work - 1);
    CUDF_CUDA_TRY(cudaPeekAtLastError());
    if (ctx.telemetry) {
      ctx.telemetry->kernel_launches += dict ? 2 : 1;
      ctx.telemetry->dict_fastpath_hits += dict;
    }
    if (count) {
      thread_local HostCounts host;
      publish<<<1, 32, 0, ctx.stream.get()>>>(counters.data(), count, host.values);
      CUDF_CUDA_TRY(cudaStreamSynchronize(ctx.stream.get()));
      if (p.ansi && host.values[count - 1] != INT32_MAX)
        throw cudf_spark_jni::exception_with_row_index(host.values[count - 1]);
      if (nullable)
        for (int j = 0; j < plan.outputs; ++j)
          results[j]->set_null_count(host.values[j]);
    }
  }
  std::vector<ColumnHandle> out;
  for (int j = 0; j < plan.outputs; ++j) {
    out.push_back(ColumnHandle::from_owned_column(logical(plan.nodes[plan.roots[j]].type),
                                                  std::move(results[j])));
  }
  return {l.rows, std::move(out)};
}

namespace {
// Spark inserts IS NOT NULL predicates before joins. A conjunction of these
// can use the existing validity masks without materializing a boolean column.
std::vector<cudf::size_type> required_fields(Plan const& plan)
{
  std::vector<cudf::size_type> keys;
  bool needed[max_nodes]{};
  needed[plan.roots[0]] = true;
  for (int i = plan.count - 1; i >= 0; --i) {
    if (!needed[i]) continue;
    auto const& n = plan.nodes[i];
    if (n.op == LogicalAnd) {
      needed[n.a] = needed[n.b] = true;
    } else if (n.op == Not && plan.nodes[n.a].op == IsNull) {
      auto const& field = plan.nodes[plan.nodes[n.a].a];
      if (field.kind != Input) return {};
      keys.push_back(field.a);
    } else {
      return {};
    }
  }
  return keys;
}

// With one nullable key the output size is already known. Scan one count per
// validity word, then copy all columns in one pass without a row index vector.
struct CompactColumns {
  Column inputs[max_fields];
  void* output[max_fields];
  unsigned* masks[max_fields];
  int widths[max_fields];
  int count;
};

__global__ void compact(
  CompactColumns columns, unsigned const* bits, int const* starts, int rows, int* nulls)
{
  int const row       = blockIdx.x * blockDim.x + threadIdx.x;
  bool const keep     = row < rows && test(bits, row);
  unsigned const kept = __ballot_sync(0xffffffff, keep);
  if (!keep) return;
  auto const lower = (1u << (row % 32)) - 1;
  int const dest   = starts[row / 32] + __popc(kept & lower);
#pragma unroll
  for (int i = 0; i < max_fields; ++i) {
    if (i == columns.count) break;
    auto const& col = columns.inputs[i];
    int const src   = col.offset + row;
    if (columns.widths[i] == 8) {
      static_cast<uint64_t*>(columns.output[i])[dest] = static_cast<uint64_t const*>(col.data)[src];
    } else {
      static_cast<uint32_t*>(columns.output[i])[dest] = static_cast<uint32_t const*>(col.data)[src];
    }
    if (columns.masks[i]) {
      bool const missing = !test(col.mask, src);
      auto const invalid = __ballot_sync(kept, missing);
      if (missing) {
        atomicAnd(columns.masks[i] + dest / 32, ~(1u << (dest % 32)));
        if (!(invalid & lower)) atomicAdd(nulls + i, __popc(invalid));
      }
    }
  }
}

std::unique_ptr<cudf::table> compact_fixed(cudf::table_view input,
                                           std::vector<cudf::size_type> const& keys,
                                           ExecContext& ctx)
{
  int key = -1;
  for (auto k : keys) {
    if (!input.column(k).has_nulls()) continue;
    if (key != -1 && key != k) return nullptr;
    key = k;
  }
  if (key == -1 || input.num_columns() > max_fields) return nullptr;
  auto const& source = input.column(key);
  auto const rows    = input.num_rows() - source.null_count();
  if (!rows || source.offset() % 32 != 0) return nullptr;
  CompactColumns columns{};
  for (auto const& c : input) {
    if (!cudf::is_fixed_width(c.type())) return nullptr;
    auto const width = cudf::size_of(c.type());
    if (width != 4 && width != 8) return nullptr;
    columns.widths[columns.count++] = width;
  }

  bool nullable = false;
  std::vector<std::unique_ptr<cudf::column>> out;
  for (int i = 0; i < columns.count; ++i) {
    auto const& c   = input.column(i);
    auto const mask = i != key && c.has_nulls();
    nullable |= mask;
    out.push_back(cudf::make_fixed_width_column(
      c.type(),
      rows,
      mask ? cudf::mask_state::ALL_VALID : cudf::mask_state::UNALLOCATED,
      ctx.stream,
      ctx.mr));
    columns.inputs[i] = describe(c);
    columns.output[i] = out.back()->mutable_view().head();
    columns.masks[i]  = out.back()->mutable_view().null_mask();
  }

  auto const* bits = source.null_mask() + source.offset() / 32;
  int const words  = 1 + (input.num_rows() - 1) / 32;
  rmm::device_uvector<int> starts(words, ctx.stream, ctx.mr);
  rmm::device_uvector<int> counts(nullable ? columns.count : 0, ctx.stream, ctx.mr);
  if (nullable) {
    CUDF_CUDA_TRY(cudaMemsetAsync(counts.data(), 0, counts.size() * sizeof(int), ctx.stream.get()));
  }
  thrust::transform_exclusive_scan(
    rmm::exec_policy_nosync(ctx.stream, ctx.mr),
    bits,
    bits + words,
    starts.begin(),
    [] __device__(unsigned v) { return __popc(v); },
    0,
    cuda::std::plus<int>{});
  compact<<<1 + (input.num_rows() - 1) / 256, 256, 0, ctx.stream.get()>>>(
    columns, bits, starts.data(), input.num_rows(), counts.data());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  if (nullable) {
    thread_local HostCounts host;
    publish<<<1, 32, 0, ctx.stream.get()>>>(counts.data(), columns.count, host.values);
    CUDF_CUDA_TRY(cudaStreamSynchronize(ctx.stream.get()));
    for (int i = 0; i < columns.count; ++i)
      out[i]->set_null_count(host.values[i]);
  }
  return std::make_unique<cudf::table>(std::move(out));
}
}  // namespace

std::unique_ptr<cudf::table> execute_table(CompiledExpression const& compiled,
                                          cudf::table_view input,
                                          ExecContext& ctx,
                                          bool filter)
{
  CUDF_EXPECTS(compiled.program, "Missing expression program");
  auto const& fields = compiled.program->fields;
  CUDF_EXPECTS(fields.size() == size_t(input.num_columns()), "Input column count mismatch");
  std::vector<ColumnHandle> columns;
  for (auto const& view : input) {
    auto type = logical(fields[columns.size()]);
    CUDF_EXPECTS(view.type() == type.to_physical_cudf_type(), "Input storage type mismatch");
    columns.push_back(ColumnHandle::from_flat(std::move(type), view));
  }
  auto const& plan = compiled.program->plan;
  if (filter) {
    CUDF_EXPECTS(plan.outputs == 1 && plan.nodes[plan.roots[0]].type == Bool,
                 "Expected one boolean predicate");
    auto keys = required_fields(plan);
    if (!keys.empty()) {
      if (auto result = compact_fixed(input, keys, ctx)) return result;
      return cudf::drop_nulls(input, keys, ctx.stream, ctx.mr);
    }
  }
  auto output = execute(compiled, BatchView{input.num_rows(), std::move(columns)}, ctx);
  if (filter) {
    return cudf::apply_retention_mask(input, output.columns()[0].flat_view(), ctx.stream, ctx.mr);
  }
  std::vector<std::unique_ptr<cudf::column>> results;
  for (auto const& column : output.columns()) {
    // Both evaluators return from_owned_column handles. Repeated projection roots
    // may share an owner, whereas each table column needs independent ownership.
    auto const& owner = column.lifetime_owner();
    CUDF_EXPECTS(owner && column.encoding() == ColumnEncoding::FLAT, "Expected owned result");
    if (owner.use_count() == 1) {
      results.push_back(std::make_unique<cudf::column>(
        std::move(*static_cast<cudf::column*>(owner.get()))));
    } else {
      results.push_back(std::make_unique<cudf::column>(column.flat_view(), ctx.stream, ctx.mr));
    }
  }
  return std::make_unique<cudf::table>(std::move(results));
}
}  // namespace cudf_spark::expr

/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "program.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf_spark/arithmetic.hpp>
#include <cudf_spark/conditionals.hpp>
#include <cudf_spark/json_eval.hpp>
#include <cudf_spark/strings.hpp>
#include <cudf/strings/strings_column_view.hpp>

#include <rmm/device_scalar.hpp>

#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/expr/scalars.hpp>
#include <cudf_spark/json_path.hpp>

#include <map>

namespace cudf_spark::expr {
namespace {
using Pair = cuda::std::pair<char const*, int>;
struct Paths {
  int count;
  char names[max_fields][64];
  int lengths[max_fields];
};
__device__ void space(char const*& p, char const* end)
{
  while (p < end && (*p == ' ' || *p == '\n' || *p == '\t' || *p == '\r'))
    ++p;
}
__device__ bool quoted(char const*& p, char const* end, Pair& token)
{
  if (p == end || *p != '"') return false;
  char const* start = ++p;
  while (p < end && *p != '"') {
    if (*p == '\\' || *p < 32) return false;
    ++p;
  }
  if (p == end) return false;
  token = Pair{start, int(p - start)};
  ++p;
  return true;
}
// Read simple object fields once for all requested paths. A batch containing
// escapes, nested objects or non-integer numbers uses the general JSON reader.
__device__ bool extract(char const* p, char const* end, Paths const& paths, Pair* out, int rows)
{
  space(p, end);
  if (p == end || *p++ != '{') return false;
  space(p, end);
  unsigned found = 0;
  while (p < end && *p != '}') {
    Pair name, value;
    if (!quoted(p, end, name)) return false;
    space(p, end);
    if (p == end || *p++ != ':') return false;
    space(p, end);
    if (p == end) return false;
    if (*p == '"') {
      if (!quoted(p, end, value)) return false;
    } else {
      auto begin = p;
      if (*p == '-') ++p;
      if (p == end || *p < '0' || *p > '9') return false;
      if (*p == '0' && begin != p) return false;
      if (*p == '0')
        ++p;
      else
        while (p < end && *p >= '0' && *p <= '9')
          ++p;
      value = Pair{begin, int(p - begin)};
    }
    for (int j = 0; j < paths.count; ++j) {
      if (paths.lengths[j] != name.second || (found & (1u << j))) continue;
      int k = 0;
      while (k < name.second && paths.names[j][k] == name.first[k])
        ++k;
      if (k == name.second) {
        out[size_t(j) * rows] = value;
        found |= 1u << j;
      }
    }
    space(p, end);
    if (p < end && *p == '}') break;
    if (p == end || *p++ != ',') return false;
    space(p, end);
    if (p == end || *p == '}') return false;
  }
  if (p == end || *p++ != '}') return false;
  space(p, end);
  return p == end;
}
__global__ void multi(Paths paths,
                      int rows,
                      int start,
                      int const* offsets,
                      char const* chars,
                      unsigned const* mask,
                      Pair* out,
                      int* fallback)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows) return;
  for (int j = 0; j < paths.count; ++j)
    out[size_t(j) * rows + i] = Pair{nullptr, 0};
  int row = i + start;
  if (test(mask, row) &&
      !extract(chars + offsets[row], chars + offsets[row + 1], paths, out + i, rows))
    atomicExch(fallback, 1);
}
// ANSI modules report the first failing input row. Evaluate them in physical
// order so that duplicate or reordered selections cannot change that index.
__global__ void selected_mask(int const* indices, int rows, int physical, unsigned* bits)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < rows) {
    auto row = indices[i];
    if (row >= 0 && row < physical) atomicOr(bits + row / 32, 1u << (row % 32));
  }
}

__global__ void active_indices(Launch l, int* indices)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < l.rows) {
    int row    = selected(l, i);
    indices[i] = row < 0 ? l.physical : row;
  }
}
}  // namespace

BatchView project(Program const& p, BatchView const& batch, ExecContext& ctx, ActiveRowMask active)
{
  auto const& plan = p.plan;
  std::map<int, std::vector<int>> groups;
  std::map<int, ColumnHandle> columns;
  for (int i = 0; i < plan.count; ++i)
    if (plan.nodes[i].kind == Json) groups[plan.nodes[plan.nodes[i].a].a].push_back(i);
  auto sel = batch.selection().indices;
  int rows = batch.num_rows();
  rmm::device_uvector<int> indices(active.all_active ? 0 : rows, ctx.stream, ctx.mr);
  if (!active.all_active && rows) {
    Launch l{};
    l.rows      = rows;
    l.physical  = batch.physical_base_rows();
    l.selection = sel.empty() ? nullptr : sel.data();
    l.active    = active.bitmask;
    active_indices<<<1 + (rows - 1) / 256, 256, 0, ctx.stream.get()>>>(l, indices.data());
    sel = {indices.data(), indices.size()};
  }
  std::map<int, ColumnHandle> inputs;
  auto get = [&](int field) {
    if (!inputs.contains(field)) {
      auto input = batch.columns()[field];
      // Nullify inactive physical rows before evaluating any scalar module.
      if (!active.all_active) input = input.materialize_flat({}, ctx);
      inputs.emplace(field, input.materialize_flat(sel, ctx));
    }
    return inputs.at(field);
  };
  int first_error = INT32_MAX;
  rmm::device_uvector<unsigned> selected_bits(0, ctx.stream, ctx.mr);
  auto physical_mask = [&]() -> ActiveRowMask {
    if (sel.empty()) return active;
    auto n = batch.physical_base_rows();
    if (selected_bits.size() == 0) {
      selected_bits.resize((n + 31u) / 32, ctx.stream);
      CUDF_CUDA_TRY(cudaMemsetAsync(selected_bits.data(), 0, selected_bits.size() * sizeof(unsigned),
                                    ctx.stream.get()));
      selected_mask<<<1 + (rows - 1) / 256, 256, 0, ctx.stream.get()>>>(
        sel.data(), rows, n, selected_bits.data());
    }
    return {selected_bits.data(), n, false};
  };
  std::map<std::string, SessionTimeZone> zones;
  for (int j = 0; j < plan.outputs; ++j) {
    int id           = plan.roots[j];
    auto const& node = plan.nodes[id];
    if (node.kind == Json || columns.contains(id)) continue;
    auto field = plan.nodes[node.a].a;
    bool physical = node.mode == Ansi &&
                    (node.op == ScalarCast || node.op == Round || node.op == BRound);
    auto arg = physical ? batch.columns()[field] : get(field);
    if (arg.encoding() == ColumnEncoding::DEFERRED) arg = arg.materialize_flat({}, ctx);
    auto local              = ctx;
    local.default_eval_mode = static_cast<EvalMode>(node.mode);
    try {
      switch (node.op) {
        case Like: columns[id] = like(arg, p.paths[node.b], local); break;
        case Concat: {
          ColumnHandle args[] = {arg, get(plan.nodes[node.b].a)};
          columns[id]         = concat(args, local);
          break;
        }
        case DateFormat:
        case ToDate: {
          auto const& zone = zones.try_emplace(p.zones[id], p.zones[id]).first->second;
          columns[id]      = node.op == ToDate ? to_date(arg, zone, local)
                                               : date_format(arg, p.paths[node.b], zone, local);
          break;
        }
        case Round:
        case BRound:
          columns[id] = arithmetic(node.op == Round ? ArithmeticOp::ROUND : ArithmeticOp::BROUND,
                                   arg, logical(node.type), node.b, local,
                                   physical ? physical_mask() : ActiveRowMask{});
          break;
        case Coalesce: {
          auto other = get(plan.nodes[node.b].a);
          conditionals::Input args[] = {conditionals::input(arg), conditionals::input(other)};
          columns[id] = ColumnHandle::from_owned_column(
            logical(node.type), conditionals::coalesce(args, conditionals::options(local, {}, rows)));
          break;
        }
        case Reverse: columns[id] = reverse_strings(arg, local); break;
        case Length: columns[id] = utf8_length(arg, local); break;
        case ScalarCast:
          columns[id] = ColumnHandle::from_owned_column(
            logical(node.type), cast(arg, logical(node.type), local.default_eval_mode,
                                     physical ? physical_mask() : ActiveRowMask{}, local));
          break;
        case MakeDecimal: columns[id] = make_decimal(arg, logical(node.type), local, sel); break;
        default: CUDF_FAIL("Invalid projection");
      }
      if (physical) columns[id] = columns[id].materialize_flat(sel, local);
    } catch (cudf_spark_jni::exception_with_row_index const& error) {
      first_error = std::min(first_error, error.get_row_index());
    }
  }
  if (first_error != INT32_MAX) throw cudf_spark_jni::exception_with_row_index(first_error);
  for (auto const& [field, ids] : groups) {
    auto input = get(field);
    cudf::strings_column_view strings(input.flat_view());
    Paths paths{};
    bool fast = rows && strings.offsets().type().id() == cudf::type_id::INT32;
    for (auto id : ids) {
      auto parsed = cudf_spark_jni::inspect_json_path(p.paths[plan.nodes[id].b]);
      if (parsed.instructions.size() != 1) {
        fast = false;
        break;
      }
      auto const& [kind, name, index] = parsed.instructions.front();
      if (kind != cudf_spark_jni::path_instruction_type::NAMED || name.size() > 64) {
        fast = false;
        break;
      }
      std::copy(name.begin(), name.end(), paths.names[paths.count]);
      paths.lengths[paths.count++] = name.size();
    }
    rmm::device_uvector<Pair> pairs(fast ? size_t(rows) * ids.size() : 0, ctx.stream, ctx.mr);
    if (fast) {
      int zero = 0;
      rmm::device_scalar<int> fallback(zero, ctx.stream, ctx.mr);
      multi<<<1 + (rows - 1) / 256, 256, 0, ctx.stream.get()>>>(paths,
                                                                rows,
                                                                strings.offset(),
                                                                strings.offsets().data<int>(),
                                                                strings.chars_begin(ctx.stream),
                                                                strings.null_mask(),
                                                                pairs.data(),
                                                                fallback.data());
      fast = !fallback.value(ctx.stream);
      if (ctx.telemetry) ++ctx.telemetry->kernel_launches;
    }
    for (size_t j = 0; j < ids.size(); ++j) {
      std::unique_ptr<cudf::column> out;
      if (fast)
        out = cudf::make_strings_column(
          cudf::device_span<Pair const>{pairs.data() + j * rows, size_t(rows)}, ctx.stream, ctx.mr);
      else
        out = get_json_object(input, p.paths[plan.nodes[ids[j]].b], {}, ctx);
      columns.emplace(ids[j],
                      ColumnHandle::from_owned_column({LogicalKind::STRING}, std::move(out)));
    }
  }
  std::vector<ColumnHandle> output;
  for (int j = 0; j < plan.outputs; ++j)
    output.push_back(columns.at(plan.roots[j]));
  return {rows, std::move(output)};
}
}  // namespace cudf_spark::expr

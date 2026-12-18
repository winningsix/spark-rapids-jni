// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cudf_spark/json_eval.hpp>
#include "../cast/rows.cuh"
#include "evaluate.cuh"
#include <cudf/copying.hpp>
#include <cudf/table/table.hpp>

namespace cudf_spark_jni {
namespace json_rows {

struct evaluate {
  cudf::device_span<path_instruction const> path;
  bool tuple;
  bool malformed;
  int8_t* depth_error;

  __device__ inline rows::text_result operator()(rows::input_view const& input, int i,
                                                 char* dst) const
  {
    if (malformed)
      return {};
    auto const str = input.string_at(i);
    if (!str.bytes)
      return {};
    char_range source{str.data, str.bytes};
    if (tuple) {
      json_parser parser{source};
      auto selected = select_last_non_null(parser, path.front().name, depth_error);
      if (!selected.valid || selected.value.is_null())
        return {};
      source = selected.value;
    }
    json_parser parser{source};
    auto [ok, length, extent] =
        evaluate_path(parser, tuple ? decltype(path){} : path, dst, depth_error);
    if (parser.max_nesting_depth_exceeded())
      set_device_flag(depth_error);
    return {ok, length, extent};
  }
};

auto run(rows::input_view input, std::vector<json_path_instruction> const& instructions, bool tuple,
         bool malformed, ExecContext ctx, bool speculative = false)
{
  CUDF_EXPECTS(input.type == rows::id::STRING, "JSON input must be strings");
  auto const [stream, mr] = ctx;
  size_t bytes = 0;
  for (auto const& cmd : instructions) bytes += std::get<1>(cmd).size();
  rmm::device_uvector<char> names(bytes + 1, stream, mr);
  rmm::device_uvector<path_instruction> commands(instructions.size(), stream, mr);
  std::vector<path_instruction> host;
  std::string text;
  for (auto const& [type, name, index] : instructions) {
    auto& cmd = host.emplace_back(type);
    cmd.index = index;
    cmd.name = cudf::string_view{names.data() + text.size(), int(name.size())};
    text += name;
  }
  if (bytes)
    CUDF_CUDA_TRY(
        cudaMemcpyAsync(names.data(), text.data(), bytes, cudaMemcpyHostToDevice, stream.get()));
  if (!host.empty()) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(commands.data(), host.data(),
                                  host.size() * sizeof(path_instruction), cudaMemcpyHostToDevice,
                                  stream.get()));
  }
  rmm::device_uvector<int8_t> depth(1, stream, mr);
  depth.set_element_to_zero_async(0, stream);
  evaluate writer{{commands.data(), commands.size()}, tuple, malformed, depth.data()};
  auto result = rows::strings(input, writer, ctx);
  if (depth.front_element(stream)) {
    if (speculative)
      return std::unique_ptr<cudf::column>{};
    throw std::invalid_argument("JSON nesting too deep");
  }
  return result;
}

auto project(ColumnHandle const& input, ActiveRowMask active, ExecContext ctx,
             std::vector<json_path_instruction> const& instructions, bool tuple, bool malformed)
{
  using id = cudf::type_id;
  // On a low-cardinality dictionary, parse each key once and gather only
  // the result bytes. Null indices and partial masks require row resolution.
  if (input.encoding == ColumnHandle::Encoding::DICTIONARY &&
      input.values.type().id() == id::DICTIONARY32 && !active.bits && !input.values.nullable() &&
      input.size > 0) {
    cudf::dictionary_column_view dict(input.values);
    if (dict.keys_size() <= input.size / 4) {
      auto keys = rows::bind(ColumnHandle{dict.keys()}, {}, ctx);
      auto values = run(keys, instructions, tuple, malformed, ctx, true);
      // A nesting error on a key outside the slice must not fail this batch.
      if (values) {
        auto table = cudf::gather(cudf::table_view{{values->view()}}, dict.get_indices_annotated(),
                                  cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, ctx.mr);
        return std::move(table->release().front());
      }
    }
  }
  return run(rows::bind(input, active, ctx), instructions, tuple, malformed, ctx);
}
}  // namespace json_rows

std::unique_ptr<cudf::column> get_json_object(ColumnHandle const& input, std::string_view path,
                                              ActiveRowMask active, ExecContext ctx)
{
  auto parsed = parse_json_path(path);
  return json_rows::project(input, active, ctx,
                            parsed.value_or(std::vector<json_path_instruction>{}), false, !parsed);
}

std::vector<std::unique_ptr<cudf::column>> json_tuple(ColumnHandle const& input,
                                                      std::vector<std::string> const& names,
                                                      ActiveRowMask active, ExecContext ctx)
{
  std::vector<std::unique_ptr<cudf::column>> result;
  for (auto const& name : names) {
    result.push_back(json_rows::project(input, active, ctx,
                                        {{path_instruction_type::NAMED, name, 0}}, true, false));
  }
  return result;
}
}  // namespace cudf_spark_jni

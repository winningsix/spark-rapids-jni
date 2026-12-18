// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "convert.cuh"

namespace cudf_spark_jni {
namespace rows {
struct status {
  int nulls;
  int first;
};

// Total conversions on non-null inputs need neither a mask nor a host
// status readback. Native dictionaries guarantee in-range indices.
__global__ void cast_present(input_view input, id type, void* data)
{
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= input.size)
    return;
  int i = input.resolve(row);
  store_int(data, row, type, i < 0 ? 0 : integral(input, i), true);
}

/// One warp owns one output mask word. Only failed conversions of present,
/// active rows participate in the minimum. Padding lanes never increment nulls.
template <bool integral_only>
__global__ void cast_rows(input_view input, target_type t, void* data, mask* bits, status* result)
{
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  int i = row < input.size ? input.resolve(row) : -1;
  bool ok = i >= 0;
  if (ok) {
    if constexpr (integral_only) {
      ok = store_int(data, row, t.type, integral(input, i), t.mode == EvalMode::LEGACY);
    } else {
      ok = convert(input, i, t, data, row);
    }
  }
  unsigned errors = __ballot_sync(0xffffffff, i >= 0 && !ok);
  unsigned word = __ballot_sync(0xffffffff, ok);
  if (row < input.size && !(row % 32)) {
    bits[row / 32] = word;
    int nulls = min(input.size - row, 32) - __popc(word);
    if (nulls)
      atomicAdd(&result->nulls, nulls);
    if (errors && t.mode == EvalMode::ANSI)
      atomicMin(&result->first, row + __ffs(errors) - 1);
  }
}
}  // namespace rows

std::unique_ptr<cudf::column> cast(ColumnHandle const& input, LogicalType target, EvalMode mode,
                                   ActiveRowMask active, ExecContext ctx)
{
  using namespace rows;
  auto view = bind(input, active, ctx);
  auto const [stream, mr] = ctx;
  CUDF_EXPECTS(
      integer(view.type) || floating(view.type) || fixed(view.type) || view.type == id::STRING,
      "Unsupported cast source");
  CUDF_EXPECTS(!fixed(view.type) || (view.scale >= -38 && view.scale <= 38),
               "Invalid source scale");
  auto type = target.type.id();
  if (type == id::STRING)
    return strings(view, formatter{mode == EvalMode::ANSI}, ctx);
  target_type t{type, target.type.scale(), 1, mode};
  if (integer(type)) {
    t.limit <<= cudf::size_of(target.type) * 8 - 1;
  } else if (fixed(type)) {
    int max_precision = type == id::DECIMAL32 ? 9 : type == id::DECIMAL64 ? 18 : 38;
    int precision = target.precision ? target.precision : max_precision;
    CUDF_EXPECTS(
        precision >= 1 && precision <= max_precision && t.scale >= -precision && t.scale <= 38,
        "Invalid decimal precision or scale");
    for (int i = 0; i < precision; ++i) t.limit *= 10;
  } else {
    CUDF_EXPECTS(floating(type), "Unsupported cast target");
  }
  if (!view.size)
    return cudf::make_empty_column(target.type);
  int blocks = 1 + (view.size - 1) / 256;
  if (integer(view.type) && integer(type) && !view.active.bits && !view.validity &&
      !view.index_validity && input.indices.type().id() == id::EMPTY &&
      (mode == EvalMode::LEGACY ||
       cudf::size_of(cudf::data_type{view.type}) <= cudf::size_of(target.type))) {
    auto output = cudf::make_fixed_width_column(target.type, view.size,
                                                cudf::mask_state::UNALLOCATED, stream, mr);
    cast_present<<<blocks, 256, 0, stream.get()>>>(view, type, output->mutable_view().head());
    CUDF_CUDA_TRY(cudaPeekAtLastError());
    return output;
  }
  auto output = cudf::make_fixed_width_column(target.type, view.size,
                                              cudf::mask_state::UNINITIALIZED, stream, mr);
  auto out = output->mutable_view();
  rmm::device_uvector<status> state(1, stream, mr);
  status init{0, view.size};
  state.set_element_async(0, init, stream);
  if (integer(view.type) && integer(type)) {
    cast_rows<true>
        <<<blocks, 256, 0, stream.get()>>>(view, t, out.head(), out.null_mask(), state.data());
  } else {
    cast_rows<false>
        <<<blocks, 256, 0, stream.get()>>>(view, t, out.head(), out.null_mask(), state.data());
  }
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  auto result = state.front_element(stream);
  if (result.first != view.size)
    throw exception_with_row_index(result.first);
  output->set_null_count(result.nulls);
  return output;
}
}  // namespace cudf_spark_jni

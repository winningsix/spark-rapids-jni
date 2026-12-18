// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf_spark/cast.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/error.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <thrust/scan.h>

namespace cudf_spark_jni::rows {
using id = cudf::type_id;
using mask = cudf::bitmask_type;

__device__ inline bool valid(mask const* bits, unsigned i)
{
  return !bits || ((bits[i / 32] >> (i % 32)) & 1);
}

struct input_view {
  int size;
  id type;
  int scale;
  void const* data;
  mask const* validity;
  int offset;
  bool constant;
  ActiveRowMask active;
  void const* indices{};
  int index_width{};
  mask const* index_validity{};
  int index_offset{};
  int key_count{};
  void const* offsets{};
  bool large{};
  StringView const* views{};

  __device__ inline int resolve(int row) const
  {
    if (!valid(active.bits, unsigned(row) + active.offset))
      return -1;
    int i = constant ? 0 : row;
    if (indices) {
      i += index_offset;
      if (!valid(index_validity, i))
        return -1;
      i = index_width == 4   ? static_cast<int const*>(indices)[i]
          : index_width == 2 ? static_cast<uint16_t const*>(indices)[i]
                             : static_cast<uint8_t const*>(indices)[i];
      if (unsigned(i) >= unsigned(key_count))
        return -1;
    }
    i += offset;
    return valid(validity, i) && (!views || views[i].data) ? i : -1;
  }

  __device__ inline StringView string_at(int i) const
  {
    if (views)
      return views[i];
    auto const at = [=, this](int j) -> int64_t {
      return large ? static_cast<int64_t const*>(offsets)[j] : static_cast<int const*>(offsets)[j];
    };
    auto const begin = at(i);
    return {data ? static_cast<char const*>(data) + begin : "", int(at(i + 1) - begin)};
  }
};

inline input_view bind(ColumnHandle const& input, ActiveRowMask active, ExecContext ctx)
{
  using enc = ColumnHandle::Encoding;
  auto values = input.values;
  auto indices = input.indices;
  CUDF_EXPECTS(input.size >= 0 && active.offset >= 0 && input.offset >= 0 &&
                   input.offset <= INT_MAX - input.size,
               "Invalid input extent");
  if (input.encoding == enc::STRING_VIEW) {
    CUDF_EXPECTS(!input.size || input.strings, "Missing string views");
    input_view result{input.size, id::STRING, 0, nullptr, nullptr, input.offset, false, active};
    result.views = input.strings;
    return result;
  }
  if (values.type().id() == id::DICTIONARY32) {
    cudf::dictionary_column_view dict(values);
    indices = dict.get_indices_annotated();
    values = dict.keys();
  }
  input_view result{
      input.size,         values.type().id(), values.type().scale(),           values.head(),
      values.null_mask(), values.offset(),    input.encoding == enc::CONSTANT, active};
  if (indices.type().id() != id::EMPTY) {
    switch (indices.type().id()) {
      case id::INT8:
      case id::UINT8:
        result.index_width = 1;
        break;
      case id::INT16:
      case id::UINT16:
        result.index_width = 2;
        break;
      case id::INT32:
      case id::UINT32:
        result.index_width = 4;
        break;
      default:
        CUDF_FAIL("Invalid dictionary indices");
    }
    result.indices = indices.head();
    result.index_validity = indices.null_mask();
    result.index_offset = indices.offset();
    result.key_count = values.size();
  }
  CUDF_EXPECTS(
      (result.constant ? 1 : input.size) == (result.indices ? indices.size() : values.size()),
      "Invalid input size");
  if (result.type == id::STRING && values.size()) {
    cudf::strings_column_view strings(values);
    result.offsets = strings.offsets().head();
    result.large = strings.offsets().type().id() == id::INT64;
    result.data = strings.chars_begin(ctx.stream);
  }
  return result;
}

using pair = cuda::std::pair<char const*, int>;
struct text_result {
  bool valid;
  int length;
  int extent;
};

/// A sizing pass includes speculative wildcard writes. Adjacent rows never
/// share scratch, even when normalization expands the original input.
template <typename Writer>
__global__ void render(input_view input, Writer writer, int64_t* ends, char* scratch, pair* strings)
{
  auto row = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= input.size)
    return;
  int i = input.resolve(row);
  char* dst = scratch ? scratch + (row ? ends[row - 1] : 0) : nullptr;
  auto r = i < 0 ? text_result{} : writer(input, i, dst);
  if (!scratch) {
    ends[row] = r.extent;
  } else {
    strings[row] = pair{r.valid ? dst : nullptr, r.valid ? r.length : 0};
  }
}

template <typename Writer>
auto strings(input_view input, Writer writer, ExecContext ctx)
{
  auto const [stream, mr] = ctx;
  if (!input.size)
    return cudf::make_empty_column(id::STRING);
  auto blocks = 1 + (input.size - 1) / 128;
  rmm::device_uvector<int64_t> ends(input.size, stream, mr);
  render<<<blocks, 128, 0, stream.get()>>>(input, writer, ends.data(), nullptr, nullptr);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  thrust::inclusive_scan(rmm::exec_policy_nosync(stream, mr), ends.begin(), ends.end(),
                         ends.begin());
  auto bytes = ends.back_element(stream);
  rmm::device_uvector<char> scratch(bytes + 1, stream, mr);
  rmm::device_uvector<pair> strings(input.size, stream, mr);
  render<<<blocks, 128, 0, stream.get()>>>(input, writer, ends.data(), scratch.data(),
                                           strings.data());
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  return cudf::make_strings_column(cudf::device_span<pair const>{strings.data(), strings.size()},
                                   stream, mr);
}
}  // namespace cudf_spark_jni::rows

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

#include <cudf_spark/parquet_page_upload.hpp>
#include <cudf_spark/runtime/stream_dma.hpp>

#include "nvtx_ranges.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cudf_spark::parquet {

cudaError_t upload(Plan const& plan,
                   std::span<std::byte const> source,
                   uint64_t file_offset,
                   std::span<std::byte> packed,
                   std::span<Entry> directory,
                   cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  if (plan.bytes() == 0) { return cudaSuccess; }
  if (plan.bytes() > packed.size() || plan.directory().size() > directory.size()) {
    return cudaErrorInvalidValue;
  }

  std::size_t const dir_bytes = plan.directory().size_bytes();
  std::size_t const count     = plan.ranges().size() + (dir_bytes > 0 ? 1ULL : 0ULL);
  std::vector<void*> dst(count);
  std::vector<void const*> src(count);
  std::vector<std::size_t> sizes(count);
  std::size_t idx = 0;
  std::size_t pos = 0;
  for (Range const range : plan.ranges()) {
    if (range.bytes == 0 || range.offset < file_offset ||
        range.offset - file_offset > source.size() ||
        range.bytes > source.size() - (range.offset - file_offset)) {
      return cudaErrorInvalidValue;
    }
    src[idx]   = source.data() + (range.offset - file_offset);
    dst[idx]   = packed.data() + pos;
    sizes[idx] = static_cast<std::size_t>(range.bytes);
    ++idx;
    pos += static_cast<std::size_t>(range.bytes);
  }
  if (dir_bytes > 0) {
    src[idx]   = plan.directory().data();
    dst[idx]   = directory.data();
    sizes[idx] = dir_bytes;
  }

  cudaStream_t const raw_stream = stream.get();
  if (raw_stream != nullptr && raw_stream != cudaStreamLegacy && count > 2) {
    cudaError_t const batch_status =
      batch_memcpy_async(dst.data(), src.data(), sizes.data(), count, cudaMemcpyHostToDevice, 0, raw_stream);
    if (batch_status != cudaErrorNotSupported) { return batch_status; }
  }

  for (std::size_t j = 0; j < count; ++j) {
    cudaError_t const status =
      cudaMemcpyAsync(dst[j], src[j], sizes[j], cudaMemcpyHostToDevice, raw_stream);
    if (status != cudaSuccess) {
      (void)cudaStreamSynchronize(raw_stream);
      return status;
    }
  }
  return cudaSuccess;
}

}  // namespace cudf_spark::parquet

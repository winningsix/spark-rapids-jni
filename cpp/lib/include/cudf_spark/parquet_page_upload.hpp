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

#pragma once

#include <cudf_spark/parquet_page_coalesce.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace cudf_spark::parquet {

/**
 * @brief Upload coalesced Parquet page ranges and page directory to disjoint device buffers.
 *
 * `source` is a host file window starting at `file_offset`. Keep `plan`, `source`, and both
 * disjoint device buffers alive and unchanged until `stream` completes. Empty plans submit no
 * device work and allocate zero device memory.
 *
 * @param plan Coalesced page pruning and DMA range plan.
 * @param source Host byte window starting at `file_offset`.
 * @param file_offset Starting byte offset of `source` within the Parquet file.
 * @param packed Destination device byte span of at least `plan.bytes()` capacity.
 * @param directory Destination device directory span of at least `plan.directory().size()`.
 * @param stream Non-owning CUDA stream reference for asynchronous H2D transfers.
 * @return `cudaSuccess` on successful enqueue, or a CUDA runtime error code.
 */
cudaError_t upload(Plan const& plan,
                   std::span<std::byte const> source,
                   uint64_t file_offset,
                   std::span<std::byte> packed,
                   std::span<Entry> directory,
                   cuda::stream_ref stream);

}  // namespace cudf_spark::parquet

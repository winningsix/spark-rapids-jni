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
#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cub/device/device_scan.cuh>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf_spark/ops/shuffle_router.hpp>

#include <cstring>
#include <lz4.h>
#include <numeric>
#include <nvcomp/lz4.h>

namespace cudf_spark::ops {
cudf::packed_columns ContiguousChunkFramer::pack(BatchView const& b, ExecContext& c)
{
  std::vector<cudf::column_view> cols;
  std::vector<std::unique_ptr<cudf::column>> dictionaries;
  for (auto const& h : b.columns()) {
    CUDF_EXPECTS(h.size() == b.physical_base_rows(), "Invalid column size");
    if (h.encoding() == ColumnEncoding::DICTIONARY) {
      dictionaries.push_back(cudf::make_dictionary_column(h.dict_values().flat_view(),
                                                          h.dict_indices(), c.stream, c.mr));
      cols.push_back(dictionaries.back()->view());
    }
    else {
      CUDF_EXPECTS(h.encoding() == ColumnEncoding::FLAT, "Pack requires physical columns");
      cols.push_back(h.flat_view());
    }
  }
  cudf::table_view v(cols);
  if (b.selection().is_trivial()) return cudf::pack(v, c.stream, c.mr);
  cudf::column_view map{cudf::data_type{cudf::type_id::INT32}, b.num_rows(),
                        b.selection().indices.data(), nullptr, 0};
  auto gathered = cudf::gather(v, map, cudf::out_of_bounds_policy::DONT_CHECK, c.stream, c.mr);
  return cudf::pack(gathered->view(), c.stream, c.mr);
}

namespace {
// Each thread transposes an 8x8 bit tile. Leave the final partial tile in delta
// order.
template <bool inverse> __global__ void transpose(uint8_t const* src, uint8_t* dst, size_t n)
{
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = n / 8;
  if (i >= stride) {
    if (i == stride)
      for (auto j = 8 * stride; j < n; ++j)
        dst[j] = inverse ? src[j] : src[j] - (j ? src[j - 1] : 0);
    return;
  }
  uint8_t tile[8]{};
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    size_t pos = i * 8 + j;
    uint8_t byte = inverse ? src[j * stride + i] : src[pos] - (pos ? src[pos - 1] : 0);
#pragma unroll
    for (int bit = 0; bit < 8; ++bit) tile[bit] |= ((byte >> bit) & 1) << j;
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) dst[inverse ? i * 8 + j : j * stride + i] = tile[j];
}

__global__ void delta_words_block(void* const* ptrs,
                                  std::size_t const* sizes,
                                  uint32_t* modes,
                                  bool decode)
{
  std::size_t const block_id = blockIdx.x;
  std::size_t const bytes    = sizes[block_id];
  auto* words                = static_cast<uint32_t*>(ptrs[block_id]);
  std::size_t const count    = bytes / sizeof(uint32_t);
  if (!decode) {
    if (count < 16 || (reinterpret_cast<std::uintptr_t>(words) & 3U) != 0U) {
      if (threadIdx.x == 0) { modes[block_id] = 0U; }
      return;
    }
    if (threadIdx.x == 0) {
      modes[block_id] = 1U;
      for (std::size_t idx = count; idx > 1; --idx) {
        words[idx - 1] -= words[idx - 2];
      }
    }
  } else {
    if (modes[block_id] == 0U || count < 2) { return; }
    if (threadIdx.x == 0) {
      for (std::size_t idx = 1; idx < count; ++idx) {
        words[idx] += words[idx - 1];
      }
    }
  }
}

// Independent raw LZ4 blocks. Keep only compressed bytes on the host.
constexpr size_t chunk = 65536;
void check(nvcompStatus_t codec_status)
{
  CUDF_EXPECTS(codec_status == nvcompSuccess, "nvCOMP LZ4 call failed");
}

template <class Frame> void transfer(Frame& frame, uint8_t* planes, ExecContext& c)
{
  static_assert(sizeof(void*) == sizeof(size_t));
  constexpr bool encode = !std::is_const_v<Frame>;
  auto n = frame.raw_size;
  auto count = (n + chunk - 1) / chunk;
  auto s = c.stream;
  auto compress = nvcompBatchedLZ4CompressDefaultOpts;
  auto decompress = nvcompBatchedLZ4DecompressDefaultOpts;
  decompress.backend = NVCOMP_DECOMPRESS_BACKEND_CUDA;
  size_t stride, temp;
  check(nvcompBatchedLZ4CompressGetMaxOutputChunkSize(chunk, compress, &stride));
  stride = (stride + 255) & ~size_t(255);
  if constexpr (encode)
    check(nvcompBatchedLZ4CompressGetTempSize(count, chunk, compress, &temp, n, s.get()));
  else
    check(nvcompBatchedLZ4DecompressGetTempSize(count, chunk, decompress, &temp, n, s.get()));
  rmm::device_buffer scratch(temp, s, c.mr);
  rmm::device_uvector<uint8_t> blocks(count * stride, s, c.mr);
  std::vector<void*> raw(count), compressed(count);
  std::vector<size_t> sizes(count), lengths(count);
  size_t offset = 0;
  for (size_t i = 0; i < count; ++i) {
    raw[i] = planes + i * chunk;
    compressed[i] = blocks.data() + i * stride;
    sizes[i] = std::min(chunk, n - i * chunk);
    if (!encode) {
      lengths[i] = frame.chunk_bytes.at(i);
      CUDF_EXPECTS(lengths[i] && lengths[i] <= stride &&
                       offset + lengths[i] <= frame.payload.size(),
                   "Invalid chunk size");
      CUDF_CUDA_TRY(cudaMemcpyAsync(compressed[i], frame.payload.data() + offset, lengths[i],
                                    cudaMemcpyHostToDevice, s.get()));
      offset += lengths[i];
    }
  }
  // Single coalesced H2D upload for all pointer & length arrays.
  size_t const param_words = encode ? (3 * count) : (4 * count);
  std::vector<size_t> params(param_words);
  std::memcpy(params.data(), raw.data(), count * sizeof(void*));
  std::memcpy(params.data() + count, compressed.data(), count * sizeof(void*));
  std::memcpy(params.data() + 2 * count, sizes.data(), count * sizeof(size_t));
  if constexpr (!encode) {
    std::memcpy(params.data() + 3 * count, lengths.data(), count * sizeof(size_t));
  }
  rmm::device_buffer d_params(params.size() * sizeof(size_t), s, c.mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(d_params.data(),
                                params.data(),
                                params.size() * sizeof(size_t),
                                cudaMemcpyHostToDevice,
                                s.get()));
  auto* param_base     = static_cast<size_t*>(d_params.data());
  auto* d_raw_ptrs     = reinterpret_cast<void**>(param_base);
  auto* d_comp_ptrs    = reinterpret_cast<void**>(param_base + count);
  auto* d_raw_sizes    = param_base + 2 * count;
  size_t const res_sz  = count * sizeof(size_t) + count * sizeof(nvcompStatus_t);
  rmm::device_buffer d_res(res_sz, s, c.mr);
  auto* d_actual_sizes = static_cast<size_t*>(d_res.data());
  auto* d_statuses     = reinterpret_cast<nvcompStatus_t*>(d_actual_sizes + count);

  if constexpr (encode) {
    check(nvcompBatchedLZ4CompressAsync(d_raw_ptrs, d_raw_sizes, chunk, count, scratch.data(),
                                        temp, d_comp_ptrs, d_actual_sizes, compress,
                                        d_statuses, s.get()));
  } else {
    CUDF_EXPECTS(frame.chunk_bytes.size() == count && offset == frame.payload.size(),
                 "Invalid LZ4 payload");
    auto const* d_comp_sizes = param_base + 3 * count;
    check(nvcompBatchedLZ4DecompressAsync(d_comp_ptrs, d_comp_sizes, d_raw_sizes, d_actual_sizes,
                                          count, scratch.data(), temp, d_raw_ptrs, decompress,
                                          d_statuses, s.get()));
  }

  // Single coalesced D2H download for actual sizes + nvcompStatus_t array.
  std::vector<uint8_t> host_res(res_sz);
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(host_res.data(), d_res.data(), res_sz, cudaMemcpyDeviceToHost, s.get()));
  s.sync();
  std::memcpy(lengths.data(), host_res.data(), count * sizeof(size_t));
  auto const* status_bytes = host_res.data() + count * sizeof(size_t);
  for (size_t i = 0; i < count; ++i) {
    nvcompStatus_t st{};
    std::memcpy(&st, status_bytes + i * sizeof(nvcompStatus_t), sizeof(nvcompStatus_t));
    check(st);
    if constexpr (encode) {
      CUDF_EXPECTS(lengths[i] && lengths[i] <= stride, "Invalid compressed length");
      frame.chunk_bytes.push_back(lengths[i]);
    } else {
      CUDF_EXPECTS(lengths[i] == sizes[i], "Invalid decoded length");
    }
  }
  if constexpr (encode) {
    frame.payload.resize(std::accumulate(lengths.begin(), lengths.end(), size_t{}));
    for (size_t i = 0; i < count; ++i) {
      CUDF_CUDA_TRY(cudaMemcpyAsync(frame.payload.data() + offset, compressed[i], lengths[i],
                                    cudaMemcpyDeviceToHost, s.get()));
      offset += lengths[i];
    }
    s.sync();
  }
}
} // namespace

CompactPartitionFramer CompactPartitionFramer::encode(cudf::packed_columns const& packed,
                                                      ExecContext& c)
{
  auto n = packed.gpu_data->size();
  CUDF_EXPECTS(n <= LZ4_MAX_INPUT_SIZE, "Partition too large");
  CompactPartitionFramer result{*packed.metadata, {}, n, {}};
  if (!n) return result;
  auto s = c.stream;
  rmm::device_uvector<uint8_t> planes(n, s, c.mr);
  transpose<false><<<1 + n / 2048, 256, 0, s.get()>>>(
      static_cast<uint8_t const*>(packed.gpu_data->data()), planes.data(), n);
  CUDF_CUDA_TRY(cudaPeekAtLastError());
  transfer(result, planes.data(), c);
  return result;
}

cudf::packed_columns CompactPartitionFramer::decode(ExecContext& c) const
{
  CUDF_EXPECTS(raw_size <= LZ4_MAX_INPUT_SIZE && payload.size() <= INT_MAX &&
                   payload.empty() == (raw_size == 0),
               "Invalid block size");
  auto s = c.stream;
  auto gpu = std::make_unique<rmm::device_buffer>(raw_size, s, c.mr);
  if (raw_size) {
    rmm::device_uvector<uint8_t> planes(raw_size, s, c.mr);
    if (!chunk_bytes.empty()) {
      transfer(*this, planes.data(), c);
    }
    else {
      std::vector<char> host(raw_size);
      CUDF_EXPECTS(LZ4_decompress_safe(payload.data(), host.data(), payload.size(), raw_size) ==
                       int(raw_size),
                   "Invalid LZ4 payload");
      CUDF_CUDA_TRY(
          cudaMemcpyAsync(planes.data(), host.data(), raw_size, cudaMemcpyHostToDevice, s.get()));
      s.sync();
    }
    auto out = static_cast<uint8_t*>(gpu->data());
    transpose<true><<<1 + raw_size / 2048, 256, 0, s.get()>>>(planes.data(), out, raw_size);
    CUDF_CUDA_TRY(cudaPeekAtLastError());
    size_t bytes = 0;
    CUDF_CUDA_TRY(cub::DeviceScan::InclusiveSum(nullptr, bytes, out, out, raw_size, s.get()));
    rmm::device_buffer scratch(bytes, s, c.mr);
    CUDF_CUDA_TRY(
        cub::DeviceScan::InclusiveSum(scratch.data(), bytes, out, out, raw_size, s.get()));
  }
  return {std::make_unique<std::vector<uint8_t>>(metadata), std::move(gpu)};
}

CoalescedLz4PartitionBatch CoalescedLz4PartitionBatch::encode(
  std::span<cudf::packed_table const> buckets, ExecContext& ctx, bool enable_word_delta)
{
  SRJ_FUNC_RANGE();
  static_assert(sizeof(void*) == sizeof(std::size_t));
  CoalescedLz4PartitionBatch out{};
  out.partitions.reserve(buckets.size());

  std::size_t total_blocks = 0;
  std::size_t total_raw    = 0;
  for (auto const& b : buckets) {
    std::size_t const raw_sz = b.data.gpu_data ? b.data.gpu_data->size() : 0ULL;
    uint32_t const nblocks =
      raw_sz == 0 ? 0U : static_cast<uint32_t>((raw_sz + chunk - 1ULL) / chunk);
    PartitionEntry entry{};
    if (b.data.metadata) { entry.metadata = *b.data.metadata; }
    entry.raw_size    = raw_sz;
    entry.first_block = static_cast<uint32_t>(total_blocks);
    entry.block_count = nblocks;
    out.partitions.push_back(std::move(entry));
    total_blocks += nblocks;
    total_raw += raw_sz;
  }

  if (total_blocks == 0) { return out; }

  auto temp_mr  = cudf::get_current_device_resource_ref();
  auto comp_opt = nvcompBatchedLZ4CompressDefaultOpts;
  std::size_t max_chunk_out = 0;
  check(nvcompBatchedLZ4CompressGetMaxOutputChunkSize(chunk, comp_opt, &max_chunk_out));
  max_chunk_out = (max_chunk_out + 255ULL) & ~std::size_t{255};

  std::size_t temp_bytes = 0;
  check(nvcompBatchedLZ4CompressGetTempSize(
    total_blocks, chunk, comp_opt, &temp_bytes, total_raw, ctx.stream.get()));

  // Copy raw partition payloads into a working staging buffer if word-delta is enabled so the
  // caller's input packed_tables are never mutated in place.
  rmm::device_buffer work_raw(enable_word_delta ? total_raw : 0ULL, ctx.stream, temp_mr);
  rmm::device_buffer comp_slab(total_blocks * max_chunk_out, ctx.stream, temp_mr);
  rmm::device_buffer temp_buf(temp_bytes, ctx.stream, temp_mr);

  std::vector<void*> src_ptrs(total_blocks);
  std::vector<void*> dst_ptrs(total_blocks);
  std::vector<std::size_t> raw_lengths(total_blocks);

  std::size_t work_cursor = 0;
  std::size_t blk_cursor  = 0;
  for (auto const& b : buckets) {
    std::size_t const raw_sz = b.data.gpu_data ? b.data.gpu_data->size() : 0ULL;
    if (raw_sz == 0) { continue; }
    uint8_t* part_src = nullptr;
    if (enable_word_delta) {
      part_src = static_cast<uint8_t*>(work_raw.data()) + work_cursor;
      JNI_CUDA_TRY(cudaMemcpyAsync(
        part_src, b.data.gpu_data->data(), raw_sz, cudaMemcpyDeviceToDevice, ctx.stream.get()));
      work_cursor += raw_sz;
    } else {
      part_src = static_cast<uint8_t*>(b.data.gpu_data->data());
    }
    std::size_t const nblocks = (raw_sz + chunk - 1ULL) / chunk;
    for (std::size_t bi = 0; bi < nblocks; ++bi) {
      src_ptrs[blk_cursor]    = part_src + bi * chunk;
      dst_ptrs[blk_cursor]    = static_cast<uint8_t*>(comp_slab.data()) + blk_cursor * max_chunk_out;
      raw_lengths[blk_cursor] = std::min<std::size_t>(chunk, raw_sz - bi * chunk);
      ++blk_cursor;
    }
  }

  // One coalesced H2D upload for all pointer & length descriptors across the entire batch!
  std::vector<std::size_t> params(3ULL * total_blocks);
  std::memcpy(params.data(), src_ptrs.data(), total_blocks * sizeof(void*));
  std::memcpy(params.data() + total_blocks, dst_ptrs.data(), total_blocks * sizeof(void*));
  std::memcpy(
    params.data() + 2ULL * total_blocks, raw_lengths.data(), total_blocks * sizeof(std::size_t));

  rmm::device_buffer d_args(params.size() * sizeof(std::size_t), ctx.stream, temp_mr);
  JNI_CUDA_TRY(cudaMemcpyAsync(d_args.data(),
                               params.data(),
                               params.size() * sizeof(std::size_t),
                               cudaMemcpyHostToDevice,
                               ctx.stream.get()));
  out.h2d_descriptor_uploads = 1;

  auto* d_base       = static_cast<std::size_t*>(d_args.data());
  auto* d_src_ptrs   = reinterpret_cast<void**>(d_base);
  auto* d_dst_ptrs   = reinterpret_cast<void**>(d_base + total_blocks);
  auto* d_raw_lens   = d_base + 2ULL * total_blocks;

  std::size_t const status_bytes = total_blocks * sizeof(nvcompStatus_t);
  std::size_t const flag_bytes   = total_blocks * sizeof(uint32_t);
  std::size_t const res_bytes =
    total_blocks * sizeof(std::size_t) + status_bytes + flag_bytes;
  rmm::device_buffer d_res(res_bytes, ctx.stream, temp_mr);
  auto* d_actual_lens = static_cast<std::size_t*>(d_res.data());
  auto* d_statuses    = reinterpret_cast<nvcompStatus_t*>(d_actual_lens + total_blocks);
  auto* d_flags       = reinterpret_cast<uint32_t*>(
    reinterpret_cast<uint8_t*>(d_statuses) + status_bytes);

  if (enable_word_delta) {
    delta_words_block<<<static_cast<uint32_t>(total_blocks), 256, 0, ctx.stream.get()>>>(
      d_src_ptrs, d_raw_lens, d_flags, false);
    JNI_CHECK_CUDA(ctx.stream.get());
  } else {
    JNI_CUDA_TRY(cudaMemsetAsync(d_flags, 0, flag_bytes, ctx.stream.get()));
  }

  check(nvcompBatchedLZ4CompressAsync(d_src_ptrs,
                                      d_raw_lens,
                                      chunk,
                                      total_blocks,
                                      temp_buf.data(),
                                      temp_bytes,
                                      d_dst_ptrs,
                                      d_actual_lens,
                                      comp_opt,
                                      d_statuses,
                                      ctx.stream.get()));

  // One coalesced D2H transfer for actual compressed lengths, statuses, and transform flags!
  std::vector<uint8_t> host_res(res_bytes);
  JNI_CUDA_TRY(cudaMemcpyAsync(
    host_res.data(), d_res.data(), res_bytes, cudaMemcpyDeviceToHost, ctx.stream.get()));
  ctx.stream.sync();
  out.d2h_status_downloads = 1;

  std::vector<std::size_t> comp_lens(total_blocks);
  std::memcpy(comp_lens.data(), host_res.data(), total_blocks * sizeof(std::size_t));
  auto const* host_sts = host_res.data() + total_blocks * sizeof(std::size_t);
  out.block_transform_modes.resize(total_blocks);
  std::memcpy(out.block_transform_modes.data(), host_sts + status_bytes, flag_bytes);

  out.block_compressed_bytes.resize(total_blocks);
  std::size_t total_comp_bytes = 0;
  for (std::size_t bi = 0; bi < total_blocks; ++bi) {
    nvcompStatus_t st{};
    std::memcpy(&st, host_sts + bi * sizeof(nvcompStatus_t), sizeof(nvcompStatus_t));
    check(st);
    JNI_EXPECTS(comp_lens[bi] > 0 && comp_lens[bi] <= max_chunk_out,
                "LZ4 compressed block size out of bounds");
    out.block_compressed_bytes[bi] = static_cast<uint32_t>(comp_lens[bi]);
    total_comp_bytes += comp_lens[bi];
  }

  out.payload.resize(total_comp_bytes);
  std::size_t host_off = 0;
  for (std::size_t bi = 0; bi < total_blocks; ++bi) {
    JNI_CUDA_TRY(cudaMemcpyAsync(out.payload.data() + host_off,
                                 dst_ptrs[bi],
                                 comp_lens[bi],
                                 cudaMemcpyDeviceToHost,
                                 ctx.stream.get()));
    host_off += comp_lens[bi];
  }
  ctx.stream.sync();
  return out;
}

std::vector<cudf::packed_columns> CoalescedLz4PartitionBatch::decode(ExecContext& ctx) const
{
  SRJ_FUNC_RANGE();
  static_assert(sizeof(void*) == sizeof(std::size_t));
  std::vector<cudf::packed_columns> result;
  result.reserve(partitions.size());

  std::size_t const total_blocks = block_compressed_bytes.size();
  JNI_EXPECTS(block_transform_modes.size() == total_blocks,
              "Mismatched transform mode count in CoalescedLz4PartitionBatch");

  std::size_t total_raw = 0;
  for (auto const& entry : partitions) {
    total_raw += entry.raw_size;
    auto gpu_buf = std::make_unique<rmm::device_buffer>(entry.raw_size, ctx.stream, ctx.mr);
    if (entry.raw_size > 0ULL) {
      JNI_CUDA_TRY(cudaMemsetAsync(gpu_buf->data(), 0, entry.raw_size, ctx.stream.get()));
    }
    result.push_back(cudf::packed_columns{
      std::make_unique<std::vector<uint8_t>>(entry.metadata), std::move(gpu_buf)});
  }

  if (total_blocks == 0) { return result; }

  auto temp_mr = cudf::get_current_device_resource_ref();
  rmm::device_buffer d_comp_payload(payload.size(), ctx.stream, temp_mr);
  JNI_CUDA_TRY(cudaMemcpyAsync(d_comp_payload.data(),
                               payload.data(),
                               payload.size(),
                               cudaMemcpyHostToDevice,
                               ctx.stream.get()));

  std::vector<void*> src_ptrs(total_blocks);
  std::vector<void*> dst_ptrs(total_blocks);
  std::vector<std::size_t> comp_lens(total_blocks);
  std::vector<std::size_t> raw_caps(total_blocks);

  std::size_t comp_off = 0;
  for (std::size_t pi = 0; pi < partitions.size(); ++pi) {
    auto const& entry = partitions[pi];
    if (entry.block_count == 0) { continue; }
    auto* raw_base = static_cast<uint8_t*>(result[pi].gpu_data->data());
    for (uint32_t local_b = 0; local_b < entry.block_count; ++local_b) {
      std::size_t const bi = static_cast<std::size_t>(entry.first_block) + local_b;
      src_ptrs[bi]         = static_cast<uint8_t*>(d_comp_payload.data()) + comp_off;
      dst_ptrs[bi]         = raw_base + static_cast<std::size_t>(local_b) * chunk;
      comp_lens[bi]        = block_compressed_bytes[bi];
      raw_caps[bi]         = std::min<std::size_t>(
        chunk, entry.raw_size - static_cast<std::size_t>(local_b) * chunk);
      comp_off += comp_lens[bi];
    }
  }
  JNI_EXPECTS(comp_off == payload.size(), "Compressed payload offset mismatch");

  // Single coalesced H2D upload for all 5 descriptor arrays (src, dst, comp_lens, raw_caps, modes)!
  std::size_t const mode_words = (total_blocks + 1ULL) / 2ULL;
  std::vector<std::size_t> params(4ULL * total_blocks + mode_words, 0ULL);
  std::memcpy(params.data(), src_ptrs.data(), total_blocks * sizeof(void*));
  std::memcpy(params.data() + total_blocks, dst_ptrs.data(), total_blocks * sizeof(void*));
  std::memcpy(
    params.data() + 2ULL * total_blocks, comp_lens.data(), total_blocks * sizeof(std::size_t));
  std::memcpy(
    params.data() + 3ULL * total_blocks, raw_caps.data(), total_blocks * sizeof(std::size_t));
  std::memcpy(params.data() + 4ULL * total_blocks,
              block_transform_modes.data(),
              total_blocks * sizeof(uint32_t));

  rmm::device_buffer d_args(params.size() * sizeof(std::size_t), ctx.stream, temp_mr);
  JNI_CUDA_TRY(cudaMemcpyAsync(d_args.data(),
                               params.data(),
                               params.size() * sizeof(std::size_t),
                               cudaMemcpyHostToDevice,
                               ctx.stream.get()));

  auto* d_base     = static_cast<std::size_t*>(d_args.data());
  auto* d_src_ptrs = reinterpret_cast<void**>(d_base);
  auto* d_dst_ptrs = reinterpret_cast<void**>(d_base + total_blocks);
  auto* d_comp_sz  = d_base + 2ULL * total_blocks;
  auto* d_raw_caps = d_base + 3ULL * total_blocks;
  auto* d_modes    = reinterpret_cast<uint32_t*>(d_base + 4ULL * total_blocks);

  auto dec_opt    = nvcompBatchedLZ4DecompressDefaultOpts;
  dec_opt.backend = NVCOMP_DECOMPRESS_BACKEND_CUDA;
  std::size_t temp_bytes = 0;
  check(nvcompBatchedLZ4DecompressGetTempSize(
    total_blocks, chunk, dec_opt, &temp_bytes, total_raw, ctx.stream.get()));
  rmm::device_buffer temp_buf(temp_bytes, ctx.stream, temp_mr);

  std::size_t const res_bytes =
    total_blocks * sizeof(std::size_t) + total_blocks * sizeof(nvcompStatus_t);
  rmm::device_buffer d_res(res_bytes, ctx.stream, temp_mr);
  auto* d_actual = static_cast<std::size_t*>(d_res.data());
  auto* d_sts    = reinterpret_cast<nvcompStatus_t*>(d_actual + total_blocks);

  check(nvcompBatchedLZ4DecompressAsync(d_src_ptrs,
                                        d_comp_sz,
                                        d_raw_caps,
                                        d_actual,
                                        total_blocks,
                                        temp_buf.data(),
                                        temp_bytes,
                                        d_dst_ptrs,
                                        dec_opt,
                                        d_sts,
                                        ctx.stream.get()));

  delta_words_block<<<static_cast<uint32_t>(total_blocks), 256, 0, ctx.stream.get()>>>(
    d_dst_ptrs, d_raw_caps, d_modes, true);
  JNI_CHECK_CUDA(ctx.stream.get());

  // Single coalesced D2H download for actual decoded sizes + nvcompStatus_t!
  std::vector<uint8_t> host_res(res_bytes);
  JNI_CUDA_TRY(cudaMemcpyAsync(
    host_res.data(), d_res.data(), res_bytes, cudaMemcpyDeviceToHost, ctx.stream.get()));
  ctx.stream.sync();

  std::vector<std::size_t> actual_lens(total_blocks);
  std::memcpy(actual_lens.data(), host_res.data(), total_blocks * sizeof(std::size_t));
  auto const* host_sts = host_res.data() + total_blocks * sizeof(std::size_t);
  for (std::size_t bi = 0; bi < total_blocks; ++bi) {
    nvcompStatus_t st{};
    std::memcpy(&st, host_sts + bi * sizeof(nvcompStatus_t), sizeof(nvcompStatus_t));
    check(st);
    JNI_EXPECTS(actual_lens[bi] == raw_caps[bi], "Decoded LZ4 block length mismatch");
  }
  return result;
}

} // namespace cudf_spark::ops

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cub/device/device_scan.cuh>
#include <cudf/contiguous_split.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf_spark/ops/shuffle_router.hpp>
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

// Independent raw LZ4 blocks. Keep only compressed bytes on the host.
constexpr size_t chunk = 65536;
void check(nvcompStatus_t codec_status)
{
  CUDF_EXPECTS(codec_status == nvcompSuccess, "nvCOMP LZ4 call failed");
}
template <class Frame> void transfer(Frame& frame, uint8_t* planes, ExecContext& c)
{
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
  auto upload = [&]<class T>(std::vector<T> const& host) {
    rmm::device_uvector<T> out(count, s, c.mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(out.data(), host.data(), count * sizeof(T),
                                  cudaMemcpyHostToDevice, s.get()));
    return out;
  };
  auto src = upload(raw), dst = upload(compressed);
  auto bytes = upload(sizes), encoded = upload(lengths);
  rmm::device_uvector<size_t> actual(count, s, c.mr);
  rmm::device_uvector<nvcompStatus_t> codec_status(count, s, c.mr);
  if constexpr (encode) {
    check(nvcompBatchedLZ4CompressAsync(src.data(), bytes.data(), chunk, count, scratch.data(),
                                        temp, dst.data(), encoded.data(), compress,
                                        codec_status.data(), s.get()));
  }
  else {
    CUDF_EXPECTS(frame.chunk_bytes.size() == count && offset == frame.payload.size(),
                 "Invalid LZ4 payload");
    check(nvcompBatchedLZ4DecompressAsync(dst.data(), encoded.data(), bytes.data(), actual.data(),
                                          count, scratch.data(), temp, src.data(), decompress,
                                          codec_status.data(), s.get()));
  }
  std::vector<nvcompStatus_t> results(count);
  CUDF_CUDA_TRY(cudaMemcpyAsync(results.data(), codec_status.data(), count * sizeof(nvcompStatus_t),
                                cudaMemcpyDeviceToHost, s.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(lengths.data(), encode ? encoded.data() : actual.data(),
                                count * sizeof(size_t), cudaMemcpyDeviceToHost, s.get()));
  s.sync();
  for (size_t i = 0; i < count; ++i) {
    check(results[i]);
    if constexpr (encode) {
      CUDF_EXPECTS(lengths[i] && lengths[i] <= stride, "Invalid compressed length");
      frame.chunk_bytes.push_back(lengths[i]);
    }
    else
      CUDF_EXPECTS(lengths[i] == sizes[i], "Invalid decoded length");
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
} // namespace cudf_spark::ops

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

#include <cudf_spark/column_codecs.hpp>

#include "nvtx_ranges.hpp"

#include <cuda/std/bit>

#include <climits>
#include <cstddef>
#include <cstdint>

namespace cudf_spark::codec {

namespace {

template <typename T, int PlaneCount>
__device__ T unpack_planes(uint8_t const* planes, Layout layout, unsigned row_idx)
{
  T assembled = static_cast<T>(layout.base);
#pragma unroll
  for (int j = 0; j < PlaneCount; ++j) {
    assembled |=
      static_cast<T>(planes[static_cast<std::size_t>(j) * layout.rows + row_idx]) << (8 * j);
  }
  return assembled;
}

template <int PlaneCount>
__global__ void decode_offsets_kernel(Layout layout, uint8_t const* data, unsigned* out)
{
  unsigned const tid     = threadIdx.x;
  unsigned const row_idx = blockIdx.x * tile + tid;
  uint8_t const* planes  = data + gridDim.x * 4U;
  unsigned prefix_val =
    row_idx < layout.rows ? unpack_planes<unsigned, PlaneCount>(planes, layout, row_idx) : 0U;

  __shared__ unsigned warp_sums[tile / 32U];
  unsigned const lane = tid % 32U;
  unsigned const warp = tid / 32U;
#pragma unroll
  for (unsigned step = 1; step < 32U; step *= 2U) {
    unsigned const prev = __shfl_up_sync(0xffff'ffffU, prefix_val, step);
    if (lane >= step) { prefix_val += prev; }
  }
  if (lane == 31U) { warp_sums[warp] = prefix_val; }
  __syncthreads();
  if (warp == 0U) {
    unsigned warp_acc = lane < (tile / 32U) ? warp_sums[lane] : 0U;
#pragma unroll
    for (unsigned step = 1; step < (tile / 32U); step *= 2U) {
      unsigned const prev = __shfl_up_sync(0xffff'ffffU, warp_acc, step);
      if (lane >= step) { warp_acc += prev; }
    }
    if (lane < (tile / 32U)) { warp_sums[lane] = warp_acc; }
  }
  __syncthreads();
  if (row_idx == 0U) { out[0] = 0U; }
  if (row_idx < layout.rows) {
    unsigned const cta_base  = reinterpret_cast<unsigned const*>(data)[blockIdx.x];
    unsigned const warp_base = warp != 0U ? warp_sums[warp - 1U] : 0U;
    out[row_idx + 1U]        = cta_base + warp_base + prefix_val;
  }
}

template <typename T, int PlaneCount>
__global__ void decode_floats_kernel(Layout layout, uint8_t const* data, T* out)
{
  unsigned const row_idx = blockIdx.x * tile + threadIdx.x;
  if (row_idx >= layout.rows) { return; }
  T bits = unpack_planes<T, PlaneCount>(data, layout, row_idx);
  if (layout.mode == cents) {
    auto const zigzag  = static_cast<unsigned>(bits);
    int const signed_q = static_cast<int>((zigzag >> 1U) ^ (0U - (zigzag & 1U)));
    if constexpr (sizeof(T) == 4) {
      float const restored = layout.base < (1U << 25U)
                               ? __fdiv_rn(static_cast<float>(signed_q), 100.0f)
                               : static_cast<float>(__ddiv_rn(static_cast<double>(signed_q), 100.0));
      bits = __float_as_uint(restored);
    } else {
      bits = static_cast<T>(__double_as_longlong(__ddiv_rn(static_cast<double>(signed_q), 100.0)));
    }
  }
  out[row_idx] = bits;
}

template <int PlaneCount>
cudaError_t launch_decode(Layout layout, uint8_t const* data, uint8_t* out, cudaStream_t raw_stream)
{
  unsigned const blocks = (layout.rows + tile - 1U) / tile;
  if (layout.type == float64) {
    decode_floats_kernel<uint64_t, PlaneCount>
      <<<blocks, tile, 0, raw_stream>>>(layout, data, reinterpret_cast<uint64_t*>(out));
  } else if constexpr (PlaneCount < 4) {
    if (layout.type == float32) {
      decode_floats_kernel<uint32_t, PlaneCount>
        <<<blocks, tile, 0, raw_stream>>>(layout, data, reinterpret_cast<uint32_t*>(out));
    } else {
      decode_offsets_kernel<PlaneCount>
        <<<blocks, tile, 0, raw_stream>>>(layout, data, reinterpret_cast<uint32_t*>(out));
    }
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

__device__ inline uint32_t zigzag_delta(uint32_t cur, uint32_t prev)
{
  uint32_t const diff = cur - prev;
  return (diff << 1U) ^ (0U - (diff >> 31U));
}

__global__ void delta_words_kernel(uint32_t* const* blocks,
                                   std::size_t const* lengths,
                                   uint32_t* modes,
                                   bool decode_mode,
                                   bool byte_lz4)
{
  unsigned const block     = blockIdx.x;
  unsigned const tid       = threadIdx.x;
  unsigned const lane      = tid % 32U;
  uint32_t* const data     = blocks[block];
  std::size_t const words  = lengths[block] / 4U;

  __shared__ int saving[2];
  if (!decode_mode) {
    if (tid < 2U) { saving[tid] = 0; }
    __syncthreads();
    int score1 = 0;
    int score2 = 0;
    for (unsigned i = tid; i - lane < words; i += blockDim.x) {
      unsigned const mask = __ballot_sync(0xffff'ffffU, i < words);
      if (i >= words) { break; }
      uint32_t const word  = data[i];
      uint32_t const one   = zigzag_delta(word, __shfl_up_sync(mask, word, 1));
      uint32_t const two   = zigzag_delta(word, __shfl_up_sync(mask, word, 2));
      bool const frequent  = byte_lz4 && cuda::std::popcount(__match_any_sync(mask, word)) >= 5;
      if (!byte_lz4 || (!frequent && (one != 0U || two != 0U))) {
        if (lane != 0U) { score1 += __clz(static_cast<int>(one)) - __clz(static_cast<int>(word)); }
        if (lane >= 2U) { score2 += __clz(static_cast<int>(two)) - __clz(static_cast<int>(word)); }
      }
    }
#if __CUDA_ARCH__ >= 800
    score1 = __reduce_add_sync(0xffff'ffffU, score1);
    score2 = __reduce_add_sync(0xffff'ffffU, score2);
#else
    for (int step = 16; step != 0; step /= 2) {
      score1 += __shfl_down_sync(0xffff'ffffU, score1, step);
      score2 += __shfl_down_sync(0xffff'ffffU, score2, step);
    }
#endif
    if (lane == 0U) {
      atomicAdd(&saving[0], score1);
      atomicAdd(&saving[1], score2);
    }
    __syncthreads();
    if (tid == 0U) {
      int const best         = saving[1] > saving[0] ? 1 : 0;
      uint32_t const chosen  = best != 0 ? 3U : 2U;
      bool const worthwhile  = words >= 256U && saving[best] > static_cast<int>(words) * 3;
      modes[block]           = worthwhile ? chosen : 0U;
    }
    __syncthreads();
  }

  unsigned const mode = modes[block];
  if (mode == 0U) { return; }
  unsigned const stride = (mode == 3U) ? 2U : 1U;

  __shared__ uint32_t scratch[32 * 129];
  for (unsigned base = 0; base < words; base += 4'096U) {
    unsigned const count = min(4'096U, static_cast<unsigned>(words) - base);
    unsigned const full  = count & ~31U;
    if (stride == 2U && decode_mode) {
      for (unsigned j = tid; j < count; j += blockDim.x) {
        scratch[j + j / 128U] = data[base + j];
      }
      __syncthreads();
    }
    for (unsigned j = tid; j - lane < count; j += blockDim.x) {
      unsigned const mask = __ballot_sync(0xffff'ffffU, j < count);
      if (j >= count) { break; }
      unsigned pos =
        j < full ? (lane % 2U) * (full / 2U) + (lane / 2U) * (full / 32U) + j / 32U : j;
      pos += pos / 128U;
      uint32_t word = (decode_mode && stride == 2U) ? scratch[pos] : data[base + j];
      if (!decode_mode) {
        uint32_t const prev = __shfl_up_sync(mask, word, stride);
        if (lane >= stride) { word = zigzag_delta(word, prev); }
      } else {
        if (lane >= stride) { word = (word >> 1U) ^ (0U - (word & 1U)); }
        for (unsigned step = stride; step < 32U; step *= 2U) {
          uint32_t const prev = __shfl_up_sync(mask, word, step);
          if (lane >= step) { word += prev; }
        }
      }
      if (!decode_mode && stride == 2U) {
        scratch[pos] = word;
      } else {
        data[base + j] = word;
      }
    }
    if (stride == 2U) {
      if (!decode_mode) {
        __syncthreads();
        for (unsigned j = tid; j < count; j += blockDim.x) {
          data[base + j] = scratch[j + j / 128U];
        }
      }
      __syncthreads();
    }
  }
}

}  // namespace

cudaError_t delta_words(uint32_t* const* blocks,
                        std::size_t const* sizes,
                        uint32_t* modes,
                        std::size_t count,
                        bool decode_mode,
                        bool byte_lz4,
                        cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  if (count == 0) { return cudaSuccess; }
  if (blocks == nullptr || sizes == nullptr || modes == nullptr ||
      count > static_cast<std::size_t>(INT_MAX)) {
    return cudaErrorInvalidValue;
  }
  delta_words_kernel<<<static_cast<unsigned>(count), 256, 0, stream.get()>>>(
    blocks, sizes, modes, decode_mode, byte_lz4);
  return cudaGetLastError();
}

cudaError_t decode(Layout layout,
                   uint8_t const* input,
                   uint8_t* output,
                   cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  if (input == nullptr || output == nullptr || layout.rows == 0 ||
      layout.rows >= static_cast<uint32_t>(INT_MAX) ||
      (layout.type != float32 && layout.type != float64 && layout.type != string_offsets)) {
    return cudaErrorInvalidValue;
  }
  uint8_t const* data = input + header;
  using Launcher      = decltype(&launch_decode<0>);
  static constexpr Launcher launches[]{launch_decode<0>,
                                       launch_decode<1>,
                                       launch_decode<2>,
                                       launch_decode<3>,
                                       launch_decode<4>,
                                       launch_decode<5>,
                                       launch_decode<6>,
                                       launch_decode<7>};
  if (layout.planes >= 8U) { return cudaErrorInvalidValue; }
  return launches[layout.planes](layout, data, output, stream.get());
}

}  // namespace cudf_spark::codec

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

#include <cudf_spark/ops/packed_pages.hpp>

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_uvector.hpp>

#include <cub/device/device_scan.cuh>
#include <cuda/atomic>
#include <cuda/std/array>
#include <cuda/std/bit>
#include <cuda/std/limits>
#include <cuda_runtime_api.h>
#include <nvcomp/snappy.h>

#include <dlfcn.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace cudf_spark {

namespace {

constexpr int32_t kPageTileRows = 63 * 8;

struct DevicePage {
  uint8_t const* src;
  uint8_t* dst;
  uint8_t const* dict;
  int32_t entries;
  int32_t width;
  int32_t rows;
  int32_t bytes;
  int32_t first_block;
};

__device__ inline uint32_t load_le32(uint8_t const* ptr)
{
  return static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8U) |
         (static_cast<uint32_t>(ptr[2]) << 16U) | (static_cast<uint32_t>(ptr[3]) << 24U);
}

__device__ inline int32_t decode_def_prefix(DevicePage const& p)
{
  if (p.bytes < 6) { return 0; }
  uint32_t const len = load_le32(p.src);
  if (len < 2U || len > 6U || static_cast<int32_t>(len + 4U) > p.bytes ||
      p.src[3 + len] != 1U) {
    return 0;
  }
  uint32_t run = static_cast<uint32_t>(p.rows) * 2U;
  for (uint32_t i = 0; i < len - 1U; ++i) {
    uint32_t const expected = (run & 127U) | (i + 2U < len ? 128U : 0U);
    if (p.src[4 + i] != expected) { return 0; }
    run >>= 7U;
  }
  return run == 0U ? static_cast<int32_t>(4U + len) : 0;
}

__global__ void validate_snappy_pages_kernel(std::size_t const* expected_lens,
                                             std::size_t const* actual_lens,
                                             nvcompStatus_t const* statuses,
                                             int32_t count,
                                             int32_t* bad_flag)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx < count && (statuses[idx] != nvcompSuccess || expected_lens[idx] != actual_lens[idx])) {
    cuda::atomic_ref<int32_t, cuda::thread_scope_device>{*bad_flag}.store(
      1, cuda::memory_order_relaxed);
  }
}

/**
 * @brief Lightweight per-page CUDA Snappy block decompressor for compact Parquet page batches
 * (`< 256 KiB` total uncompressed), avoiding temporary nvCOMP workspace setup while validating
 * stream bounds and exact uncompressed byte counts.
 */
__global__ void snappy_decompress_pages_kernel(void const* const* comp_ptrs,
                                               std::size_t const* comp_lens,
                                               std::size_t const* expected_uncomp_lens,
                                               void* const* uncomp_ptrs,
                                               std::size_t* actual_uncomp_lens,
                                               nvcompStatus_t* statuses,
                                               int32_t num_pages)
{
  int32_t const page_idx = static_cast<int32_t>(blockIdx.x);
  if (page_idx >= num_pages || threadIdx.x != 0) { return; }

  auto const* src            = static_cast<uint8_t const*>(comp_ptrs[page_idx]);
  std::size_t const src_size = comp_lens[page_idx];
  std::size_t const cap_size = expected_uncomp_lens[page_idx];
  auto* dst                  = static_cast<uint8_t*>(uncomp_ptrs[page_idx]);

  std::size_t sp      = 0ULL;
  uint64_t parsed_len = 0ULL;
  int32_t shift       = 0;
  bool got_len        = false;
  while (sp < src_size && shift < 35) {
    uint8_t const b = src[sp++];
    parsed_len |= static_cast<uint64_t>(b & 0x7FU) << shift;
    if ((b & 0x80U) == 0U) {
      got_len = true;
      break;
    }
    shift += 7;
  }
  if (!got_len || parsed_len != cap_size) {
    actual_uncomp_lens[page_idx] = 0ULL;
    statuses[page_idx]           = nvcompErrorCannotDecompress;
    return;
  }

  std::size_t dp = 0ULL;
  while (sp < src_size) {
    uint8_t const tag      = src[sp++];
    uint8_t const tag_type = tag & 0x03U;
    if (tag_type == 0U) {
      uint32_t const len_code = tag >> 2U;
      std::size_t lit_len     = 0ULL;
      if (len_code < 60U) {
        lit_len = static_cast<std::size_t>(len_code) + 1ULL;
      } else {
        std::size_t const extra = static_cast<std::size_t>(len_code - 59U);
        if (sp + extra > src_size) {
          actual_uncomp_lens[page_idx] = dp;
          statuses[page_idx]           = nvcompErrorCannotDecompress;
          return;
        }
        uint32_t raw_len = 0U;
        for (std::size_t b = 0ULL; b < extra; ++b) {
          raw_len |= static_cast<uint32_t>(src[sp++]) << (8U * b);
        }
        lit_len = static_cast<std::size_t>(raw_len) + 1ULL;
      }
      if (sp + lit_len > src_size || dp + lit_len > cap_size) {
        actual_uncomp_lens[page_idx] = dp;
        statuses[page_idx]           = nvcompErrorCannotDecompress;
        return;
      }
      for (std::size_t i = 0ULL; i < lit_len; ++i) {
        dst[dp + i] = src[sp + i];
      }
      sp += lit_len;
      dp += lit_len;
    } else {
      std::size_t copy_len = 0ULL;
      std::size_t copy_off = 0ULL;
      if (tag_type == 1U) {
        if (sp + 1ULL > src_size) {
          actual_uncomp_lens[page_idx] = dp;
          statuses[page_idx]           = nvcompErrorCannotDecompress;
          return;
        }
        copy_len = static_cast<std::size_t>((tag >> 2U) & 0x07U) + 4ULL;
        copy_off = (static_cast<std::size_t>(tag & 0xE0U) << 3U) | static_cast<std::size_t>(src[sp++]);
      } else if (tag_type == 2U) {
        if (sp + 2ULL > src_size) {
          actual_uncomp_lens[page_idx] = dp;
          statuses[page_idx]           = nvcompErrorCannotDecompress;
          return;
        }
        copy_len = static_cast<std::size_t>(tag >> 2U) + 1ULL;
        copy_off = static_cast<std::size_t>(src[sp]) | (static_cast<std::size_t>(src[sp + 1ULL]) << 8U);
        sp += 2ULL;
      } else {
        if (sp + 4ULL > src_size) {
          actual_uncomp_lens[page_idx] = dp;
          statuses[page_idx]           = nvcompErrorCannotDecompress;
          return;
        }
        copy_len = static_cast<std::size_t>(tag >> 2U) + 1ULL;
        copy_off = static_cast<std::size_t>(load_le32(src + sp));
        sp += 4ULL;
      }
      if (copy_off == 0ULL || copy_off > dp || dp + copy_len > cap_size) {
        actual_uncomp_lens[page_idx] = dp;
        statuses[page_idx]           = nvcompErrorCannotDecompress;
        return;
      }
      std::size_t const match_pos = dp - copy_off;
      for (std::size_t i = 0ULL; i < copy_len; ++i) {
        dst[dp + i] = dst[match_pos + i];
      }
      dp += copy_len;
    }
  }

  actual_uncomp_lens[page_idx] = dp;
  statuses[page_idx]           = (dp == cap_size) ? nvcompSuccess : nvcompErrorCannotDecompress;
}

__global__ void unpack_snappy_pages_kernel(DevicePage const* pages,
                                           int32_t page_count,
                                           int32_t* bad_flag)
{
  cuda::atomic_ref<int32_t, cuda::thread_scope_device> bad_ref{*bad_flag};
  int32_t lo = 0;
  int32_t hi = page_count;
  while (hi - lo > 1) {
    int32_t const mid = (hi + lo) / 2;
    if (pages[mid].first_block <= static_cast<int32_t>(blockIdx.x)) {
      lo = mid;
    } else {
      hi = mid;
    }
  }

  DevicePage const p  = pages[lo];
  int32_t const start = (static_cast<int32_t>(blockIdx.x) - p.first_block) * kPageTileRows;
  int32_t const n     = min(kPageTileRows, p.rows - start);
  int32_t off         = decode_def_prefix(p);
  if (off == 0 || off >= p.bytes) {
    if (threadIdx.x == 0) { bad_ref.store(1, cuda::memory_order_relaxed); }
    return;
  }

  int32_t bits = 0;
  if (p.dict != nullptr) {
    bits                 = p.src[off++];
    int32_t const groups = (n + 7) / 8;
    off += (start / kPageTileRows) * (1 + 63 * bits);
    int32_t const end = off + 1 + groups * bits;
    if (bits < 1 || bits > 24 || end > p.bytes || (start + n == p.rows && end != p.bytes) ||
        p.src[off++] != 2 * groups + 1) {
      if (threadIdx.x == 0) { bad_ref.store(1, cuda::memory_order_relaxed); }
      return;
    }
  } else if (static_cast<int64_t>(p.rows) * p.width != p.bytes - off) {
    if (threadIdx.x == 0) { bad_ref.store(1, cuda::memory_order_relaxed); }
    return;
  }

  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n;
       i += static_cast<int32_t>(blockDim.x)) {
    uint8_t const* src = p.src + off;
    if (p.dict != nullptr) {
      uint32_t const idx =
        (load_le32(src + (i * bits / 8)) >> (i * bits % 8)) & ((1U << bits) - 1U);
      if (idx >= static_cast<uint32_t>(p.entries)) {
        bad_ref.store(1, cuda::memory_order_relaxed);
        continue;
      }
      src = p.dict + static_cast<std::size_t>(idx) * static_cast<std::size_t>(p.width);
    } else {
      src += static_cast<std::size_t>(start + i) * static_cast<std::size_t>(p.width);
    }

    uint8_t* dst = p.dst + static_cast<std::size_t>(start + i) * static_cast<std::size_t>(p.width);
    if (p.width == 8 && (reinterpret_cast<std::uintptr_t>(src) & 7U) == 0U &&
        (reinterpret_cast<std::uintptr_t>(dst) & 7U) == 0U) {
      *reinterpret_cast<uint64_t*>(dst) = *reinterpret_cast<uint64_t const*>(src);
    } else if (p.width == 4 && (reinterpret_cast<std::uintptr_t>(src) & 3U) == 0U &&
               (reinterpret_cast<std::uintptr_t>(dst) & 3U) == 0U) {
      *reinterpret_cast<uint32_t*>(dst) = *reinterpret_cast<uint32_t const*>(src);
    } else {
      auto* words = reinterpret_cast<uint32_t*>(dst);
      words[0]    = load_le32(src);
      if (p.width == 8) { words[1] = load_le32(src + 4); }
    }
  }
}

struct ByteDictionary {
  uint8_t values[256];
};

__global__ void init_offsets_kernel(int32_t* offsets, int32_t rows)
{
  int32_t const tid  = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  int32_t const base = tid * 4;
  if (base + 4 <= rows && (reinterpret_cast<std::uintptr_t>(offsets) & 15U) == 0U) {
    *reinterpret_cast<int4*>(offsets + base) = make_int4(base, base + 1, base + 2, base + 3);
    if (base + 4 == rows) { offsets[rows] = rows; }
  } else {
    for (int32_t k = 0; k < 4; ++k) {
      int32_t const i = base + k;
      if (i <= rows) { offsets[i] = i; }
    }
  }
}

__global__ void unpack_bytes_kernel(uint8_t* chars,
                                    int32_t* offsets,
                                    int32_t rows,
                                    const __grid_constant__ ByteDictionary dict)
{
  int32_t const tid  = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  int32_t const base = tid * 4;
  if (base + 4 <= rows && (reinterpret_cast<std::uintptr_t>(chars) & 3U) == 0U &&
      (reinterpret_cast<std::uintptr_t>(offsets) & 15U) == 0U) {
    *reinterpret_cast<int4*>(offsets + base) = make_int4(base, base + 1, base + 2, base + 3);
    uint32_t const idx4                      = *reinterpret_cast<uint32_t const*>(chars + base);
    uint32_t const out4 =
      static_cast<uint32_t>(dict.values[idx4 & 0xFFU]) |
      (static_cast<uint32_t>(dict.values[(idx4 >> 8U) & 0xFFU]) << 8U) |
      (static_cast<uint32_t>(dict.values[(idx4 >> 16U) & 0xFFU]) << 16U) |
      (static_cast<uint32_t>(dict.values[(idx4 >> 24U) & 0xFFU]) << 24U);
    *reinterpret_cast<uint32_t*>(chars + base) = out4;
    if (base + 4 == rows) { offsets[rows] = rows; }
  } else {
    for (int32_t k = 0; k < 4; ++k) {
      int32_t const i = base + k;
      if (i <= rows) { offsets[i] = i; }
      if (i < rows) { chars[i] = dict.values[chars[i]]; }
    }
  }
}

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("bmi2"))) bool expand_ids_bmi2(uint8_t const* data,
                                                     int32_t size,
                                                     uint8_t* out,
                                                     int32_t n,
                                                     int32_t base,
                                                     int32_t entries) noexcept
{
  if (size < 7) { return false; }
  uint32_t const len = static_cast<uint32_t>(data[0]) | (static_cast<uint32_t>(data[1]) << 8U) |
                       (static_cast<uint32_t>(data[2]) << 16U) |
                       (static_cast<uint32_t>(data[3]) << 24U);
  if (len < 2U || len > 6U || static_cast<int32_t>(len + 5U) > size || data[len + 3U] != 1U) {
    return false;
  }
  uint32_t defs = static_cast<uint32_t>(n) * 2U;
  for (uint32_t i = 0; i < len - 1U; ++i) {
    if (data[4U + i] != ((defs & 127U) | (i + 2U < len ? 128U : 0U))) { return false; }
    defs >>= 7U;
  }
  int32_t pos       = static_cast<int32_t>(4U + len);
  int32_t const bits = data[pos++];
  if (defs != 0U || bits < 1 || bits > 8) { return false; }
  uint32_t const mask = (1U << bits) - 1U;
  while (pos < size && n > 0) {
    uint32_t header = 0U;
    int32_t shift   = 0;
    do {
      if (pos >= size || shift >= 28) { return false; }
      header |= static_cast<uint32_t>(data[pos] & 127U) << shift;
      shift += 7;
    } while ((data[pos++] & 128U) != 0U);
    int32_t const run = static_cast<int32_t>(header >> 1U);
    if (run == 0) { return false; }
    if ((header & 1U) != 0U) {
      if (run > (n + 7) / 8 || run * bits > size - pos) { return false; }
      int32_t const take = std::min(n, run * 8);
      int32_t i          = 0;
      if (bits <= 4 && entries <= 16) {
        constexpr uint64_t kOnes = 0x0101'0101'0101'0101ULL;
        for (; i + 8 <= take && pos + (i / 8) * bits + 4 <= size; i += 8) {
          uint32_t packed = 0U;
          std::memcpy(&packed, data + pos + (i / 8) * bits, 4);
          uint64_t ids = _pdep_u64(packed, kOnes * mask);
          if (((ids + kOnes * static_cast<uint64_t>(128 - entries)) & (kOnes * 128ULL)) != 0ULL) {
            return false;
          }
          ids += kOnes * static_cast<uint64_t>(base);
          std::memcpy(out, &ids, 8);
          out += 8;
        }
      }
      for (; i < take; ++i) {
        int32_t const off = i * bits;
        uint32_t id       = static_cast<uint32_t>(data[pos + off / 8]);
        if (off % 8 + bits > 8) { id |= static_cast<uint32_t>(data[pos + off / 8 + 1]) << 8U; }
        id = (id >> (off % 8)) & mask;
        if (id >= static_cast<uint32_t>(entries)) { return false; }
        *out++ = static_cast<uint8_t>(base + static_cast<int32_t>(id));
      }
      n -= take;
      pos += run * bits;
    } else {
      if (run > n || pos >= size || data[pos] >= entries || data[pos] > mask) { return false; }
      std::fill_n(out, run, static_cast<uint8_t>(base + data[pos++]));
      out += run;
      n -= run;
    }
  }
  return pos == size && n == 0;
}

__attribute__((target("ssse3,bmi2"))) bool expand_ids_remap_simd(uint8_t const* data,
                                                                 int32_t size,
                                                                 uint8_t* out,
                                                                 int32_t n,
                                                                 uint8_t const* remap,
                                                                 int32_t entries) noexcept
{
  if (size < 7) { return false; }
  uint32_t const len = static_cast<uint32_t>(data[0]) | (static_cast<uint32_t>(data[1]) << 8U) |
                       (static_cast<uint32_t>(data[2]) << 16U) |
                       (static_cast<uint32_t>(data[3]) << 24U);
  if (len < 2U || len > 6U || static_cast<int32_t>(len + 5U) > size || data[len + 3U] != 1U) {
    return false;
  }
  uint32_t defs = static_cast<uint32_t>(n) * 2U;
  for (uint32_t i = 0; i < len - 1U; ++i) {
    if (data[4U + i] != ((defs & 127U) | (i + 2U < len ? 128U : 0U))) { return false; }
    defs >>= 7U;
  }
  int32_t pos        = static_cast<int32_t>(4U + len);
  int32_t const bits = data[pos++];
  if (defs != 0U || bits < 1 || bits > 8) { return false; }
  uint32_t const mask      = (1U << bits) - 1U;
  __m128i const remap_vec  = _mm_loadu_si128(reinterpret_cast<__m128i const*>(remap));
  while (pos < size && n > 0) {
    uint32_t header = 0U;
    int32_t shift   = 0;
    do {
      if (pos >= size || shift >= 28) { return false; }
      header |= static_cast<uint32_t>(data[pos] & 127U) << shift;
      shift += 7;
    } while ((data[pos++] & 128U) != 0U);
    int32_t const run = static_cast<int32_t>(header >> 1U);
    if (run == 0) { return false; }
    if ((header & 1U) != 0U) {
      if (run > (n + 7) / 8 || run * bits > size - pos) { return false; }
      int32_t const take = std::min(n, run * 8);
      int32_t i          = 0;
      if (bits <= 4 && entries <= 16) {
        constexpr uint64_t kOnes = 0x0101'0101'0101'0101ULL;
        for (; i + 8 <= take && pos + (i / 8) * bits + 4 <= size; i += 8) {
          uint32_t packed = 0U;
          std::memcpy(&packed, data + pos + (i / 8) * bits, 4);
          uint64_t const ids = _pdep_u64(packed, kOnes * mask);
          if (((ids + kOnes * static_cast<uint64_t>(128 - entries)) & (kOnes * 128ULL)) != 0ULL) {
            return false;
          }
          auto const mapped = static_cast<uint64_t>(_mm_cvtsi128_si64(
            _mm_shuffle_epi8(remap_vec, _mm_cvtsi64_si128(static_cast<long long>(ids)))));
          std::memcpy(out, &mapped, 8);
          out += 8;
        }
      }
      for (; i < take; ++i) {
        int32_t const off = i * bits;
        uint32_t id       = static_cast<uint32_t>(data[pos + off / 8]);
        if (off % 8 + bits > 8) { id |= static_cast<uint32_t>(data[pos + off / 8 + 1]) << 8U; }
        id = (id >> (off % 8)) & mask;
        if (id >= static_cast<uint32_t>(entries)) { return false; }
        *out++ = remap[id];
      }
      n -= take;
      pos += run * bits;
    } else {
      if (run > n || pos >= size || data[pos] >= entries || data[pos] > mask) { return false; }
      std::fill_n(out, run, remap[data[pos++]]);
      out += run;
      n -= run;
    }
  }
  return pos == size && n == 0;
}
#endif

bool expand_ids_scalar(uint8_t const* data,
                       int32_t size,
                       uint8_t* out,
                       int32_t n,
                       uint8_t const* remap,
                       int32_t base,
                       int32_t entries) noexcept
{
  if (size < 7) { return false; }
  uint32_t const len = static_cast<uint32_t>(data[0]) | (static_cast<uint32_t>(data[1]) << 8U) |
                       (static_cast<uint32_t>(data[2]) << 16U) |
                       (static_cast<uint32_t>(data[3]) << 24U);
  if (len < 2U || len > 6U || static_cast<int32_t>(len + 5U) > size || data[len + 3U] != 1U) {
    return false;
  }
  uint32_t defs = static_cast<uint32_t>(n) * 2U;
  for (uint32_t i = 0; i < len - 1U; ++i) {
    if (data[4U + i] != ((defs & 127U) | (i + 2U < len ? 128U : 0U))) { return false; }
    defs >>= 7U;
  }
  int32_t pos        = static_cast<int32_t>(4U + len);
  int32_t const bits = data[pos++];
  if (defs != 0U || bits < 1 || bits > 8) { return false; }
  uint32_t const mask = (1U << bits) - 1U;
  while (pos < size && n > 0) {
    uint32_t header = 0U;
    int32_t shift   = 0;
    do {
      if (pos >= size || shift >= 28) { return false; }
      header |= static_cast<uint32_t>(data[pos] & 127U) << shift;
      shift += 7;
    } while ((data[pos++] & 128U) != 0U);
    int32_t const run = static_cast<int32_t>(header >> 1U);
    if (run == 0) { return false; }
    if ((header & 1U) != 0U) {
      if (run > (n + 7) / 8 || run * bits > size - pos) { return false; }
      int32_t const take = std::min(n, run * 8);
      for (int32_t i = 0; i < take; ++i) {
        int32_t const off = i * bits;
        uint32_t id       = static_cast<uint32_t>(data[pos + off / 8]);
        if (off % 8 + bits > 8) { id |= static_cast<uint32_t>(data[pos + off / 8 + 1]) << 8U; }
        id = (id >> (off % 8)) & mask;
        if (id >= static_cast<uint32_t>(entries)) { return false; }
        *out++ = remap != nullptr ? remap[id] : static_cast<uint8_t>(base + static_cast<int32_t>(id));
      }
      n -= take;
      pos += run * bits;
    } else {
      if (run > n || pos >= size || data[pos] >= entries || data[pos] > mask) { return false; }
      uint8_t const val = remap != nullptr ? remap[data[pos++]]
                                           : static_cast<uint8_t>(base + data[pos++]);
      std::fill_n(out, run, val);
      out += run;
      n -= run;
    }
  }
  return pos == size && n == 0;
}

// ============================================================================
// Spark-compatible XXHash64 + Murmur3_32 + V1/V2 Bloom Filter Kernels
// ============================================================================

constexpr int64_t kXxPrime1 = 0x9E37'79B1'85EB'CA87LL;
constexpr int64_t kXxPrime2 = -4'417'276'706'812'531'889LL;  // 0xC2B2AE3D27D4EB4F
constexpr int64_t kXxPrime3 = 0x1656'67B1'9E37'79F9LL;
constexpr int64_t kXxPrime4 = -8'796'714'831'421'723'037LL;  // 0x85EBCA77C2B2AE63
constexpr int64_t kXxPrime5 = 0x27D4'EB2F'1656'67C5LL;

__host__ __device__ constexpr int64_t rotl64_signed(int64_t val, int32_t shift) noexcept
{
  uint64_t const u = static_cast<uint64_t>(val);
  return static_cast<int64_t>((u << shift) | (u >> (64 - shift)));
}

__device__ inline uint32_t xx_load32(uint8_t const* ptr)
{
  return static_cast<uint32_t>(ptr[0]) | (static_cast<uint32_t>(ptr[1]) << 8U) |
         (static_cast<uint32_t>(ptr[2]) << 16U) | (static_cast<uint32_t>(ptr[3]) << 24U);
}

__device__ inline int64_t xx_load64(uint8_t const* ptr)
{
  uint64_t const lo = xx_load32(ptr);
  uint64_t const hi = xx_load32(ptr + 4);
  return static_cast<int64_t>(lo | (hi << 32U));
}

__device__ inline int64_t spark_xxhash64_bytes(uint8_t const* data,
                                               int64_t nbytes,
                                               int64_t seed)
{
  int64_t offset = 0;
  int64_t h64    = 0;
  if (nbytes >= 32) {
    int64_t const limit = nbytes - 32;
    int64_t v1          = seed + kXxPrime1 + kXxPrime2;
    int64_t v2          = seed + kXxPrime2;
    int64_t v3          = seed;
    int64_t v4          = seed - kXxPrime1;
    do {
      v1 = rotl64_signed(v1 + xx_load64(data + offset) * kXxPrime2, 31) * kXxPrime1;
      offset += 8;
      v2 = rotl64_signed(v2 + xx_load64(data + offset) * kXxPrime2, 31) * kXxPrime1;
      offset += 8;
      v3 = rotl64_signed(v3 + xx_load64(data + offset) * kXxPrime2, 31) * kXxPrime1;
      offset += 8;
      v4 = rotl64_signed(v4 + xx_load64(data + offset) * kXxPrime2, 31) * kXxPrime1;
      offset += 8;
    } while (offset <= limit);

    h64 = rotl64_signed(v1, 1) + rotl64_signed(v2, 7) + rotl64_signed(v3, 12) +
          rotl64_signed(v4, 18);
    v1  = rotl64_signed(v1 * kXxPrime2, 31) * kXxPrime1;
    h64 = (h64 ^ v1) * kXxPrime1 + kXxPrime4;
    v2  = rotl64_signed(v2 * kXxPrime2, 31) * kXxPrime1;
    h64 = (h64 ^ v2) * kXxPrime1 + kXxPrime4;
    v3  = rotl64_signed(v3 * kXxPrime2, 31) * kXxPrime1;
    h64 = (h64 ^ v3) * kXxPrime1 + kXxPrime4;
    v4  = rotl64_signed(v4 * kXxPrime2, 31) * kXxPrime1;
    h64 = (h64 ^ v4) * kXxPrime1 + kXxPrime4;
  } else {
    h64 = seed + kXxPrime5;
  }

  h64 += nbytes;
  while (offset <= nbytes - 8) {
    int64_t k1 = xx_load64(data + offset) * kXxPrime2;
    k1         = rotl64_signed(k1, 31) * kXxPrime1;
    h64 ^= k1;
    h64 = rotl64_signed(h64, 27) * kXxPrime1 + kXxPrime4;
    offset += 8;
  }
  while (offset <= nbytes - 4) {
    h64 ^= static_cast<int64_t>(static_cast<uint64_t>(xx_load32(data + offset))) * kXxPrime1;
    h64 = rotl64_signed(h64, 23) * kXxPrime2 + kXxPrime3;
    offset += 4;
  }
  while (offset < nbytes) {
    h64 ^= static_cast<int64_t>(data[offset]) * kXxPrime5;
    h64 = rotl64_signed(h64, 11) * kXxPrime1;
    ++offset;
  }

  h64 ^= static_cast<int64_t>(static_cast<uint64_t>(h64) >> 33U);
  h64 *= kXxPrime2;
  h64 ^= static_cast<int64_t>(static_cast<uint64_t>(h64) >> 29U);
  h64 *= kXxPrime3;
  h64 ^= static_cast<int64_t>(static_cast<uint64_t>(h64) >> 32U);
  return h64;
}

__device__ inline int64_t spark_xxhash64_u32(uint32_t word, int64_t seed)
{
  auto const bytes = cuda::std::bit_cast<cuda::std::array<uint8_t, 4>>(word);
  return spark_xxhash64_bytes(bytes.data(), 4, seed);
}

__device__ inline int64_t spark_xxhash64_u64(uint64_t word, int64_t seed)
{
  auto const bytes = cuda::std::bit_cast<cuda::std::array<uint8_t, 8>>(word);
  return spark_xxhash64_bytes(bytes.data(), 8, seed);
}

__device__ inline int32_t murmur3_32_int64(int64_t val, int32_t seed)
{
  constexpr uint32_t c1 = 0xCC9E'2D51U;
  constexpr uint32_t c2 = 0x1B87'3593U;
  constexpr uint32_t c3 = 0xE654'6B64U;

  uint64_t const u  = static_cast<uint64_t>(val);
  uint32_t words[2] = {static_cast<uint32_t>(u & 0xFFFF'FFFFULL),
                       static_cast<uint32_t>(u >> 32U)};
  uint32_t h        = static_cast<uint32_t>(seed);
#pragma unroll
  for (int32_t i = 0; i < 2; ++i) {
    uint32_t k1 = words[i];
    k1 *= c1;
    k1 = __funnelshift_l(k1, k1, 15U);
    k1 *= c2;
    h ^= k1;
    h = __funnelshift_l(h, h, 13U);
    h = h * 5U + c3;
  }
  h ^= 8U;
  h ^= h >> 16U;
  h *= 0x85EB'CA6BU;
  h ^= h >> 13U;
  h *= 0xC2B2'AE35U;
  h ^= h >> 16U;
  return static_cast<int32_t>(h);
}

__device__ inline cuda::std::pair<int64_t, uint32_t> bloom_bit_word_mask(int64_t bit_pos)
{
  int64_t const word_idx = (bit_pos / 32) ^ 0x1LL;
  int32_t const bit_idx  = static_cast<int32_t>(bit_pos % 32) ^ 0x18;
  return {word_idx, 1U << bit_idx};
}

struct BloomKeyColumnDesc {
  void const* data{nullptr};
  void const* offsets{nullptr};
  cudf::bitmask_type const* null_mask{nullptr};
  cudf::size_type col_offset{0};
  cudf::type_id type{cudf::type_id::INT64};
  bool offsets_int64{false};
  bool prehashed{false};

  __device__ bool is_valid(cudf::size_type row) const
  {
    return null_mask == nullptr || cudf::bit_is_set(null_mask, col_offset + row);
  }

  __device__ int64_t hash_row(cudf::size_type row, int64_t seed) const
  {
    cudf::size_type const phys = col_offset + row;
    if (prehashed) { return static_cast<int64_t const*>(data)[phys]; }
    switch (type) {
      case cudf::type_id::BOOL8: {
        uint8_t const b = static_cast<uint8_t const*>(data)[phys];
        return spark_xxhash64_u32(b != 0 ? 1U : 0U, seed);
      }
      case cudf::type_id::INT8: {
        int32_t const v = static_cast<int8_t const*>(data)[phys];
        return spark_xxhash64_u32(static_cast<uint32_t>(v), seed);
      }
      case cudf::type_id::UINT8: {
        uint32_t const v = static_cast<uint8_t const*>(data)[phys];
        return spark_xxhash64_u32(v, seed);
      }
      case cudf::type_id::INT16: {
        int32_t const v = static_cast<int16_t const*>(data)[phys];
        return spark_xxhash64_u32(static_cast<uint32_t>(v), seed);
      }
      case cudf::type_id::UINT16: {
        uint32_t const v = static_cast<uint16_t const*>(data)[phys];
        return spark_xxhash64_u32(v, seed);
      }
      case cudf::type_id::INT32:
      case cudf::type_id::UINT32:
      case cudf::type_id::TIMESTAMP_DAYS: {
        uint32_t const v = static_cast<uint32_t const*>(data)[phys];
        return spark_xxhash64_u32(v, seed);
      }
      case cudf::type_id::DECIMAL32: {
        int64_t const v = static_cast<int32_t const*>(data)[phys];
        return spark_xxhash64_u64(static_cast<uint64_t>(v), seed);
      }
      case cudf::type_id::FLOAT32: {
        float const fv  = static_cast<float const*>(data)[phys];
        uint32_t const u = isnan(fv) ? 0x7FC0'0000U : __float_as_uint(fv == 0.0F ? 0.0F : fv);
        return spark_xxhash64_u32(u, seed);
      }
      case cudf::type_id::FLOAT64: {
        double const dv  = static_cast<double const*>(data)[phys];
        uint64_t const u = isnan(dv) ? 0x7FF8'0000'0000'0000ULL
                                     : static_cast<uint64_t>(__double_as_longlong(dv == 0.0 ? 0.0 : dv));
        return spark_xxhash64_u64(u, seed);
      }
      case cudf::type_id::STRING: {
        int64_t const beg = offsets_int64 ? static_cast<int64_t const*>(offsets)[phys]
                                          : static_cast<int64_t>(static_cast<int32_t const*>(offsets)[phys]);
        int64_t const end = offsets_int64
                              ? static_cast<int64_t const*>(offsets)[phys + 1]
                              : static_cast<int64_t>(static_cast<int32_t const*>(offsets)[phys + 1]);
        auto const* ptr = static_cast<uint8_t const*>(data);
        return spark_xxhash64_bytes(ptr != nullptr ? (ptr + beg) : nullptr, end - beg, seed);
      }
      default: {
        uint64_t const v = static_cast<uint64_t const*>(data)[phys];
        return spark_xxhash64_u64(v, seed);
      }
    }
  }
};

BloomKeyColumnDesc make_bloom_key_desc(cudf::column_view const& col,
                                       bool prehashed,
                                       cuda::stream_ref stream)
{
  BloomKeyColumnDesc desc{};
  desc.null_mask  = col.null_mask();
  desc.col_offset = col.offset();
  desc.type       = col.type().id();
  desc.prehashed  = prehashed;

  if (prehashed) {
    JNI_EXPECTS(col.type().id() == cudf::type_id::INT64,
                "Prehashed Bloom keys must have type INT64",
                std::invalid_argument);
    desc.data = col.head();
    return desc;
  }

  switch (col.type().id()) {
    case cudf::type_id::BOOL8:
    case cudf::type_id::INT8:
    case cudf::type_id::UINT8:
    case cudf::type_id::INT16:
    case cudf::type_id::UINT16:
    case cudf::type_id::INT32:
    case cudf::type_id::UINT32:
    case cudf::type_id::INT64:
    case cudf::type_id::UINT64:
    case cudf::type_id::FLOAT32:
    case cudf::type_id::FLOAT64:
    case cudf::type_id::DECIMAL32:
    case cudf::type_id::DECIMAL64:
    case cudf::type_id::TIMESTAMP_DAYS:
    case cudf::type_id::TIMESTAMP_SECONDS:
    case cudf::type_id::TIMESTAMP_MILLISECONDS:
    case cudf::type_id::TIMESTAMP_MICROSECONDS:
    case cudf::type_id::TIMESTAMP_NANOSECONDS:
      desc.data = col.head();
      break;
    case cudf::type_id::STRING: {
      if (col.size() > 0) {
        cudf::strings_column_view scv{col};
        desc.data          = scv.chars_begin(stream);
        desc.offsets       = scv.offsets().head();
        desc.offsets_int64 = (scv.offsets().type().id() == cudf::type_id::INT64);
      }
      break;
    }
    default:
      JNI_FAIL("Unsupported column type for HybridBloom", std::invalid_argument);
  }
  return desc;
}

__global__ void compute_xxhash64_kernel(const __grid_constant__ BloomKeyColumnDesc key_desc,
                                        cudf::size_type num_rows,
                                        int64_t seed,
                                        int64_t* out_hashes)
{
  cudf::size_type const row =
    static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_rows) { return; }
  out_hashes[row] = key_desc.is_valid(row) ? key_desc.hash_row(row, seed) : seed;
}

template <int32_t Version>
__global__ void hybrid_bloom_put_kernel(const __grid_constant__ BloomKeyColumnDesc key_desc,
                                        cudf::size_type num_rows,
                                        int64_t xxhash_seed,
                                        uint32_t* bloom_words,
                                        int64_t bloom_bits,
                                        int32_t num_hashes,
                                        int32_t murmur_seed)
{
  cudf::size_type const row =
    static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_rows || !key_desc.is_valid(row)) { return; }

  int64_t const hv        = key_desc.hash_row(row, xxhash_seed);
  int32_t const seed0     = (Version == 1) ? 0 : murmur_seed;
  int32_t const h1        = murmur3_32_int64(hv, seed0);
  int32_t const h2        = murmur3_32_int64(hv, h1);

  if constexpr (Version == 1) {
    for (int32_t idx = 1; idx <= num_hashes; ++idx) {
      int32_t const combined = static_cast<int32_t>(
        static_cast<uint32_t>(h1) + static_cast<uint32_t>(idx) * static_cast<uint32_t>(h2));
      int64_t const bit_pos =
        static_cast<int64_t>(combined < 0 ? ~combined : combined) % bloom_bits;
      auto const [word_idx, mask] = bloom_bit_word_mask(bit_pos);
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device>{bloom_words[word_idx]}.fetch_or(
        mask, cuda::memory_order_relaxed);
    }
  } else {
    int64_t combined =
      static_cast<int64_t>(h1) * static_cast<int64_t>(cuda::std::numeric_limits<int32_t>::max());
    for (int32_t idx = 0; idx < num_hashes; ++idx) {
      combined += h2;
      int64_t const non_neg       = combined < 0 ? ~combined : combined;
      int64_t const bit_pos       = non_neg % bloom_bits;
      auto const [word_idx, mask] = bloom_bit_word_mask(bit_pos);
      cuda::atomic_ref<uint32_t, cuda::thread_scope_device>{bloom_words[word_idx]}.fetch_or(
        mask, cuda::memory_order_relaxed);
    }
  }
}

template <int32_t Version>
__global__ void hybrid_bloom_probe_kernel(const __grid_constant__ BloomKeyColumnDesc key_desc,
                                          cudf::size_type num_rows,
                                          int64_t xxhash_seed,
                                          uint32_t const* bloom_words,
                                          int64_t bloom_bits,
                                          int32_t num_hashes,
                                          int32_t murmur_seed,
                                          uint8_t* out_hits)
{
  cudf::size_type const row =
    static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= num_rows) { return; }
  if (!key_desc.is_valid(row)) {
    out_hits[row] = 0U;
    return;
  }

  int64_t const hv    = key_desc.hash_row(row, xxhash_seed);
  int32_t const seed0 = (Version == 1) ? 0 : murmur_seed;
  int32_t const h1    = murmur3_32_int64(hv, seed0);
  int32_t const h2    = murmur3_32_int64(hv, h1);

  bool hit = true;
  if constexpr (Version == 1) {
    for (int32_t idx = 1; idx <= num_hashes; ++idx) {
      int32_t const combined = static_cast<int32_t>(
        static_cast<uint32_t>(h1) + static_cast<uint32_t>(idx) * static_cast<uint32_t>(h2));
      int64_t const bit_pos       = static_cast<int64_t>(combined < 0 ? ~combined : combined) % bloom_bits;
      auto const [word_idx, mask] = bloom_bit_word_mask(bit_pos);
      if ((bloom_words[word_idx] & mask) == 0U) {
        hit = false;
        break;
      }
    }
  } else {
    int64_t combined =
      static_cast<int64_t>(h1) * static_cast<int64_t>(cuda::std::numeric_limits<int32_t>::max());
    for (int32_t idx = 0; idx < num_hashes; ++idx) {
      combined += h2;
      int64_t const non_neg       = combined < 0 ? ~combined : combined;
      int64_t const bit_pos       = non_neg % bloom_bits;
      auto const [word_idx, mask] = bloom_bit_word_mask(bit_pos);
      if ((bloom_words[word_idx] & mask) == 0U) {
        hit = false;
        break;
      }
    }
  }
  out_hits[row] = hit ? 1U : 0U;
}

struct UnpackedBloomHeader {
  int32_t version{2};
  int32_t num_hashes{0};
  int32_t num_longs{0};
  int32_t seed{0};
  std::size_t header_bytes{16};
};

int32_t bswap_i32(int32_t val) noexcept
{
  return static_cast<int32_t>(__builtin_bswap32(static_cast<uint32_t>(val)));
}

UnpackedBloomHeader read_bloom_header(cudf::device_span<uint8_t const> bloom_buffer,
                                      cuda::stream_ref stream)
{
  JNI_EXPECTS(bloom_buffer.size() >= 12ULL,
              "Truncated Spark Bloom filter buffer",
              std::invalid_argument);
  int32_t raw[4]{};
  std::size_t const copy_len = std::min<std::size_t>(bloom_buffer.size(), 16ULL);
  JNI_CUDA_TRY(
    cudaMemcpyAsync(raw, bloom_buffer.data(), copy_len, cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();

  UnpackedBloomHeader hdr{};
  hdr.version = bswap_i32(raw[0]);
  JNI_EXPECTS(hdr.version == 1 || hdr.version == 2,
              "Unsupported Spark Bloom filter version",
              std::invalid_argument);
  hdr.header_bytes = hdr.version == 1 ? 12ULL : 16ULL;
  JNI_EXPECTS(bloom_buffer.size() >= hdr.header_bytes,
              "Truncated Spark Bloom filter header",
              std::invalid_argument);
  hdr.num_hashes = bswap_i32(raw[1]);
  hdr.seed       = hdr.version == 2 ? bswap_i32(raw[2]) : 0;
  hdr.num_longs  = hdr.version == 1 ? bswap_i32(raw[2]) : bswap_i32(raw[3]);
  JNI_EXPECTS(hdr.num_hashes > 0 && hdr.num_longs > 0,
              "Invalid Spark Bloom filter header parameters",
              std::invalid_argument);
  std::size_t const expected_bytes =
    hdr.header_bytes + static_cast<std::size_t>(hdr.num_longs) * sizeof(int64_t);
  JNI_EXPECTS(bloom_buffer.size() == expected_bytes,
              "Spark Bloom filter byte size does not match header num_longs",
              std::invalid_argument);
  return hdr;
}

__global__ void mask_to_flags_kernel(uint8_t const* mask_data,
                                     cudf::bitmask_type const* mask_nulls,
                                     cudf::size_type mask_offset,
                                     cudf::size_type n,
                                     int32_t* flags)
{
  cudf::size_type const idx =
    static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx > n) { return; }
  if (idx == n) {
    flags[n] = 0;
    return;
  }
  cudf::size_type const phys = mask_offset + idx;
  bool const valid = mask_nulls == nullptr || cudf::bit_is_set(mask_nulls, phys);
  flags[idx]       = (valid && mask_data[phys] != 0U) ? 1 : 0;
}

__global__ void scatter_compacted_hits_kernel(uint8_t const* mask_data,
                                              cudf::bitmask_type const* mask_nulls,
                                              cudf::size_type mask_offset,
                                              int32_t const* prefix_positions,
                                              uint8_t const* hits_data,
                                              cudf::bitmask_type const* hits_nulls,
                                              cudf::size_type hits_offset,
                                              cudf::size_type n,
                                              uint8_t* out_mask)
{
  cudf::size_type const idx =
    static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= n) { return; }
  cudf::size_type const mphys = mask_offset + idx;
  bool const active =
    (mask_nulls == nullptr || cudf::bit_is_set(mask_nulls, mphys)) && (mask_data[mphys] != 0U);
  if (!active) {
    out_mask[idx] = 0U;
    return;
  }
  cudf::size_type const hphys = hits_offset + prefix_positions[idx];
  bool const hvalid = hits_nulls == nullptr || cudf::bit_is_set(hits_nulls, hphys);
  out_mask[idx]     = (hvalid && hits_data[hphys] != 0U) ? 1U : 0U;
}

}  // namespace

bool init_packed_pages_nvcomp(char const* optional_library_path) noexcept
{
  if (optional_library_path != nullptr && optional_library_path[0] != '\0') {
    (void)::dlopen(optional_library_path, RTLD_LAZY | RTLD_LOCAL);
  }
  return true;
}

std::size_t packed_pages_required_scratch_bytes(
  std::span<PackedPageDescriptor const> pages, cuda::stream_ref stream) noexcept
{
  if (pages.empty() || pages.size() > 8'192ULL) { return 0ULL; }
  auto align256 = [](std::size_t sz) noexcept { return (sz + 255ULL) & ~std::size_t{255}; };

  std::size_t const n   = pages.size();
  std::size_t offset    = 0ULL;
  offset += align256(n * 4ULL * sizeof(std::size_t));
  offset += align256(n * sizeof(DevicePage));
  offset += align256(sizeof(int32_t));
  offset += align256(n * sizeof(std::size_t));
  offset += align256(n * sizeof(nvcompStatus_t));

  std::size_t largest = 0ULL;
  std::size_t total   = 0ULL;
  int32_t blocks      = 0;
  for (std::size_t i = 0; i < n; ++i) {
    auto const& desc = pages[i];
    if (desc.compressed_ptr == nullptr || desc.compressed_bytes == 0 ||
        desc.uncompressed_bytes == 0 || desc.uncompressed_bytes > (1ULL << 24) ||
        desc.num_values <= 0 || desc.num_values > (1 << 24) ||
        (desc.element_width != 4 && desc.element_width != 8) ||
        desc.dict_page_index >= static_cast<int32_t>(i) || desc.dict_page_index < -1) {
      return 0ULL;
    }
    offset += align256(desc.uncompressed_bytes + 4ULL);
    total += desc.uncompressed_bytes;
    largest = std::max(largest, desc.uncompressed_bytes);
    if (desc.dst_ptr == nullptr) {
      if (desc.uncompressed_bytes !=
          static_cast<std::size_t>(desc.element_width) * static_cast<std::size_t>(desc.num_values)) {
        return 0ULL;
      }
      continue;
    }
    if (desc.dict_page_index >= 0) {
      auto const& dict_desc = pages[static_cast<std::size_t>(desc.dict_page_index)];
      if (dict_desc.dst_ptr != nullptr || dict_desc.element_width != desc.element_width) {
        return 0ULL;
      }
    }
    blocks += (desc.num_values + kPageTileRows - 1) / kPageTileRows;
  }
  if (blocks <= 0) { return 0ULL; }

  auto opts    = nvcompBatchedSnappyDecompressDefaultOpts;
  opts.backend = NVCOMP_DECOMPRESS_BACKEND_CUDA;
  std::size_t temp_bytes = 0ULL;
  if (nvcompBatchedSnappyDecompressGetTempSize(
        n, largest, opts, &temp_bytes, total, stream.get()) != nvcompSuccess) {
    return 0ULL;
  }
  return offset + align256(temp_bytes);
}

bool decode_packed_pages_with_scratch(std::span<PackedPageDescriptor const> pages,
                                      void* d_scratch,
                                      std::size_t scratch_capacity,
                                      cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  if (d_scratch == nullptr || pages.empty() || pages.size() > 8'192ULL) { return false; }

  std::size_t const n = pages.size();
  auto* base          = static_cast<uint8_t*>(d_scratch);
  std::size_t offset  = 0ULL;
  auto reserve        = [&](std::size_t sz) noexcept {
    std::size_t const old = offset;
    offset += (sz + 255ULL) & ~std::size_t{255};
    return base + old;
  };

  auto* arrays         = reinterpret_cast<std::size_t*>(reserve(n * 4ULL * sizeof(std::size_t)));
  auto* device_pages   = reinterpret_cast<DevicePage*>(reserve(n * sizeof(DevicePage)));
  auto* bad_ptr        = reinterpret_cast<int32_t*>(reserve(sizeof(int32_t)));
  std::size_t const h2d_bytes = offset;
  auto* actual_lens    = reinterpret_cast<std::size_t*>(reserve(n * sizeof(std::size_t)));
  auto* statuses       = reinterpret_cast<nvcompStatus_t*>(reserve(n * sizeof(nvcompStatus_t)));
  std::size_t const uncomp_region_start = offset;

  std::vector<uint8_t> h2d_stage(h2d_bytes, 0U);
  auto* host_buffers = reinterpret_cast<std::size_t*>(h2d_stage.data());
  auto* host_pages   = reinterpret_cast<DevicePage*>(
    h2d_stage.data() + (reinterpret_cast<uint8_t*>(device_pages) - base));

  int32_t page_count  = 0;
  std::size_t largest = 0ULL;
  std::size_t total   = 0ULL;
  int32_t blocks      = 0;

  for (std::size_t i = 0; i < n; ++i) {
    auto const& desc = pages[i];
    if (desc.compressed_ptr == nullptr || desc.compressed_bytes == 0 ||
        desc.uncompressed_bytes == 0 || desc.uncompressed_bytes > (1ULL << 24) ||
        desc.num_values <= 0 || desc.num_values > (1 << 24) ||
        (desc.element_width != 4 && desc.element_width != 8) ||
        desc.dict_page_index >= static_cast<int32_t>(i) || desc.dict_page_index < -1) {
      return false;
    }

    uint8_t* raw_page_ptr = reserve(desc.uncompressed_bytes + 4ULL);
    if (offset > scratch_capacity) { return false; }

    host_buffers[i]          = reinterpret_cast<std::size_t>(desc.compressed_ptr);
    host_buffers[n + i]      = desc.compressed_bytes;
    host_buffers[2ULL * n + i] = desc.uncompressed_bytes;
    host_buffers[3ULL * n + i] = reinterpret_cast<std::size_t>(raw_page_ptr);

    total += desc.uncompressed_bytes;
    largest = std::max(largest, desc.uncompressed_bytes);

    if (desc.dst_ptr == nullptr) {
      if (desc.uncompressed_bytes !=
          static_cast<std::size_t>(desc.element_width) * static_cast<std::size_t>(desc.num_values)) {
        return false;
      }
      continue;
    }

    PackedPageDescriptor const* dict_desc =
      desc.dict_page_index < 0 ? nullptr : &pages[static_cast<std::size_t>(desc.dict_page_index)];
    if (dict_desc != nullptr &&
        (dict_desc->dst_ptr != nullptr || dict_desc->element_width != desc.element_width)) {
      return false;
    }

    host_pages[page_count++] = DevicePage{
      .src         = raw_page_ptr,
      .dst         = static_cast<uint8_t*>(desc.dst_ptr),
      .dict        = dict_desc != nullptr
                       ? reinterpret_cast<uint8_t const*>(
                           host_buffers[3ULL * n + static_cast<std::size_t>(desc.dict_page_index)])
                       : nullptr,
      .entries     = dict_desc != nullptr ? dict_desc->num_values : 0,
      .width       = desc.element_width,
      .rows        = desc.num_values,
      .bytes       = static_cast<int32_t>(desc.uncompressed_bytes),
      .first_block = blocks,
    };
    blocks += (desc.num_values + kPageTileRows - 1) / kPageTileRows;
  }

  std::size_t const uncomp_region_bytes = offset - uncomp_region_start;
  constexpr std::size_t kCompactSnappyMaxBytes = 256ULL * 1'024ULL;
  bool const use_compact_kernel                = (total <= kCompactSnappyMaxBytes);

  auto opts              = nvcompBatchedSnappyDecompressDefaultOpts;
  opts.backend           = NVCOMP_DECOMPRESS_BACKEND_DEFAULT;
  std::size_t temp_bytes = 0ULL;
  if (blocks <= 0) { return false; }
  if (!use_compact_kernel) {
    if (nvcompBatchedSnappyDecompressGetTempSize(
          n, largest, opts, &temp_bytes, total, stream.get()) != nvcompSuccess ||
        temp_bytes > scratch_capacity - offset) {
      return false;
    }
  }

  // Zero uncompressed scratch region (including the 4-byte tail padding per page) so unaligned
  // 32-bit bit-unpack loads never touch uninitialized memory under compute-sanitizer initcheck.
  JNI_CUDA_TRY(
    cudaMemsetAsync(base + uncomp_region_start, 0, uncomp_region_bytes, stream.get()));
  JNI_CUDA_TRY(
    cudaMemcpyAsync(base, h2d_stage.data(), h2d_bytes, cudaMemcpyHostToDevice, stream.get()));

  if (use_compact_kernel) {
    snappy_decompress_pages_kernel<<<static_cast<uint32_t>(n), 32, 0, stream.get()>>>(
      reinterpret_cast<void const* const*>(arrays),
      arrays + n,
      arrays + 2ULL * n,
      reinterpret_cast<void* const*>(arrays + 3ULL * n),
      actual_lens,
      statuses,
      static_cast<int32_t>(n));
    JNI_CHECK_CUDA(stream.get());
  } else if (nvcompBatchedSnappyDecompressAsync(reinterpret_cast<void const* const*>(arrays),
                                                arrays + n,
                                                arrays + 2ULL * n,
                                                actual_lens,
                                                n,
                                                base + offset,
                                                temp_bytes,
                                                reinterpret_cast<void* const*>(arrays + 3ULL * n),
                                                opts,
                                                statuses,
                                                stream.get()) != nvcompSuccess) {
    stream.sync();
    return false;
  }

  validate_snappy_pages_kernel<<<static_cast<uint32_t>((n + 127ULL) / 128ULL),
                                 128,
                                 0,
                                 stream.get()>>>(
    arrays + 2ULL * n, actual_lens, statuses, static_cast<int32_t>(n), bad_ptr);
  unpack_snappy_pages_kernel<<<blocks, 256, 0, stream.get()>>>(
    device_pages, page_count, bad_ptr);
  JNI_CHECK_CUDA(stream.get());

  int32_t failed = 1;
  JNI_CUDA_TRY(
    cudaMemcpyAsync(&failed, bad_ptr, sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return failed == 0;
}

bool decode_packed_pages(std::span<PackedPageDescriptor const> pages, cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  std::size_t const req = packed_pages_required_scratch_bytes(pages, stream);
  if (req == 0ULL) { return false; }
  rmm::device_buffer scratch(req, stream, cudf::get_current_device_resource_ref());
  return decode_packed_pages_with_scratch(pages, scratch.data(), scratch.size(), stream);
}

std::vector<rmm::device_buffer> compress_snappy_host_chunks(
  std::span<std::span<uint8_t const> const> raw_chunks,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  std::vector<rmm::device_buffer> out;
  if (raw_chunks.empty()) { return out; }

  std::size_t const n = raw_chunks.size();
  std::size_t max_in  = 0ULL;
  std::size_t tot_in  = 0ULL;
  for (auto const& c : raw_chunks) {
    JNI_EXPECTS(!c.empty(), "Empty chunk passed to compress_snappy_host_chunks", std::invalid_argument);
    max_in = std::max(max_in, c.size());
    tot_in += c.size();
  }

  auto const comp_opts = nvcompBatchedSnappyCompressDefaultOpts;
  std::size_t max_out  = 0ULL;
  JNI_EXPECTS(
    nvcompBatchedSnappyCompressGetMaxOutputChunkSize(max_in, comp_opts, &max_out) == nvcompSuccess,
    "nvcompBatchedSnappyCompressGetMaxOutputChunkSize failed");
  max_out = (max_out + 255ULL) & ~std::size_t{255};

  std::size_t temp_bytes = 0ULL;
  JNI_EXPECTS(nvcompBatchedSnappyCompressGetTempSize(
                n, max_in, comp_opts, &temp_bytes, tot_in, stream.get()) == nvcompSuccess,
              "nvcompBatchedSnappyCompressGetTempSize failed");

  auto temp_mr = cudf::get_current_device_resource_ref();
  rmm::device_buffer d_raw(tot_in, stream, temp_mr);
  rmm::device_buffer d_comp(n * max_out, stream, temp_mr);
  rmm::device_buffer d_temp(temp_bytes, stream, temp_mr);

  std::vector<uint8_t> h_raw(tot_in);
  std::vector<void const*> src_ptrs(n);
  std::vector<void*> dst_ptrs(n);
  std::vector<std::size_t> raw_lens(n);

  std::size_t off = 0ULL;
  for (std::size_t i = 0; i < n; ++i) {
    std::memcpy(h_raw.data() + off, raw_chunks[i].data(), raw_chunks[i].size());
    src_ptrs[i] = static_cast<uint8_t const*>(d_raw.data()) + off;
    dst_ptrs[i] = static_cast<uint8_t*>(d_comp.data()) + i * max_out;
    raw_lens[i] = raw_chunks[i].size();
    off += raw_chunks[i].size();
  }
  JNI_CUDA_TRY(
    cudaMemcpyAsync(d_raw.data(), h_raw.data(), tot_in, cudaMemcpyHostToDevice, stream.get()));

  std::vector<std::size_t> params(3ULL * n);
  std::memcpy(params.data(), src_ptrs.data(), n * sizeof(void*));
  std::memcpy(params.data() + n, dst_ptrs.data(), n * sizeof(void*));
  std::memcpy(params.data() + 2ULL * n, raw_lens.data(), n * sizeof(std::size_t));
  rmm::device_buffer d_params(params.size() * sizeof(std::size_t), stream, temp_mr);
  JNI_CUDA_TRY(cudaMemcpyAsync(d_params.data(),
                               params.data(),
                               params.size() * sizeof(std::size_t),
                               cudaMemcpyHostToDevice,
                               stream.get()));

  auto* d_base     = static_cast<std::size_t*>(d_params.data());
  auto* d_src_ptrs = reinterpret_cast<void const* const*>(d_base);
  auto* d_dst_ptrs = reinterpret_cast<void* const*>(d_base + n);
  auto* d_raw_lens = d_base + 2ULL * n;

  rmm::device_uvector<std::size_t> d_comp_lens(n, stream, temp_mr);
  rmm::device_uvector<nvcompStatus_t> d_sts(n, stream, temp_mr);

  JNI_EXPECTS(nvcompBatchedSnappyCompressAsync(d_src_ptrs,
                                               d_raw_lens,
                                               max_in,
                                               n,
                                               d_temp.data(),
                                               temp_bytes,
                                               d_dst_ptrs,
                                               d_comp_lens.data(),
                                               comp_opts,
                                               d_sts.data(),
                                               stream.get()) == nvcompSuccess,
              "nvcompBatchedSnappyCompressAsync failed");

  std::vector<std::size_t> comp_lens(n);
  std::vector<nvcompStatus_t> sts(n);
  JNI_CUDA_TRY(cudaMemcpyAsync(
    comp_lens.data(), d_comp_lens.data(), n * sizeof(std::size_t), cudaMemcpyDeviceToHost, stream.get()));
  JNI_CUDA_TRY(cudaMemcpyAsync(
    sts.data(), d_sts.data(), n * sizeof(nvcompStatus_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();

  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    JNI_EXPECTS(sts[i] == nvcompSuccess && comp_lens[i] > 0, "Snappy chunk compression failed");
    rmm::device_buffer chunk_buf(comp_lens[i], stream, mr);
    JNI_CUDA_TRY(cudaMemcpyAsync(
      chunk_buf.data(), dst_ptrs[i], comp_lens[i], cudaMemcpyDeviceToDevice, stream.get()));
    out.push_back(std::move(chunk_buf));
  }
  stream.sync();
  return out;
}

bool expand_rle_dictionary_ids(std::span<uint8_t const> page_bytes,
                               std::span<uint8_t> out_ids,
                               int32_t num_rows,
                               int32_t base_offset,
                               int32_t num_entries) noexcept
{
  if (num_rows <= 0 || num_rows > (1 << 24) ||
      out_ids.size() < static_cast<std::size_t>(num_rows) || base_offset < 0 || num_entries <= 0 ||
      num_entries > 256 - base_offset) {
    return false;
  }
#if defined(__x86_64__) || defined(_M_X64)
  if (__builtin_cpu_supports("bmi2")) {
    return expand_ids_bmi2(page_bytes.data(),
                           static_cast<int32_t>(page_bytes.size()),
                           out_ids.data(),
                           num_rows,
                           base_offset,
                           num_entries);
  }
#endif
  return expand_ids_scalar(page_bytes.data(),
                           static_cast<int32_t>(page_bytes.size()),
                           out_ids.data(),
                           num_rows,
                           nullptr,
                           base_offset,
                           num_entries);
}

bool expand_rle_dictionary_ids_remap(std::span<uint8_t const> page_bytes,
                                     std::span<uint8_t> out_ids,
                                     int32_t num_rows,
                                     std::span<uint8_t const> remap_table) noexcept
{
  if (num_rows <= 0 || num_rows > (1 << 24) ||
      out_ids.size() < static_cast<std::size_t>(num_rows) || remap_table.empty() ||
      remap_table.size() > 256ULL) {
    return false;
  }
  uint8_t padded_remap[256]{};
  std::memcpy(padded_remap, remap_table.data(), remap_table.size());
#if defined(__x86_64__) || defined(_M_X64)
  if (__builtin_cpu_supports("ssse3") && __builtin_cpu_supports("bmi2")) {
    return expand_ids_remap_simd(page_bytes.data(),
                                 static_cast<int32_t>(page_bytes.size()),
                                 out_ids.data(),
                                 num_rows,
                                 padded_remap,
                                 static_cast<int32_t>(remap_table.size()));
  }
#endif
  return expand_ids_scalar(page_bytes.data(),
                           static_cast<int32_t>(page_bytes.size()),
                           out_ids.data(),
                           num_rows,
                           padded_remap,
                           0,
                           static_cast<int32_t>(remap_table.size()));
}

void init_unit_string_offsets(int32_t* d_offsets, int32_t num_rows, cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(num_rows > 0 && d_offsets != nullptr,
              "Invalid arguments to init_unit_string_offsets",
              std::invalid_argument);
  int32_t const nthreads = (num_rows + 4) / 4;
  init_offsets_kernel<<<(nthreads + 255) / 256, 256, 0, stream.get()>>>(d_offsets, num_rows);
  JNI_CHECK_CUDA(stream.get());
}

void unpack_byte_dictionary_strings(uint8_t* d_chars,
                                    int32_t* d_offsets,
                                    int32_t num_rows,
                                    std::span<uint8_t const> dictionary,
                                    cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(num_rows > 0 && d_chars != nullptr && d_offsets != nullptr && !dictionary.empty() &&
                dictionary.size() <= 256ULL,
              "Invalid arguments to unpack_byte_dictionary_strings",
              std::invalid_argument);
  ByteDictionary dict{};
  std::memcpy(dict.values, dictionary.data(), dictionary.size());
  int32_t const nthreads = (num_rows + 4) / 4;
  unpack_bytes_kernel<<<(nthreads + 255) / 256, 256, 0, stream.get()>>>(
    d_chars, d_offsets, num_rows, dict);
  JNI_CHECK_CUDA(stream.get());
}

HybridBloomParams compute_hybrid_bloom_params(int64_t num_rows,
                                              std::size_t total_vram_bytes,
                                              int32_t version) noexcept
{
  int64_t const safe_rows = std::max<int64_t>(1, num_rows);
  int64_t const max_bits  = total_vram_bytes >= (std::size_t{60} << 30) ? 536'870'912LL
                                                                        : 134'217'728LL;
  int64_t const aligned   = (safe_rows * 10LL + 63LL) & ~int64_t{63};
  int64_t const target    = std::clamp<int64_t>(aligned, 65'536LL, max_bits);
  int32_t const hashes    = std::clamp<int32_t>(
    static_cast<int32_t>(std::llround((static_cast<double>(target) / static_cast<double>(safe_rows)) *
                                      0.6931471805599453)),
    1,
    16);
  return HybridBloomParams{
    .version     = version,
    .num_hashes  = hashes,
    .num_bits    = target,
    .seed        = 0,
    .xxhash_seed = 42,
  };
}

std::unique_ptr<cudf::column> compute_spark_xxhash64(cudf::column_view const& input,
                                                     int64_t seed,
                                                     cuda::stream_ref stream,
                                                     cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  if (input.is_empty()) { return cudf::make_empty_column(cudf::type_id::INT64); }
  auto const desc = make_bloom_key_desc(input, false, stream);
  auto out_col    = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, input.size(), cudf::mask_state::UNALLOCATED, stream, mr);
  int32_t const grid = (input.size() + 255) / 256;
  compute_xxhash64_kernel<<<grid, 256, 0, stream.get()>>>(
    desc, input.size(), seed, out_col->mutable_view().data<int64_t>());
  JNI_CHECK_CUDA(stream.get());
  return out_col;
}

rmm::device_buffer hybrid_bloom_build(cudf::column_view const& build_keys,
                                      HybridBloomParams const& params,
                                      bool keys_are_prehashed,
                                      cuda::stream_ref stream,
                                      cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(params.version == 1 || params.version == 2,
              "Bloom filter version must be 1 or 2",
              std::invalid_argument);
  JNI_EXPECTS(params.num_hashes > 0 && params.num_bits > 0,
              "Bloom filter num_hashes and num_bits must be positive",
              std::invalid_argument);

  int32_t const num_longs       = static_cast<int32_t>((params.num_bits + 63LL) / 64LL);
  int64_t const actual_bits     = static_cast<int64_t>(num_longs) * 64LL;
  std::size_t const hdr_bytes   = params.version == 1 ? 12ULL : 16ULL;
  std::size_t const bit_bytes   = static_cast<std::size_t>(num_longs) * sizeof(int64_t);
  std::size_t const total_bytes = hdr_bytes + bit_bytes;

  rmm::device_buffer buf(total_bytes, stream, mr);
  JNI_CUDA_TRY(cudaMemsetAsync(buf.data(), 0, total_bytes, stream.get()));

  int32_t raw_hdr[4]{};
  if (params.version == 1) {
    JNI_EXPECTS(actual_bits <= std::numeric_limits<int32_t>::max(),
                "V1 Bloom filter bits exceed int32 range",
                std::overflow_error);
    raw_hdr[0] = bswap_i32(1);
    raw_hdr[1] = bswap_i32(params.num_hashes);
    raw_hdr[2] = bswap_i32(num_longs);
  } else {
    raw_hdr[0] = bswap_i32(2);
    raw_hdr[1] = bswap_i32(params.num_hashes);
    raw_hdr[2] = bswap_i32(params.seed);
    raw_hdr[3] = bswap_i32(num_longs);
  }
  JNI_CUDA_TRY(
    cudaMemcpyAsync(buf.data(), raw_hdr, hdr_bytes, cudaMemcpyHostToDevice, stream.get()));
  stream.sync();

  if (!build_keys.is_empty() && build_keys.null_count() < build_keys.size()) {
    auto const desc     = make_bloom_key_desc(build_keys, keys_are_prehashed, stream);
    auto* words         = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(buf.data()) + hdr_bytes);
    int32_t const grid  = (build_keys.size() + 255) / 256;
    if (params.version == 1) {
      hybrid_bloom_put_kernel<1><<<grid, 256, 0, stream.get()>>>(
        desc, build_keys.size(), params.xxhash_seed, words, actual_bits, params.num_hashes, 0);
    } else {
      hybrid_bloom_put_kernel<2><<<grid, 256, 0, stream.get()>>>(
        desc,
        build_keys.size(),
        params.xxhash_seed,
        words,
        actual_bits,
        params.num_hashes,
        params.seed);
    }
    JNI_CHECK_CUDA(stream.get());
  }
  return buf;
}

void hybrid_bloom_put_hashes(cudf::device_span<uint8_t> bloom_buffer,
                             cudf::column_view const& int64_hashes,
                             cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  auto const hdr = read_bloom_header(
    cudf::device_span<uint8_t const>{bloom_buffer.data(), bloom_buffer.size()}, stream);
  if (int64_hashes.is_empty() || int64_hashes.null_count() == int64_hashes.size()) { return; }

  auto const desc          = make_bloom_key_desc(int64_hashes, true, stream);
  auto* words              = reinterpret_cast<uint32_t*>(bloom_buffer.data() + hdr.header_bytes);
  int64_t const total_bits = static_cast<int64_t>(hdr.num_longs) * 64LL;
  int32_t const grid       = (int64_hashes.size() + 255) / 256;
  if (hdr.version == 1) {
    hybrid_bloom_put_kernel<1><<<grid, 256, 0, stream.get()>>>(
      desc, int64_hashes.size(), 42, words, total_bits, hdr.num_hashes, 0);
  } else {
    hybrid_bloom_put_kernel<2><<<grid, 256, 0, stream.get()>>>(
      desc, int64_hashes.size(), 42, words, total_bits, hdr.num_hashes, hdr.seed);
  }
  JNI_CHECK_CUDA(stream.get());
}

std::unique_ptr<cudf::column> hybrid_bloom_probe(cudf::device_span<uint8_t const> bloom_buffer,
                                                 cudf::column_view const& probe_keys,
                                                 int64_t xxhash_seed,
                                                 bool keys_are_prehashed,
                                                 cuda::stream_ref stream,
                                                 cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  auto const hdr = read_bloom_header(bloom_buffer, stream);
  if (probe_keys.is_empty()) { return cudf::make_empty_column(cudf::type_id::BOOL8); }

  auto out_col = cudf::make_numeric_column(cudf::data_type{cudf::type_id::BOOL8},
                                           probe_keys.size(),
                                           cudf::mask_state::UNALLOCATED,
                                           stream,
                                           mr);
  if (probe_keys.null_count() == probe_keys.size()) {
    JNI_CUDA_TRY(
      cudaMemsetAsync(out_col->mutable_view().data<uint8_t>(), 0, probe_keys.size(), stream.get()));
    return out_col;
  }

  auto const desc          = make_bloom_key_desc(probe_keys, keys_are_prehashed, stream);
  auto const* words        = reinterpret_cast<uint32_t const*>(bloom_buffer.data() + hdr.header_bytes);
  int64_t const total_bits = static_cast<int64_t>(hdr.num_longs) * 64LL;
  int32_t const grid       = (probe_keys.size() + 255) / 256;
  if (hdr.version == 1) {
    hybrid_bloom_probe_kernel<1><<<grid, 256, 0, stream.get()>>>(
      desc,
      probe_keys.size(),
      xxhash_seed,
      words,
      total_bits,
      hdr.num_hashes,
      0,
      out_col->mutable_view().data<uint8_t>());
  } else {
    hybrid_bloom_probe_kernel<2><<<grid, 256, 0, stream.get()>>>(
      desc,
      probe_keys.size(),
      xxhash_seed,
      words,
      total_bits,
      hdr.num_hashes,
      hdr.seed,
      out_col->mutable_view().data<uint8_t>());
  }
  JNI_CHECK_CUDA(stream.get());
  return out_col;
}

std::unique_ptr<cudf::column> hybrid_bloom_expand_mask(cudf::column_view const& parent_mask,
                                                       cudf::column_view const& compacted_hits,
                                                       cuda::stream_ref stream,
                                                       cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(parent_mask.type().id() == cudf::type_id::BOOL8 &&
                compacted_hits.type().id() == cudf::type_id::BOOL8,
              "hybrid_bloom_expand_mask requires BOOL8 parent_mask and compacted_hits",
              std::invalid_argument);

  cudf::size_type const n = parent_mask.size();
  if (n == 0) {
    JNI_EXPECTS(compacted_hits.is_empty(),
                "compacted_hits must be empty when parent_mask is empty",
                std::invalid_argument);
    return cudf::make_empty_column(cudf::type_id::BOOL8);
  }
  if (compacted_hits.size() == n && !parent_mask.has_nulls() && !compacted_hits.has_nulls()) {
    return std::make_unique<cudf::column>(compacted_hits, stream, mr);
  }

  auto temp_mr = cudf::get_current_device_resource_ref();
  rmm::device_uvector<int32_t> d_flags(static_cast<std::size_t>(n) + 1ULL, stream, temp_mr);
  rmm::device_uvector<int32_t> d_prefix(static_cast<std::size_t>(n) + 1ULL, stream, temp_mr);
  JNI_CUDA_TRY(
    cudaMemsetAsync(d_prefix.data(), 0, d_prefix.size() * sizeof(int32_t), stream.get()));

  int32_t const flag_grid = (n + 1 + 255) / 256;
  mask_to_flags_kernel<<<flag_grid, 256, 0, stream.get()>>>(
    parent_mask.head<uint8_t>(), parent_mask.null_mask(), parent_mask.offset(), n, d_flags.data());
  JNI_CHECK_CUDA(stream.get());

  std::size_t scan_temp_bytes = 0ULL;
  JNI_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    nullptr, scan_temp_bytes, d_flags.data(), d_prefix.data(), n + 1, stream.get()));
  rmm::device_buffer d_scan_temp(scan_temp_bytes, stream, temp_mr);
  JNI_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    d_scan_temp.data(), scan_temp_bytes, d_flags.data(), d_prefix.data(), n + 1, stream.get()));

  int32_t active_total = 0;
  JNI_CUDA_TRY(cudaMemcpyAsync(
    &active_total, d_prefix.data() + n, sizeof(int32_t), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  JNI_EXPECTS(active_total == compacted_hits.size(),
              "compacted_hits row count does not match true count of parent_mask",
              std::invalid_argument);

  auto out_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::BOOL8}, n, cudf::mask_state::UNALLOCATED, stream, mr);
  int32_t const grid = (n + 255) / 256;
  scatter_compacted_hits_kernel<<<grid, 256, 0, stream.get()>>>(
    parent_mask.head<uint8_t>(),
    parent_mask.null_mask(),
    parent_mask.offset(),
    d_prefix.data(),
    compacted_hits.head<uint8_t>(),
    compacted_hits.null_mask(),
    compacted_hits.offset(),
    n,
    out_col->mutable_view().data<uint8_t>());
  JNI_CHECK_CUDA(stream.get());
  return out_col;
}

}  // namespace cudf_spark

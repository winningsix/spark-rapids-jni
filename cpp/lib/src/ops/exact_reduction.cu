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

#include <cudf_spark/ops/exact_reduction.hpp>

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/atomic>
#include <cuda/std/bit>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace cudf_spark {

namespace {

using Word = unsigned long long;

static_assert(sizeof(RangeFilterDescriptor) == 5 * sizeof(int64_t));

__device__ inline double eval_term_cached(ExactTermProgram const& tp,
                                          double const* col_vals,
                                          int32_t term_idx)
{
  int32_t const start = tp.prog_off[term_idx];
  int32_t const end   = tp.prog_off[term_idx + 1];
  if (end == start + 1) {
    int32_t const op0 = tp.prog[start];
    if (op0 >= 0 && op0 < tp.num_cols) { return col_vals[op0]; }
    return tp.consts[op0 - 100];
  }
  double stack[4]{};
  int32_t sp = 0;
  for (int32_t pc = start; pc < end; ++pc) {
    int32_t const op = tp.prog[pc];
    if (op >= 100) {
      stack[sp++] = tp.consts[op - 100];
    } else if (op >= 0) {
      stack[sp++] = col_vals[op];
    } else if (op == -5) {
      stack[sp - 1] = -stack[sp - 1];
    } else {
      double const rhs = stack[--sp];
      double const lhs = stack[sp - 1];
      stack[sp - 1]    = (op == -1)   ? __dadd_rn(lhs, rhs)
                         : (op == -2) ? __dsub_rn(lhs, rhs)
                                      : __dmul_rn(lhs, rhs);
    }
  }
  return stack[0];
}

__device__ inline int64_t reduce_signed30_peers(uint32_t mask, int32_t val, int32_t peer_cnt)
{
#if __CUDA_ARCH__ >= 800
  uint32_t const biased = static_cast<uint32_t>(val + (1 << 30));
  uint32_t const lo     = __reduce_add_sync(mask, biased & 0xFFFFU);
  uint32_t const hi     = __reduce_add_sync(mask, biased >> 16);
  return static_cast<int64_t>((static_cast<uint64_t>(hi) << 16) + lo) -
         (static_cast<int64_t>(peer_cnt) << 30);
#else
  int64_t acc = 0;
  uint32_t m  = mask;
  while (m != 0U) {
    int32_t const src = __ffs(static_cast<int>(m)) - 1;
    acc += static_cast<int64_t>(__shfl_sync(mask, val, src));
    m &= m - 1U;
  }
  return acc;
#endif
}

__device__ inline double reduce_double_peers(uint32_t mask, double val)
{
  if (mask == 0xFFFF'FFFFU) {
    val += __shfl_down_sync(0xFFFF'FFFFU, val, 16);
    val += __shfl_down_sync(0xFFFF'FFFFU, val, 8);
    val += __shfl_down_sync(0xFFFF'FFFFU, val, 4);
    val += __shfl_down_sync(0xFFFF'FFFFU, val, 2);
    val += __shfl_down_sync(0xFFFF'FFFFU, val, 1);
    return val;
  }
  int32_t const cnt  = cuda::std::popcount(mask);
  int32_t const lane = static_cast<int32_t>(threadIdx.x & 31U);
  int32_t const rank = cuda::std::popcount(mask & ((1U << lane) - 1U));
  for (int32_t step = 1; step < cnt; step <<= 1) {
    int32_t const partner = rank + step;
    int32_t const src     = (partner < cnt) ? static_cast<int32_t>(__fns(mask, 0, partner + 1)) : lane;
    double const other    = __shfl_sync(mask, val, src);
    if (partner < cnt) { val += other; }
  }
  return val;
}

struct AsciiInputs {
  int32_t const* offsets[kExactMaxKeys]{};
  uint8_t const* chars[kExactMaxKeys]{};
  uint8_t const* mask{nullptr};
  ExactTermProgram tp{};
  int32_t keys{0};
};

struct AsciiResult {
  Word tag[kExactAsciiSlots];
  Word count[kExactAsciiSlots];
  Word digits[kExactMaxTerms][3][kExactAsciiSlots];
  double sums[kExactMaxTerms][kExactAsciiSlots];
  Word retry;
};

__global__ void reduce_ascii_kernel(const __grid_constant__ AsciiInputs in,
                                    int32_t rows,
                                    AsciiResult* out)
{
  constexpr int32_t kStripes = 8;
  int32_t const lane         = static_cast<int32_t>(threadIdx.x & 31U);
  int32_t const warp_id      = static_cast<int32_t>(threadIdx.x >> 5U);

  __shared__ double sums[kExactMaxTerms][kExactAsciiSlots][kStripes];
  __shared__ Word counts[kExactAsciiSlots];
  __shared__ Word tags[kExactAsciiSlots];
  __shared__ Word digits[kExactMaxTerms][3][kExactAsciiSlots];

  int32_t const slot_in_block = static_cast<int32_t>(threadIdx.x) % kExactAsciiSlots;
  int32_t const term_init     = static_cast<int32_t>(threadIdx.x) / kExactAsciiSlots;
  if (term_init == 0) {
    counts[slot_in_block] = 0ULL;
    tags[slot_in_block]   = 0ULL;
  }
  if (term_init < kExactMaxTerms) {
    for (int32_t k = 0; k < 3; ++k) {
      digits[term_init][k][slot_in_block] = 0ULL;
    }
    for (int32_t k = 0; k < kStripes; ++k) {
      sums[term_init][slot_in_block][k] = 0.0;
    }
  }
  __syncthreads();

  cuda::atomic_ref<Word, cuda::thread_scope_device> retry_ref{out->retry};

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < rows;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    bool const active_row = (in.mask == nullptr) || (in.mask[idx] != 0);
    if (!active_row) { continue; }

    Word key = 1ULL;
    for (int32_t j = 0; j < in.keys; ++j) {
      uint8_t ch = 0;
      if (in.offsets[j] == nullptr) {
        ch = in.chars[j][idx];
        if (ch >= 128U || ch == 0U) {
          retry_ref.store(1ULL, cuda::memory_order_relaxed);
          key = 0ULL;
          break;
        }
      } else {
        int32_t const start = in.offsets[j][idx];
        if (in.offsets[j][idx + 1] != start + 1 || in.chars[j][start] >= 128U ||
            in.chars[j][start] == 0U) {
          retry_ref.store(1ULL, cuda::memory_order_relaxed);
          key = 0ULL;
          break;
        }
        ch = in.chars[j][start];
      }
      key = (key << 8U) | static_cast<Word>(ch);
    }
    if (key == 0ULL) { break; }

    uint32_t const peers  = __match_any_sync(__activemask(), key);
    int32_t const leader  = __ffs(static_cast<int>(peers)) - 1;
    uint32_t slot         = static_cast<uint32_t>((key * 2'654'435'769ULL >> 27U) & (kExactAsciiSlots - 1));
    if (lane == leader) {
      for (int32_t tries = 0; tries < kExactAsciiSlots; ++tries) {
        Word tag = atomicAdd(&tags[slot], 0ULL);
        if (tag == 0ULL) {
          cuda::atomic_ref<Word, cuda::thread_scope_device> global_tag{out->tag[slot]};
          Word expected = 0ULL;
          (void)global_tag.compare_exchange_strong(
            expected, key, cuda::memory_order_relaxed, cuda::memory_order_relaxed);
          tag = expected;
          (void)atomicCAS(&tags[slot], 0ULL, tag != 0ULL ? tag : key);
        }
        if (tag == 0ULL || tag == key) { break; }
        if (tries == kExactAsciiSlots - 1) {
          retry_ref.store(1ULL, cuda::memory_order_relaxed);
        }
        slot = (slot + 1U) & static_cast<uint32_t>(kExactAsciiSlots - 1);
      }
      (void)atomicAdd(&counts[slot], static_cast<Word>(cuda::std::popcount(peers)));
    }

    slot                      = __shfl_sync(peers, slot, leader);
    uint32_t const slot_peers = __match_any_sync(__activemask(), slot);
    int32_t const s_leader    = __ffs(static_cast<int>(slot_peers)) - 1;
    int32_t const peer_cnt    = cuda::std::popcount(slot_peers);
    int32_t const row         = static_cast<int32_t>(idx);

    double col_vals[kExactMaxCols]{};
    for (int32_t c = 0; c < in.tp.num_cols; ++c) {
      col_vals[c] = in.tp.cols[c][row];
    }

    for (int32_t j = 0; j < in.tp.num_terms; ++j) {
      constexpr double kRadix = 1'073'741'824.0;
      double const val        = eval_term_cached(in.tp, col_vals, j);
      bool const bad_mag      = !(fabs(val) < kRadix);
      int32_t const high      = bad_mag ? 0 : static_cast<int32_t>(val);
      double const frac       = bad_mag ? 0.0 : (val - high) * kRadix;
      int32_t const mid       = bad_mag ? 0 : static_cast<int32_t>(frac);
      double const rem        = bad_mag ? 0.0 : (frac - mid) * kRadix;
      int32_t const low       = bad_mag ? 0 : static_cast<int32_t>(rem);
      if (bad_mag || static_cast<double>(low) != rem) {
        retry_ref.store(1ULL, cuda::memory_order_relaxed);
      }
      if (peer_cnt == 1) {
        if (high != 0) {
          cuda::atomic_ref<Word, cuda::thread_scope_block>{digits[j][0][slot]}.fetch_add(
            static_cast<Word>(static_cast<int64_t>(high)), cuda::memory_order_relaxed);
        }
        if (mid != 0) {
          cuda::atomic_ref<Word, cuda::thread_scope_block>{digits[j][1][slot]}.fetch_add(
            static_cast<Word>(static_cast<int64_t>(mid)), cuda::memory_order_relaxed);
        }
        if (low != 0) {
          cuda::atomic_ref<Word, cuda::thread_scope_block>{digits[j][2][slot]}.fetch_add(
            static_cast<Word>(static_cast<int64_t>(low)), cuda::memory_order_relaxed);
        }
        sums[j][slot][warp_id] += val;
      } else {
        Word const sh = static_cast<Word>(reduce_signed30_peers(slot_peers, high, peer_cnt));
        Word const sm = static_cast<Word>(reduce_signed30_peers(slot_peers, mid, peer_cnt));
        Word const sl = static_cast<Word>(reduce_signed30_peers(slot_peers, low, peer_cnt));
        double const sx = reduce_double_peers(slot_peers, val);
        if (lane == s_leader) {
          if (sh != 0ULL) {
            cuda::atomic_ref<Word, cuda::thread_scope_block>{digits[j][0][slot]}.fetch_add(
              sh, cuda::memory_order_relaxed);
          }
          if (sm != 0ULL) {
            cuda::atomic_ref<Word, cuda::thread_scope_block>{digits[j][1][slot]}.fetch_add(
              sm, cuda::memory_order_relaxed);
          }
          if (sl != 0ULL) {
            cuda::atomic_ref<Word, cuda::thread_scope_block>{digits[j][2][slot]}.fetch_add(
              sl, cuda::memory_order_relaxed);
          }
          sums[j][slot][warp_id] += sx;
        }
      }
    }
  }
  __syncthreads();

  int32_t const slot = static_cast<int32_t>(threadIdx.x) % kExactAsciiSlots;
  int32_t const j    = static_cast<int32_t>(threadIdx.x) / kExactAsciiSlots;
  Word const slot_cnt =
    cuda::atomic_ref<Word, cuda::thread_scope_block>{counts[slot]}.load(cuda::memory_order_relaxed);
  if (slot_cnt > 0ULL) {
    if (j == 0) {
      cuda::atomic_ref<Word, cuda::thread_scope_device>{out->count[slot]}.fetch_add(
        slot_cnt, cuda::memory_order_relaxed);
    }
    if (j < in.tp.num_terms) {
      for (int32_t k = 0; k < 3; ++k) {
        Word const dval = cuda::atomic_ref<Word, cuda::thread_scope_block>{digits[j][k][slot]}.load(
          cuda::memory_order_relaxed);
        cuda::atomic_ref<Word, cuda::thread_scope_device>{out->digits[j][k][slot]}.fetch_add(
          dval, cuda::memory_order_relaxed);
      }
      double total = 0.0;
      for (int32_t k = 0; k < kStripes; ++k) {
        total += sums[j][slot][k];
      }
      cuda::atomic_ref<double, cuda::thread_scope_device>{out->sums[j][slot]}.fetch_add(
        total, cuda::memory_order_relaxed);
    }
  }
}

struct GeneralInputs {
  int32_t kind[kExactMaxKeys]{};
  int64_t data1[kExactMaxKeys]{};
  int64_t data2[kExactMaxKeys]{};
  uint8_t const* mask{nullptr};
  ExactTermProgram tp{};
  int32_t keys{0};
};

struct GeneralResult {
  Word state[kExactGeneralSlots];
  Word count[kExactGeneralSlots];
  Word digits[kExactMaxTerms][3][kExactGeneralSlots];
  double sums[kExactMaxTerms][kExactGeneralSlots];
  uint32_t active_groups;
  uint32_t retry;
};

__device__ inline uint64_t mix64(uint64_t k)
{
  k ^= k >> 33U;
  k *= 0xFF51'AFD7'ED55'8CCDULL;
  k ^= k >> 33U;
  k *= 0xC4CE'B9FE'1A85'EC53ULL;
  return k ^ (k >> 33U);
}

__device__ uint64_t hash_general_row(GeneralInputs const& in, int32_t row)
{
  uint64_t hv = 0x9E37'79B9'7F4A'7C15ULL;
  for (int32_t m = 0; m < in.keys; ++m) {
    int32_t const kind = in.kind[m];
    if (kind == 1) {
      int32_t const v = reinterpret_cast<int32_t const*>(in.data1[m])[row];
      hv              = mix64(hv ^ static_cast<uint64_t>(static_cast<uint32_t>(v)));
    } else if (kind == 2) {
      uint64_t const v = reinterpret_cast<uint64_t const*>(in.data1[m])[row];
      hv               = mix64(hv ^ v);
    } else {
      auto const* off   = reinterpret_cast<int32_t const*>(in.data1[m]);
      int32_t const beg = off[row];
      int32_t const len = off[row + 1] - beg;
      hv                = mix64(hv ^ static_cast<uint64_t>(static_cast<uint32_t>(len)));
      if (len > 0 && in.data2[m] != 0) {
        auto const* ch      = reinterpret_cast<uint8_t const*>(in.data2[m]) + beg;
        int32_t const limit = len < 24 ? len : 24;
        uint64_t w          = 0;
        for (int32_t pos = 0; pos < limit; ++pos) {
          w = (w << 8U) | ch[pos];
          if ((pos & 7) == 7) {
            hv = mix64(hv ^ w);
            w  = 0;
          }
        }
        if ((limit & 7) != 0) { hv = mix64(hv ^ w); }
        if (len > 24) {
          uint64_t tail = 0;
          for (int32_t pos = len - 8; pos < len; ++pos) {
            tail = (tail << 8U) | ch[pos];
          }
          hv = mix64(hv ^ tail);
        }
      }
    }
  }
  return hv;
}

__device__ bool equal_general_rows(GeneralInputs const& in, int32_t r1, int32_t r2)
{
  if (r1 == r2) { return true; }
  for (int32_t m = 0; m < in.keys; ++m) {
    int32_t const kind = in.kind[m];
    if (kind == 1) {
      auto const* ptr = reinterpret_cast<int32_t const*>(in.data1[m]);
      if (ptr[r1] != ptr[r2]) { return false; }
    } else if (kind == 2) {
      auto const* ptr = reinterpret_cast<int64_t const*>(in.data1[m]);
      if (ptr[r1] != ptr[r2]) { return false; }
    } else {
      auto const* off    = reinterpret_cast<int32_t const*>(in.data1[m]);
      int32_t const b1   = off[r1];
      int32_t const len1 = off[r1 + 1] - b1;
      int32_t const b2   = off[r2];
      int32_t const len2 = off[r2 + 1] - b2;
      if (len1 != len2) { return false; }
      if (len1 > 0) {
        auto const* ch = reinterpret_cast<uint8_t const*>(in.data2[m]);
        if (ch == nullptr) { return false; }
        for (int32_t pos = 0; pos < len1; ++pos) {
          if (ch[b1 + pos] != ch[b2 + pos]) { return false; }
        }
      }
    }
  }
  return true;
}

__global__ void reduce_general_kernel(const __grid_constant__ GeneralInputs in,
                                      int32_t rows,
                                      GeneralResult* out)
{
  // Stores (exemplar_row + 1U); 0U denotes empty slot.
  __shared__ uint32_t block_exemplar[kExactGeneralSlots];
  for (int32_t slot = static_cast<int32_t>(threadIdx.x); slot < kExactGeneralSlots;
       slot += static_cast<int32_t>(blockDim.x)) {
    block_exemplar[slot] = 0U;
  }
  __syncthreads();

  cuda::atomic_ref<uint32_t, cuda::thread_scope_device> retry_ref{out->retry};
  cuda::atomic_ref<uint32_t, cuda::thread_scope_device> groups_ref{out->active_groups};

  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < rows;
       idx += static_cast<int64_t>(blockDim.x) * gridDim.x) {
    if (retry_ref.load(cuda::memory_order_relaxed) != 0U) { break; }
    int32_t const row = static_cast<int32_t>(idx);
    if (in.mask != nullptr && in.mask[row] == 0) { continue; }

    uint64_t const hv = hash_general_row(in, row);
    uint32_t slot =
      static_cast<uint32_t>((hv ^ (hv >> 32U)) & static_cast<uint64_t>(kExactGeneralSlots - 1));
    bool matched = false;
    for (int32_t tries = 0; tries < kExactGeneralSlots; ++tries) {
      uint32_t const cached_ex = atomicAdd(&block_exemplar[slot], 0U);
      int32_t ex               = static_cast<int32_t>(cached_ex) - 1;
      if (cached_ex == 0U) {
        Word const desired = 2ULL + static_cast<Word>(static_cast<uint32_t>(row));
        cuda::atomic_ref<Word, cuda::thread_scope_device> state_ref{out->state[slot]};
        Word expected = 0ULL;
        if (state_ref.compare_exchange_strong(
              expected, desired, cuda::memory_order_relaxed, cuda::memory_order_relaxed)) {
          if (groups_ref.fetch_add(1U, cuda::memory_order_relaxed) >=
              static_cast<uint32_t>(kExactGeneralMaxGroups)) {
            retry_ref.store(1U, cuda::memory_order_relaxed);
            break;
          }
          ex = row;
        } else {
          ex = static_cast<int32_t>(expected - 2ULL);
        }
        (void)atomicCAS(&block_exemplar[slot], 0U, static_cast<uint32_t>(ex) + 1U);
      }
      if (equal_general_rows(in, row, ex)) {
        matched = true;
        break;
      }
      slot = (slot + 1U) & static_cast<uint32_t>(kExactGeneralSlots - 1);
    }
    if (!matched) {
      retry_ref.store(1U, cuda::memory_order_relaxed);
      break;
    }

    bool row_bad = false;
    int32_t high_arr[kExactMaxTerms]{};
    int32_t mid_arr[kExactMaxTerms]{};
    int32_t low_arr[kExactMaxTerms]{};
    double x_arr[kExactMaxTerms]{};
    double col_vals[kExactMaxCols]{};
    for (int32_t c = 0; c < in.tp.num_cols; ++c) {
      col_vals[c] = in.tp.cols[c][row];
    }
    for (int32_t j = 0; j < in.tp.num_terms; ++j) {
      constexpr double kRadix = 1'073'741'824.0;
      double const val        = eval_term_cached(in.tp, col_vals, j);
      bool const ok_mag       = fabs(val) < kRadix;
      int32_t const high      = ok_mag ? static_cast<int32_t>(val) : 0;
      double const frac       = ok_mag ? (val - high) * kRadix : 0.0;
      int32_t const mid       = ok_mag ? static_cast<int32_t>(frac) : 0;
      double const rem        = ok_mag ? (frac - mid) * kRadix : 0.0;
      int32_t const low       = ok_mag ? static_cast<int32_t>(rem) : 0;
      if (!ok_mag || static_cast<double>(low) != rem) { row_bad = true; }
      high_arr[j] = high;
      mid_arr[j]  = mid;
      low_arr[j]  = low;
      x_arr[j]    = val;
    }

    uint32_t const active = __activemask();
    if (__any_sync(active, row_bad)) {
      if (row_bad) { retry_ref.store(1U, cuda::memory_order_relaxed); }
      break;
    }

    uint32_t const peers   = __match_any_sync(active, slot);
    int32_t const leader   = __ffs(static_cast<int>(peers)) - 1;
    int32_t const lane     = static_cast<int32_t>(threadIdx.x & 31U);
    int32_t const peer_cnt = cuda::std::popcount(peers);
    if (lane == leader) {
      cuda::atomic_ref<Word, cuda::thread_scope_device>{out->count[slot]}.fetch_add(
        static_cast<Word>(peer_cnt), cuda::memory_order_relaxed);
    }
    for (int32_t j = 0; j < in.tp.num_terms; ++j) {
      int64_t sh = high_arr[j];
      int64_t sm = mid_arr[j];
      int64_t sl = low_arr[j];
      double sx  = x_arr[j];
      if (peer_cnt > 1) {
        sh = reduce_signed30_peers(peers, high_arr[j], peer_cnt);
        sm = reduce_signed30_peers(peers, mid_arr[j], peer_cnt);
        sl = reduce_signed30_peers(peers, low_arr[j], peer_cnt);
        sx = reduce_double_peers(peers, sx);
      }
      if (lane == leader) {
        if (sh != 0) {
          cuda::atomic_ref<Word, cuda::thread_scope_device>{out->digits[j][0][slot]}.fetch_add(
            static_cast<Word>(sh), cuda::memory_order_relaxed);
        }
        if (sm != 0) {
          cuda::atomic_ref<Word, cuda::thread_scope_device>{out->digits[j][1][slot]}.fetch_add(
            static_cast<Word>(sm), cuda::memory_order_relaxed);
        }
        if (sl != 0) {
          cuda::atomic_ref<Word, cuda::thread_scope_device>{out->digits[j][2][slot]}.fetch_add(
            static_cast<Word>(sl), cuda::memory_order_relaxed);
        }
        cuda::atomic_ref<double, cuda::thread_scope_device>{out->sums[j][slot]}.fetch_add(
          sx, cuda::memory_order_relaxed);
      }
    }
  }
}

struct RunSegmentsState {
  int32_t count;
  int32_t invalid;
};

__global__ void check_runs_kernel(int64_t const* keys, int32_t n, RunSegmentsState* state)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= n) { return; }
  if ((idx > 0 && keys[idx] < keys[idx - 1]) || (idx >= 128 && keys[idx] == keys[idx - 128])) {
    cuda::atomic_ref<int32_t, cuda::thread_scope_device>{state->invalid}.store(
      1, cuda::memory_order_relaxed);
  }
  if (idx == 0 || keys[idx] != keys[idx - 1]) {
    cuda::atomic_ref<int32_t, cuda::thread_scope_device>{state->count}.fetch_add(
      1, cuda::memory_order_relaxed);
  }
}

__global__ void sum_runs_kernel(int64_t const* keys,
                                double const* values,
                                int32_t n,
                                RunSegmentsState* state,
                                int64_t* output,
                                int64_t stride)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= n || (idx > 0 && keys[idx] == keys[idx - 1])) { return; }

  cuda::atomic_ref<int32_t, cuda::thread_scope_device> inv_ref{state->invalid};
  cuda::atomic_ref<int32_t, cuda::thread_scope_device> cnt_ref{state->count};

  int64_t high = 0;
  int64_t mid  = 0;
  int64_t low  = 0;
  double sum   = 0.0;
  int32_t end  = idx;
  do {
    constexpr double kRadix = 1'073'741'824.0;
    double const val        = values[end];
    if (!(fabs(val) < kRadix)) {
      inv_ref.store(1, cuda::memory_order_relaxed);
      return;
    }
    int32_t const h = static_cast<int32_t>(val);
    double const fr = (val - h) * kRadix;
    int32_t const m = static_cast<int32_t>(fr);
    double const rm = (fr - m) * kRadix;
    int32_t const l = static_cast<int32_t>(rm);
    if (rm != static_cast<double>(l)) {
      inv_ref.store(1, cuda::memory_order_relaxed);
      return;
    }
    sum += val;
    high += h;
    mid += m;
    low += l;
    ++end;
  } while (end < n && keys[idx] == keys[end]);

  int32_t const pos = cnt_ref.fetch_add(1, cuda::memory_order_relaxed);
  if (pos >= stride) {
    inv_ref.store(1, cuda::memory_order_relaxed);
    return;
  }
  int64_t const run_len      = end - idx;
  output[pos]                = keys[idx];
  output[pos + stride]       = run_len;
  output[pos + 2 * stride]   = run_len;
  output[pos + 3 * stride]   = high;
  output[pos + 4 * stride]   = mid;
  output[pos + 5 * stride]   = low;
  output[pos + 6 * stride]   = __double_as_longlong(sum);
}

__global__ void check_runs2_kernel(int64_t const* keys0,
                                   int64_t const* keys1,
                                   int32_t n,
                                   RunSegmentsState* state)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= n) { return; }
  int64_t const k0 = keys0[idx];
  if ((idx > 0 && k0 < keys0[idx - 1]) || (idx >= 32 && k0 == keys0[idx - 32])) {
    cuda::atomic_ref<int32_t, cuda::thread_scope_device>{state->invalid}.store(
      1, cuda::memory_order_relaxed);
    return;
  }
  int64_t const k1 = keys1[idx];
  for (int32_t prev = idx - 1; prev >= 0 && keys0[prev] == k0; --prev) {
    if (keys1[prev] == k1) { return; }
  }
  cuda::atomic_ref<int32_t, cuda::thread_scope_device>{state->count}.fetch_add(
    1, cuda::memory_order_relaxed);
}

__global__ void sum_runs2_kernel(int64_t const* keys0,
                                 int64_t const* keys1,
                                 double const* values,
                                 int32_t n,
                                 RunSegmentsState* state,
                                 int64_t* output,
                                 int64_t stride)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= n) { return; }
  int64_t const k0 = keys0[idx];
  int64_t const k1 = keys1[idx];
  for (int32_t prev = idx - 1; prev >= 0 && keys0[prev] == k0; --prev) {
    if (keys1[prev] == k1) { return; }
  }

  cuda::atomic_ref<int32_t, cuda::thread_scope_device> inv_ref{state->invalid};
  cuda::atomic_ref<int32_t, cuda::thread_scope_device> cnt_ref{state->count};

  int64_t high = 0;
  int64_t mid  = 0;
  int64_t low  = 0;
  int64_t cnt  = 0;
  double sum   = 0.0;
  for (int32_t end = idx; end < n && keys0[end] == k0; ++end) {
    if (keys1[end] != k1) { continue; }
    constexpr double kRadix = 1'073'741'824.0;
    double const val        = values[end];
    if (!(fabs(val) < kRadix)) {
      inv_ref.store(1, cuda::memory_order_relaxed);
      return;
    }
    int32_t const h = static_cast<int32_t>(val);
    double const fr = (val - h) * kRadix;
    int32_t const m = static_cast<int32_t>(fr);
    double const rm = (fr - m) * kRadix;
    int32_t const l = static_cast<int32_t>(rm);
    if (rm != static_cast<double>(l)) {
      inv_ref.store(1, cuda::memory_order_relaxed);
      return;
    }
    sum += val;
    high += h;
    mid += m;
    low += l;
    ++cnt;
  }

  int32_t const pos = cnt_ref.fetch_add(1, cuda::memory_order_relaxed);
  if (pos >= stride) {
    inv_ref.store(1, cuda::memory_order_relaxed);
    return;
  }
  output[pos]              = k0;
  output[pos + stride]     = k1;
  output[pos + 2 * stride] = cnt;
  output[pos + 3 * stride] = cnt;
  output[pos + 4 * stride] = high;
  output[pos + 5 * stride] = mid;
  output[pos + 6 * stride] = low;
  output[pos + 7 * stride] = __double_as_longlong(sum);
}

__device__ int64_t floating_key(int64_t bits, bool wide)
{
  int64_t const magnitude = bits & (wide ? INT64_MAX : INT32_MAX);
  int64_t const infinity  = wide ? 0x7FF0'0000'0000'0000LL : 0x7F80'0000LL;
  if (magnitude > infinity) { return INT64_MAX; }
  return bits < 0 ? -magnitude : magnitude;
}

__device__ bool valid_at(int64_t validity, int32_t row)
{
  auto const* bits = reinterpret_cast<uint32_t const*>(validity);
  return bits == nullptr || (bits[row / 32] & (1U << (row % 32))) != 0U;
}

__device__ int64_t key_at(int64_t data, int64_t flags, int32_t row)
{
  bool const wide     = (flags & (exact_pred::kBitmapFlag - 1)) == 8;
  int64_t const value = wide ? reinterpret_cast<int64_t const*>(data)[row]
                             : reinterpret_cast<int32_t const*>(data)[row];
  return (flags & exact_pred::kFloatingFlag) != 0 ? floating_key(value, wide) : value;
}

template <int32_t Capacity>
struct RangeProgram {
  RangeFilterDescriptor columns[Capacity];
};

template <int32_t Capacity>
__global__ void filter_ranges_kernel(const __grid_constant__ RangeProgram<Capacity> input,
                                     int32_t count,
                                     int32_t rows,
                                     int8_t* mask)
{
  int32_t const row = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row >= rows) { return; }

  uint32_t stack = 0U;
  bool keep      = true;
  for (int32_t idx = 0; idx < count; ++idx) {
    auto const& col = input.columns[idx];
    if constexpr (Capacity == kExactPredicateMaxOps) {
      if (col.width_flags < 0) {
        uint32_t const pair = stack & 3U;
        bool const res      = (col.width_flags == exact_pred::kAndOp) ? (pair == 3U) : (pair != 0U);
        stack               = ((stack >> 2U) << 1U) | static_cast<uint32_t>(res);
        continue;
      }
      keep = true;
    }

    keep = keep && valid_at(col.validity, row);
    if (Capacity == kExactPredicateMaxOps && col.width_flags == exact_pred::kIsNull) {
      keep = !keep;
    } else if (Capacity == kExactPredicateMaxOps &&
               (col.width_flags & exact_pred::kStringSet) != 0) {
      auto const* offsets = reinterpret_cast<int32_t const*>(col.data);
      auto const* chars   = reinterpret_cast<uint8_t const*>(col.lower);
      int32_t begin       = offsets[row];
      int32_t size        = offsets[row + 1] - begin;
      if ((col.width_flags & (exact_pred::kPrefix | exact_pred::kSuffix)) != 0) {
        int32_t const needle_bytes = static_cast<int32_t>(input.columns[idx + 1].width_flags);
        if (size > needle_bytes) {
          if ((col.width_flags & exact_pred::kSuffix) != 0) { begin += size - needle_bytes; }
          size = needle_bytes;
        }
      }
      uint64_t lo = 0ULL;
      uint64_t hi = 0ULL;
      if (keep && size <= 16) {
#pragma unroll
        for (int32_t j = 0; j < 8; ++j) {
          if (j < size) { lo |= static_cast<uint64_t>(chars[begin + j]) << (8 * j); }
          if (j + 8 < size) { hi |= static_cast<uint64_t>(chars[begin + j + 8]) << (8 * j); }
        }
      }
      bool found = false;
      for (int32_t j = 0; j < col.upper; ++j) {
        auto const& key = input.columns[++idx];
        found           = found || (size == key.width_flags && lo == static_cast<uint64_t>(key.lower) &&
                          hi == static_cast<uint64_t>(key.upper));
      }
      keep = keep && ((col.width_flags & exact_pred::kNegate) != 0 ? !found : found);
    } else if (col.width_flags != 0) {
      int64_t const value = key_at(col.data, col.width_flags, row);
      if (Capacity == kExactPredicateMaxOps && (col.width_flags & exact_pred::kRelations) != 0) {
        int64_t const rhs = key_at(col.lower, col.width_flags, row);
        int64_t const outcome =
          value < rhs ? exact_pred::kLess : (value == rhs ? exact_pred::kEqual : exact_pred::kGreater);
        bool const right_valid = valid_at(col.upper, row);
        if ((col.width_flags & exact_pred::kNullSafe) != 0) {
          bool const same =
            (keep && right_valid) ? (outcome == exact_pred::kEqual) : (keep == right_valid);
          keep = (same == ((col.width_flags & exact_pred::kEqual) != 0));
        } else {
          keep = keep && right_valid && ((col.width_flags & outcome) != 0);
        }
      } else if (Capacity == kExactPredicateMaxOps &&
                 (col.width_flags & exact_pred::kMaskedEqual) != 0) {
        bool const found = (value & col.lower) == col.upper;
        keep = keep && ((col.width_flags & exact_pred::kNegate) != 0 ? !found : found);
      } else if (Capacity == kExactPredicateMaxOps &&
                 (col.width_flags & exact_pred::kBitmapFlag) != 0) {
        uint64_t const offset = static_cast<uint64_t>(value) - static_cast<uint64_t>(col.lower);
        bool const found =
          offset < 64ULL && (((static_cast<uint64_t>(col.upper) >> offset) & 1ULL) != 0ULL);
        keep = keep && ((col.width_flags & exact_pred::kNegate) != 0 ? !found : found);
      } else {
        bool const found = value >= col.lower && value <= col.upper;
        keep             = keep && ((Capacity == kExactPredicateMaxOps &&
                         (col.width_flags & exact_pred::kNegate) != 0)
                                      ? !found
                                      : found);
      }
    }

    if constexpr (Capacity == kExactPredicateMaxOps) {
      stack = (stack << 1U) | static_cast<uint32_t>(keep);
    }
  }

  mask[row] = static_cast<int8_t>(Capacity == kExactPredicateMaxOps ? (stack & 1U) : keep);
}

std::vector<ExactGroupEntry> unpack_group_entries(std::vector<int64_t> const& packed,
                                                  int32_t num_terms)
{
  int32_t const stride = 2 + 4 * num_terms;
  std::vector<ExactGroupEntry> groups;
  if (stride <= 0) { return groups; }
  groups.reserve(packed.size() / static_cast<std::size_t>(stride));
  for (std::size_t pos = 0; pos + static_cast<std::size_t>(stride) <= packed.size();
       pos += static_cast<std::size_t>(stride)) {
    ExactGroupEntry entry{};
    entry.group_id = static_cast<uint64_t>(packed[pos]);
    entry.count    = static_cast<uint64_t>(packed[pos + 1]);
    entry.terms.resize(static_cast<std::size_t>(num_terms));
    for (int32_t t = 0; t < num_terms; ++t) {
      std::size_t const base = pos + 2 + static_cast<std::size_t>(t) * 4;
      entry.terms[static_cast<std::size_t>(t)].high = packed[base];
      entry.terms[static_cast<std::size_t>(t)].mid  = packed[base + 1];
      entry.terms[static_cast<std::size_t>(t)].low  = packed[base + 2];
      double fp_val                                 = 0.0;
      std::memcpy(&fp_val, &packed[base + 3], sizeof(double));
      entry.terms[static_cast<std::size_t>(t)].fp_sum = fp_val;
    }
    groups.push_back(std::move(entry));
  }
  return groups;
}

template <int32_t Capacity>
void run_filter_program(int32_t num_rows,
                        std::span<RangeFilterDescriptor const> descriptors,
                        int8_t* d_output_mask,
                        cuda::stream_ref stream)
{
  JNI_EXPECTS(num_rows > 0 && d_output_mask != nullptr && !descriptors.empty() &&
                descriptors.size() <= static_cast<std::size_t>(Capacity),
              "Invalid range filter arguments",
              std::invalid_argument);
  RangeProgram<Capacity> prog{};
  std::memcpy(
    prog.columns, descriptors.data(), descriptors.size() * sizeof(RangeFilterDescriptor));
  int32_t const count = static_cast<int32_t>(descriptors.size());

  if constexpr (Capacity == kExactPredicateMaxOps) {
    for (int32_t idx = 0; idx < count; ++idx) {
      auto const& col = prog.columns[idx];
      if (col.width_flags > 0 && (col.width_flags & exact_pred::kStringSet) != 0) {
        bool const invalid_affix =
          ((col.width_flags & (exact_pred::kPrefix | exact_pred::kSuffix)) != 0) &&
          (col.upper != 1 || prog.columns[idx + 1].width_flags < 0 ||
           prog.columns[idx + 1].width_flags > 16);
        JNI_EXPECTS(col.upper > 0 && col.upper < count - idx && !invalid_affix,
                    "Invalid string set descriptor in predicate tree",
                    std::invalid_argument);
        idx += static_cast<int32_t>(col.upper);
      }
    }
  }

  int32_t const blocks = 1 + (num_rows - 1) / 256;
  filter_ranges_kernel<Capacity><<<blocks, 256, 0, stream.get()>>>(
    prog, count, num_rows, d_output_mask);
  JNI_CHECK_CUDA(stream.get());
}

}  // namespace

std::optional<ExactTermProgram> ExactTermProgram::parse(
  std::span<double const* const> col_ptrs,
  std::span<double const> constants,
  std::span<int32_t const> program,
  std::span<int32_t const> program_offsets) noexcept
{
  if (col_ptrs.size() > static_cast<std::size_t>(kExactMaxCols) ||
      constants.size() > static_cast<std::size_t>(kExactMaxConsts) ||
      program_offsets.size() < 2ULL ||
      program_offsets.size() > static_cast<std::size_t>(kExactMaxTerms + 1) || program.empty() ||
      program.size() > static_cast<std::size_t>(kExactMaxProgOps)) {
    return std::nullopt;
  }

  ExactTermProgram out{};
  out.num_cols   = static_cast<int32_t>(col_ptrs.size());
  out.num_consts = static_cast<int32_t>(constants.size());
  out.num_terms  = static_cast<int32_t>(program_offsets.size() - 1ULL);

  for (int32_t i = 0; i < out.num_cols; ++i) {
    if (col_ptrs[static_cast<std::size_t>(i)] == nullptr) { return std::nullopt; }
    out.cols[i] = col_ptrs[static_cast<std::size_t>(i)];
  }
  if (!constants.empty()) {
    std::memcpy(out.consts, constants.data(), constants.size() * sizeof(double));
  }
  std::memcpy(out.prog, program.data(), program.size() * sizeof(int32_t));
  std::memcpy(out.prog_off, program_offsets.data(), program_offsets.size() * sizeof(int32_t));

  if (out.prog_off[0] != 0 || out.prog_off[out.num_terms] != static_cast<int32_t>(program.size())) {
    return std::nullopt;
  }
  for (int32_t term = 0; term < out.num_terms; ++term) {
    int32_t const beg = out.prog_off[term];
    int32_t const end = out.prog_off[term + 1];
    if (beg < 0 || beg >= end || end > static_cast<int32_t>(program.size())) {
      return std::nullopt;
    }
    int32_t sp = 0;
    for (int32_t pc = beg; pc < end; ++pc) {
      int32_t const op = out.prog[pc];
      if (op >= 100) {
        if (op - 100 >= out.num_consts || sp >= 4) { return std::nullopt; }
        ++sp;
      } else if (op >= 0) {
        if (op >= out.num_cols || sp >= 4) { return std::nullopt; }
        ++sp;
      } else if (op == -5) {
        if (sp < 1) { return std::nullopt; }
      } else if (op >= -3 && op <= -1) {
        if (sp < 2) { return std::nullopt; }
        --sp;
      } else {
        return std::nullopt;
      }
    }
    if (sp != 1) { return std::nullopt; }
  }
  return out;
}

std::optional<ExactTermProgram> ExactTermProgram::identity_columns(
  std::span<double const* const> col_ptrs) noexcept
{
  if (col_ptrs.empty() || col_ptrs.size() > static_cast<std::size_t>(kExactMaxTerms)) {
    return std::nullopt;
  }
  ExactTermProgram out{};
  out.num_cols  = static_cast<int32_t>(col_ptrs.size());
  out.num_terms = out.num_cols;
  for (int32_t j = 0; j < out.num_cols; ++j) {
    if (col_ptrs[static_cast<std::size_t>(j)] == nullptr) { return std::nullopt; }
    out.cols[j]     = col_ptrs[static_cast<std::size_t>(j)];
    out.prog[j]     = j;
    out.prog_off[j] = j;
  }
  out.prog_off[out.num_cols] = out.num_cols;
  return out;
}

double ExactTermAccumulator::exact_double() const noexcept
{
  constexpr int64_t kMask  = (int64_t{1} << 30) - 1;
  constexpr double kScale1 = 1.0 / 1'073'741'824.0;
  constexpr double kScale2 = kScale1 * kScale1;

  // Normalize carries from low -> mid -> high in 128-bit integer arithmetic before converting.
  __int128 total = static_cast<__int128>(high);
  total          = (total << 30) + static_cast<__int128>(mid);
  total          = (total << 30) + static_cast<__int128>(low);

  bool const neg     = total < 0;
  __uint128_t mag    = neg ? static_cast<__uint128_t>(-total) : static_cast<__uint128_t>(total);
  uint64_t const lo  = static_cast<uint64_t>(mag & static_cast<__uint128_t>(kMask));
  uint64_t const md  = static_cast<uint64_t>((mag >> 30U) & static_cast<__uint128_t>(kMask));
  uint64_t const hi  = static_cast<uint64_t>(mag >> 60U);
  double const exact = static_cast<double>(hi) + static_cast<double>(md) * kScale1 +
                       static_cast<double>(lo) * kScale2;
  return neg ? -exact : exact;
}

std::size_t exact_reduce_ascii_scratch_bytes() noexcept { return sizeof(AsciiResult); }
std::size_t exact_reduce_general_scratch_bytes() noexcept { return sizeof(GeneralResult); }
std::size_t exact_reduce_runs_scratch_bytes() noexcept { return sizeof(RunSegmentsState); }

std::optional<std::vector<int64_t>> exact_reduce_ascii_raw(
  int32_t num_rows,
  uint8_t const* mask_ptr,
  std::span<int32_t const* const> key_offsets,
  std::span<uint8_t const* const> key_chars,
  ExactTermProgram const& program,
  void* d_scratch,
  std::size_t scratch_capacity,
  cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  static_assert(sizeof(AsciiResult) <= 16'384);
  if (num_rows <= 0 || key_offsets.size() > static_cast<std::size_t>(kExactMaxKeys) ||
      key_chars.size() != key_offsets.size() || program.num_terms <= 0 ||
      program.num_terms > kExactMaxTerms) {
    return std::nullopt;
  }

  rmm::device_buffer owned_scratch(
    d_scratch == nullptr ? sizeof(AsciiResult) : 0ULL,
    stream,
    cudf::get_current_device_resource_ref());
  if (d_scratch != nullptr && scratch_capacity < sizeof(AsciiResult)) { return std::nullopt; }
  auto* out_dev =
    static_cast<AsciiResult*>(d_scratch != nullptr ? d_scratch : owned_scratch.data());

  AsciiInputs in{};
  in.keys = static_cast<int32_t>(key_offsets.size());
  in.mask = mask_ptr;
  in.tp   = program;
  for (int32_t idx = 0; idx < in.keys; ++idx) {
    if (key_chars[static_cast<std::size_t>(idx)] == nullptr) { return std::nullopt; }
    in.offsets[idx] = key_offsets[static_cast<std::size_t>(idx)];
    in.chars[idx]   = key_chars[static_cast<std::size_t>(idx)];
  }

  JNI_CUDA_TRY(cudaMemsetAsync(out_dev, 0, sizeof(AsciiResult), stream.get()));
  int32_t const grid = std::min(2'048, 1 + (num_rows - 1) / 256);
  reduce_ascii_kernel<<<grid, 256, 0, stream.get()>>>(in, num_rows, out_dev);
  JNI_CHECK_CUDA(stream.get());

  AsciiResult host{};
  JNI_CUDA_TRY(
    cudaMemcpyAsync(&host, out_dev, sizeof(AsciiResult), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  if (host.retry != 0ULL) { return std::nullopt; }

  std::vector<int64_t> packed;
  packed.reserve(static_cast<std::size_t>(kExactAsciiSlots * (2 + 4 * program.num_terms)));
  for (int32_t slot = 0; slot < kExactAsciiSlots; ++slot) {
    if (host.count[slot] == 0ULL) { continue; }
    packed.push_back(static_cast<int64_t>(host.tag[slot]));
    packed.push_back(static_cast<int64_t>(host.count[slot]));
    for (int32_t j = 0; j < program.num_terms; ++j) {
      for (int32_t k = 0; k < 3; ++k) {
        packed.push_back(static_cast<int64_t>(host.digits[j][k][slot]));
      }
      int64_t sum_bits = 0;
      std::memcpy(&sum_bits, &host.sums[j][slot], sizeof(double));
      packed.push_back(sum_bits);
    }
  }
  return packed;
}

std::optional<std::vector<ExactGroupEntry>> exact_reduce_ascii_groups(
  int32_t num_rows,
  uint8_t const* mask_ptr,
  std::span<int32_t const* const> key_offsets,
  std::span<uint8_t const* const> key_chars,
  ExactTermProgram const& program,
  cuda::stream_ref stream)
{
  auto const raw = exact_reduce_ascii_raw(
    num_rows, mask_ptr, key_offsets, key_chars, program, nullptr, 0, stream);
  if (!raw.has_value()) { return std::nullopt; }
  return unpack_group_entries(*raw, program.num_terms);
}

std::optional<std::vector<int64_t>> exact_reduce_general_raw(
  int32_t num_rows,
  uint8_t const* mask_ptr,
  std::span<ExactGeneralKeyDesc const> keys,
  ExactTermProgram const& program,
  void* d_scratch,
  std::size_t scratch_capacity,
  cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  static_assert(sizeof(GeneralResult) <= 147'456);
  if (num_rows <= 0 || keys.empty() || keys.size() > static_cast<std::size_t>(kExactMaxKeys) ||
      program.num_terms <= 0 || program.num_terms > kExactMaxTerms) {
    return std::nullopt;
  }

  GeneralInputs in{};
  in.keys = static_cast<int32_t>(keys.size());
  in.mask = mask_ptr;
  in.tp   = program;
  for (int32_t idx = 0; idx < in.keys; ++idx) {
    auto const& kd = keys[static_cast<std::size_t>(idx)];
    int32_t const k = static_cast<int32_t>(kd.kind);
    if (k < 1 || k > 3 || kd.data_or_offsets == nullptr) { return std::nullopt; }
    in.kind[idx]  = k;
    in.data1[idx] = reinterpret_cast<int64_t>(kd.data_or_offsets);
    in.data2[idx] = reinterpret_cast<int64_t>(kd.string_chars);
  }

  rmm::device_buffer owned_scratch(
    d_scratch == nullptr ? sizeof(GeneralResult) : 0ULL,
    stream,
    cudf::get_current_device_resource_ref());
  if (d_scratch != nullptr && scratch_capacity < sizeof(GeneralResult)) { return std::nullopt; }
  auto* out_dev =
    static_cast<GeneralResult*>(d_scratch != nullptr ? d_scratch : owned_scratch.data());

  JNI_CUDA_TRY(cudaMemsetAsync(out_dev, 0, sizeof(GeneralResult), stream.get()));
  int32_t const grid = std::min(2'048, 1 + (num_rows - 1) / 256);
  reduce_general_kernel<<<grid, 256, 0, stream.get()>>>(in, num_rows, out_dev);
  JNI_CHECK_CUDA(stream.get());

  GeneralResult host{};
  JNI_CUDA_TRY(
    cudaMemcpyAsync(&host, out_dev, sizeof(GeneralResult), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  if (host.retry != 0U || host.active_groups > static_cast<uint32_t>(kExactGeneralMaxGroups)) {
    return std::nullopt;
  }

  std::vector<int64_t> packed;
  packed.reserve(static_cast<std::size_t>(kExactGeneralMaxGroups * (2 + 4 * program.num_terms)));
  int32_t groups_seen = 0;
  for (int32_t slot = 0; slot < kExactGeneralSlots; ++slot) {
    if (host.count[slot] == 0ULL) { continue; }
    if (groups_seen >= kExactGeneralMaxGroups || host.state[slot] < 2ULL) {
      return std::nullopt;
    }
    ++groups_seen;
    packed.push_back(static_cast<int64_t>(host.state[slot] - 2ULL));
    packed.push_back(static_cast<int64_t>(host.count[slot]));
    for (int32_t j = 0; j < program.num_terms; ++j) {
      for (int32_t k = 0; k < 3; ++k) {
        packed.push_back(static_cast<int64_t>(host.digits[j][k][slot]));
      }
      int64_t sum_bits = 0;
      std::memcpy(&sum_bits, &host.sums[j][slot], sizeof(double));
      packed.push_back(sum_bits);
    }
  }
  return packed;
}

std::optional<std::vector<ExactGroupEntry>> exact_reduce_general_table(
  cudf::table_view const& key_columns,
  cudf::table_view const& term_columns,
  cudf::column_view const* optional_mask,
  cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  int32_t const rows = key_columns.num_rows();
  if (rows <= 0 || term_columns.num_rows() != rows || key_columns.num_columns() <= 0 ||
      key_columns.num_columns() > kExactMaxKeys || term_columns.num_columns() <= 0 ||
      term_columns.num_columns() > kExactMaxTerms) {
    return std::nullopt;
  }

  std::vector<ExactGeneralKeyDesc> key_descs;
  key_descs.reserve(static_cast<std::size_t>(key_columns.num_columns()));
  for (int32_t i = 0; i < key_columns.num_columns(); ++i) {
    auto const col = key_columns.column(i);
    if (col.has_nulls()) { return std::nullopt; }
    if (col.type().id() == cudf::type_id::INT32 || col.type().id() == cudf::type_id::TIMESTAMP_DAYS) {
      key_descs.push_back(ExactGeneralKeyDesc{
        .kind            = ExactKeyKind::INT32,
        .data_or_offsets = col.data<int32_t>(),
        .string_chars    = nullptr,
      });
    } else if (col.type().id() == cudf::type_id::INT64 ||
               col.type().id() == cudf::type_id::TIMESTAMP_MICROSECONDS) {
      key_descs.push_back(ExactGeneralKeyDesc{
        .kind            = ExactKeyKind::INT64,
        .data_or_offsets = col.data<int64_t>(),
        .string_chars    = nullptr,
      });
    } else if (col.type().id() == cudf::type_id::STRING) {
      cudf::strings_column_view scv{col};
      if (scv.offsets().type().id() != cudf::type_id::INT32) { return std::nullopt; }
      key_descs.push_back(ExactGeneralKeyDesc{
        .kind            = ExactKeyKind::STRING,
        .data_or_offsets = scv.offsets().head<int32_t>() + col.offset(),
        .string_chars    = scv.chars_begin(stream),
      });
    } else {
      return std::nullopt;
    }
  }

  std::vector<double const*> term_ptrs;
  term_ptrs.reserve(static_cast<std::size_t>(term_columns.num_columns()));
  for (int32_t j = 0; j < term_columns.num_columns(); ++j) {
    auto const tcol = term_columns.column(j);
    if (tcol.type().id() != cudf::type_id::FLOAT64 || tcol.has_nulls()) { return std::nullopt; }
    term_ptrs.push_back(tcol.data<double>());
  }

  uint8_t const* mask_ptr = nullptr;
  if (optional_mask != nullptr) {
    if (optional_mask->size() != rows || optional_mask->type().id() != cudf::type_id::BOOL8 ||
        optional_mask->has_nulls()) {
      return std::nullopt;
    }
    mask_ptr = optional_mask->data<uint8_t>();
  }

  auto const prog = ExactTermProgram::identity_columns(term_ptrs);
  if (!prog.has_value()) { return std::nullopt; }

  auto const raw =
    exact_reduce_general_raw(rows, mask_ptr, key_descs, *prog, nullptr, 0, stream);
  if (!raw.has_value()) { return std::nullopt; }
  return unpack_group_entries(*raw, prog->num_terms);
}

int32_t exact_reduce_runs_raw(int32_t num_rows,
                              int64_t const* d_keys,
                              double const* d_values,
                              int64_t* d_output,
                              int64_t stride,
                              void* d_scratch,
                              std::size_t scratch_capacity,
                              cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  static_assert(sizeof(RunSegmentsState) <= 8);
  if (num_rows <= 0 || d_keys == nullptr || (d_output != nullptr && (d_values == nullptr || stride <= 0))) {
    return 0;
  }

  rmm::device_buffer owned_scratch(
    d_scratch == nullptr ? sizeof(RunSegmentsState) : 0ULL,
    stream,
    cudf::get_current_device_resource_ref());
  if (d_scratch != nullptr && scratch_capacity < sizeof(RunSegmentsState)) { return 0; }
  auto* state =
    static_cast<RunSegmentsState*>(d_scratch != nullptr ? d_scratch : owned_scratch.data());

  JNI_CUDA_TRY(cudaMemsetAsync(state, 0, sizeof(RunSegmentsState), stream.get()));
  int32_t const blocks = 1 + (num_rows - 1) / 256;
  if (d_output == nullptr) {
    check_runs_kernel<<<blocks, 256, 0, stream.get()>>>(d_keys, num_rows, state);
  } else {
    sum_runs_kernel<<<blocks, 256, 0, stream.get()>>>(
      d_keys, d_values, num_rows, state, d_output, stride);
  }
  JNI_CHECK_CUDA(stream.get());

  RunSegmentsState host{};
  JNI_CUDA_TRY(
    cudaMemcpyAsync(&host, state, sizeof(RunSegmentsState), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return host.invalid != 0 ? 0 : host.count;
}

int32_t exact_reduce_runs2_raw(int32_t num_rows,
                               int64_t const* d_keys0,
                               int64_t const* d_keys1,
                               double const* d_values,
                               int64_t* d_output,
                               int64_t stride,
                               void* d_scratch,
                               std::size_t scratch_capacity,
                               cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  static_assert(sizeof(RunSegmentsState) <= 8);
  if (num_rows <= 0 || d_keys0 == nullptr || d_keys1 == nullptr ||
      (d_output != nullptr && (d_values == nullptr || stride <= 0))) {
    return 0;
  }

  rmm::device_buffer owned_scratch(
    d_scratch == nullptr ? sizeof(RunSegmentsState) : 0ULL,
    stream,
    cudf::get_current_device_resource_ref());
  if (d_scratch != nullptr && scratch_capacity < sizeof(RunSegmentsState)) { return 0; }
  auto* state =
    static_cast<RunSegmentsState*>(d_scratch != nullptr ? d_scratch : owned_scratch.data());

  JNI_CUDA_TRY(cudaMemsetAsync(state, 0, sizeof(RunSegmentsState), stream.get()));
  int32_t const blocks = 1 + (num_rows - 1) / 256;
  if (d_output == nullptr) {
    check_runs2_kernel<<<blocks, 256, 0, stream.get()>>>(d_keys0, d_keys1, num_rows, state);
  } else {
    sum_runs2_kernel<<<blocks, 256, 0, stream.get()>>>(
      d_keys0, d_keys1, d_values, num_rows, state, d_output, stride);
  }
  JNI_CHECK_CUDA(stream.get());

  RunSegmentsState host{};
  JNI_CUDA_TRY(
    cudaMemcpyAsync(&host, state, sizeof(RunSegmentsState), cudaMemcpyDeviceToHost, stream.get()));
  stream.sync();
  return host.invalid != 0 ? 0 : host.count;
}

void exact_filter_ranges_raw(int32_t num_rows,
                             std::span<RangeFilterDescriptor const> descriptors,
                             int8_t* d_output_mask,
                             cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  run_filter_program<kExactRangeMaxTerms>(num_rows, descriptors, d_output_mask, stream);
}

void exact_filter_predicate_tree_raw(int32_t num_rows,
                                     std::span<RangeFilterDescriptor const> descriptors,
                                     int8_t* d_output_mask,
                                     cuda::stream_ref stream)
{
  SRJ_FUNC_RANGE();
  run_filter_program<kExactPredicateMaxOps>(num_rows, descriptors, d_output_mask, stream);
}

std::unique_ptr<cudf::column> exact_filter_predicate_tree(
  int32_t num_rows,
  std::span<RangeFilterDescriptor const> descriptors,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  if (num_rows == 0) { return cudf::make_empty_column(cudf::type_id::BOOL8); }
  auto mask_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::BOOL8}, num_rows, cudf::mask_state::UNALLOCATED, stream, mr);
  run_filter_program<kExactPredicateMaxOps>(
    num_rows, descriptors, mask_col->mutable_view().data<int8_t>(), stream);
  return mask_col;
}

}  // namespace cudf_spark

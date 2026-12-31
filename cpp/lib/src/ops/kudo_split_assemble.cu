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

#include <cudf_spark/ops/kudo_split_assemble.hpp>

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/structs/structs_column_view.hpp>
#include <cudf/utilities/bit.hpp>
#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/traits.hpp>

#include <cub/device/device_scan.cuh>
#include <cuda/atomic>
#include <cuda/std/bit>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cudf_spark {

namespace {

constexpr std::size_t kSectionPad = 4ULL;
constexpr std::size_t kSliceAlign = 64ULL;

struct KudoPartitionHeader {
  uint32_t magic_number;
  uint32_t row_index;
  uint32_t num_rows;
  uint32_t validity_size;
  uint32_t offset_size;
  uint32_t total_size;
  uint32_t num_flattened_columns;
};

static_assert(sizeof(KudoPartitionHeader) == 28);

__host__ __device__ constexpr std::size_t align_up(std::size_t val, std::size_t alignment) noexcept
{
  return (val + alignment - 1ULL) & ~(alignment - 1ULL);
}

__host__ __device__ constexpr std::size_t per_partition_meta_bytes(std::size_t num_cols) noexcept
{
  return sizeof(KudoPartitionHeader) + (num_cols + 7ULL) / 8ULL;
}

__host__ __device__ constexpr bool is_fixed_point_type(cudf::type_id id) noexcept
{
  return id == cudf::type_id::DECIMAL32 || id == cudf::type_id::DECIMAL64 ||
         id == cudf::type_id::DECIMAL128;
}

std::size_t fixed_elem_bytes(cudf::type_id id)
{
  if (id == cudf::type_id::STRUCT || id == cudf::type_id::LIST || id == cudf::type_id::STRING) {
    return 0ULL;
  }
  return cudf::size_of(cudf::data_type{id});
}

struct FlatSrcColDesc {
  cudf::type_id type{cudf::type_id::EMPTY};
  int32_t parent_list_col{-1};
  cudf::size_type col_offset{0};
  std::size_t elem_bytes{0};
  uint8_t const* data_ptr{nullptr};
  int32_t const* offsets_ptr{nullptr};
  cudf::bitmask_type const* null_mask{nullptr};
  bool include_validity{false};
};

void flatten_source_columns(cudf::column_view const& col,
                            int32_t parent_list_col,
                            cudf::size_type inherited_struct_offset,
                            cuda::stream_ref stream,
                            std::vector<FlatSrcColDesc>& out,
                            KudoTableMetadata& meta)
{
  int32_t const my_idx         = static_cast<int32_t>(out.size());
  cudf::type_id const tid      = col.type().id();
  cudf::size_type const eff_off = col.offset() + inherited_struct_offset;
  bool const has_null_buf      = col.nullable() && col.size() > 0 && col.null_mask() != nullptr;

  FlatSrcColDesc desc{};
  desc.type             = tid;
  desc.parent_list_col  = parent_list_col;
  desc.col_offset       = eff_off;
  desc.elem_bytes       = fixed_elem_bytes(tid);
  desc.null_mask        = col.null_mask();
  desc.include_validity = has_null_buf;

  if (tid == cudf::type_id::STRUCT) {
    meta.columns.push_back(KudoColumnInfo{tid, col.num_children()});
    out.push_back(desc);
    for (cudf::size_type i = 0; i < col.num_children(); ++i) {
      flatten_source_columns(col.child(i), parent_list_col, eff_off, stream, out, meta);
    }
  } else if (tid == cudf::type_id::LIST) {
    JNI_EXPECTS(col.num_children() == 2, "Malformed LIST column in kudo_split");
    cudf::lists_column_view lcv{col};
    desc.offsets_ptr =
      col.size() > 0 ? lcv.offsets().head<int32_t>() : nullptr;
    meta.columns.push_back(KudoColumnInfo{tid, 1});
    out.push_back(desc);
    flatten_source_columns(lcv.child(), my_idx, 0, stream, out, meta);
  } else if (tid == cudf::type_id::STRING) {
    if (col.num_children() > 0 && col.size() > 0) {
      cudf::strings_column_view scv{col};
      JNI_EXPECTS(scv.offsets().type().id() == cudf::type_id::INT32,
                  "Kudo wire format requires 32-bit STRING offsets");
      desc.offsets_ptr = scv.offsets().head<int32_t>();
      desc.data_ptr    = reinterpret_cast<uint8_t const*>(scv.chars_begin(stream));
    }
    meta.columns.push_back(KudoColumnInfo{tid, 0});
    out.push_back(desc);
  } else {
    JNI_EXPECTS(cudf::is_fixed_width(col.type()),
                "Unsupported column type in kudo_split",
                std::invalid_argument);
    desc.data_ptr = col.head<uint8_t>();
    cudf::size_type const param = is_fixed_point_type(tid) ? col.type().scale() : 0;
    meta.columns.push_back(KudoColumnInfo{tid, param});
    out.push_back(desc);
  }
}

struct SplitColInstance {
  cudf::size_type logical_row_start{0};
  cudf::size_type num_rows{0};
  cudf::size_type char_start{0};
  cudf::size_type num_chars{0};
  std::size_t validity_bytes{0};
  std::size_t offsets_bytes{0};
  std::size_t data_bytes{0};
  std::size_t dst_validity_rel{0};
  std::size_t dst_offsets_rel{0};
  std::size_t dst_data_rel{0};
  bool has_validity{false};
};

struct SplitPartSummary {
  cudf::size_type row_start{0};
  cudf::size_type num_rows{0};
  std::size_t validity_padded{0};
  std::size_t offsets_padded{0};
  std::size_t data_padded{0};
  std::size_t total_frame_bytes{0};
};

__global__ void plan_kudo_split_kernel(FlatSrcColDesc const* cols,
                                       int32_t num_cols,
                                       cudf::size_type const* split_bounds,
                                       int32_t num_parts,
                                       SplitColInstance* instances,
                                       SplitPartSummary* summaries)
{
  int32_t const p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (p >= num_parts) { return; }

  cudf::size_type const root_start = split_bounds[p];
  cudf::size_type const root_end   = split_bounds[p + 1];
  std::size_t const meta_bytes     = per_partition_meta_bytes(static_cast<std::size_t>(num_cols));

  std::size_t val_cursor = 0ULL;
  std::size_t off_cursor = 0ULL;
  std::size_t dat_cursor = 0ULL;

  SplitColInstance* p_inst = instances + static_cast<std::size_t>(p) * num_cols;
  for (int32_t c = 0; c < num_cols; ++c) {
    FlatSrcColDesc const& sc = cols[c];
    cudf::size_type r_start  = root_start;
    cudf::size_type r_end    = root_end;
    if (sc.parent_list_col >= 0) {
      SplitColInstance const& p_list = p_inst[sc.parent_list_col];
      FlatSrcColDesc const& lcol     = cols[sc.parent_list_col];
      if (p_list.num_rows > 0 && lcol.offsets_ptr != nullptr) {
        cudf::size_type const off_base = lcol.col_offset + p_list.logical_row_start;
        r_start                        = lcol.offsets_ptr[off_base];
        r_end                          = lcol.offsets_ptr[off_base + p_list.num_rows];
      } else {
        r_start = 0;
        r_end   = 0;
      }
    }

    cudf::size_type const nrows = r_end - r_start;
    SplitColInstance inst{};
    inst.logical_row_start = r_start;
    inst.num_rows          = nrows;
    inst.has_validity      = sc.include_validity && (nrows > 0);

    if (inst.has_validity) {
      // Kudo header stores root_start for root columns and child r_start for list children;
      // bit offset inside the serialized validity byte is (logical_row_start % 8).
      inst.validity_bytes   = static_cast<std::size_t>((nrows + (r_start % 8) + 7) / 8);
      inst.dst_validity_rel = val_cursor;
      val_cursor += inst.validity_bytes;
    }

    if ((sc.type == cudf::type_id::STRING || sc.type == cudf::type_id::LIST) && nrows > 0 &&
        sc.offsets_ptr != nullptr) {
      inst.offsets_bytes   = static_cast<std::size_t>(nrows + 1) * sizeof(int32_t);
      inst.dst_offsets_rel = off_cursor;
      off_cursor += inst.offsets_bytes;
    }

    if (sc.type == cudf::type_id::STRING) {
      if (nrows > 0 && sc.offsets_ptr != nullptr) {
        cudf::size_type const off_base = sc.col_offset + r_start;
        inst.char_start                = sc.offsets_ptr[off_base];
        inst.num_chars                 = sc.offsets_ptr[off_base + nrows] - inst.char_start;
        inst.data_bytes                = static_cast<std::size_t>(inst.num_chars);
      }
      inst.dst_data_rel = dat_cursor;
      dat_cursor += inst.data_bytes;
    } else if (sc.elem_bytes > 0) {
      inst.data_bytes   = static_cast<std::size_t>(nrows) * sc.elem_bytes;
      inst.dst_data_rel = dat_cursor;
      dat_cursor += inst.data_bytes;
    }

    p_inst[c] = inst;
  }

  std::size_t const val_begin = meta_bytes;
  std::size_t const off_begin = align_up(val_begin + val_cursor, kSectionPad);
  std::size_t const dat_begin = align_up(off_begin + off_cursor, kSectionPad);
  std::size_t const dat_end   = align_up(dat_begin + dat_cursor, kSectionPad);

  SplitPartSummary sum{};
  sum.row_start         = root_start;
  sum.num_rows          = root_end - root_start;
  sum.validity_padded   = off_begin - val_begin;
  sum.offsets_padded    = dat_begin - off_begin;
  sum.data_padded       = dat_end - dat_begin;
  sum.total_frame_bytes = dat_end;
  summaries[p]          = sum;
}

__global__ void write_kudo_headers_kernel(uint8_t* dst_base,
                                          std::size_t const* part_offsets,
                                          SplitPartSummary const* summaries,
                                          SplitColInstance const* instances,
                                          int32_t num_parts,
                                          int32_t num_cols)
{
  int32_t const p = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (p >= num_parts) { return; }

  uint8_t* frame              = dst_base + part_offsets[p];
  auto* hdr                   = reinterpret_cast<KudoPartitionHeader*>(frame);
  SplitPartSummary const& sum = summaries[p];

  hdr->magic_number = cuda::std::byteswap(kKudoMagicNumber);
  hdr->row_index    = cuda::std::byteswap(static_cast<uint32_t>(sum.row_start));
  hdr->num_rows     = cuda::std::byteswap(static_cast<uint32_t>(sum.num_rows));
  hdr->validity_size = cuda::std::byteswap(static_cast<uint32_t>(sum.validity_padded));
  hdr->offset_size   = cuda::std::byteswap(static_cast<uint32_t>(sum.offsets_padded));
  hdr->total_size    = cuda::std::byteswap(
    static_cast<uint32_t>(sum.validity_padded + sum.offsets_padded + sum.data_padded));
  hdr->num_flattened_columns = cuda::std::byteswap(static_cast<uint32_t>(num_cols));

  uint8_t* hv_bytes               = frame + sizeof(KudoPartitionHeader);
  SplitColInstance const* p_inst  = instances + static_cast<std::size_t>(p) * num_cols;
  int32_t const num_hv_bytes      = (num_cols + 7) / 8;
  for (int32_t bi = 0; bi < num_hv_bytes; ++bi) {
    uint8_t byte_val = 0U;
    for (int32_t bit = 0; bit < 8; ++bit) {
      int32_t const col_idx = bi * 8 + bit;
      if (col_idx < num_cols && p_inst[col_idx].has_validity) {
        byte_val |= static_cast<uint8_t>(1U << bit);
      }
    }
    hv_bytes[bi] = byte_val;
  }
}

__global__ void write_kudo_payload_kernel(uint8_t* dst_base,
                                          std::size_t const* part_offsets,
                                          SplitPartSummary const* summaries,
                                          FlatSrcColDesc const* cols,
                                          SplitColInstance const* instances,
                                          int32_t num_parts,
                                          int32_t num_cols)
{
  int32_t const pair_idx = static_cast<int32_t>(blockIdx.x);
  if (pair_idx >= num_parts * num_cols) { return; }
  int32_t const p = pair_idx / num_cols;
  int32_t const c = pair_idx % num_cols;

  FlatSrcColDesc const& sc       = cols[c];
  SplitColInstance const& inst   = instances[pair_idx];
  SplitPartSummary const& sum    = summaries[p];
  std::size_t const meta_bytes   = per_partition_meta_bytes(static_cast<std::size_t>(num_cols));
  uint8_t* frame                 = dst_base + part_offsets[p];
  uint8_t* val_section           = frame + meta_bytes;
  uint8_t* off_section           = val_section + sum.validity_padded;
  uint8_t* dat_section           = off_section + sum.offsets_padded;

  // 1. Validity bytes (supporting arbitrary sliced col_offset!)
  if (inst.has_validity && inst.validity_bytes > 0) {
    uint8_t* dst_val          = val_section + inst.dst_validity_rel;
    int32_t const bit_lead    = inst.logical_row_start % 8;
    cudf::size_type const src_row0 = sc.col_offset + inst.logical_row_start;
    if (sc.col_offset % 8 == 0) {
      auto const* raw_mask = reinterpret_cast<uint8_t const*>(sc.null_mask) + (src_row0 / 8);
      for (std::size_t b = threadIdx.x; b < inst.validity_bytes; b += blockDim.x) {
        dst_val[b] = raw_mask[b];
      }
    } else {
      for (std::size_t b = threadIdx.x; b < inst.validity_bytes; b += blockDim.x) {
        uint8_t out_byte = 0U;
        for (int32_t bit = 0; bit < 8; ++bit) {
          int64_t const rel = static_cast<int64_t>(b * 8ULL) + bit - bit_lead;
          if (rel >= 0 && rel < inst.num_rows) {
            if (cudf::bit_is_set(sc.null_mask, src_row0 + static_cast<cudf::size_type>(rel))) {
              out_byte |= static_cast<uint8_t>(1U << bit);
            }
          }
        }
        dst_val[b] = out_byte;
      }
    }
  }

  // 2. Offsets (int32_t, nrows + 1)
  if (inst.offsets_bytes > 0 && sc.offsets_ptr != nullptr) {
    auto* dst_off                  = reinterpret_cast<int32_t*>(off_section + inst.dst_offsets_rel);
    cudf::size_type const src_base = sc.col_offset + inst.logical_row_start;
    int32_t const count            = inst.num_rows + 1;
    for (int32_t idx = static_cast<int32_t>(threadIdx.x); idx < count;
         idx += static_cast<int32_t>(blockDim.x)) {
      dst_off[idx] = sc.offsets_ptr[src_base + idx];
    }
  }

  // 3. Data bytes
  if (inst.data_bytes > 0 && sc.data_ptr != nullptr) {
    uint8_t* dst_dat = dat_section + inst.dst_data_rel;
    uint8_t const* src_dat =
      sc.type == cudf::type_id::STRING
        ? (sc.data_ptr + static_cast<std::size_t>(inst.char_start))
        : (sc.data_ptr +
           static_cast<std::size_t>(sc.col_offset + inst.logical_row_start) * sc.elem_bytes);

    if (((reinterpret_cast<std::uintptr_t>(src_dat) | reinterpret_cast<std::uintptr_t>(dst_dat)) &
         3U) == 0U &&
        (inst.data_bytes & 3ULL) == 0ULL) {
      std::size_t const words = inst.data_bytes / 4ULL;
      auto const* s32         = reinterpret_cast<uint32_t const*>(src_dat);
      auto* d32               = reinterpret_cast<uint32_t*>(dst_dat);
      for (std::size_t w = threadIdx.x; w < words; w += blockDim.x) {
        d32[w] = s32[w];
      }
    } else {
      for (std::size_t b = threadIdx.x; b < inst.data_bytes; b += blockDim.x) {
        dst_dat[b] = src_dat[b];
      }
    }
  }
}

// ============================================================================
// Multi-Frame Zero-Extra-Concat Assemble Structures & Kernels
// ============================================================================

struct DeviceColSchema {
  cudf::type_id type{cudf::type_id::EMPTY};
  int32_t parent_list_col{-1};
  std::size_t elem_bytes{0};
};

struct FrameColInstance {
  cudf::size_type num_rows{0};
  cudf::size_type src_row_index{0};
  cudf::size_type num_chars{0};
  cudf::size_type child_num_rows{0};
  cudf::size_type child_src_row_index{0};
  cudf::size_type dst_row_offset{0};
  std::size_t dst_data_byte_offset{0};
  uint8_t const* validity_src{nullptr};
  int32_t const* offsets_src{nullptr};
  uint8_t const* data_src{nullptr};
  std::size_t data_bytes{0};
  bool has_validity{false};
};

struct AssembledColSummary {
  cudf::size_type total_rows{0};
  std::size_t total_data_bytes{0};
  cudf::size_type null_count{0};
  bool has_validity{false};
};

int32_t build_schema_parent_links(std::span<KudoColumnInfo const> cols,
                                  int32_t col_idx,
                                  int32_t parent_list,
                                  std::vector<DeviceColSchema>& out)
{
  auto const& info = cols[static_cast<std::size_t>(col_idx)];
  out[static_cast<std::size_t>(col_idx)] = DeviceColSchema{
    .type            = info.type,
    .parent_list_col = parent_list,
    .elem_bytes      = fixed_elem_bytes(info.type),
  };
  int32_t next = col_idx + 1;
  if (info.type == cudf::type_id::STRUCT) {
    for (cudf::size_type i = 0; i < info.num_children(); ++i) {
      next = build_schema_parent_links(cols, next, parent_list, out);
    }
  } else if (info.type == cudf::type_id::LIST) {
    next = build_schema_parent_links(cols, next, col_idx, out);
  }
  return next;
}

__global__ void inspect_kudo_frames_kernel(uint8_t const* const* frame_ptrs,
                                           std::size_t const* frame_sizes,
                                           int32_t num_frames,
                                           DeviceColSchema const* schema,
                                           int32_t num_cols,
                                           FrameColInstance* instances,
                                           int32_t* bad_frame_flag)
{
  int32_t const f = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (f >= num_frames) { return; }

  cuda::atomic_ref<int32_t, cuda::thread_scope_device> bad_ref{*bad_frame_flag};
  uint8_t const* frame    = frame_ptrs[f];
  std::size_t const fsize = frame_sizes[f];
  std::size_t const meta  = per_partition_meta_bytes(static_cast<std::size_t>(num_cols));

  if (fsize == 0ULL) {
    // Empty 0-byte frame represents 0 rows across all columns.
    for (int32_t c = 0; c < num_cols; ++c) {
      instances[static_cast<std::size_t>(c) * num_frames + f] = FrameColInstance{};
    }
    return;
  }

  if (frame == nullptr || fsize < meta) {
    bad_ref.store(1, cuda::memory_order_relaxed);
    return;
  }

  auto const* hdr            = reinterpret_cast<KudoPartitionHeader const*>(frame);
  uint32_t const magic       = cuda::std::byteswap(hdr->magic_number);
  uint32_t const base_row_ix = cuda::std::byteswap(hdr->row_index);
  uint32_t const base_rows   = cuda::std::byteswap(hdr->num_rows);
  uint32_t const val_sz      = cuda::std::byteswap(hdr->validity_size);
  uint32_t const off_sz      = cuda::std::byteswap(hdr->offset_size);
  uint32_t const tot_sz      = cuda::std::byteswap(hdr->total_size);
  uint32_t const hdr_cols    = cuda::std::byteswap(hdr->num_flattened_columns);

  if (magic != kKudoMagicNumber || static_cast<int32_t>(hdr_cols) != num_cols ||
      meta + static_cast<std::size_t>(tot_sz) > fsize ||
      static_cast<std::size_t>(val_sz) + static_cast<std::size_t>(off_sz) > tot_sz) {
    bad_ref.store(1, cuda::memory_order_relaxed);
    return;
  }

  uint8_t const* hv_bits     = frame + sizeof(KudoPartitionHeader);
  uint8_t const* val_cur     = frame + meta;
  auto const* off_cur        = reinterpret_cast<int32_t const*>(val_cur + val_sz);
  uint8_t const* dat_cur     = val_cur + val_sz + off_sz;

  for (int32_t c = 0; c < num_cols; ++c) {
    DeviceColSchema const& sc = schema[c];
    FrameColInstance inst{};
    bool const hv_bit = ((hv_bits[c / 8] >> (c % 8)) & 1U) != 0U;

    if (sc.parent_list_col < 0) {
      inst.num_rows      = static_cast<cudf::size_type>(base_rows);
      inst.src_row_index = static_cast<cudf::size_type>(base_row_ix);
    } else {
      FrameColInstance const& plist =
        instances[static_cast<std::size_t>(sc.parent_list_col) * num_frames + f];
      inst.num_rows      = plist.child_num_rows;
      inst.src_row_index = plist.child_src_row_index;
    }

    inst.has_validity = hv_bit && (inst.num_rows > 0);
    if (inst.has_validity) {
      std::size_t const vbytes =
        static_cast<std::size_t>((inst.num_rows + (inst.src_row_index % 8) + 7) / 8);
      inst.validity_src = val_cur;
      val_cur += vbytes;
    }

    if (sc.type == cudf::type_id::STRING) {
      if (inst.num_rows > 0) {
        inst.offsets_src = off_cur;
        inst.num_chars   = off_cur[inst.num_rows] - off_cur[0];
        off_cur += (inst.num_rows + 1);
        inst.data_src   = dat_cur;
        inst.data_bytes = static_cast<std::size_t>(inst.num_chars);
        dat_cur += inst.data_bytes;
      }
    } else if (sc.type == cudf::type_id::LIST) {
      if (inst.num_rows > 0) {
        inst.offsets_src         = off_cur;
        inst.child_src_row_index = off_cur[0];
        inst.child_num_rows      = off_cur[inst.num_rows] - off_cur[0];
        off_cur += (inst.num_rows + 1);
      } else {
        inst.child_src_row_index = inst.src_row_index;
        inst.child_num_rows      = 0;
      }
    } else if (sc.elem_bytes > 0 && inst.num_rows > 0) {
      inst.data_src   = dat_cur;
      inst.data_bytes = static_cast<std::size_t>(inst.num_rows) * sc.elem_bytes;
      dat_cur += inst.data_bytes;
    }

    // Stored in column-major order [col][frame] for coalesced per-column scan & binary search!
    instances[static_cast<std::size_t>(c) * num_frames + f] = inst;
  }
}

__global__ void scan_column_instances_kernel(FrameColInstance* instances,
                                             int32_t num_frames,
                                             int32_t num_cols,
                                             AssembledColSummary* summaries)
{
  int32_t const c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (c >= num_cols) { return; }

  FrameColInstance* col_insts = instances + static_cast<std::size_t>(c) * num_frames;
  cudf::size_type row_acc     = 0;
  std::size_t byte_acc        = 0ULL;
  bool any_validity           = false;

  for (int32_t f = 0; f < num_frames; ++f) {
    col_insts[f].dst_row_offset       = row_acc;
    col_insts[f].dst_data_byte_offset = byte_acc;
    row_acc += col_insts[f].num_rows;
    byte_acc += col_insts[f].data_bytes;
    any_validity = any_validity || col_insts[f].has_validity;
  }

  AssembledColSummary sum{};
  sum.total_rows       = row_acc;
  sum.total_data_bytes = byte_acc;
  sum.null_count       = 0;
  sum.has_validity     = any_validity;
  summaries[c]         = sum;
}

__device__ int32_t find_instance_for_row(FrameColInstance const* col_insts,
                                         int32_t num_frames,
                                         cudf::size_type target_row)
{
  int32_t lo = 0;
  int32_t hi = num_frames - 1;
  while (lo <= hi) {
    int32_t const mid         = (lo + hi) / 2;
    cudf::size_type const beg = col_insts[mid].dst_row_offset;
    cudf::size_type const end = beg + col_insts[mid].num_rows;
    if (target_row < beg) {
      hi = mid - 1;
    } else if (target_row >= end) {
      lo = mid + 1;
    } else {
      return mid;
    }
  }
  return 0;
}

__global__ void assemble_validity_words_kernel(FrameColInstance const* col_insts,
                                               int32_t num_frames,
                                               cudf::size_type total_rows,
                                               cudf::bitmask_type* dst_mask,
                                               cudf::size_type* out_null_count)
{
  int32_t const word_idx = static_cast<int32_t>(blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32);
  int32_t const lane     = static_cast<int32_t>(threadIdx.x & 31U);
  int32_t const num_words = (total_rows + 31) / 32;
  if (word_idx >= num_words) { return; }

  cudf::size_type const row = word_idx * 32 + lane;
  bool is_valid             = false;
  if (row < total_rows) {
    int32_t const f              = find_instance_for_row(col_insts, num_frames, row);
    FrameColInstance const& inst = col_insts[f];
    if (!inst.has_validity) {
      is_valid = true;
    } else {
      int32_t const bit_pos =
        (inst.src_row_index % 8) + (row - inst.dst_row_offset);
      is_valid = ((inst.validity_src[bit_pos / 8] >> (bit_pos % 8)) & 1U) != 0U;
    }
  }

  uint32_t const mask_word = __ballot_sync(0xFFFF'FFFFU, is_valid);
  if (lane == 0) {
    dst_mask[word_idx] = mask_word;
    int32_t const valid_lanes_in_word =
      min(32, static_cast<int32_t>(total_rows) - word_idx * 32);
    int32_t const nulls_in_word =
      valid_lanes_in_word - cuda::std::popcount(mask_word);
    if (nulls_in_word > 0) {
      cuda::atomic_ref<cudf::size_type, cuda::thread_scope_device>{*out_null_count}.fetch_add(
        nulls_in_word, cuda::memory_order_relaxed);
    }
  }
}

__global__ void assemble_offsets_kernel(FrameColInstance const* col_insts,
                                        FrameColInstance const* child_or_self_insts,
                                        bool is_list,
                                        int32_t num_frames,
                                        cudf::size_type total_rows,
                                        cudf::size_type terminal_offset,
                                        int32_t* dst_offsets)
{
  cudf::size_type const row =
    static_cast<cudf::size_type>(blockIdx.x * blockDim.x + threadIdx.x);
  if (row > total_rows) { return; }
  if (row == total_rows) {
    dst_offsets[total_rows] = terminal_offset;
    return;
  }

  int32_t const f              = find_instance_for_row(col_insts, num_frames, row);
  FrameColInstance const& inst = col_insts[f];
  int32_t const local_row      = row - inst.dst_row_offset;
  int32_t const rel_off        = inst.offsets_src[local_row] - inst.offsets_src[0];
  int32_t const base_off =
    is_list ? child_or_self_insts[f].dst_row_offset
            : static_cast<int32_t>(inst.dst_data_byte_offset);
  dst_offsets[row] = base_off + rel_off;
}

__global__ void assemble_data_chunks_kernel(FrameColInstance const* instances,
                                            uint8_t* const* col_data_bases,
                                            int32_t num_frames,
                                            int32_t num_cols)
{
  int32_t const idx = static_cast<int32_t>(blockIdx.x);
  if (idx >= num_cols * num_frames) { return; }
  int32_t const c = idx / num_frames;
  uint8_t* base   = col_data_bases[c];
  if (base == nullptr) { return; }

  FrameColInstance const& inst = instances[idx];
  if (inst.data_bytes == 0ULL || inst.data_src == nullptr) { return; }

  uint8_t* dst       = base + inst.dst_data_byte_offset;
  uint8_t const* src = inst.data_src;

  if (((reinterpret_cast<std::uintptr_t>(src) | reinterpret_cast<std::uintptr_t>(dst)) & 3U) ==
        0U &&
      (inst.data_bytes & 3ULL) == 0ULL) {
    std::size_t const words = inst.data_bytes / 4ULL;
    auto const* s32         = reinterpret_cast<uint32_t const*>(src);
    auto* d32               = reinterpret_cast<uint32_t*>(dst);
    for (std::size_t w = threadIdx.x; w < words; w += blockDim.x) {
      d32[w] = s32[w];
    }
  } else {
    for (std::size_t b = threadIdx.x; b < inst.data_bytes; b += blockDim.x) {
      dst[b] = src[b];
    }
  }
}

std::pair<std::size_t, std::unique_ptr<cudf::column_view>> build_assembled_column_view(
  std::span<KudoColumnInfo const> meta_cols,
  std::span<AssembledColSummary const> summaries,
  std::span<KudoBufferSlice const> slices,
  std::size_t col_idx)
{
  auto const& mcol      = meta_cols[col_idx];
  auto const& sum       = summaries[col_idx];
  auto const& val_slice = slices[col_idx * 3ULL];
  auto const& off_slice = slices[col_idx * 3ULL + 1ULL];
  auto const& dat_slice = slices[col_idx * 3ULL + 2ULL];

  auto const* mask_ptr =
    sum.has_validity ? reinterpret_cast<cudf::bitmask_type const*>(val_slice.data) : nullptr;
  cudf::size_type const ncount = sum.has_validity ? sum.null_count : 0;

  if (mcol.type == cudf::type_id::STRUCT) {
    std::vector<cudf::column_view> children;
    children.reserve(static_cast<std::size_t>(mcol.num_children()));
    std::size_t next = col_idx + 1ULL;
    for (cudf::size_type i = 0; i < mcol.num_children(); ++i) {
      auto [next_after, child_cv] =
        build_assembled_column_view(meta_cols, summaries, slices, next);
      children.push_back(*child_cv);
      next = next_after;
    }
    return {next,
            std::make_unique<cudf::column_view>(cudf::data_type{cudf::type_id::STRUCT},
                                                sum.total_rows,
                                                nullptr,
                                                mask_ptr,
                                                ncount,
                                                0,
                                                std::move(children))};
  }

  if (mcol.type == cudf::type_id::LIST) {
    auto [next_after, child_cv] =
      build_assembled_column_view(meta_cols, summaries, slices, col_idx + 1ULL);
    std::vector<cudf::column_view> children;
    children.reserve(2);
    children.emplace_back(cudf::data_type{cudf::type_id::INT32},
                          sum.total_rows + 1,
                          static_cast<void const*>(off_slice.data),
                          nullptr,
                          0);
    children.push_back(*child_cv);
    return {next_after,
            std::make_unique<cudf::column_view>(cudf::data_type{cudf::type_id::LIST},
                                                sum.total_rows,
                                                nullptr,
                                                mask_ptr,
                                                ncount,
                                                0,
                                                std::move(children))};
  }

  if (mcol.type == cudf::type_id::STRING) {
    std::vector<cudf::column_view> children;
    children.emplace_back(cudf::data_type{cudf::type_id::INT32},
                          sum.total_rows + 1,
                          static_cast<void const*>(off_slice.data),
                          nullptr,
                          0);
    return {col_idx + 1ULL,
            std::make_unique<cudf::column_view>(cudf::data_type{cudf::type_id::STRING},
                                                sum.total_rows,
                                                static_cast<void const*>(dat_slice.data),
                                                mask_ptr,
                                                ncount,
                                                0,
                                                std::move(children))};
  }

  int32_t const scale = mcol.is_fixed_point() ? mcol.scale() : 0;
  cudf::data_type const dtype{mcol.type, scale};
  return {col_idx + 1ULL,
          std::make_unique<cudf::column_view>(
            dtype,
            sum.total_rows,
            dat_slice.size > 0ULL ? static_cast<void const*>(dat_slice.data) : nullptr,
            mask_ptr,
            ncount)};
}

KudoAssembleResult build_empty_assembled_table(KudoTableMetadata const& metadata,
                                               cuda::stream_ref stream,
                                               cuda::mr::device_resource_ref mr)
{
  std::size_t const num_cols = metadata.columns.size();
  std::vector<AssembledColSummary> summaries(num_cols);
  std::vector<KudoBufferSlice> slices(num_cols * 3ULL);

  std::size_t total_bytes = 0ULL;
  for (std::size_t c = 0; c < num_cols; ++c) {
    auto const tid = metadata.columns[c].type;
    if (tid == cudf::type_id::STRING || tid == cudf::type_id::LIST) {
      std::size_t const off_sz    = align_up(sizeof(int32_t), kSliceAlign);
      slices[c * 3ULL + 1ULL].size   = off_sz;
      slices[c * 3ULL + 1ULL].offset = total_bytes;
      total_bytes += off_sz;
    }
  }

  rmm::device_buffer shared_buf(total_bytes, stream, mr);
  if (total_bytes > 0ULL) {
    JNI_CUDA_TRY(cudaMemsetAsync(shared_buf.data(), 0, total_bytes, stream.get()));
  }
  auto* base = static_cast<uint8_t*>(shared_buf.data());
  for (auto& sl : slices) {
    if (sl.size > 0ULL) { sl.data = base + sl.offset; }
  }

  KudoAssembleResult res{};
  res.shared_buffer = std::move(shared_buf);
  res.buffer_slices = std::move(slices);

  std::size_t col_idx = 0ULL;
  while (col_idx < num_cols) {
    auto [next_idx, cv] =
      build_assembled_column_view(metadata.columns, summaries, res.buffer_slices, col_idx);
    res.column_views.push_back(std::move(cv));
    col_idx = next_idx;
  }
  stream.sync();
  return res;
}

}  // namespace

bool KudoColumnInfo::is_fixed_point() const noexcept { return is_fixed_point_type(type); }

cudf::size_type KudoColumnInfo::num_children() const noexcept
{
  return is_fixed_point() ? 0 : param;
}

cudf::size_type KudoColumnInfo::scale() const noexcept
{
  return is_fixed_point() ? param : 0;
}

KudoTableMetadata KudoTableMetadata::from_table(cudf::table_view const& table)
{
  std::vector<FlatSrcColDesc> dummy;
  KudoTableMetadata meta{};
  for (cudf::size_type i = 0; i < table.num_columns(); ++i) {
    flatten_source_columns(table.column(i), -1, 0, cudf::get_default_stream(), dummy, meta);
  }
  return meta;
}

KudoTableMetadata KudoTableMetadata::from_flattened(std::span<int32_t const> num_children,
                                                    std::span<int32_t const> type_ids,
                                                    std::span<int32_t const> scales)
{
  JNI_EXPECTS(num_children.size() == type_ids.size() && type_ids.size() == scales.size() &&
                !type_ids.empty(),
              "Invalid flattened Kudo schema arrays",
              std::invalid_argument);
  KudoTableMetadata meta{};
  meta.columns.reserve(type_ids.size());
  for (std::size_t i = 0; i < type_ids.size(); ++i) {
    auto const tid = static_cast<cudf::type_id>(type_ids[i]);
    cudf::size_type const param =
      is_fixed_point_type(tid) ? static_cast<cudf::size_type>(scales[i])
                               : static_cast<cudf::size_type>(num_children[i]);
    meta.columns.push_back(KudoColumnInfo{tid, param});
  }
  return meta;
}

cudf::device_span<uint8_t const> KudoSplitResult::partition_frame(std::size_t index) const
{
  JNI_EXPECTS(index + 1ULL < host_offsets.size() && partitions != nullptr,
              "Partition index out of range in KudoSplitResult::partition_frame",
              std::out_of_range);
  std::size_t const start = host_offsets[index];
  std::size_t const len   = host_offsets[index + 1ULL] - start;
  return cudf::device_span<uint8_t const>{
    static_cast<uint8_t const*>(partitions->data()) + start, len};
}

cudf::table_view KudoAssembleResult::view() const
{
  std::vector<cudf::column_view> cols;
  cols.reserve(column_views.size());
  for (auto const& cv : column_views) {
    cols.push_back(*cv);
  }
  return cudf::table_view{cols};
}

KudoSplitResult kudo_split(cudf::table_view const& input,
                           std::span<cudf::size_type const> splits,
                           cuda::stream_ref stream,
                           cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(input.num_columns() > 0,
              "kudo_split requires at least one column",
              std::invalid_argument);

  std::vector<FlatSrcColDesc> flat_cols;
  KudoTableMetadata meta{};
  for (cudf::size_type i = 0; i < input.num_columns(); ++i) {
    flatten_source_columns(input.column(i), -1, 0, stream, flat_cols, meta);
  }

  cudf::size_type const total_rows = input.num_rows();
  cudf::size_type prev             = 0;
  for (cudf::size_type sp : splits) {
    JNI_EXPECTS(sp >= prev && sp <= total_rows,
                "Invalid split indices in kudo_split",
                std::invalid_argument);
    prev = sp;
  }

  if (total_rows == 0) {
    KudoSplitResult empty_res{};
    empty_res.partitions = std::make_unique<rmm::device_buffer>(0, stream, mr);
    empty_res.offsets    = rmm::device_uvector<std::size_t>(1, stream, mr);
    JNI_CUDA_TRY(cudaMemsetAsync(empty_res.offsets.data(), 0, sizeof(std::size_t), stream.get()));
    empty_res.host_offsets = {0ULL};
    empty_res.metadata     = std::move(meta);
    stream.sync();
    return empty_res;
  }

  int32_t const num_parts = static_cast<int32_t>(splits.size()) + 1;
  int32_t const num_cols  = static_cast<int32_t>(flat_cols.size());
  std::vector<cudf::size_type> host_bounds(static_cast<std::size_t>(num_parts) + 1ULL);
  host_bounds[0] = 0;
  std::copy(splits.begin(), splits.end(), host_bounds.begin() + 1);
  host_bounds[static_cast<std::size_t>(num_parts)] = total_rows;

  auto temp_mr = cudf::get_current_device_resource_ref();
  std::size_t const cols_bytes =
    align_up(flat_cols.size() * sizeof(FlatSrcColDesc), kSliceAlign);
  std::size_t const bounds_bytes =
    align_up(host_bounds.size() * sizeof(cudf::size_type), kSliceAlign);
  std::vector<uint8_t> h_upload(cols_bytes + bounds_bytes, 0U);
  std::memcpy(h_upload.data(), flat_cols.data(), flat_cols.size() * sizeof(FlatSrcColDesc));
  std::memcpy(
    h_upload.data() + cols_bytes, host_bounds.data(), host_bounds.size() * sizeof(cudf::size_type));

  rmm::device_buffer d_upload(h_upload.size(), stream, temp_mr);
  JNI_CUDA_TRY(cudaMemcpyAsync(
    d_upload.data(), h_upload.data(), h_upload.size(), cudaMemcpyHostToDevice, stream.get()));

  auto const* d_cols = static_cast<FlatSrcColDesc const*>(d_upload.data());
  auto const* d_bounds =
    reinterpret_cast<cudf::size_type const*>(static_cast<uint8_t const*>(d_upload.data()) +
                                             cols_bytes);

  rmm::device_uvector<SplitColInstance> d_instances(
    static_cast<std::size_t>(num_parts) * static_cast<std::size_t>(num_cols), stream, temp_mr);
  rmm::device_uvector<SplitPartSummary> d_summaries(
    static_cast<std::size_t>(num_parts), stream, temp_mr);
  JNI_CUDA_TRY(cudaMemsetAsync(
    d_summaries.data(), 0, d_summaries.size() * sizeof(SplitPartSummary), stream.get()));

  plan_kudo_split_kernel<<<(num_parts + 127) / 128, 128, 0, stream.get()>>>(
    d_cols, num_cols, d_bounds, num_parts, d_instances.data(), d_summaries.data());
  JNI_CHECK_CUDA(stream.get());

  std::vector<SplitPartSummary> h_summaries(static_cast<std::size_t>(num_parts));
  JNI_CUDA_TRY(cudaMemcpyAsync(h_summaries.data(),
                               d_summaries.data(),
                               h_summaries.size() * sizeof(SplitPartSummary),
                               cudaMemcpyDeviceToHost,
                               stream.get()));
  stream.sync();

  std::vector<std::size_t> h_offsets(static_cast<std::size_t>(num_parts) + 1ULL, 0ULL);
  for (int32_t p = 0; p < num_parts; ++p) {
    h_offsets[static_cast<std::size_t>(p) + 1ULL] =
      h_offsets[static_cast<std::size_t>(p)] +
      h_summaries[static_cast<std::size_t>(p)].total_frame_bytes;
  }
  std::size_t const total_frame_bytes = h_offsets.back();

  rmm::device_uvector<std::size_t> d_offsets(h_offsets.size(), stream, mr);
  JNI_CUDA_TRY(cudaMemcpyAsync(d_offsets.data(),
                               h_offsets.data(),
                               h_offsets.size() * sizeof(std::size_t),
                               cudaMemcpyHostToDevice,
                               stream.get()));

  auto dst_buf = std::make_unique<rmm::device_buffer>(total_frame_bytes, stream, mr);
  if (total_frame_bytes > 0ULL) {
    // Zero entire frame buffer so section alignment pads & bitmask tail bits are deterministic.
    JNI_CUDA_TRY(cudaMemsetAsync(dst_buf->data(), 0, total_frame_bytes, stream.get()));

    write_kudo_headers_kernel<<<(num_parts + 127) / 128, 128, 0, stream.get()>>>(
      static_cast<uint8_t*>(dst_buf->data()),
      d_offsets.data(),
      d_summaries.data(),
      d_instances.data(),
      num_parts,
      num_cols);
    JNI_CHECK_CUDA(stream.get());

    write_kudo_payload_kernel<<<num_parts * num_cols, 128, 0, stream.get()>>>(
      static_cast<uint8_t*>(dst_buf->data()),
      d_offsets.data(),
      d_summaries.data(),
      d_cols,
      d_instances.data(),
      num_parts,
      num_cols);
    JNI_CHECK_CUDA(stream.get());
  }

  stream.sync();
  return KudoSplitResult{
    .partitions   = std::move(dst_buf),
    .offsets      = std::move(d_offsets),
    .host_offsets = std::move(h_offsets),
    .metadata     = std::move(meta),
  };
}

KudoAssembleResult kudo_assemble_frames(
  KudoTableMetadata const& metadata,
  std::span<cudf::device_span<uint8_t const> const> frames,
  cuda::stream_ref stream,
  cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!metadata.columns.empty(),
              "kudo_assemble_frames requires non-empty schema metadata",
              std::invalid_argument);

  if (frames.empty()) { return build_empty_assembled_table(metadata, stream, mr); }

  int32_t const num_frames = static_cast<int32_t>(frames.size());
  int32_t const num_cols   = static_cast<int32_t>(metadata.columns.size());

  std::vector<DeviceColSchema> h_schema(static_cast<std::size_t>(num_cols));
  int32_t cursor = 0;
  while (cursor < num_cols) {
    cursor = build_schema_parent_links(metadata.columns, cursor, -1, h_schema);
  }
  JNI_EXPECTS(cursor == num_cols,
              "Malformed nested column count in KudoTableMetadata",
              std::invalid_argument);

  std::vector<uint8_t const*> h_ptrs(static_cast<std::size_t>(num_frames));
  std::vector<std::size_t> h_sizes(static_cast<std::size_t>(num_frames));
  bool any_non_empty_bytes = false;
  for (int32_t f = 0; f < num_frames; ++f) {
    h_ptrs[static_cast<std::size_t>(f)]  = frames[static_cast<std::size_t>(f)].data();
    h_sizes[static_cast<std::size_t>(f)] = frames[static_cast<std::size_t>(f)].size();
    any_non_empty_bytes = any_non_empty_bytes || (h_sizes[static_cast<std::size_t>(f)] > 0ULL);
  }
  if (!any_non_empty_bytes) { return build_empty_assembled_table(metadata, stream, mr); }

  auto temp_mr = cudf::get_current_device_resource_ref();
  std::size_t const ptrs_bytes   = align_up(h_ptrs.size() * sizeof(uint8_t const*), kSliceAlign);
  std::size_t const sizes_bytes  = align_up(h_sizes.size() * sizeof(std::size_t), kSliceAlign);
  std::size_t const schema_bytes = align_up(h_schema.size() * sizeof(DeviceColSchema), kSliceAlign);

  std::vector<uint8_t> h_upload(ptrs_bytes + sizes_bytes + schema_bytes, 0U);
  std::memcpy(h_upload.data(), h_ptrs.data(), h_ptrs.size() * sizeof(uint8_t const*));
  std::memcpy(h_upload.data() + ptrs_bytes, h_sizes.data(), h_sizes.size() * sizeof(std::size_t));
  std::memcpy(h_upload.data() + ptrs_bytes + sizes_bytes,
              h_schema.data(),
              h_schema.size() * sizeof(DeviceColSchema));

  rmm::device_buffer d_upload(h_upload.size(), stream, temp_mr);
  JNI_CUDA_TRY(cudaMemcpyAsync(
    d_upload.data(), h_upload.data(), h_upload.size(), cudaMemcpyHostToDevice, stream.get()));

  auto const* d_ptrs = reinterpret_cast<uint8_t const* const*>(d_upload.data());
  auto const* d_sizes =
    reinterpret_cast<std::size_t const*>(static_cast<uint8_t const*>(d_upload.data()) + ptrs_bytes);
  auto const* d_schema = reinterpret_cast<DeviceColSchema const*>(
    static_cast<uint8_t const*>(d_upload.data()) + ptrs_bytes + sizes_bytes);

  rmm::device_uvector<FrameColInstance> d_instances(
    static_cast<std::size_t>(num_cols) * static_cast<std::size_t>(num_frames), stream, temp_mr);
  rmm::device_uvector<AssembledColSummary> d_summaries(
    static_cast<std::size_t>(num_cols) + 1ULL, stream, temp_mr);
  // Zero entire d_summaries buffer (including struct alignment padding & terminal bad_frame slot)
  // so D2H cudaMemcpyAsync reads zero uninitialized bytes under compute-sanitizer initcheck.
  JNI_CUDA_TRY(cudaMemsetAsync(
    d_summaries.data(), 0, d_summaries.size() * sizeof(AssembledColSummary), stream.get()));
  int32_t* d_bad_flag = &d_summaries.data()[num_cols].null_count;

  inspect_kudo_frames_kernel<<<(num_frames + 127) / 128, 128, 0, stream.get()>>>(
    d_ptrs, d_sizes, num_frames, d_schema, num_cols, d_instances.data(), d_bad_flag);
  JNI_CHECK_CUDA(stream.get());

  scan_column_instances_kernel<<<(num_cols + 127) / 128, 128, 0, stream.get()>>>(
    d_instances.data(), num_frames, num_cols, d_summaries.data());
  JNI_CHECK_CUDA(stream.get());

  std::vector<AssembledColSummary> h_summaries(static_cast<std::size_t>(num_cols) + 1ULL);
  JNI_CUDA_TRY(cudaMemcpyAsync(h_summaries.data(),
                               d_summaries.data(),
                               h_summaries.size() * sizeof(AssembledColSummary),
                               cudaMemcpyDeviceToHost,
                               stream.get()));
  stream.sync();

  JNI_EXPECTS(h_summaries[static_cast<std::size_t>(num_cols)].null_count == 0,
              "Invalid or corrupted Kudo partition frame header");

  if (h_summaries[0].total_rows == 0) {
    return build_empty_assembled_table(metadata, stream, mr);
  }

  for (int32_t c = 0; c < num_cols; ++c) {
    auto const& sum = h_summaries[static_cast<std::size_t>(c)];
    if (metadata.columns[static_cast<std::size_t>(c)].type == cudf::type_id::STRING) {
      JNI_EXPECTS(sum.total_data_bytes <= static_cast<std::size_t>(INT32_MAX),
                  "Assembled Kudo STRING column exceeds 32-bit offset limit",
                  std::overflow_error);
    }
  }

  // Compute 64-byte-aligned layout in shared_buffer.
  std::vector<KudoBufferSlice> slices(static_cast<std::size_t>(num_cols) * 3ULL);
  std::size_t shared_bytes = 0ULL;
  for (int32_t c = 0; c < num_cols; ++c) {
    auto const& sum  = h_summaries[static_cast<std::size_t>(c)];
    auto const tid   = metadata.columns[static_cast<std::size_t>(c)].type;
    std::size_t const base_s = static_cast<std::size_t>(c) * 3ULL;

    if (sum.has_validity) {
      std::size_t const v_sz  = align_up(cudf::bitmask_allocation_size_bytes(sum.total_rows), kSliceAlign);
      slices[base_s].size     = v_sz;
      slices[base_s].offset   = shared_bytes;
      shared_bytes += v_sz;
    }
    if (tid == cudf::type_id::STRING || tid == cudf::type_id::LIST) {
      std::size_t const o_sz =
        align_up(static_cast<std::size_t>(sum.total_rows + 1) * sizeof(int32_t), kSliceAlign);
      slices[base_s + 1ULL].size   = o_sz;
      slices[base_s + 1ULL].offset = shared_bytes;
      shared_bytes += o_sz;
    }
    if (sum.total_data_bytes > 0ULL) {
      std::size_t const d_sz       = align_up(sum.total_data_bytes, kSliceAlign);
      slices[base_s + 2ULL].size   = d_sz;
      slices[base_s + 2ULL].offset = shared_bytes;
      shared_bytes += d_sz;
    }
  }

  rmm::device_buffer shared_buf(shared_bytes, stream, mr);
  if (shared_bytes > 0ULL) {
    JNI_CUDA_TRY(cudaMemsetAsync(shared_buf.data(), 0, shared_bytes, stream.get()));
  }
  auto* shared_base = static_cast<uint8_t*>(shared_buf.data());
  std::vector<uint8_t*> h_data_bases(static_cast<std::size_t>(num_cols), nullptr);
  for (int32_t c = 0; c < num_cols; ++c) {
    std::size_t const base_s = static_cast<std::size_t>(c) * 3ULL;
    for (std::size_t k = 0; k < 3ULL; ++k) {
      if (slices[base_s + k].size > 0ULL) {
        slices[base_s + k].data = shared_base + slices[base_s + k].offset;
      }
    }
    h_data_bases[static_cast<std::size_t>(c)] = slices[base_s + 2ULL].data;
  }

  rmm::device_uvector<cudf::size_type> d_null_counts(
    static_cast<std::size_t>(num_cols), stream, temp_mr);
  JNI_CUDA_TRY(
    cudaMemsetAsync(d_null_counts.data(), 0, d_null_counts.size() * sizeof(cudf::size_type), stream.get()));

  rmm::device_buffer d_data_bases(h_data_bases.size() * sizeof(uint8_t*), stream, temp_mr);
  JNI_CUDA_TRY(cudaMemcpyAsync(d_data_bases.data(),
                               h_data_bases.data(),
                               h_data_bases.size() * sizeof(uint8_t*),
                               cudaMemcpyHostToDevice,
                               stream.get()));

  // Launch validity & offsets kernels per column, plus 1 batched data-copy kernel across all columns!
  for (int32_t c = 0; c < num_cols; ++c) {
    auto const& sum               = h_summaries[static_cast<std::size_t>(c)];
    auto const tid                = metadata.columns[static_cast<std::size_t>(c)].type;
    std::size_t const base_s      = static_cast<std::size_t>(c) * 3ULL;
    FrameColInstance const* cinst = d_instances.data() + static_cast<std::size_t>(c) * num_frames;

    if (sum.has_validity && sum.total_rows > 0) {
      int32_t const num_words = (sum.total_rows + 31) / 32;
      int32_t const grid      = (num_words + 7) / 8;  // 8 warps (256 threads) per block
      assemble_validity_words_kernel<<<grid, 256, 0, stream.get()>>>(
        cinst,
        num_frames,
        sum.total_rows,
        reinterpret_cast<cudf::bitmask_type*>(slices[base_s].data),
        d_null_counts.data() + c);
      JNI_CHECK_CUDA(stream.get());
    }

    if ((tid == cudf::type_id::STRING || tid == cudf::type_id::LIST) && sum.total_rows > 0) {
      bool const is_list = (tid == cudf::type_id::LIST);
      FrameColInstance const* child_inst =
        is_list ? (d_instances.data() + static_cast<std::size_t>(c + 1) * num_frames) : cinst;
      cudf::size_type const term_off =
        is_list ? h_summaries[static_cast<std::size_t>(c + 1)].total_rows
                : static_cast<cudf::size_type>(sum.total_data_bytes);
      int32_t const grid = (sum.total_rows + 1 + 255) / 256;
      assemble_offsets_kernel<<<grid, 256, 0, stream.get()>>>(
        cinst,
        child_inst,
        is_list,
        num_frames,
        sum.total_rows,
        term_off,
        reinterpret_cast<int32_t*>(slices[base_s + 1ULL].data));
      JNI_CHECK_CUDA(stream.get());
    }
  }

  assemble_data_chunks_kernel<<<num_cols * num_frames, 256, 0, stream.get()>>>(
    d_instances.data(),
    static_cast<uint8_t* const*>(d_data_bases.data()),
    num_frames,
    num_cols);
  JNI_CHECK_CUDA(stream.get());

  std::vector<cudf::size_type> h_null_counts(static_cast<std::size_t>(num_cols), 0);
  JNI_CUDA_TRY(cudaMemcpyAsync(h_null_counts.data(),
                               d_null_counts.data(),
                               h_null_counts.size() * sizeof(cudf::size_type),
                               cudaMemcpyDeviceToHost,
                               stream.get()));
  stream.sync();

  for (int32_t c = 0; c < num_cols; ++c) {
    h_summaries[static_cast<std::size_t>(c)].null_count =
      h_null_counts[static_cast<std::size_t>(c)];
  }

  KudoAssembleResult res{};
  res.shared_buffer = std::move(shared_buf);
  res.buffer_slices = std::move(slices);

  std::size_t col_idx = 0ULL;
  while (col_idx < static_cast<std::size_t>(num_cols)) {
    auto [next_idx, cv] = build_assembled_column_view(
      std::span<KudoColumnInfo const>{metadata.columns},
      std::span<AssembledColSummary const>{h_summaries.data(), static_cast<std::size_t>(num_cols)},
      res.buffer_slices,
      col_idx);
    res.column_views.push_back(std::move(cv));
    col_idx = next_idx;
  }
  return res;
}

KudoAssembleResult kudo_assemble(KudoTableMetadata const& metadata,
                                 cudf::device_span<uint8_t const> partitions,
                                 cudf::device_span<std::size_t const> partition_offsets,
                                 cuda::stream_ref stream,
                                 cuda::mr::device_resource_ref mr)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(partition_offsets.size() >= 1ULL,
              "partition_offsets must contain at least 1 element",
              std::invalid_argument);
  if (partition_offsets.size() == 1ULL || partitions.empty()) {
    return build_empty_assembled_table(metadata, stream, mr);
  }

  std::vector<std::size_t> h_offsets(partition_offsets.size());
  JNI_CUDA_TRY(cudaMemcpyAsync(h_offsets.data(),
                               partition_offsets.data(),
                               partition_offsets.size_bytes(),
                               cudaMemcpyDeviceToHost,
                               stream.get()));
  stream.sync();

  std::size_t const nparts = h_offsets.size() - 1ULL;
  std::vector<cudf::device_span<uint8_t const>> frame_spans;
  frame_spans.reserve(nparts);
  for (std::size_t p = 0; p < nparts; ++p) {
    JNI_EXPECTS(h_offsets[p] <= h_offsets[p + 1ULL] && h_offsets[p + 1ULL] <= partitions.size(),
                "Out-of-bounds offset in kudo_assemble",
                std::invalid_argument);
    frame_spans.emplace_back(partitions.data() + h_offsets[p], h_offsets[p + 1ULL] - h_offsets[p]);
  }
  return kudo_assemble_frames(metadata, frame_spans, stream, mr);
}

}  // namespace cudf_spark

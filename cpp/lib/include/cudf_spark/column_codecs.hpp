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

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace cudf_spark::codec {

enum column_type : uint8_t { float32 = 6, float64 = 7, string_offsets = 13 };
using Bytes = std::span<uint8_t const>;

constexpr unsigned tile      = 256;
constexpr std::size_t header = 16;

enum Mode : uint8_t { lengths = 0, ieee = 1, cents = 2 };

template <class T>
inline T load(uint8_t const* ptr) noexcept
{
  T result{};
  std::memcpy(&result, ptr, sizeof(result));
  return result;
}

inline unsigned width(uint8_t type)
{
  if (type == float64) { return 8; }
  if (type == float32 || type == string_offsets) { return 4; }
  throw std::invalid_argument("unsupported column type");
}

inline std::size_t directory(uint32_t rows) noexcept
{
  return 4 * ((static_cast<std::size_t>(rows) + tile - 1) / tile);
}

/**
 * @brief Byte-plane compressed column layout descriptor.
 *
 * Common high bytes live in `base`; low bytes are stored contiguously as one plane per byte
 * position so warps decode without gathers or variable shifts.
 */
struct Layout {
  uint64_t base{0};
  uint32_t rows{0};
  uint8_t planes{0};
  uint8_t type{0};
  uint8_t mode{0};
};

inline uint64_t value(Layout layout, uint8_t const* planes, uint32_t row_idx) noexcept
{
  uint64_t assembled = layout.base;
  for (unsigned j = 0; j < layout.planes; ++j) {
    assembled |= static_cast<uint64_t>(planes[static_cast<std::size_t>(j) * layout.rows + row_idx])
                 << (8 * j);
  }
  return assembled;
}

namespace detail {

inline void validate_string_directory(
  Bytes encoded, Layout const& layout, std::size_t prefix, uint64_t chars)
{
  if (chars > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) ||
      chars > 64ULL * layout.rows) {
    throw std::invalid_argument("bad column chars");
  }
  uint64_t sum = 0;
  for (uint32_t i = 0; i < layout.rows; ++i) {
    if (i % tile == 0 && load<uint32_t>(encoded.data() + header + 4 * (i / tile)) != sum) {
      throw std::invalid_argument("bad column directory");
    }
    sum += value(layout, encoded.data() + prefix, i);
  }
  if (sum != chars) { throw std::invalid_argument("bad column length sum"); }
}

}  // namespace detail

/**
 * @brief Validate an encoded byte-plane column buffer before device upload/decode.
 */
inline Layout inspect(Bytes encoded, uint8_t type, uint32_t rows, uint64_t chars = 0)
{
  unsigned const elem_width = width(type);
  bool const is_str         = (type == string_offsets);
  bool const mode_ok =
    is_str ? (encoded.size() >= header && encoded[2] == lengths)
           : (encoded.size() >= header && (encoded[2] == ieee || encoded[2] == cents));
  if (encoded.size() < header || rows == 0 ||
      rows >= static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) || encoded[0] != 1 ||
      encoded[1] != type || load<uint32_t>(&encoded[4]) != rows || !mode_ok) {
    throw std::invalid_argument("bad column header");
  }
  Layout const layout{load<uint64_t>(&encoded[8]), rows, encoded[3], type, encoded[2]};
  std::size_t const prefix = header + (is_str ? directory(rows) : 0);
  if (layout.planes >= elem_width ||
      encoded.size() != prefix + static_cast<std::size_t>(rows) * layout.planes ||
      ((layout.base >> (8 * layout.planes)) << (8 * layout.planes)) != layout.base ||
      ((elem_width == 4 || layout.mode == cents) &&
       layout.base > std::numeric_limits<uint32_t>::max()) ||
      (layout.mode == cents && layout.planes > 4)) {
    throw std::invalid_argument("bad column planes");
  }
  if (is_str) { detail::validate_string_directory(encoded, layout, prefix, chars); }
  return layout;
}

/**
 * @brief Restricted ALP decimal-cent scaling `(2, 0)` accepted only when round-trip restores exact
 * IEEE-754 source bits.
 */
template <class FloatT>
inline bool scale(FloatT input_val, uint32_t& zigzag_out) noexcept
{
  double const scaled = std::nearbyint(static_cast<double>(input_val) * 100.0);
  if (!(scaled >= static_cast<double>(std::numeric_limits<int32_t>::min()) &&
        scaled <= static_cast<double>(std::numeric_limits<int32_t>::max()))) {
    return false;
  }
  auto const quantized  = static_cast<int32_t>(scaled);
  auto const restored   = static_cast<FloatT>(quantized / 100.0);
  if (std::memcmp(&input_val, &restored, sizeof(input_val)) != 0) { return false; }
  zigzag_out = (static_cast<uint32_t>(quantized) << 1) ^ (0U - static_cast<uint32_t>(quantized < 0));
  return true;
}

/**
 * @brief Split normalized `INT32` words into `plane_count` (`<= 4`) contiguous byte planes.
 */
inline void split_offsets(Bytes raw, std::span<uint8_t> planes, unsigned plane_count = 4)
{
  std::size_t const count = raw.size() / 4;
  if (raw.size() % 4 != 0 || plane_count > 4 || planes.size() != count * plane_count) {
    throw std::invalid_argument("invalid byte plane dimensions");
  }
  for (std::size_t i = 0; i < count; ++i) {
    uint32_t const word = load<uint32_t>(raw.data() + 4 * i);
    for (unsigned j = 0; j < plane_count; ++j) {
      planes[count * j + i] = static_cast<uint8_t>(word >> (8 * j));
    }
  }
}

/**
 * @brief Encode a numeric (`float32`/`float64`) or normalized `INT32` `string_offsets` buffer into
 * compact byte planes (returns empty vector when uncompressed representation is smaller).
 */
inline std::vector<uint8_t> encode(Bytes raw, uint8_t type, uint32_t rows)
{
  unsigned const elem_width = width(type);
  bool const is_str         = (type == string_offsets);
  if (rows == 0 || rows >= static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) ||
      raw.size() != (static_cast<std::size_t>(rows) + static_cast<std::size_t>(is_str)) * elem_width) {
    return {};
  }
  auto const read_offset = [raw](std::size_t idx) -> uint32_t {
    return load<uint32_t>(raw.data() + idx * 4);
  };
  if (is_str &&
      (read_offset(0) != 0 || read_offset(rows) > 64ULL * rows ||
       read_offset(rows) > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()))) {
    return {};
  }

  std::vector<uint32_t> scaled{};
  if (!is_str) { scaled.resize(rows); }
  bool exact      = !is_str;
  uint64_t first  = 0;
  uint64_t diff   = 0;
  uint32_t delta  = 0;
  for (std::size_t i = 0; i < rows; ++i) {
    uint8_t const* elem_ptr = raw.data() + i * elem_width;
    if (is_str && read_offset(i + 1) < read_offset(i)) {
      throw std::invalid_argument("decreasing offsets");
    }
    uint64_t elem_bits = 0;
    if (is_str) {
      elem_bits = read_offset(i + 1) - read_offset(i);
    } else if (elem_width == 4) {
      elem_bits = read_offset(i);
    } else {
      elem_bits = load<uint64_t>(elem_ptr);
    }
    if (i == 0) { first = elem_bits; }
    diff |= elem_bits ^ first;
    if (exact) {
      exact = (elem_width == 4) ? scale(load<float>(elem_ptr), scaled[i])
                                : scale(load<double>(elem_ptr), scaled[i]);
      delta |= scaled[i] ^ scaled[0];
    }
  }

  unsigned plane_count        = (static_cast<unsigned>(std::bit_width(diff)) + 7U) / 8U;
  unsigned const scaled_count = (static_cast<unsigned>(std::bit_width(delta)) + 7U) / 8U;
  Mode mode                   = is_str ? lengths : ieee;
  if (exact && scaled_count < plane_count) {
    plane_count = scaled_count;
    first       = scaled[0];
    mode        = cents;
  }

  std::size_t const prefix = header + (is_str ? directory(rows) : 0);
  if (plane_count >= elem_width ||
      prefix + static_cast<std::size_t>(rows) * plane_count >= raw.size()) {
    return {};
  }

  std::vector<uint8_t> out(prefix + static_cast<std::size_t>(rows) * plane_count);
  out[0] = 1;
  out[1] = type;
  out[2] = mode;
  out[3] = static_cast<uint8_t>(plane_count);
  std::memcpy(&out[4], &rows, 4);
  uint64_t const base = (first >> (8 * plane_count)) << (8 * plane_count);
  std::memcpy(&out[8], &base, 8);
  if (is_str) {
    for (std::size_t i = 0; i < rows; i += tile) {
      std::memcpy(out.data() + header + 4 * (i / tile), raw.data() + i * 4, 4);
    }
  }
  if (is_str || mode == cents) {
    if (is_str) {
      scaled.resize(rows);
      for (std::size_t i = 0; i < rows; ++i) {
        scaled[i] = read_offset(i + 1) - read_offset(i);
      }
    }
    split_offsets({reinterpret_cast<uint8_t const*>(scaled.data()), scaled.size() * 4},
                  std::span<uint8_t>(out).subspan(prefix),
                  plane_count);
    return out;
  }
  for (std::size_t i = 0; i < rows; ++i) {
    for (unsigned j = 0; j < plane_count; ++j) {
      out[prefix + j * static_cast<std::size_t>(rows) + i] = raw[i * elem_width + j];
    }
  }
  return out;
}

/**
 * @brief Decode a validated `inspect()` byte-plane column buffer on device (`rows` elements, or
 * `rows + 1` for `string_offsets`).
 */
cudaError_t decode(Layout layout,
                   uint8_t const* input,
                   uint8_t* output,
                   cuda::stream_ref stream);

/**
 * @brief Encode or decode in-place warp-transposed zigzag-delta 32-bit word streams across
 * independent device blocks.
 */
cudaError_t delta_words(uint32_t* const* blocks,
                        std::size_t const* sizes,
                        uint32_t* modes,
                        std::size_t count,
                        bool decode_mode,
                        bool byte_lz4,
                        cuda::stream_ref stream);

}  // namespace cudf_spark::codec

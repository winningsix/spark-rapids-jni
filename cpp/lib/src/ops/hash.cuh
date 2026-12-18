/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
namespace cudf_spark::ops::detail {
__device__ inline uint32_t mix(uint32_t h, uint32_t k)
{
  k *= 0xcc9e2d51u;
  h ^= __funnelshift_l(k, k, 15) * 0x1b873593u;
  return __funnelshift_l(h, h, 13) * 5 + 0xe6546b64u;
}
__device__ inline uint32_t finish(uint32_t h, int bytes)
{
  h ^= bytes;
  h = (h ^ (h >> 16)) * 0x85ebca6bu;
  h = (h ^ (h >> 13)) * 0xc2b2ae35u;
  return h ^ (h >> 16);
}
__device__ inline int hash32(uint32_t k, uint32_t seed = 42)
{
  return finish(mix(seed, k), 4);
}
__device__ inline int hash64(uint64_t k, uint32_t seed = 42)
{
  return finish(mix(mix(seed, k), k >> 32), 8);
}
__device__ inline int hash_string(char const* data, int len, uint32_t h = 42)
{
  auto p = reinterpret_cast<uint8_t const*>(data);
  int i = 0;
  for (; i <= len - 4; i += 4)
    h = mix(h, p[i] | (p[i + 1] << 8) | (p[i + 2] << 16) | (uint32_t(p[i + 3]) << 24));
  // Spark mixes each trailing signed byte as an entire word.
  for (; i < len; ++i) h = mix(h, static_cast<int8_t>(p[i]));
  return finish(h, len);
}
} // namespace cudf_spark::ops::detail

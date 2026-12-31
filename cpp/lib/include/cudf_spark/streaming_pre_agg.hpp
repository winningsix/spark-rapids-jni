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

#include <cstdint>

namespace cudf_spark {

enum class partial_op { minimum, maximum, sum, count };

struct partial_key {
  uint8_t const* data{nullptr};
  int const* offsets{nullptr};  ///< Non-null for variable-length byte strings
  uint32_t const* valid{nullptr};
  bool wide{false};
};

struct partial_value {
  uint8_t* data{nullptr};
  uint32_t* valid{nullptr};
  bool wide{false};
  partial_op op{partial_op::minimum};
};

struct partial_state {
  long long value{0};
  int present{0};
};

struct partial_batch {
  static constexpr int slots    = 65'536;
  static constexpr int capacity = 12;
  partial_key keys[capacity]{};
  partial_value values[capacity]{};
  int key_count{0};
  int value_count{0};
  int hash_key{0};
};

/**
 * @brief L2-resident pass-through streaming partial pre-aggregation on unsliced, disjoint device
 * columns.
 *
 * Groups null keys together and ignores null values. `SUM` (modulo `2^64`) and `COUNT` require
 * 64-bit storage (`wide == true`). `COUNT` counts valid inputs, including zero for an all-null
 * group. Hashes on one integer key (`hash_key`) while comparing the full key tuple; colliding rows
 * pass through intact as singleton partials so a downstream merge produces exact aggregates without
 * hash-table resizing or spilling.
 *
 * @param batch Key and value column descriptors.
 * @param rows Input row count (`>= 0`).
 * @param representatives Caller-owned device buffer of `partial_batch::slots` integers.
 * @param states Caller-owned device buffer of `partial_batch::slots * batch.value_count` states.
 * @param indices Caller-owned device buffer of `rows` surviving row indices.
 * @param counters Caller-owned device buffer of `2` integers `[surviving_rows, passthrough_rows]`.
 * @param stream Non-owning CUDA stream reference.
 * @return `cudaSuccess` on successful enqueue, or a CUDA runtime error code.
 */
cudaError_t streaming_pre_aggregate(partial_batch const& batch,
                                    int rows,
                                    int* representatives,
                                    partial_state* states,
                                    int* indices,
                                    int* counters,
                                    cuda::stream_ref stream);

}  // namespace cudf_spark

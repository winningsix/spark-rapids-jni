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

/**
 * @brief Inspected integer key domain bounds and sparsity indicator for bounded lookup joins.
 */
struct dense_key_domain {
  static constexpr int max_span = 4'194'304;
  int minimum{0};
  int maximum{0};
  int sparse{0};

  /// A contiguous domain needs no lookup index regardless of length.
  [[nodiscard]] int64_t slots() const noexcept
  {
    return sparse != 0 ? static_cast<int64_t>(maximum) - minimum + 1 : 0;
  }
};

/**
 * @brief Descriptor for bounded sparse/contiguous INT32 dimension lookup joins.
 */
struct dense_key_join {
  static constexpr int max_keys    = 6;
  static constexpr int max_columns = 16;

  struct key {
    int const* values{nullptr};
    int const* domain{nullptr};
    uint32_t const* valid{nullptr};
    int rows{0};
    int* lookup{nullptr};
    int minimum{0};
    int extent{0};
  };

  key keys[max_keys]{};
  int key_count{0};
  int column_count{0};
  int const* src[max_columns]{};
  int* dst[max_columns]{};
  int dim[max_columns]{};  ///< `-1` for fact rows, otherwise a dimension key index
};

/**
 * @brief Inspect non-null, non-empty build columns on device (`domains` has `key_count` entries).
 */
cudaError_t inspect_domains(dense_key_join const& join,
                            dense_key_domain* domains,
                            cuda::stream_ref stream);

/**
 * @brief Build a reusable sparse INT32 lookup index after `inspect_domains`.
 *
 * Set `key.minimum` to the inspected minimum and supply `key.extent == slots()` device integers in
 * `key.lookup`. `invalid` is cleared first and set to `1` on duplicate build keys or range
 * mismatch. Do not publish the index until `invalid` has been checked.
 */
cudaError_t build_dense_index(dense_key_join::key key, int* invalid, cuda::stream_ref stream);

/**
 * @brief Map each unsliced probe key to its build row index, or `-1` for null/missing keys.
 *
 * For a verified contiguous domain, pass `key.lookup == nullptr` and `key.extent == key.rows`.
 * `output` holds `fact_rows` device integers and `misses` holds one device `uint32_t` miss count.
 */
cudaError_t lookup_dense_index(dense_key_join::key key,
                               int fact_rows,
                               int* output,
                               uint32_t* misses,
                               cuda::stream_ref stream);

/**
 * @brief Probe bounded key domains and compact matching fact/dimension payload columns.
 *
 * Device `result` contains `[duplicate_key, matched_rows]`. Discard the entire output when
 * `duplicate_key != 0` and fall back to a general one-to-many hash join.
 */
cudaError_t probe_domains(dense_key_join const& join,
                          int fact_rows,
                          int* result,
                          cuda::stream_ref stream);

}  // namespace cudf_spark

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

#include "cudf_jni_apis.hpp"
#include "definitions.hpp"

#include <cudf_spark/ops/exact_reduction.hpp>
#include <cudf_spark/ops/packed_pages.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

std::optional<cudf_spark::ExactTermProgram> parse_jni_identity_terms(JNIEnv* env, jlongArray terms)
{
  if (terms == nullptr) { return std::nullopt; }
  jsize const cnt = env->GetArrayLength(terms);
  if (cnt <= 0 || cnt > cudf_spark::kExactMaxTerms) { return std::nullopt; }
  jlong raw[cudf_spark::kExactMaxTerms]{};
  env->GetLongArrayRegion(terms, 0, cnt, raw);
  if (env->ExceptionCheck()) { return std::nullopt; }
  double const* ptrs[cudf_spark::kExactMaxTerms]{};
  for (jsize j = 0; j < cnt; ++j) {
    if (raw[j] == 0) { return std::nullopt; }
    ptrs[j] = reinterpret_cast<double const*>(raw[j]);
  }
  return cudf_spark::ExactTermProgram::identity_columns(
    std::span<double const* const>{ptrs, static_cast<std::size_t>(cnt)});
}

std::optional<cudf_spark::ExactTermProgram> parse_jni_term_program(JNIEnv* env,
                                                                   jlongArray cols,
                                                                   jdoubleArray consts,
                                                                   jintArray prog,
                                                                   jintArray prog_off)
{
  if (prog == nullptr || prog_off == nullptr) { return std::nullopt; }
  jsize const ncols   = cols != nullptr ? env->GetArrayLength(cols) : 0;
  jsize const nconsts = consts != nullptr ? env->GetArrayLength(consts) : 0;
  jsize const nprog   = env->GetArrayLength(prog);
  jsize const noff    = env->GetArrayLength(prog_off);
  if (ncols < 0 || ncols > cudf_spark::kExactMaxCols || nconsts < 0 ||
      nconsts > cudf_spark::kExactMaxConsts || nprog <= 0 ||
      nprog > cudf_spark::kExactMaxProgOps || noff < 2 ||
      noff > cudf_spark::kExactMaxTerms + 1) {
    return std::nullopt;
  }

  double const* col_ptrs[cudf_spark::kExactMaxCols]{};
  if (ncols > 0) {
    jlong addrs[cudf_spark::kExactMaxCols]{};
    env->GetLongArrayRegion(cols, 0, ncols, addrs);
    for (jsize i = 0; i < ncols; ++i) {
      if (addrs[i] == 0) { return std::nullopt; }
      col_ptrs[i] = reinterpret_cast<double const*>(addrs[i]);
    }
  }
  double cvals[cudf_spark::kExactMaxConsts]{};
  if (nconsts > 0) {
    env->GetDoubleArrayRegion(consts, 0, nconsts, cvals);
  }
  jint pvals[cudf_spark::kExactMaxProgOps]{};
  jint ovals[cudf_spark::kExactMaxTerms + 1]{};
  env->GetIntArrayRegion(prog, 0, nprog, pvals);
  env->GetIntArrayRegion(prog_off, 0, noff, ovals);
  if (env->ExceptionCheck()) { return std::nullopt; }

  return cudf_spark::ExactTermProgram::parse(
    std::span<double const* const>{col_ptrs, static_cast<std::size_t>(ncols)},
    std::span<double const>{cvals, static_cast<std::size_t>(nconsts)},
    std::span<int32_t const>{pvals, static_cast<std::size_t>(nprog)},
    std::span<int32_t const>{ovals, static_cast<std::size_t>(noff)});
}

jlongArray to_jlong_array(JNIEnv* env, std::optional<std::vector<int64_t>> const& vec)
{
  if (!vec.has_value()) { return nullptr; }
  jlongArray arr = env->NewLongArray(static_cast<jsize>(vec->size()));
  if (arr != nullptr && !vec->empty()) {
    env->SetLongArrayRegion(
      arr, 0, static_cast<jsize>(vec->size()), reinterpret_cast<jlong const*>(vec->data()));
  }
  return arr;
}

jlongArray do_exact_reduce_ascii(JNIEnv* env,
                                 jlong stream_ptr,
                                 jlong scratch_ptr,
                                 jlong capacity,
                                 jint n,
                                 jlong mask_ptr,
                                 jlongArray offsets,
                                 jlongArray chars,
                                 cudf_spark::ExactTermProgram const& tp)
{
  if (offsets == nullptr || chars == nullptr) { return nullptr; }
  jsize const nkeys = env->GetArrayLength(offsets);
  if (nkeys < 0 || nkeys > cudf_spark::kExactMaxKeys || env->GetArrayLength(chars) != nkeys) {
    return nullptr;
  }
  jlong raw_off[cudf_spark::kExactMaxKeys]{};
  jlong raw_chr[cudf_spark::kExactMaxKeys]{};
  if (nkeys > 0) {
    env->GetLongArrayRegion(offsets, 0, nkeys, raw_off);
    env->GetLongArrayRegion(chars, 0, nkeys, raw_chr);
    if (env->ExceptionCheck()) { return nullptr; }
  }
  int32_t const* off_ptrs[cudf_spark::kExactMaxKeys]{};
  uint8_t const* chr_ptrs[cudf_spark::kExactMaxKeys]{};
  for (jsize i = 0; i < nkeys; ++i) {
    off_ptrs[i] = reinterpret_cast<int32_t const*>(raw_off[i]);
    chr_ptrs[i] = reinterpret_cast<uint8_t const*>(raw_chr[i]);
  }
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const res = cudf_spark::exact_reduce_ascii_raw(
      n,
      reinterpret_cast<uint8_t const*>(mask_ptr),
      std::span<int32_t const* const>{off_ptrs, static_cast<std::size_t>(nkeys)},
      std::span<uint8_t const* const>{chr_ptrs, static_cast<std::size_t>(nkeys)},
      tp,
      reinterpret_cast<void*>(scratch_ptr),
      capacity > 0 ? static_cast<std::size_t>(capacity) : 0ULL,
      cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream_ptr)});
    return to_jlong_array(env, res);
  }
  JNI_CATCH(env, nullptr);
}

jlongArray do_exact_reduce_general(JNIEnv* env,
                                   jlong stream_ptr,
                                   jlong scratch_ptr,
                                   jlong capacity,
                                   jint n,
                                   jlong mask_ptr,
                                   jintArray kinds,
                                   jlongArray data1,
                                   jlongArray data2,
                                   cudf_spark::ExactTermProgram const& tp)
{
  if (kinds == nullptr || data1 == nullptr || data2 == nullptr) { return nullptr; }
  jsize const nkeys = env->GetArrayLength(kinds);
  if (nkeys <= 0 || nkeys > cudf_spark::kExactMaxKeys || env->GetArrayLength(data1) != nkeys ||
      env->GetArrayLength(data2) != nkeys) {
    return nullptr;
  }
  jint kvals[cudf_spark::kExactMaxKeys]{};
  jlong d1vals[cudf_spark::kExactMaxKeys]{};
  jlong d2vals[cudf_spark::kExactMaxKeys]{};
  env->GetIntArrayRegion(kinds, 0, nkeys, kvals);
  env->GetLongArrayRegion(data1, 0, nkeys, d1vals);
  env->GetLongArrayRegion(data2, 0, nkeys, d2vals);
  if (env->ExceptionCheck()) { return nullptr; }

  cudf_spark::ExactGeneralKeyDesc descs[cudf_spark::kExactMaxKeys]{};
  for (jsize i = 0; i < nkeys; ++i) {
    if (kvals[i] < 1 || kvals[i] > 3 || d1vals[i] == 0) { return nullptr; }
    descs[i] = cudf_spark::ExactGeneralKeyDesc{
      .kind            = static_cast<cudf_spark::ExactKeyKind>(kvals[i]),
      .data_or_offsets = reinterpret_cast<void const*>(d1vals[i]),
      .string_chars    = reinterpret_cast<void const*>(d2vals[i]),
    };
  }

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const res = cudf_spark::exact_reduce_general_raw(
      n,
      reinterpret_cast<uint8_t const*>(mask_ptr),
      std::span<cudf_spark::ExactGeneralKeyDesc const>{descs, static_cast<std::size_t>(nkeys)},
      tp,
      reinterpret_cast<void*>(scratch_ptr),
      capacity > 0 ? static_cast<std::size_t>(capacity) : 0ULL,
      cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream_ptr)});
    return to_jlong_array(env, res);
  }
  JNI_CATCH(env, nullptr);
}

void do_exact_filter(JNIEnv* env,
                     jlong stream_ptr,
                     jint rows,
                     jlongArray descriptors,
                     jlong output_ptr,
                     bool full_tree)
{
  JNI_TRY
  {
    JNI_EXPECTS(descriptors != nullptr && output_ptr != 0,
                "Null descriptor array or output mask in ExactReduction filter",
                std::invalid_argument);
    cudf::jni::auto_set_device(env);
    jsize const len = env->GetArrayLength(descriptors);
    int32_t const cap =
      full_tree ? cudf_spark::kExactPredicateMaxOps : cudf_spark::kExactRangeMaxTerms;
    JNI_EXPECTS(rows > 0 && len > 0 && len % 5 == 0 && len <= 5 * cap,
                "Invalid range filter descriptor length",
                std::invalid_argument);
    std::vector<jlong> raw(static_cast<std::size_t>(len));
    env->GetLongArrayRegion(descriptors, 0, len, raw.data());
    if (env->ExceptionCheck()) { return; }

    std::size_t const count = static_cast<std::size_t>(len / 5);
    std::vector<cudf_spark::RangeFilterDescriptor> descs(count);
    for (std::size_t i = 0; i < count; ++i) {
      jlong const* p = raw.data() + i * 5ULL;
      descs[i]       = cudf_spark::RangeFilterDescriptor{
        .data        = static_cast<int64_t>(p[0]),
        .validity    = static_cast<int64_t>(p[1]),
        .width_flags = static_cast<int64_t>(p[2]),
        .lower       = static_cast<int64_t>(p[3]),
        .upper       = static_cast<int64_t>(p[4]),
      };
    }

    cuda::stream_ref const stream{reinterpret_cast<cudaStream_t>(stream_ptr)};
    if (full_tree) {
      cudf_spark::exact_filter_predicate_tree_raw(
        rows, descs, reinterpret_cast<int8_t*>(output_ptr), stream);
    } else {
      cudf_spark::exact_filter_ranges_raw(
        rows, descs, reinterpret_cast<int8_t*>(output_ptr), stream);
    }
  }
  JNI_CATCH(env, );
}

jint do_exact_runs(JNIEnv* env,
                   jlong stream_ptr,
                   jlong scratch_ptr,
                   jint n,
                   jlong keys_ptr,
                   jlong values_ptr,
                   jlong output_ptr,
                   jlong stride)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    return cudf_spark::exact_reduce_runs_raw(
      n,
      reinterpret_cast<int64_t const*>(keys_ptr),
      reinterpret_cast<double const*>(values_ptr),
      reinterpret_cast<int64_t*>(output_ptr),
      stride,
      reinterpret_cast<void*>(scratch_ptr),
      scratch_ptr != 0 ? cudf_spark::exact_reduce_runs_scratch_bytes() : 0ULL,
      cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream_ptr)});
  }
  JNI_CATCH(env, 0);
}

jint do_exact_runs2(JNIEnv* env,
                    jlong stream_ptr,
                    jlong scratch_ptr,
                    jint n,
                    jlong keys0_ptr,
                    jlong keys1_ptr,
                    jlong values_ptr,
                    jlong output_ptr,
                    jlong stride)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    return cudf_spark::exact_reduce_runs2_raw(
      n,
      reinterpret_cast<int64_t const*>(keys0_ptr),
      reinterpret_cast<int64_t const*>(keys1_ptr),
      reinterpret_cast<double const*>(values_ptr),
      reinterpret_cast<int64_t*>(output_ptr),
      stride,
      reinterpret_cast<void*>(scratch_ptr),
      scratch_ptr != 0 ? cudf_spark::exact_reduce_runs_scratch_bytes() : 0ULL,
      cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream_ptr)});
  }
  JNI_CATCH(env, 0);
}

jboolean do_packed_init_nvcomp(JNIEnv* env, jstring path_jstr)
{
  if (path_jstr == nullptr) {
    return cudf_spark::init_packed_pages_nvcomp(nullptr) ? JNI_TRUE : JNI_FALSE;
  }
  char const* utf = env->GetStringUTFChars(path_jstr, nullptr);
  if (utf == nullptr) { return JNI_FALSE; }
  bool const ok = cudf_spark::init_packed_pages_nvcomp(utf);
  env->ReleaseStringUTFChars(path_jstr, utf);
  return ok ? JNI_TRUE : JNI_FALSE;
}

jboolean do_packed_decode(
  JNIEnv* env, jlong stream_ptr, jlong scratch_ptr, jlong capacity, jlongArray input)
{
  if (input == nullptr || (scratch_ptr != 0 && capacity <= 0)) { return JNI_FALSE; }
  constexpr jsize kFields = 7;
  jsize const raw_len     = env->GetArrayLength(input);
  if (raw_len < kFields || (raw_len % kFields) != 0 || (raw_len / kFields) > 8'192) {
    return JNI_FALSE;
  }
  std::vector<jlong> raw(static_cast<std::size_t>(raw_len));
  env->GetLongArrayRegion(input, 0, raw_len, raw.data());
  if (env->ExceptionCheck()) { return JNI_FALSE; }

  std::size_t const npages = static_cast<std::size_t>(raw_len / kFields);
  std::vector<cudf_spark::PackedPageDescriptor> pages(npages);
  for (std::size_t i = 0; i < npages; ++i) {
    jlong const* a = raw.data() + i * kFields;
    if (a[1] <= 0 || a[2] <= 0) { return JNI_FALSE; }
    pages[i] = cudf_spark::PackedPageDescriptor{
      .compressed_ptr     = reinterpret_cast<void const*>(a[0]),
      .compressed_bytes   = static_cast<std::size_t>(a[1]),
      .uncompressed_bytes = static_cast<std::size_t>(a[2]),
      .dst_ptr            = reinterpret_cast<void*>(a[3]),
      .element_width      = static_cast<int32_t>(a[4]),
      .num_values         = static_cast<int32_t>(a[5]),
      .dict_page_index    = static_cast<int32_t>(a[6]),
    };
  }

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cuda::stream_ref const stream{reinterpret_cast<cudaStream_t>(stream_ptr)};
    bool const ok = scratch_ptr != 0
                      ? cudf_spark::decode_packed_pages_with_scratch(
                          pages,
                          reinterpret_cast<void*>(scratch_ptr),
                          static_cast<std::size_t>(capacity),
                          stream)
                      : cudf_spark::decode_packed_pages(pages, stream);
    return ok ? JNI_TRUE : JNI_FALSE;
  }
  JNI_CATCH(env, JNI_FALSE);
}

jboolean do_packed_expand(
  jlong input_ptr, jint size, jlong output_ptr, jint count, jint base, jint entries)
{
  if (input_ptr == 0 || output_ptr == 0 || size <= 0 || count <= 0) { return JNI_FALSE; }
  bool const ok = cudf_spark::expand_rle_dictionary_ids(
    std::span<uint8_t const>{reinterpret_cast<uint8_t const*>(input_ptr),
                             static_cast<std::size_t>(size)},
    std::span<uint8_t>{reinterpret_cast<uint8_t*>(output_ptr), static_cast<std::size_t>(count)},
    count,
    base,
    entries);
  return ok ? JNI_TRUE : JNI_FALSE;
}

jboolean do_packed_expand_remap(
  JNIEnv* env, jlong input_ptr, jint size, jlong output_ptr, jint count, jbyteArray remap_arr)
{
  if (input_ptr == 0 || output_ptr == 0 || size <= 0 || count <= 0 || remap_arr == nullptr) {
    return JNI_FALSE;
  }
  jsize const entries = env->GetArrayLength(remap_arr);
  if (entries <= 0 || entries > 256) { return JNI_FALSE; }
  uint8_t remap[256]{};
  env->GetByteArrayRegion(remap_arr, 0, entries, reinterpret_cast<jbyte*>(remap));
  if (env->ExceptionCheck()) { return JNI_FALSE; }

  bool const ok = cudf_spark::expand_rle_dictionary_ids_remap(
    std::span<uint8_t const>{reinterpret_cast<uint8_t const*>(input_ptr),
                             static_cast<std::size_t>(size)},
    std::span<uint8_t>{reinterpret_cast<uint8_t*>(output_ptr), static_cast<std::size_t>(count)},
    count,
    std::span<uint8_t const>{remap, static_cast<std::size_t>(entries)});
  return ok ? JNI_TRUE : JNI_FALSE;
}

void do_packed_unpack_bytes(
  JNIEnv* env, jlong stream_ptr, jlong chars_ptr, jlong offsets_ptr, jint rows, jbyteArray dict_arr)
{
  JNI_TRY
  {
    JNI_EXPECTS(dict_arr != nullptr, "Null byte dictionary array", std::invalid_argument);
    jsize const entries = env->GetArrayLength(dict_arr);
    JNI_EXPECTS(entries >= 1 && entries <= 256, "Invalid byte dictionary length", std::invalid_argument);
    uint8_t dict[256]{};
    env->GetByteArrayRegion(dict_arr, 0, entries, reinterpret_cast<jbyte*>(dict));
    if (env->ExceptionCheck()) { return; }

    cudf::jni::auto_set_device(env);
    cudf_spark::unpack_byte_dictionary_strings(
      reinterpret_cast<uint8_t*>(chars_ptr),
      reinterpret_cast<int32_t*>(offsets_ptr),
      rows,
      std::span<uint8_t const>{dict, static_cast<std::size_t>(entries)},
      cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream_ptr)});
  }
  JNI_CATCH(env, );
}

void do_packed_init_offsets(JNIEnv* env, jlong stream_ptr, jlong offsets_ptr, jint rows)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudf_spark::init_unit_string_offsets(
      reinterpret_cast<int32_t*>(offsets_ptr),
      rows,
      cuda::stream_ref{reinterpret_cast<cudaStream_t>(stream_ptr)});
  }
  JNI_CATCH(env, );
}

}  // namespace

extern "C" {

// ============================================================================
// 1. Public com.nvidia.spark.rapids.jni.ExactReduction entry points
// ============================================================================

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_ExactReduction_nativeFilterRanges(
  JNIEnv* env, jclass, jlong stream, jint rows, jlongArray bounds, jlong output)
{
  do_exact_filter(env, stream, rows, bounds, output, false);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_ExactReduction_nativeFilterPredicateTree(
  JNIEnv* env, jclass, jlong stream, jint rows, jlongArray program, jlong output)
{
  do_exact_filter(env, stream, rows, program, output, true);
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_ExactReduction_nativeRuns(
  JNIEnv* env,
  jclass,
  jlong stream,
  jlong scratch,
  jint n,
  jlong keys,
  jlong values,
  jlong output,
  jlong stride)
{
  return do_exact_runs(env, stream, scratch, n, keys, values, output, stride);
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_ExactReduction_nativeRuns2(
  JNIEnv* env,
  jclass,
  jlong stream,
  jlong scratch,
  jint n,
  jlong keys0,
  jlong keys1,
  jlong values,
  jlong output,
  jlong stride)
{
  return do_exact_runs2(env, stream, scratch, n, keys0, keys1, values, output, stride);
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_ExactReduction_nativeReduce(
  JNIEnv* env,
  jclass,
  jlong stream,
  jlong scratch,
  jlong capacity,
  jint n,
  jlongArray offsets,
  jlongArray chars,
  jlongArray terms)
{
  auto const tp = parse_jni_identity_terms(env, terms);
  return tp.has_value()
           ? do_exact_reduce_ascii(env, stream, scratch, capacity, n, 0, offsets, chars, *tp)
           : nullptr;
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_ExactReduction_nativeReduceMasked(
  JNIEnv* env,
  jclass,
  jlong stream,
  jlong scratch,
  jlong capacity,
  jint n,
  jlong mask,
  jlongArray offsets,
  jlongArray chars,
  jlongArray cols,
  jdoubleArray consts,
  jintArray prog,
  jintArray prog_off)
{
  auto const tp = parse_jni_term_program(env, cols, consts, prog, prog_off);
  return tp.has_value()
           ? do_exact_reduce_ascii(env, stream, scratch, capacity, n, mask, offsets, chars, *tp)
           : nullptr;
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_ExactReduction_nativeReduceGeneral(
  JNIEnv* env,
  jclass,
  jlong stream,
  jlong scratch,
  jlong capacity,
  jint n,
  jintArray kinds,
  jlongArray data1,
  jlongArray data2,
  jlongArray terms)
{
  auto const tp = parse_jni_identity_terms(env, terms);
  return tp.has_value()
           ? do_exact_reduce_general(env, stream, scratch, capacity, n, 0, kinds, data1, data2, *tp)
           : nullptr;
}

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_ExactReduction_nativeReduceGeneralMasked(
  JNIEnv* env,
  jclass,
  jlong stream,
  jlong scratch,
  jlong capacity,
  jint n,
  jlong mask,
  jintArray kinds,
  jlongArray data1,
  jlongArray data2,
  jlongArray cols,
  jdoubleArray consts,
  jintArray prog,
  jintArray prog_off)
{
  auto const tp = parse_jni_term_program(env, cols, consts, prog, prog_off);
  return tp.has_value()
           ? do_exact_reduce_general(
               env, stream, scratch, capacity, n, mask, kinds, data1, data2, *tp)
           : nullptr;
}

// ============================================================================
// 2. Drop-in rtm-support-spark500 com.nvidia.spark.rapids.ExactReduction ABI
// ============================================================================

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_ExactReduction_filterRanges(
  JNIEnv* env, jobject, jlong stream, jint rows, jlongArray bounds, jlong output)
{
  do_exact_filter(env, stream, rows, bounds, output, false);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_ExactReduction_filterPredicateTree(
  JNIEnv* env, jobject, jlong stream, jint rows, jlongArray program, jlong output)
{
  do_exact_filter(env, stream, rows, program, output, true);
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_ExactReduction_runs(
  JNIEnv* env,
  jobject,
  jlong stream,
  jlong scratch,
  jint n,
  jlong keys,
  jlong values,
  jlong output,
  jlong stride)
{
  return do_exact_runs(env, stream, scratch, n, keys, values, output, stride);
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_ExactReduction_runs2(
  JNIEnv* env,
  jobject,
  jlong stream,
  jlong scratch,
  jint n,
  jlong keys0,
  jlong keys1,
  jlong values,
  jlong output,
  jlong stride)
{
  return do_exact_runs2(env, stream, scratch, n, keys0, keys1, values, output, stride);
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_ExactReduction_reduce(
  JNIEnv* env,
  jobject,
  jlong stream,
  jlong scratch,
  jlong capacity,
  jint n,
  jlongArray offsets,
  jlongArray chars,
  jlongArray terms)
{
  auto const tp = parse_jni_identity_terms(env, terms);
  return tp.has_value()
           ? do_exact_reduce_ascii(env, stream, scratch, capacity, n, 0, offsets, chars, *tp)
           : nullptr;
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_ExactReduction_reduceMasked(
  JNIEnv* env,
  jobject,
  jlong stream,
  jlong scratch,
  jlong capacity,
  jint n,
  jlong mask,
  jlongArray offsets,
  jlongArray chars,
  jlongArray cols,
  jdoubleArray consts,
  jintArray prog,
  jintArray prog_off)
{
  auto const tp = parse_jni_term_program(env, cols, consts, prog, prog_off);
  return tp.has_value()
           ? do_exact_reduce_ascii(env, stream, scratch, capacity, n, mask, offsets, chars, *tp)
           : nullptr;
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_ExactReduction_reduceGeneral(
  JNIEnv* env,
  jobject,
  jlong stream,
  jlong scratch,
  jlong capacity,
  jint n,
  jintArray kinds,
  jlongArray data1,
  jlongArray data2,
  jlongArray terms)
{
  auto const tp = parse_jni_identity_terms(env, terms);
  return tp.has_value()
           ? do_exact_reduce_general(env, stream, scratch, capacity, n, 0, kinds, data1, data2, *tp)
           : nullptr;
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_ExactReduction_reduceGeneralMasked(
  JNIEnv* env,
  jobject,
  jlong stream,
  jlong scratch,
  jlong capacity,
  jint n,
  jlong mask,
  jintArray kinds,
  jlongArray data1,
  jlongArray data2,
  jlongArray cols,
  jdoubleArray consts,
  jintArray prog,
  jintArray prog_off)
{
  auto const tp = parse_jni_term_program(env, cols, consts, prog, prog_off);
  return tp.has_value()
           ? do_exact_reduce_general(
               env, stream, scratch, capacity, n, mask, kinds, data1, data2, *tp)
           : nullptr;
}

// ============================================================================
// 3. Public com.nvidia.spark.rapids.jni.PackedPages + HybridBloom entry points
// ============================================================================

JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_jni_PackedPages_nativeInitNvcomp(
  JNIEnv* env, jclass, jstring path_jstr)
{
  return do_packed_init_nvcomp(env, path_jstr);
}

JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_jni_PackedPages_nativeDecode(
  JNIEnv* env, jclass, jlong stream, jlong scratch, jlong capacity, jlongArray input)
{
  return do_packed_decode(env, stream, scratch, capacity, input);
}

JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_jni_PackedPages_nativeExpand(
  JNIEnv*, jclass, jlong input, jint size, jlong output, jint count, jint base, jint entries)
{
  return do_packed_expand(input, size, output, count, base, entries);
}

JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_jni_PackedPages_nativeExpandRemap(
  JNIEnv* env, jclass, jlong input, jint size, jlong output, jint count, jbyteArray remap)
{
  return do_packed_expand_remap(env, input, size, output, count, remap);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_PackedPages_nativeUnpackBytes(
  JNIEnv* env, jclass, jlong stream, jlong chars, jlong offsets, jint rows, jbyteArray dict)
{
  do_packed_unpack_bytes(env, stream, chars, offsets, rows, dict);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_PackedPages_nativeInitOffsets(
  JNIEnv* env, jclass, jlong stream, jlong offsets, jint rows)
{
  do_packed_init_offsets(env, stream, offsets, rows);
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_PackedPages_nativeBuildHybridBloom(
  JNIEnv* env,
  jclass,
  jlong col_view_handle,
  jint version,
  jint num_hashes,
  jlong num_bits,
  jint seed,
  jlong xxhash_seed,
  jboolean prehashed)
{
  JNI_NULL_CHECK(env, col_view_handle, "build_keys column_view is null", nullptr);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& col = *std::bit_cast<cudf::column_view const*>(col_view_handle);
    cudf_spark::HybridBloomParams params{
      .version     = version,
      .num_hashes  = num_hashes,
      .num_bits    = num_bits,
      .seed        = seed,
      .xxhash_seed = xxhash_seed,
    };
    auto bloom_buf =
      std::make_unique<rmm::device_buffer>(cudf_spark::hybrid_bloom_build(col, params, prehashed == JNI_TRUE));
    cudf::jni::native_jlongArray out(env, 3);
    out[0] = std::bit_cast<jlong>(bloom_buf->data());
    out[1] = static_cast<jlong>(bloom_buf->size());
    out[2] = std::bit_cast<jlong>(bloom_buf.release());
    return out.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_PackedPages_nativeProbeHybridBloom(
  JNIEnv* env,
  jclass,
  jlong bloom_addr,
  jlong bloom_len,
  jlong col_view_handle,
  jlong xxhash_seed,
  jboolean prehashed)
{
  JNI_NULL_CHECK(env, bloom_addr, "bloom_addr is null", 0);
  JNI_NULL_CHECK(env, col_view_handle, "probe_keys column_view is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& col = *std::bit_cast<cudf::column_view const*>(col_view_handle);
    cudf::device_span<uint8_t const> bloom_span{
      std::bit_cast<uint8_t const*>(bloom_addr), static_cast<std::size_t>(bloom_len)};
    auto hits =
      cudf_spark::hybrid_bloom_probe(bloom_span, col, xxhash_seed, prehashed == JNI_TRUE);
    return cudf::jni::release_as_jlong(hits);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_PackedPages_nativeExpandHybridBloomMask(
  JNIEnv* env, jclass, jlong mask_view_handle, jlong hits_view_handle)
{
  JNI_NULL_CHECK(env, mask_view_handle, "mask_view is null", 0);
  JNI_NULL_CHECK(env, hits_view_handle, "hits_view is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const& mask = *std::bit_cast<cudf::column_view const*>(mask_view_handle);
    auto const& hits = *std::bit_cast<cudf::column_view const*>(hits_view_handle);
    auto expanded    = cudf_spark::hybrid_bloom_expand_mask(mask, hits);
    return cudf::jni::release_as_jlong(expanded);
  }
  JNI_CATCH(env, 0);
}

// ============================================================================
// 4. Drop-in rtm-support-spark500 com.nvidia.spark.rapids.parquet.PackedPages ABI
// ============================================================================

JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_parquet_PackedPages_initNvcomp(
  JNIEnv* env, jobject, jstring path_jstr)
{
  return do_packed_init_nvcomp(env, path_jstr);
}

JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_parquet_PackedPages_decode(
  JNIEnv* env, jobject, jlong stream, jlong scratch, jlong capacity, jlongArray input)
{
  return do_packed_decode(env, stream, scratch, capacity, input);
}

JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_parquet_PackedPages_expand(
  JNIEnv*, jobject, jlong input, jint size, jlong output, jint count, jint base, jint entries)
{
  return do_packed_expand(input, size, output, count, base, entries);
}

JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_parquet_PackedPages_expandRemap(
  JNIEnv* env, jobject, jlong input, jint size, jlong output, jint count, jbyteArray remap)
{
  return do_packed_expand_remap(env, input, size, output, count, remap);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_parquet_PackedPages_unpackBytes(
  JNIEnv* env, jobject, jlong stream, jlong chars, jlong offsets, jint rows, jbyteArray dict)
{
  do_packed_unpack_bytes(env, stream, chars, offsets, rows, dict);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_parquet_PackedPages_initOffsets(
  JNIEnv* env, jobject, jlong stream, jlong offsets, jint rows)
{
  do_packed_init_offsets(env, stream, offsets, rows);
}

}  // extern "C"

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

#include <cudf/column/column.hpp>
#include <cudf/copying.hpp>
#include <cudf/dictionary/dictionary_column_view.hpp>
#include <cudf/dictionary/dictionary_factories.hpp>
#include <cudf/dictionary/encode.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf_spark/dictionary_strings.hpp>

#include <bit>
#include <memory>
#include <utility>

namespace {

std::unique_ptr<cudf::column> to_owned_column(cudf_spark_jni::dictionary_string_result&& res)
{
  if (res.output.type().id() != cudf::type_id::DICTIONARY32) {
    return std::move(res.storage);
  }
  auto const indices_child = res.output.child(cudf::dictionary_column_view::indices_column_index);
  auto const logical_indices =
    (res.output.offset() == 0 && indices_child.size() == res.output.size())
      ? indices_child
      : cudf::slice(indices_child, {res.output.offset(), res.output.offset() + res.output.size()})
          .front();
  auto indices_col = std::make_unique<cudf::column>(logical_indices);
  auto null_mask   = res.output.nullable()
                       ? cudf::copy_bitmask(res.output)
                       : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED);
  auto const nulls = res.output.nullable()
                       ? (res.output.null_count() >= 0
                            ? res.output.null_count()
                            : cudf::null_count(null_mask.data(), 0, res.output.size()))
                       : 0;
  return cudf::make_dictionary_column(
    std::move(res.storage), std::move(indices_col), std::move(null_mask), nulls);
}

cudf::column_view make_borrowed_dict_view(cudf::column_view const& keys,
                                          cudf::column_view const& indices)
{
  if (indices.is_empty() && keys.is_empty()) {
    return cudf::column_view{cudf::data_type{cudf::type_id::DICTIONARY32}, 0, nullptr, nullptr, 0};
  }
  cudf::column_view const child_indices{
    indices.type(), indices.offset() + indices.size(), indices.head(), nullptr, 0, 0};
  return cudf::column_view{cudf::data_type{cudf::type_id::DICTIONARY32},
                           indices.size(),
                           nullptr,
                           indices.null_mask(),
                           indices.null_count(),
                           indices.offset(),
                           {child_indices, keys}};
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_encodeNative(
  JNIEnv* env, jclass, jlong j_input)
{
  JNI_NULL_CHECK(env, j_input, "input column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* input = std::bit_cast<cudf::column_view const*>(j_input);
    auto encoded      = cudf::dictionary::encode(*input);
    return cudf::jni::ptr_as_jlong(encoded.release());
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_sliceNative(
  JNIEnv* env, jclass, jlong j_dict_col, jint start, jint end)
{
  JNI_NULL_CHECK(env, j_dict_col, "dictionary column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* col    = std::bit_cast<cudf::column const*>(j_dict_col);
    auto const sliced  = cudf::slice(col->view(), {start, end}).front();
    if (sliced.type().id() != cudf::type_id::DICTIONARY32) {
      auto copy = std::make_unique<cudf::column>(sliced);
      return cudf::jni::ptr_as_jlong(copy.release());
    }
    cudf::dictionary_column_view const dict_view{sliced};
    auto keys_copy = std::make_unique<cudf::column>(dict_view.keys());
    auto const idx_child = dict_view.indices();
    auto const logical_idx =
      cudf::slice(idx_child, {dict_view.offset(), dict_view.offset() + dict_view.size()}).front();
    auto idx_copy  = std::make_unique<cudf::column>(logical_idx);
    auto null_mask = sliced.nullable()
                       ? cudf::copy_bitmask(sliced)
                       : cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED);
    auto const nulls = sliced.nullable()
                         ? (sliced.null_count() >= 0
                              ? sliced.null_count()
                              : cudf::null_count(null_mask.data(), 0, sliced.size()))
                         : 0;
    auto out = cudf::make_dictionary_column(
      std::move(keys_copy), std::move(idx_copy), std::move(null_mask), nulls);
    return cudf::jni::ptr_as_jlong(out.release());
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_isDictionaryNative(
  JNIEnv* env, jclass, jlong j_col)
{
  JNI_NULL_CHECK(env, j_col, "column handle is null", JNI_FALSE);
  auto const* col = std::bit_cast<cudf::column const*>(j_col);
  return col->type().id() == cudf::type_id::DICTIONARY32 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_rowCountNative(
  JNIEnv* env, jclass, jlong j_col)
{
  JNI_NULL_CHECK(env, j_col, "column handle is null", 0);
  auto const* col = std::bit_cast<cudf::column const*>(j_col);
  return static_cast<jint>(col->size());
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_keysCountNative(
  JNIEnv* env, jclass, jlong j_col)
{
  JNI_NULL_CHECK(env, j_col, "column handle is null", 0);
  auto const* col = std::bit_cast<cudf::column const*>(j_col);
  if (col->type().id() != cudf::type_id::DICTIONARY32) { return 0; }
  return static_cast<jint>(cudf::dictionary_column_view{col->view()}.keys_size());
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_decodeNative(
  JNIEnv* env, jclass, jlong j_col)
{
  JNI_NULL_CHECK(env, j_col, "column handle is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* col = std::bit_cast<cudf::column const*>(j_col);
    if (col->type().id() == cudf::type_id::DICTIONARY32) {
      return cudf::jni::release_as_jlong(
        cudf::dictionary::decode(cudf::dictionary_column_view{col->view()}));
    }
    return cudf::jni::release_as_jlong(std::make_unique<cudf::column>(col->view()));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_closeNative(
  JNIEnv* env, jclass, jlong j_col)
{
  JNI_TRY
  {
    if (j_col != 0) {
      cudf::jni::auto_set_device(env);
      std::unique_ptr<cudf::column> owned{std::bit_cast<cudf::column*>(j_col)};
    }
  }
  JNI_CATCH(env, );
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_toUpperDict(
  JNIEnv* env, jclass, jlong j_dict_col, jint max_retained_keys)
{
  JNI_NULL_CHECK(env, j_dict_col, "dictionary column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* col = std::bit_cast<cudf::column const*>(j_dict_col);
    auto out        = to_owned_column(cudf_spark_jni::dictionary_to_upper(
      cudf::dictionary_column_view{col->view()}, static_cast<cudf::size_type>(max_retained_keys)));
    return cudf::jni::ptr_as_jlong(out.release());
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_toLowerDict(
  JNIEnv* env, jclass, jlong j_dict_col, jint max_retained_keys)
{
  JNI_NULL_CHECK(env, j_dict_col, "dictionary column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* col = std::bit_cast<cudf::column const*>(j_dict_col);
    auto out        = to_owned_column(cudf_spark_jni::dictionary_to_lower(
      cudf::dictionary_column_view{col->view()}, static_cast<cudf::size_type>(max_retained_keys)));
    return cudf::jni::ptr_as_jlong(out.release());
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_trimDict(
  JNIEnv* env, jclass, jlong j_dict_col, jint max_retained_keys)
{
  JNI_NULL_CHECK(env, j_dict_col, "dictionary column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* col = std::bit_cast<cudf::column const*>(j_dict_col);
    auto out        = to_owned_column(cudf_spark_jni::dictionary_trim(
      cudf::dictionary_column_view{col->view()}, static_cast<cudf::size_type>(max_retained_keys)));
    return cudf::jni::ptr_as_jlong(out.release());
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_startsWithDict(
  JNIEnv* env, jclass, jlong j_dict_col, jlong j_target)
{
  JNI_NULL_CHECK(env, j_dict_col, "dictionary column is null", 0);
  JNI_NULL_CHECK(env, j_target, "target scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* col    = std::bit_cast<cudf::column const*>(j_dict_col);
    auto const* target = std::bit_cast<cudf::string_scalar const*>(j_target);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::dictionary_starts_with(cudf::dictionary_column_view{col->view()}, *target));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_endsWithDict(
  JNIEnv* env, jclass, jlong j_dict_col, jlong j_target)
{
  JNI_NULL_CHECK(env, j_dict_col, "dictionary column is null", 0);
  JNI_NULL_CHECK(env, j_target, "target scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* col    = std::bit_cast<cudf::column const*>(j_dict_col);
    auto const* target = std::bit_cast<cudf::string_scalar const*>(j_target);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::dictionary_ends_with(cudf::dictionary_column_view{col->view()}, *target));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_containsDict(
  JNIEnv* env, jclass, jlong j_dict_col, jlong j_target)
{
  JNI_NULL_CHECK(env, j_dict_col, "dictionary column is null", 0);
  JNI_NULL_CHECK(env, j_target, "target scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* col    = std::bit_cast<cudf::column const*>(j_dict_col);
    auto const* target = std::bit_cast<cudf::string_scalar const*>(j_target);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::dictionary_contains(cudf::dictionary_column_view{col->view()}, *target));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_startsWithKeysIndices(
  JNIEnv* env, jclass, jlong j_keys, jlong j_indices, jlong j_target)
{
  JNI_NULL_CHECK(env, j_keys, "keys column is null", 0);
  JNI_NULL_CHECK(env, j_indices, "indices column is null", 0);
  JNI_NULL_CHECK(env, j_target, "target scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* keys    = std::bit_cast<cudf::column_view const*>(j_keys);
    auto const* indices = std::bit_cast<cudf::column_view const*>(j_indices);
    auto const* target  = std::bit_cast<cudf::string_scalar const*>(j_target);
    auto const dict_v   = make_borrowed_dict_view(*keys, *indices);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::dictionary_starts_with(cudf::dictionary_column_view{dict_v}, *target));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_endsWithKeysIndices(
  JNIEnv* env, jclass, jlong j_keys, jlong j_indices, jlong j_target)
{
  JNI_NULL_CHECK(env, j_keys, "keys column is null", 0);
  JNI_NULL_CHECK(env, j_indices, "indices column is null", 0);
  JNI_NULL_CHECK(env, j_target, "target scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* keys    = std::bit_cast<cudf::column_view const*>(j_keys);
    auto const* indices = std::bit_cast<cudf::column_view const*>(j_indices);
    auto const* target  = std::bit_cast<cudf::string_scalar const*>(j_target);
    auto const dict_v   = make_borrowed_dict_view(*keys, *indices);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::dictionary_ends_with(cudf::dictionary_column_view{dict_v}, *target));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_containsKeysIndices(
  JNIEnv* env, jclass, jlong j_keys, jlong j_indices, jlong j_target)
{
  JNI_NULL_CHECK(env, j_keys, "keys column is null", 0);
  JNI_NULL_CHECK(env, j_indices, "indices column is null", 0);
  JNI_NULL_CHECK(env, j_target, "target scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* keys    = std::bit_cast<cudf::column_view const*>(j_keys);
    auto const* indices = std::bit_cast<cudf::column_view const*>(j_indices);
    auto const* target  = std::bit_cast<cudf::string_scalar const*>(j_target);
    auto const dict_v   = make_borrowed_dict_view(*keys, *indices);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::dictionary_contains(cudf::dictionary_column_view{dict_v}, *target));
  }
  JNI_CATCH(env, 0);
}

}  // extern "C"

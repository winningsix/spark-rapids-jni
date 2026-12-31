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
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf_spark/dictionary_strings.hpp>

#include <rmm/device_buffer.hpp>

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
  auto null_mask   = res.output.nullable() ? cudf::copy_bitmask(res.output) : rmm::device_buffer{};
  auto const nulls = res.output.nullable()
                       ? (res.output.null_count() >= 0
                            ? res.output.null_count()
                            : cudf::null_count(static_cast<cudf::bitmask_type const*>(null_mask.data()),
                                               0,
                                               res.output.size()))
                       : 0;
  return cudf::make_dictionary_column(
    std::move(res.storage), std::move(indices_col), std::move(null_mask), nulls);
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_toUpper(
  JNIEnv* env, jclass, jlong j_input, jint max_retained_keys)
{
  JNI_NULL_CHECK(env, j_input, "input column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* input = std::bit_cast<cudf::column_view const*>(j_input);
    return cudf::jni::release_as_jlong(to_owned_column(cudf_spark_jni::dictionary_to_upper(
      cudf::dictionary_column_view{*input}, static_cast<cudf::size_type>(max_retained_keys))));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_toLower(
  JNIEnv* env, jclass, jlong j_input, jint max_retained_keys)
{
  JNI_NULL_CHECK(env, j_input, "input column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* input = std::bit_cast<cudf::column_view const*>(j_input);
    return cudf::jni::release_as_jlong(to_owned_column(cudf_spark_jni::dictionary_to_lower(
      cudf::dictionary_column_view{*input}, static_cast<cudf::size_type>(max_retained_keys))));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_trim(
  JNIEnv* env, jclass, jlong j_input, jint max_retained_keys)
{
  JNI_NULL_CHECK(env, j_input, "input column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* input = std::bit_cast<cudf::column_view const*>(j_input);
    return cudf::jni::release_as_jlong(to_owned_column(cudf_spark_jni::dictionary_trim(
      cudf::dictionary_column_view{*input}, static_cast<cudf::size_type>(max_retained_keys))));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_startsWith(
  JNIEnv* env, jclass, jlong j_input, jlong j_target)
{
  JNI_NULL_CHECK(env, j_input, "input column is null", 0);
  JNI_NULL_CHECK(env, j_target, "target scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* input  = std::bit_cast<cudf::column_view const*>(j_input);
    auto const* target = std::bit_cast<cudf::string_scalar const*>(j_target);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::dictionary_starts_with(cudf::dictionary_column_view{*input}, *target));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_endsWith(
  JNIEnv* env, jclass, jlong j_input, jlong j_target)
{
  JNI_NULL_CHECK(env, j_input, "input column is null", 0);
  JNI_NULL_CHECK(env, j_target, "target scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* input  = std::bit_cast<cudf::column_view const*>(j_input);
    auto const* target = std::bit_cast<cudf::string_scalar const*>(j_target);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::dictionary_ends_with(cudf::dictionary_column_view{*input}, *target));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_DictionaryStrings_contains(
  JNIEnv* env, jclass, jlong j_input, jlong j_target)
{
  JNI_NULL_CHECK(env, j_input, "input column is null", 0);
  JNI_NULL_CHECK(env, j_target, "target scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* input  = std::bit_cast<cudf::column_view const*>(j_input);
    auto const* target = std::bit_cast<cudf::string_scalar const*>(j_target);
    return cudf::jni::release_as_jlong(
      cudf_spark_jni::dictionary_contains(cudf::dictionary_column_view{*input}, *target));
  }
  JNI_CATCH(env, 0);
}

}  // extern "C"

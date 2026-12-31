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

#include <cudf_spark/predicates.hpp>

#include <bit>

extern "C" {

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_SparkPredicates_binaryOpColumns(
  JNIEnv* env, jclass, jlong j_lhs, jlong j_rhs, jint op_ordinal)
{
  JNI_NULL_CHECK(env, j_lhs, "lhs column is null", 0);
  JNI_NULL_CHECK(env, j_rhs, "rhs column is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* lhs = std::bit_cast<cudf::column_view const*>(j_lhs);
    auto const* rhs = std::bit_cast<cudf::column_view const*>(j_rhs);
    auto const kind = static_cast<cudf_spark_jni::spark_binary_operator>(op_ordinal);
    return cudf::jni::release_as_jlong(cudf_spark_jni::spark_binary_operation(*lhs, *rhs, kind));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_SparkPredicates_binaryOpScalar(
  JNIEnv* env, jclass, jlong j_lhs, jlong j_rhs_scalar, jint op_ordinal)
{
  JNI_NULL_CHECK(env, j_lhs, "lhs column is null", 0);
  JNI_NULL_CHECK(env, j_rhs_scalar, "rhs scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* lhs = std::bit_cast<cudf::column_view const*>(j_lhs);
    auto const* rhs = std::bit_cast<cudf::scalar const*>(j_rhs_scalar);
    auto const kind = static_cast<cudf_spark_jni::spark_binary_operator>(op_ordinal);
    return cudf::jni::release_as_jlong(cudf_spark_jni::spark_binary_operation(*lhs, *rhs, kind));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_SparkPredicates_binaryOpScalarAsync(
  JNIEnv* env, jclass, jlong j_lhs, jlong j_rhs_scalar, jboolean rhs_is_valid, jint op_ordinal)
{
  JNI_NULL_CHECK(env, j_lhs, "lhs column is null", 0);
  JNI_NULL_CHECK(env, j_rhs_scalar, "rhs scalar is null", 0);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto const* lhs = std::bit_cast<cudf::column_view const*>(j_lhs);
    auto const* rhs = std::bit_cast<cudf::scalar const*>(j_rhs_scalar);
    auto const kind = static_cast<cudf_spark_jni::spark_binary_operator>(op_ordinal);
    return cudf::jni::release_as_jlong(cudf_spark_jni::spark_binary_operation(
      *lhs, cudf_spark_jni::spark_scalar{*rhs, static_cast<bool>(rhs_is_valid)}, kind));
  }
  JNI_CATCH(env, 0);
}

}  // extern "C"

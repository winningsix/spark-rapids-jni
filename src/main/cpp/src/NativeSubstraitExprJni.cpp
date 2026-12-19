/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "exception_with_row_index_jni.hpp"

#include <cudf_spark/expr/engine.hpp>

#include <cudf/stream_compaction.hpp>

namespace {
using namespace cudf_spark;
using expr::CompiledExpression;

std::string_view bytes(cudf::jni::native_jbyteArray const& data)
{
  return {reinterpret_cast<char const*>(data.data()), static_cast<size_t>(data.size())};
}
}  // namespace

extern "C" {
JNIEXPORT jboolean JNICALL Java_com_nvidia_spark_rapids_jni_NativeSubstraitExpr_supported(
  JNIEnv* env, jclass, jbyteArray data)
{
  JNI_TRY
  {
    return expr::check_supported(bytes(cudf::jni::native_jbyteArray(env, data)));
  }
  JNI_CATCH(env, false);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_NativeSubstraitExpr_create(
  JNIEnv* env, jclass, jbyteArray data, jstring directory)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    expr::Options options;
    std::string const path = cudf::jni::native_jstring(env, directory);
    options.cache_directory = path;
    auto compiled = expr::compile(bytes(cudf::jni::native_jbyteArray(env, data)), options);
    return cudf::jni::ptr_as_jlong(new CompiledExpression(std::move(compiled)));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_NativeSubstraitExpr_destroy(
  JNIEnv* env, jclass, jlong handle)
{
  JNI_TRY
  {
    delete reinterpret_cast<CompiledExpression*>(handle);
  }
  JNI_CATCH(env, );
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_NativeSubstraitExpr_evaluate(
  JNIEnv* env, jclass, jlong handle, jlongArray views, jboolean filter)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    CUDF_EXPECTS(handle, "Missing expression handle");
    cudf::jni::native_jlongArray inputs(env, views);
    std::vector<cudf::column_view> columns;
    for (auto ptr : inputs) {
      CUDF_EXPECTS(ptr, "Closed input column");
      columns.push_back(*reinterpret_cast<cudf::column_view const*>(ptr));
    }
    ExecContext ctx;
    cudf::table_view input(columns);
    auto output = expr::execute_table(*reinterpret_cast<CompiledExpression const*>(handle), input, ctx);
    if (filter) {
      CUDF_EXPECTS(output->num_columns() == 1, "Expected one predicate");
      output = cudf::apply_retention_mask(input, output->view().column(0), ctx.stream, ctx.mr);
    }
    return cudf::jni::convert_table_for_return(env, output);
  }
  CATCH_EXCEPTION_WITH_ROW_INDEX(env, nullptr);
}
}  // extern "C"

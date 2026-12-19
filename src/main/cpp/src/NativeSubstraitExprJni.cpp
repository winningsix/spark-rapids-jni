/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "exception_with_row_index_jni.hpp"

#include <cudf_spark/expr/engine.hpp>

#include <cuda.h>

#include <list>

namespace {
using namespace cudf_spark;
using expr::CompiledExpression;

std::string_view bytes(cudf::jni::native_jbyteArray const& data)
{
  return {reinterpret_cast<char const*>(data.data()), static_cast<size_t>(data.size())};
}

// Repeated partitions often run on the same executor thread. Retain a small
// number of immutable programs to avoid reloading and unloading their cubins.
// Never cache input views, output buffers or the task's memory resource.
CompiledExpression compile_plan(std::string_view data, expr::Options const& options)
{
  struct Entry {
    unsigned long long context;
    std::string bytes;
    CompiledExpression plan;
  };
  constexpr size_t max_entries = 4;
  constexpr size_t max_bytes   = 64 * 1024;
  thread_local std::list<Entry> cache;
  CUcontext current{};
  unsigned long long id{};
  if (data.size() > max_bytes || options.cache_directory.empty() ||
      cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current ||
      cuCtxGetId(current, &id) != CUDA_SUCCESS) {
    return expr::compile(data, options);
  }
  for (auto it = cache.begin(); it != cache.end(); ++it) {
    if (it->context == id && it->bytes == data) {
      cache.splice(cache.begin(), cache, it);
      return cache.front().plan;
    }
  }
  auto compiled = expr::compile(data, options);
  cache.push_front({id, std::string(data), compiled});
  if (cache.size() > max_entries) cache.pop_back();
  return compiled;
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
    // Cache.DIRECTORY is final for the lifetime of this JVM's JNI library.
    // Retain the decoded path only, never the JNI local reference.
    static auto const options = [env, directory] {
      expr::Options opts;
      opts.cache_directory = std::string(cudf::jni::native_jstring(env, directory));
      return opts;
    }();
    auto compiled = compile_plan(bytes(cudf::jni::native_jbyteArray(env, data)), options);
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
    columns.reserve(inputs.size());
    for (auto ptr : inputs) {
      CUDF_EXPECTS(ptr, "Closed input column");
      columns.push_back(*reinterpret_cast<cudf::column_view const*>(ptr));
    }
    // The handles are read-only. Release the array before submitting GPU work.
    inputs.cancel();
    ExecContext ctx;
    cudf::table_view input(columns);
    auto const& plan = *reinterpret_cast<CompiledExpression const*>(handle);
    auto output      = expr::execute_table(plan, std::move(input), ctx, filter);
    return cudf::jni::convert_table_for_return(env, output);
  }
  CATCH_EXCEPTION_WITH_ROW_INDEX(env, nullptr);
}
}  // extern "C"

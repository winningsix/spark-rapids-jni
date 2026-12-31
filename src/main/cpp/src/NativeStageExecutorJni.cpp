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

#include <cudf_spark/plan/stage_plan_ir.hpp>
#include <cudf_spark/spill/cucascade_pool.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
T& checked_ptr(jlong handle, char const* name)
{
  JNI_EXPECTS(handle != 0, std::string{"Closed or null "} + name + " handle", std::invalid_argument);
  return *reinterpret_cast<T*>(handle);
}

std::vector<cudf::table_view> unpack_input_views(JNIEnv* env, jlongArray input_handles)
{
  std::vector<cudf::table_view> views{};
  if (input_handles == nullptr) { return views; }
  cudf::jni::native_jlongArray raw_handles(env, input_handles);
  views.reserve(static_cast<std::size_t>(raw_handles.size()));
  for (int i = 0; i < raw_handles.size(); ++i) {
    views.push_back(checked_ptr<cudf::table_view const>(raw_handles[i], "input Table"));
  }
  return views;
}

void write_metrics_array(JNIEnv* env,
                         jlongArray out_metrics,
                         cudf_spark::StageExecutionResult const& res)
{
  if (out_metrics == nullptr) { return; }
  cudf::jni::native_jlongArray metrics_out(env, out_metrics);
  JNI_EXPECTS(metrics_out.size() >= 10, "outMetrics array must have length >= 10", std::invalid_argument);
  metrics_out[0] = static_cast<jlong>(res.metrics.rows_in);
  metrics_out[1] = static_cast<jlong>(res.metrics.rows_out);
  metrics_out[2] = static_cast<jlong>(res.metrics.elapsed_us);
  metrics_out[3] = static_cast<jlong>(res.metrics.last_join_engine);
  metrics_out[4] = static_cast<jlong>(res.metrics.last_agg_engine);
  metrics_out[5] = static_cast<jlong>(res.nested_sink_stats.bytes_written);
  metrics_out[6] = static_cast<jlong>(res.nested_sink_stats.device_write_calls);
  metrics_out[7] = static_cast<jlong>(res.nested_sink_stats.chunks_flushed);
  metrics_out[8] = static_cast<jlong>(res.shuffle_partition_slabs.size());
  uint64_t total_slab_bytes = 0;
  for (auto const& part_slabs : res.shuffle_partition_slabs) {
    for (auto const& slab : part_slabs) { total_slab_bytes += slab.total_bytes(); }
  }
  metrics_out[9] = static_cast<jlong>(total_slab_bytes);
}

}  // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_nvidia_spark_rapids_jni_NativeStageExecutor_nativeIsCuCascadeEnabled(JNIEnv*, jclass)
{
  return cudf_spark::CuCascadeSpillPool::is_cucascade_enabled() ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_NativeStageExecutor_nativeCreateSpillPool(
  JNIEnv* env,
  jclass,
  jint device_id,
  jlong gpu_capacity_bytes,
  jlong host_capacity_bytes,
  jlong disk_capacity_bytes,
  jint concurrent_slots,
  jstring spill_directory,
  jlong gpu_high_bytes,
  jlong host_high_bytes,
  jboolean prefer_odirect)
{
  JNI_TRY
  {
    JNI_EXPECTS(spill_directory != nullptr, "spillDirectory cannot be null", std::invalid_argument);
    JNI_EXPECTS(gpu_capacity_bytes > 0 && host_capacity_bytes > 0 && disk_capacity_bytes >= 0,
                "Pool capacities must be positive",
                std::invalid_argument);
    cudf::jni::auto_set_device(env);
    cudf::jni::native_jstring dir_str(env, spill_directory);

    cudf_spark::CuCascadePoolConfig cfg{};
    cfg.device_id                 = device_id;
    cfg.gpu_capacity_bytes        = static_cast<std::size_t>(gpu_capacity_bytes);
    cfg.host_capacity_bytes       = static_cast<std::size_t>(host_capacity_bytes);
    cfg.disk_capacity_bytes       = static_cast<std::size_t>(disk_capacity_bytes);
    cfg.concurrent_slots          = concurrent_slots;
    cfg.spill_directory           = dir_str.get();
    cfg.gpu_high_watermark_bytes  = gpu_high_bytes > 0 ? static_cast<std::size_t>(gpu_high_bytes) : 0ULL;
    cfg.host_high_watermark_bytes = host_high_bytes > 0 ? static_cast<std::size_t>(host_high_bytes) : 0ULL;
    cfg.prefer_odirect            = (prefer_odirect == JNI_TRUE);

    auto pool = std::make_unique<cudf_spark::CuCascadeSpillPool>(cfg);
    return cudf::jni::release_as_jlong(pool);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeStageExecutor_nativeCloseSpillPool(JNIEnv* env,
                                                                          jclass,
                                                                          jlong pool_handle)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    delete reinterpret_cast<cudf_spark::CuCascadeSpillPool*>(pool_handle);
  }
  JNI_CATCH(env, );
}

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_NativeStageExecutor_nativeGetSpillPoolStats(JNIEnv* env,
                                                                             jclass,
                                                                             jlong pool_handle)
{
  JNI_TRY
  {
    auto const& pool =
      checked_ptr<cudf_spark::CuCascadeSpillPool const>(pool_handle, "CuCascadeSpillPool");
    auto const telemetry = pool.snapshot();
    jlong packed[16]{
      static_cast<jlong>(telemetry.tasks_executed),
      static_cast<jlong>(telemetry.live_batches),
      static_cast<jlong>(telemetry.active_reservations),
      static_cast<jlong>(telemetry.reserved_bytes),
      static_cast<jlong>(telemetry.gpu_charged),
      static_cast<jlong>(telemetry.host_charged),
      static_cast<jlong>(telemetry.disk_charged),
      static_cast<jlong>(telemetry.peak_task_gpu_bytes),
      static_cast<jlong>(telemetry.gpu_to_host.bytes),
      static_cast<jlong>(telemetry.host_to_disk.bytes),
      static_cast<jlong>(telemetry.disk_to_host.bytes),
      static_cast<jlong>(telemetry.host_to_gpu.bytes),
      telemetry.odirect_supported ? 1L : 0L,
      telemetry.buffered_fallback_active ? 1L : 0L,
      telemetry.real_cucascade_linked ? 1L : 0L,
      static_cast<jlong>(telemetry.errors),
    };
    cudf::jni::native_jlongArray out(env, packed, 16);
    return out.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jstring JNICALL
Java_com_nvidia_spark_rapids_jni_NativeStageExecutor_nativeGetSpillPoolStatsJson(JNIEnv* env,
                                                                                 jclass,
                                                                                 jlong pool_handle)
{
  JNI_TRY
  {
    auto const& pool =
      checked_ptr<cudf_spark::CuCascadeSpillPool const>(pool_handle, "CuCascadeSpillPool");
    auto const json = pool.stats_json();
    return env->NewStringUTF(json.c_str());
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeStageExecutor_nativeResetSpillPoolStats(JNIEnv* env,
                                                                               jclass,
                                                                               jlong pool_handle)
{
  JNI_TRY
  {
    auto& pool = checked_ptr<cudf_spark::CuCascadeSpillPool>(pool_handle, "CuCascadeSpillPool");
    pool.reset_stats();
  }
  JNI_CATCH(env, );
}

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_NativeStageExecutor_nativeExecuteStageJson(
  JNIEnv* env,
  jclass,
  jstring plan_json,
  jlongArray input_views,
  jlong pool_handle,
  jlong in_core_budget_bytes,
  jlongArray out_metrics)
{
  JNI_TRY
  {
    JNI_EXPECTS(plan_json != nullptr, "planJson cannot be null", std::invalid_argument);
    cudf::jni::auto_set_device(env);
    cudf::jni::native_jstring json_str(env, plan_json);
    auto const views = unpack_input_views(env, input_views);
    auto* pool = pool_handle != 0
                   ? reinterpret_cast<cudf_spark::CuCascadeSpillPool*>(pool_handle)
                   : nullptr;
    std::size_t const budget =
      in_core_budget_bytes > 0 ? static_cast<std::size_t>(in_core_budget_bytes) : 0ULL;

    cudf_spark::ExecContext ctx{};
    auto res = cudf_spark::StagePlanExecutor::execute_json(
      json_str.get(), views, ctx, pool, budget);
    write_metrics_array(env, out_metrics, res);
    return res.output_table ? cudf::jni::convert_table_for_return(env, res.output_table) : nullptr;
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_NativeStageExecutor_nativeExecuteStageBinary(
  JNIEnv* env,
  jclass,
  jbyteArray plan_bytes,
  jlongArray input_views,
  jlong pool_handle,
  jlong in_core_budget_bytes,
  jlongArray out_metrics)
{
  JNI_TRY
  {
    JNI_EXPECTS(plan_bytes != nullptr, "planBytes cannot be null", std::invalid_argument);
    cudf::jni::auto_set_device(env);
    cudf::jni::native_jbyteArray raw_plan(env, plan_bytes);
    std::span<uint8_t const> const span_bytes{
      reinterpret_cast<uint8_t const*>(raw_plan.data()),
      static_cast<std::size_t>(raw_plan.size())};
    auto const views = unpack_input_views(env, input_views);
    auto* pool = pool_handle != 0
                   ? reinterpret_cast<cudf_spark::CuCascadeSpillPool*>(pool_handle)
                   : nullptr;
    std::size_t const budget =
      in_core_budget_bytes > 0 ? static_cast<std::size_t>(in_core_budget_bytes) : 0ULL;

    cudf_spark::ExecContext ctx{};
    auto res = cudf_spark::StagePlanExecutor::execute_binary(
      span_bytes, views, ctx, pool, budget);
    write_metrics_array(env, out_metrics, res);
    return res.output_table ? cudf::jni::convert_table_for_return(env, res.output_table) : nullptr;
  }
  JNI_CATCH(env, nullptr);
}

}  // extern "C"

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

#include <cudf_spark/runtime/device_calibrator.hpp>
#include <cudf_spark/runtime/elastic_lifecycle.hpp>
#include <cudf_spark/runtime/offload_cost_model.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>

namespace {

struct LifecycleJniHolder {
  cudf_spark::ElasticWorkerLifecycle lifecycle{};
  std::mutex endpoint_mutex{};
  std::unique_ptr<cudf_spark::CloudNativeHttpEndpoint> endpoint{};
};

template <typename T>
T& checked_handle(jlong handle)
{
  JNI_EXPECTS(handle != 0, "Closed or null native elastic runtime handle", std::invalid_argument);
  return *reinterpret_cast<T*>(handle);
}

jlong pack_double(double value) noexcept { return std::bit_cast<jlong>(value); }

cudf_spark::OperatorKind to_operator_kind(jint raw_kind)
{
  JNI_EXPECTS(
    raw_kind >= 0 && raw_kind < static_cast<jint>(cudf_spark::kNumOperatorKinds),
    "Invalid OperatorKind ordinal",
    std::invalid_argument);
  return static_cast<cudf_spark::OperatorKind>(raw_kind);
}

}  // namespace

extern "C" {

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeCalibrateDevice(JNIEnv* env,
                                                                            jclass,
                                                                            jint device_id,
                                                                            jlong probe_bytes)
{
  JNI_TRY
  {
    JNI_EXPECTS(probe_bytes > 0, "probeBytes must be positive", std::invalid_argument);
    cudf::jni::auto_set_device(env);
    auto const profile =
      cudf_spark::calibrate_device(device_id, static_cast<std::size_t>(probe_bytes));

    jlong packed[16]{
      static_cast<jlong>(profile.device_id),
      static_cast<jlong>(profile.total_vram_bytes),
      static_cast<jlong>(profile.free_vram_bytes),
      static_cast<jlong>(profile.sm_count),
      static_cast<jlong>(profile.async_engine_count),
      static_cast<jlong>(profile.host_ram_bytes),
      pack_double(profile.hbm_bandwidth_gbps),
      pack_double(profile.pcie_h2d_gbps),
      pack_double(profile.pcie_d2h_gbps),
      pack_double(profile.calibration_time_ms),
      static_cast<jlong>(profile.recommended_pool_bytes),
      static_cast<jlong>(profile.device_spill_high_watermark_bytes),
      static_cast<jlong>(profile.device_spill_low_watermark_bytes),
      static_cast<jlong>(profile.host_spill_high_watermark_bytes),
      static_cast<jlong>(profile.host_spill_low_watermark_bytes),
      static_cast<jlong>(profile.max_concurrent_permits),
    };
    cudf::jni::native_jlongArray out(env, packed, 16);
    return out.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeRecommendedBatchBytes(
  JNIEnv* env, jclass, jlong recommended_pool_bytes, jint active_streams)
{
  JNI_TRY
  {
    JNI_EXPECTS(recommended_pool_bytes >= 0, "Pool bytes cannot be negative", std::invalid_argument);
    cudf_spark::DeviceProfile profile{};
    profile.recommended_pool_bytes = static_cast<std::size_t>(recommended_pool_bytes);
    uint32_t const streams         = active_streams > 0 ? static_cast<uint32_t>(active_streams) : 1U;
    return static_cast<jlong>(profile.recommended_batch_bytes(streams));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeRecommendedCoalesceBytes(
  JNIEnv* env, jclass, jint active_workers)
{
  JNI_TRY
  {
    cudf_spark::DeviceProfile const profile{};
    uint32_t const workers = active_workers > 0 ? static_cast<uint32_t>(active_workers) : 1U;
    return static_cast<jlong>(profile.recommended_coalesce_bytes(workers));
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeEstimateScratch(
  JNIEnv* env, jclass, jint operator_kind, jlong input_bytes, jlong build_bytes, jint fanout_factor)
{
  JNI_TRY
  {
    JNI_EXPECTS(input_bytes >= 0 && build_bytes >= 0,
                "Input and build byte sizes must be non-negative",
                std::invalid_argument);
    auto const kind = to_operator_kind(operator_kind);
    uint32_t const fanout = fanout_factor > 0 ? static_cast<uint32_t>(fanout_factor) : 1U;
    auto const est        = cudf_spark::estimate_operator_scratch(
      kind, static_cast<std::size_t>(input_bytes), static_cast<std::size_t>(build_bytes), fanout);
    jlong packed[4]{
      static_cast<jlong>(est.min_scratch_bytes),
      static_cast<jlong>(est.optimal_scratch_bytes),
      static_cast<jlong>(est.estimated_output_bytes),
      est.supports_chunking ? 1L : 0L,
    };
    cudf::jni::native_jlongArray out(env, packed, 4);
    return out.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeCreateCostModel(
  JNIEnv* env, jclass, jdouble hbm_gbps, jdouble pcie_h2d_gbps, jdouble pcie_d2h_gbps)
{
  JNI_TRY
  {
    cudf_spark::DeviceProfile profile{};
    profile.hbm_bandwidth_gbps = hbm_gbps;
    profile.pcie_h2d_gbps      = pcie_h2d_gbps;
    profile.pcie_d2h_gbps      = pcie_d2h_gbps;
    auto model                 = std::make_unique<cudf_spark::OffloadCostModel>(profile);
    return cudf::jni::release_as_jlong(model);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeCloseCostModel(JNIEnv* env,
                                                                           jclass,
                                                                           jlong handle)
{
  JNI_TRY { delete reinterpret_cast<cudf_spark::OffloadCostModel*>(handle); }
  JNI_CATCH(env, );
}

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeEvaluateStage(
  JNIEnv* env,
  jclass,
  jlong handle,
  jlong input_bytes,
  jlong build_bytes,
  jlong estimated_output_bytes,
  jlong row_count,
  jint op_bitmask,
  jint total_columns,
  jint unsupported_expr_columns,
  jdouble input_resident_ratio,
  jdouble output_resident_ratio,
  jint cpu_cores,
  jdouble cpu_price_per_sec,
  jdouble gpu_price_per_sec,
  jdouble latency_sla_priority,
  jint active_gpu_workers,
  jint sleeping_gpu_workers,
  jlong queued_wait_us,
  jdouble warm_wake_latency_s,
  jdouble cold_boot_latency_s)
{
  JNI_TRY
  {
    auto const& model = checked_handle<cudf_spark::OffloadCostModel const>(handle);
    JNI_EXPECTS(input_bytes >= 0 && build_bytes >= 0 && estimated_output_bytes >= 0,
                "Stage byte counts must be non-negative",
                std::invalid_argument);

    cudf_spark::StageCostInput stage{};
    stage.input_bytes            = static_cast<std::size_t>(input_bytes);
    stage.build_bytes            = static_cast<std::size_t>(build_bytes);
    stage.estimated_output_bytes = static_cast<std::size_t>(estimated_output_bytes);
    stage.row_count              = row_count > 0 ? static_cast<uint64_t>(row_count) : 0ULL;
    stage.op_bitmask             = static_cast<uint32_t>(op_bitmask);
    stage.total_columns          = total_columns > 0 ? static_cast<uint32_t>(total_columns) : 1U;
    stage.unsupported_expr_columns =
      unsupported_expr_columns > 0 ? static_cast<uint32_t>(unsupported_expr_columns) : 0U;
    stage.input_device_resident_ratio  = input_resident_ratio;
    stage.output_device_resident_ratio = output_resident_ratio;
    stage.cpu_cores                    = cpu_cores > 0 ? static_cast<uint32_t>(cpu_cores) : 1U;
    stage.cpu_price_per_sec            = cpu_price_per_sec;
    stage.gpu_price_per_sec            = gpu_price_per_sec;
    stage.latency_sla_priority         = latency_sla_priority;

    cudf_spark::PoolQueueState queue{};
    queue.active_gpu_workers =
      active_gpu_workers > 0 ? static_cast<uint32_t>(active_gpu_workers) : 0U;
    queue.sleeping_gpu_workers =
      sleeping_gpu_workers > 0 ? static_cast<uint32_t>(sleeping_gpu_workers) : 0U;
    queue.queued_wait_us      = queued_wait_us > 0 ? static_cast<uint64_t>(queued_wait_us) : 0ULL;
    queue.warm_wake_latency_s = warm_wake_latency_s;
    queue.cold_boot_latency_s = cold_boot_latency_s;

    auto const dec = model.evaluate(stage, queue);
    jlong packed[6]{
      static_cast<jlong>(dec.route),
      pack_double(dec.estimated_cpu_seconds),
      pack_double(dec.estimated_gpu_seconds),
      pack_double(dec.estimated_cpu_cost),
      pack_double(dec.estimated_gpu_cost),
      pack_double(dec.confidence_score),
    };
    cudf::jni::native_jlongArray out(env, packed, 6);
    return out.get_jArray();
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeRecordExecutionSample(
  JNIEnv* env,
  jclass,
  jlong handle,
  jint op_bitmask,
  jlong processed_bytes,
  jlong decode_us,
  jlong compute_us,
  jlong pack_us)
{
  JNI_TRY
  {
    auto& model = checked_handle<cudf_spark::OffloadCostModel>(handle);
    if (processed_bytes <= 0) { return; }
    model.record_execution_sample(static_cast<uint32_t>(op_bitmask),
                                  static_cast<std::size_t>(processed_bytes),
                                  decode_us > 0 ? static_cast<uint64_t>(decode_us) : 0ULL,
                                  compute_us > 0 ? static_cast<uint64_t>(compute_us) : 0ULL,
                                  pack_us > 0 ? static_cast<uint64_t>(pack_us) : 0ULL);
  }
  JNI_CATCH(env, );
}

JNIEXPORT jdouble JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeGetOperatorMultiplier(
  JNIEnv* env, jclass, jlong handle, jint operator_kind)
{
  JNI_TRY
  {
    auto const& model = checked_handle<cudf_spark::OffloadCostModel const>(handle);
    return model.operator_throughput_multiplier(to_operator_kind(operator_kind));
  }
  JNI_CATCH(env, 1.0);
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeCreateLifecycle(JNIEnv* env, jclass)
{
  JNI_TRY
  {
    auto holder = std::make_unique<LifecycleJniHolder>();
    return cudf::jni::release_as_jlong(holder);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeCloseLifecycle(JNIEnv* env,
                                                                           jclass,
                                                                           jlong handle)
{
  JNI_TRY
  {
    auto* holder = reinterpret_cast<LifecycleJniHolder*>(handle);
    if (holder != nullptr) {
      {
        std::scoped_lock<std::mutex> lock{holder->endpoint_mutex};
        if (holder->endpoint) {
          holder->endpoint->stop();
          holder->endpoint.reset();
        }
      }
      delete holder;
    }
  }
  JNI_CATCH(env, );
}

JNIEXPORT jboolean JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeSetDrainState(JNIEnv* env,
                                                                          jclass,
                                                                          jlong handle,
                                                                          jboolean draining)
{
  JNI_TRY
  {
    auto& holder = checked_handle<LifecycleJniHolder>(handle);
    bool const ok =
      draining ? holder.lifecycle.begin_drain() : holder.lifecycle.cancel_drain();
    return ok ? JNI_TRUE : JNI_FALSE;
  }
  JNI_CATCH(env, JNI_FALSE);
}

JNIEXPORT jint JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeGetLifecycleState(JNIEnv* env,
                                                                              jclass,
                                                                              jlong handle)
{
  JNI_TRY
  {
    auto const& holder = checked_handle<LifecycleJniHolder const>(handle);
    return static_cast<jint>(holder.lifecycle.state());
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jboolean JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeEnterTask(JNIEnv* env,
                                                                      jclass,
                                                                      jlong handle)
{
  JNI_TRY
  {
    auto& holder = checked_handle<LifecycleJniHolder>(handle);
    return holder.lifecycle.enter_task() ? JNI_TRUE : JNI_FALSE;
  }
  JNI_CATCH(env, JNI_FALSE);
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeExitTask(JNIEnv* env,
                                                                     jclass,
                                                                     jlong handle)
{
  JNI_TRY
  {
    auto& holder = checked_handle<LifecycleJniHolder>(handle);
    holder.lifecycle.exit_task();
  }
  JNI_CATCH(env, );
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeAddEphemeralBytes(JNIEnv* env,
                                                                              jclass,
                                                                              jlong handle,
                                                                              jlong bytes)
{
  JNI_TRY
  {
    JNI_EXPECTS(bytes >= 0, "Ephemeral byte delta must be non-negative", std::invalid_argument);
    auto& holder = checked_handle<LifecycleJniHolder>(handle);
    holder.lifecycle.add_ephemeral_bytes(static_cast<std::size_t>(bytes));
  }
  JNI_CATCH(env, );
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeReleaseEphemeralBytes(JNIEnv* env,
                                                                                  jclass,
                                                                                  jlong handle,
                                                                                  jlong bytes)
{
  JNI_TRY
  {
    JNI_EXPECTS(bytes >= 0, "Ephemeral byte delta must be non-negative", std::invalid_argument);
    auto& holder = checked_handle<LifecycleJniHolder>(handle);
    holder.lifecycle.release_ephemeral_bytes(static_cast<std::size_t>(bytes));
  }
  JNI_CATCH(env, );
}

JNIEXPORT jint JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeGetDeletionCost(JNIEnv* env,
                                                                            jclass,
                                                                            jlong handle)
{
  JNI_TRY
  {
    auto const& holder = checked_handle<LifecycleJniHolder const>(handle);
    return holder.lifecycle.pod_deletion_cost();
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jint JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeStartHttpEndpoint(
  JNIEnv* env, jclass, jlong lifecycle_handle, jlong cost_model_handle, jint port)
{
  JNI_TRY
  {
    JNI_EXPECTS(port >= 0 && port <= 65'535, "Invalid TCP port", std::invalid_argument);
    auto& holder = checked_handle<LifecycleJniHolder>(lifecycle_handle);
    auto const* model =
      cost_model_handle != 0
        ? reinterpret_cast<cudf_spark::OffloadCostModel const*>(cost_model_handle)
        : nullptr;
    std::scoped_lock<std::mutex> lock{holder.endpoint_mutex};
    if (!holder.endpoint) {
      holder.endpoint =
        std::make_unique<cudf_spark::CloudNativeHttpEndpoint>(holder.lifecycle, model);
    }
    return static_cast<jint>(holder.endpoint->start(static_cast<uint16_t>(port)));
  }
  JNI_CATCH(env, -1);
}

JNIEXPORT void JNICALL
Java_com_nvidia_spark_rapids_jni_NativeElasticRuntime_nativeStopHttpEndpoint(JNIEnv* env,
                                                                             jclass,
                                                                             jlong lifecycle_handle)
{
  JNI_TRY
  {
    auto& holder = checked_handle<LifecycleJniHolder>(lifecycle_handle);
    std::scoped_lock<std::mutex> lock{holder.endpoint_mutex};
    if (holder.endpoint) {
      holder.endpoint->stop();
      holder.endpoint.reset();
    }
  }
  JNI_CATCH(env, );
}

}  // extern "C"

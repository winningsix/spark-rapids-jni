/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION.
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
#include "shuffle_split.hpp"

#include <cudf_spark/ops/kudo_split_assemble.hpp>

#include <bit>
#include <span>

extern "C" {

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_KudoGpuSerializer_splitAndSerializeToDevice(
  JNIEnv* env, jclass, jlong j_table_view, jintArray j_splits)
{
  JNI_NULL_CHECK(env, j_table_view, "table is null", NULL);
  JNI_NULL_CHECK(env, j_splits, "splits is null", NULL);
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    auto table = std::bit_cast<cudf::table_view const*>(j_table_view);
    cudf::jni::native_jintArray const n_splits(env, j_splits);
    std::vector<cudf::size_type> splits = n_splits.to_vector<int>();

    auto [split_result, split_meta] = cudf_spark_jni::shuffle_split(
      *table, splits, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

    // The following code is ugly. We need to return two device buffers to java, but
    // there is no good way to do this. For this we return three values for each buffer.
    // These values are {data_address, data_size, rmm::device_buffer*}
    // These values are then returned to java and we call into `DeviceMemoryBuffer.fromRmm`
    // That creates a new DeviceMemoryBuffer that takes ownership of the rmm::device_buffer*
    // and will free it when the DeviceMemoryBuffer is closed.
    // To make this work it looks like we pull data out of the rmm::device_buffer and
    // then either leak it or release the memory held by it, but that is not technically
    // the case.
    cudf::jni::native_jlongArray result(env, 6);
    result[0] = std::bit_cast<jlong>(split_result.partitions->data());
    result[1] = static_cast<jlong>(split_result.partitions->size());
    result[2] = std::bit_cast<jlong>(split_result.partitions.release());

    // split_result.offsets is an rmm::device_uvector<size_t> so we have to
    // pull out the rmm::device_buffer * from inside it to return the data in a way that
    // java can handle it.
    auto offsets = std::make_unique<rmm::device_buffer>(std::move(split_result.offsets.release()));
    result[3]    = std::bit_cast<jlong>(offsets->data());
    result[4]    = static_cast<jlong>(offsets->size());
    result[5]    = std::bit_cast<jlong>(offsets.release());

    return result.get_jArray();
  }
  JNI_CATCH(env, NULL);
}

JNIEXPORT jobject JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_KudoGpuSerializer_assembleFromDeviceRawNative(
  JNIEnv* env,
  jclass,
  jlong part_addr,
  jlong part_len,
  jlong offset_addr,
  jlong offset_len,
  jintArray flat_num_children,
  jintArray flat_type_ids,
  jintArray flat_scale)
{
  JNI_NULL_CHECK(env, part_addr, "part_addr is null", NULL);
  JNI_NULL_CHECK(env, offset_addr, "offset_addr is null", NULL);
  JNI_NULL_CHECK(env, flat_num_children, "num_children is null", NULL);
  JNI_NULL_CHECK(env, flat_type_ids, "type_ids is null", NULL);
  JNI_NULL_CHECK(env, flat_scale, "scale is null", NULL);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    cudf::device_span<uint8_t const> partitions(std::bit_cast<uint8_t*>(part_addr), part_len);
    cudf::device_span<size_t const> offsets(std::bit_cast<size_t*>(offset_addr),
                                            offset_len / sizeof(size_t));

    cudf::jni::native_jintArray nnc(env, flat_num_children);
    cudf::jni::native_jintArray nti(env, flat_type_ids);
    cudf::jni::native_jintArray ns(env, flat_scale);

    cudf_spark_jni::shuffle_split_metadata meta;
    meta.col_info.reserve(nnc.size());

    for (int i = 0; i < nnc.size(); ++i) {
      auto tid          = static_cast<cudf::type_id>(nti[i]);
      auto scale        = ns[i];
      auto num_children = static_cast<cudf::size_type>(nnc[i]);
      cudf::size_type param =
        cudf_spark_jni::is_fixed_point(cudf::data_type{tid, scale}) ? scale : num_children;
      meta.col_info.emplace_back(tid, param);
    }

    // Get shuffle assemble result from shuffle_assemble
    auto assemble_result = shuffle_assemble(meta,
                                            partitions,
                                            offsets,
                                            cudf::get_default_stream(),
                                            cudf::get_current_device_resource_ref());

    // Create buffer metadata. The device DATA address must be captured and returned separately
    // from the rmm::device_buffer* owner handle: Java wraps this allocation via
    // DeviceMemoryBuffer.fromRmm(address, length, rmmBufferAddress), and any consumer of that
    // buffer's address (e.g. spill) performs device memory operations on it.
    auto shared_buffer =
      std::make_unique<rmm::device_buffer>(std::move(assemble_result.shared_buffer));
    jlong buffer_size    = static_cast<jlong>(shared_buffer->size());
    jlong buffer_address = cudf::jni::ptr_as_jlong(shared_buffer->data());
    jlong buffer_handle  = cudf::jni::release_as_jlong(std::move(shared_buffer));

    // Create column handles array
    cudf::jni::native_jlongArray column_handles(env, assemble_result.column_views.size());
    for (size_t i = 0; i < assemble_result.column_views.size(); ++i) {
      column_handles[i] = cudf::jni::ptr_as_jlong(assemble_result.column_views[i].release());
    }

    // Create and return Java AssembleResult object
    jclass result_class =
      env->FindClass("com/nvidia/spark/rapids/jni/kudo/KudoGpuSerializer$AssembleResult");
    jmethodID constructor = env->GetMethodID(result_class, "<init>", "(JJJ[J)V");

    return env->NewObject(result_class,
                          constructor,
                          buffer_address,
                          buffer_size,
                          buffer_handle,
                          column_handles.get_jArray());
  }
  JNI_CATCH(env, NULL);
}

JNIEXPORT jobject JNICALL
Java_com_nvidia_spark_rapids_jni_kudo_KudoGpuSerializer_assembleFramesFromDeviceRawNative(
  JNIEnv* env,
  jclass,
  jlongArray frame_addrs,
  jlongArray frame_lens,
  jintArray flat_num_children,
  jintArray flat_type_ids,
  jintArray flat_scale)
{
  JNI_NULL_CHECK(env, frame_addrs, "frame_addrs is null", NULL);
  JNI_NULL_CHECK(env, frame_lens, "frame_lens is null", NULL);
  JNI_NULL_CHECK(env, flat_num_children, "num_children is null", NULL);
  JNI_NULL_CHECK(env, flat_type_ids, "type_ids is null", NULL);
  JNI_NULL_CHECK(env, flat_scale, "scale is null", NULL);

  JNI_TRY
  {
    cudf::jni::auto_set_device(env);

    cudf::jni::native_jlongArray n_addrs(env, frame_addrs);
    cudf::jni::native_jlongArray n_lens(env, frame_lens);
    JNI_EXPECTS(n_addrs.size() == n_lens.size(),
                "frame_addrs and frame_lens length mismatch",
                std::invalid_argument);

    std::vector<cudf::device_span<uint8_t const>> frames;
    frames.reserve(static_cast<std::size_t>(n_addrs.size()));
    for (int i = 0; i < n_addrs.size(); ++i) {
      JNI_EXPECTS(n_lens[i] >= 0, "Negative frame length", std::invalid_argument);
      frames.emplace_back(std::bit_cast<uint8_t const*>(n_addrs[i]),
                          static_cast<std::size_t>(n_lens[i]));
    }

    cudf::jni::native_jintArray nnc(env, flat_num_children);
    cudf::jni::native_jintArray nti(env, flat_type_ids);
    cudf::jni::native_jintArray ns(env, flat_scale);

    auto const meta = cudf_spark::KudoTableMetadata::from_flattened(
      std::span<int32_t const>{nnc.data(), static_cast<std::size_t>(nnc.size())},
      std::span<int32_t const>{nti.data(), static_cast<std::size_t>(nti.size())},
      std::span<int32_t const>{ns.data(), static_cast<std::size_t>(ns.size())});

    auto assemble_result = cudf_spark::kudo_assemble_frames(
      meta, frames, cudf::get_default_stream(), cudf::get_current_device_resource_ref());

    auto shared_buffer =
      std::make_unique<rmm::device_buffer>(std::move(assemble_result.shared_buffer));
    jlong buffer_size    = static_cast<jlong>(shared_buffer->size());
    jlong buffer_address = cudf::jni::ptr_as_jlong(shared_buffer->data());
    jlong buffer_handle  = cudf::jni::release_as_jlong(std::move(shared_buffer));

    cudf::jni::native_jlongArray column_handles(env, assemble_result.column_views.size());
    for (std::size_t i = 0; i < assemble_result.column_views.size(); ++i) {
      column_handles[i] = cudf::jni::ptr_as_jlong(assemble_result.column_views[i].release());
    }

    jclass result_class =
      env->FindClass("com/nvidia/spark/rapids/jni/kudo/KudoGpuSerializer$AssembleResult");
    jmethodID constructor = env->GetMethodID(result_class, "<init>", "(JJJ[J)V");

    return env->NewObject(result_class,
                          constructor,
                          buffer_address,
                          buffer_size,
                          buffer_handle,
                          column_handles.get_jArray());
  }
  JNI_CATCH(env, NULL);
}

}

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cudf_jni_apis.hpp"
#include "jni_compiled_expr.hpp"

#include <cudf_spark/ops/agg_window.hpp>
#include <cudf_spark/ops/io_parquet.hpp>
#include <cudf_spark/ops/join_chain.hpp>
#include <cudf_spark/ops/shuffle_router.hpp>
#include <cudf/io/datasource.hpp>

namespace {
using namespace cudf_spark;
using namespace cudf_spark::ops;
using Bytes = std::vector<char>;

template <class T> T& checked(jlong handle)
{
  CUDF_EXPECTS(handle != 0, "Closed native resource");
  return *reinterpret_cast<T*>(handle);
}

BatchView batch(jlong handle)
{
  auto const& view = checked<cudf::table_view const>(handle);
  std::vector<ColumnHandle> columns;
  columns.reserve(view.num_columns());
  for (auto const& v : view) columns.push_back(ColumnHandle::from_flat({}, v));
  return {view.num_rows(), std::move(columns)};
}

std::vector<int> columns(JNIEnv* env, jintArray array)
{
  cudf::jni::native_jintArray indices(env, array);
  CUDF_EXPECTS(indices.size() > 0 && indices.size() <= 16, "Expected 1 to 16 key indices");
  return {indices.begin(), indices.end()};
}

// Transfer the original RMM owner to DeviceMemoryBuffer.fromRmm. The visible
// length can be smaller than the allocation (Top-K and filtered row maps).
template <class T> jlongArray words(JNIEnv* env, rmm::device_uvector<T>& data, size_t count)
{
  static_assert(sizeof(T) % sizeof(int) == 0);
  CUDF_EXPECTS(count <= data.size() && count <= INT_MAX / (sizeof(T) / sizeof(int)),
               "Result exceeds column limit");
  auto owner = std::make_unique<rmm::device_buffer>(data.release());
  jlong values[]{cudf::jni::ptr_as_jlong(owner->data()), jlong(count * sizeof(T)),
                 cudf::jni::ptr_as_jlong(owner.get())};
  cudf::jni::native_jlongArray result(env, values, 3);
  owner.release();
  return result.get_jArray();
}
jlongArray selection(JNIEnv* env, SelectionVector const& ids)
{
  if (ids.indices.empty()) return nullptr;
  CUDF_EXPECTS(ids.owner && ids.owner->data() == ids.indices.data(), "Expected owned row map");
  return words(env, *ids.owner, ids.indices.size());
}
static_assert(sizeof(PartialSum) == 32 && offsetof(PartialSum, sum) == 16 &&
              offsetof(PartialSum, representative) == 28);
static_assert(offsetof(BuildSideFilterStats, bloom) == 272 &&
              sizeof(BuildSideFilterStats) == 33040);
} // namespace

extern "C" {

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_route(
    JNIEnv* env, jclass, jlong input, jintArray keys, jlong limits, jintArray offsets)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    ExecContext c;
    auto b = batch(input);
    auto cols = columns(env, keys);
    cudf::jni::native_jintArray out(env, offsets);
    auto r = limits ? ShuffleRouter::range(b, cols, batch(limits), c)
                    : ShuffleRouter::hash(b, cols, out.size() - 1, c);
    CUDF_EXPECTS(size_t(out.size()) == r.offsets.size(), "Invalid partition offsets");
    std::copy(r.offsets.begin(), r.offsets.end(), out.begin());
    return selection(env, r.rows.selection());
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_stats(
    JNIEnv* env, jclass, jlong input, jintArray keys)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    ExecContext c;
    auto result = build_filter_stats(batch(input), columns(env, keys), c);
    return words(env, result, 1);
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_join(
    JNIEnv* env, jclass, jlong left, jintArray probe_keys, jlong right, jintArray build_keys)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    ExecContext c;
    JoinStep step{0, columns(env, probe_keys), batch(right), columns(env, build_keys)};
    auto result = JoinChain::run(batch(left), {&step, 1}, c);
    return result.count ? words(env, *result.row_ids, 2ull * result.count) : nullptr;
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_partial(
    JNIEnv* env, jclass, jlong input, jintArray keys, jint value, jboolean rollup)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    ExecContext c;
    auto b = batch(input);
    auto cols = columns(env, keys);
    auto result =
        rollup ? AggWindow::rollup(b, cols, value, c) : AggWindow::pre_join(b, cols, value, c);
    return result.count ? words(env, result.rows, result.count) : nullptr;
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_window(
    JNIEnv* env, jclass, jlong input, jintArray keys, jint score, jint k)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    ExecContext c;
    auto result = AggWindow::top_k(batch(input), columns(env, keys), score, k, c);
    return selection(env, result.selection());
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_encode(JNIEnv* env,
                                                                                  jclass,
                                                                                  jlongArray inputs,
                                                                                  jboolean zstd)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    ExecContext c;
    using codec = cudf::io::compression_type;
    GpuParquetChunkedSink sink(zstd ? codec::ZSTD : codec::SNAPPY, c);
    cudf::jni::native_jlongArray tables(env, inputs);
    CUDF_EXPECTS(tables.size() > 0, "Expected at least one batch");
    for (auto handle : tables) sink.write(checked<cudf::table_view const>(handle));
    auto result = std::make_unique<Bytes>(sink.close());
    CUDF_EXPECTS(result->size() <= INT_MAX, "Parquet buffer exceeds Java capacity");
    return cudf::jni::release_as_jlong(result);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jobject JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_buffer(JNIEnv* env,
                                                                                    jclass,
                                                                                    jlong handle)
{
  JNI_TRY
  {
    auto& bytes = checked<Bytes>(handle);
    return env->NewDirectByteBuffer(bytes.data(), bytes.size());
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_freeBytes(JNIEnv*, jclass,
                                                                                    jlong handle)
{
  delete reinterpret_cast<Bytes*>(handle);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_read(JNIEnv* env, jclass,
                                                                                jobject buffer,
                                                                                jlong predicate)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    ExecContext c;
    auto data = static_cast<std::byte const*>(env->GetDirectBufferAddress(buffer));
    auto length = env->GetDirectBufferCapacity(buffer);
    CUDF_EXPECTS(data && length > 0, "Expected a non-empty direct buffer");
    auto source = cudf::io::datasource::create(std::span<std::byte const>{data, size_t(length)});
    auto& expr = checked<cudf::jni::ast::compiled_expr const>(predicate);
    auto result = std::make_unique<ScanResult>(
        HybridParquetScan::read(*source, expr.get_top_expression(), c));
    c.stream.sync();
    return cudf::jni::release_as_jlong(result);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_take(JNIEnv* env,
                                                                                     jclass,
                                                                                     jlong scan,
                                                                                     jint field)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    auto& result = checked<ScanResult>(scan);
    if (field == 0) return selection(env, result.selection);
    auto& table = field == 1 ? result.filters : result.payload;
    return table ? cudf::jni::convert_table_for_return(env, table) : nullptr;
  }
  JNI_CATCH(env, nullptr);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_NativePipelineOps_freeScan(JNIEnv* env,
                                                                                   jclass,
                                                                                   jlong handle)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    delete reinterpret_cast<ScanResult*>(handle);
  }
  JNI_CATCH(env, );
}
}

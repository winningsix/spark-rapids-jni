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
package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.ColumnView;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.NativeDepsLoader;
import java.lang.ref.Reference;

/**
 * Thin JNI bindings for {@code cudf_spark::PackedPages} Parquet V1 Snappy page decoding,
 * host dictionary RLE index expansion, and fused GPU {@code HybridBloom} build/probe/expand in
 * {@code cudf_spark_lib}.
 *
 * <p>Callers own returned {@link DeviceMemoryBuffer} and {@link ColumnVector} instances and must
 * close them via {@code try-with-resources}. Input views and buffers are pinned via
 * {@link Reference#reachabilityFence(Object)} for the duration of each native call.
 */
public final class PackedPages {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private PackedPages() {}

  public static boolean initNvcomp(String optionalLibraryPath) {
    return nativeInitNvcomp(optionalLibraryPath);
  }

  public static boolean decode(long stream, long scratch, long capacity, long[] descriptors) {
    return nativeDecode(stream, scratch, capacity, descriptors);
  }

  public static boolean expand(long input, int size, long output, int count, int base, int entries) {
    return nativeExpand(input, size, output, count, base, entries);
  }

  public static boolean expandRemap(
      long input, int size, long output, int count, byte[] remapTable) {
    return nativeExpandRemap(input, size, output, count, remapTable);
  }

  public static void unpackBytes(
      long stream, long chars, long offsets, int rows, byte[] dictionary) {
    nativeUnpackBytes(stream, chars, offsets, rows, dictionary);
  }

  public static void initOffsets(long stream, long offsets, int rows) {
    nativeInitOffsets(stream, offsets, rows);
  }

  /**
   * Build a Spark V1/V2 serialized GPU {@code HybridBloom} filter in 1 fused pass over
   * {@code buildKeys}. Caller owns and must close the returned {@link DeviceMemoryBuffer}.
   */
  public static DeviceMemoryBuffer buildHybridBloom(
      ColumnView buildKeys,
      int version,
      int numHashes,
      long numBits,
      int seed,
      long xxhashSeed,
      boolean keysArePrehashed) {
    if (buildKeys == null) {
      throw new IllegalArgumentException("buildKeys must not be null");
    }
    try {
      long[] rmmTriple =
          nativeBuildHybridBloom(
              buildKeys.getNativeView(),
              version,
              numHashes,
              numBits,
              seed,
              xxhashSeed,
              keysArePrehashed);
      return DeviceMemoryBuffer.fromRmm(rmmTriple[0], rmmTriple[1], rmmTriple[2]);
    } finally {
      Reference.reachabilityFence(buildKeys);
    }
  }

  /**
   * Probe a Spark V1/V2 serialized GPU {@code HybridBloom} filter in 1 fused pass over
   * {@code probeKeys}, returning a non-nullable {@code BOOL8} {@link ColumnVector}.
   */
  public static ColumnVector probeHybridBloom(
      DeviceMemoryBuffer bloomBuffer,
      ColumnView probeKeys,
      long xxhashSeed,
      boolean keysArePrehashed) {
    if (bloomBuffer == null || probeKeys == null) {
      throw new IllegalArgumentException("bloomBuffer and probeKeys must not be null");
    }
    try {
      long handle =
          nativeProbeHybridBloom(
              bloomBuffer.getAddress(),
              bloomBuffer.getLength(),
              probeKeys.getNativeView(),
              xxhashSeed,
              keysArePrehashed);
      return new ColumnVector(handle);
    } finally {
      Reference.reachabilityFence(bloomBuffer);
      Reference.reachabilityFence(probeKeys);
    }
  }

  /**
   * Scatter compacted two-stage {@code HybridBloom} probe hits back onto original row ordinals
   * where {@code parentMask} is {@code true}.
   */
  public static ColumnVector expandHybridBloomMask(
      ColumnView parentMask, ColumnView compactedHits) {
    if (parentMask == null || compactedHits == null) {
      throw new IllegalArgumentException("parentMask and compactedHits must not be null");
    }
    try {
      long handle =
          nativeExpandHybridBloomMask(parentMask.getNativeView(), compactedHits.getNativeView());
      return new ColumnVector(handle);
    } finally {
      Reference.reachabilityFence(parentMask);
      Reference.reachabilityFence(compactedHits);
    }
  }

  private static native boolean nativeInitNvcomp(String path);

  private static native boolean nativeDecode(
      long stream, long scratch, long capacity, long[] descriptors);

  private static native boolean nativeExpand(
      long input, int size, long output, int count, int base, int entries);

  private static native boolean nativeExpandRemap(
      long input, int size, long output, int count, byte[] remapTable);

  private static native void nativeUnpackBytes(
      long stream, long chars, long offsets, int rows, byte[] dictionary);

  private static native void nativeInitOffsets(long stream, long offsets, int rows);

  private static native long[] nativeBuildHybridBloom(
      long colViewHandle,
      int version,
      int numHashes,
      long numBits,
      int seed,
      long xxhashSeed,
      boolean prehashed);

  private static native long nativeProbeHybridBloom(
      long bloomAddr, long bloomLen, long colViewHandle, long xxhashSeed, boolean prehashed);

  private static native long nativeExpandHybridBloomMask(long maskViewHandle, long hitsViewHandle);
}

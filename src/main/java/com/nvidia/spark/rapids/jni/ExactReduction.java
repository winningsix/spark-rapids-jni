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

import ai.rapids.cudf.NativeDepsLoader;

/**
 * Thin JNI bindings for {@code cudf_spark::ExactReduction} 90-bit exact grouped reductions,
 * ordered primary-key run reductions, and single-pass range / predicate-tree filters in
 * {@code cudf_spark_lib}.
 *
 * <p>All methods are stateless and thread-safe when invoked on thread-isolated CUDA streams and
 * caller-owned device buffers.
 */
public final class ExactReduction {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private ExactReduction() {}

  public static void filterRanges(long stream, int rows, long[] bounds, long output) {
    nativeFilterRanges(stream, rows, bounds, output);
  }

  public static void filterPredicateTree(long stream, int rows, long[] program, long output) {
    nativeFilterPredicateTree(stream, rows, program, output);
  }

  public static int runs(
      long stream, long scratch, int n, long keys, long values, long output, long stride) {
    return nativeRuns(stream, scratch, n, keys, values, output, stride);
  }

  public static int runs2(
      long stream,
      long scratch,
      int n,
      long keys0,
      long keys1,
      long values,
      long output,
      long stride) {
    return nativeRuns2(stream, scratch, n, keys0, keys1, values, output, stride);
  }

  public static long[] reduce(
      long stream,
      long scratch,
      long capacity,
      int n,
      long[] offsets,
      long[] chars,
      long[] terms) {
    return nativeReduce(stream, scratch, capacity, n, offsets, chars, terms);
  }

  public static long[] reduceMasked(
      long stream,
      long scratch,
      long capacity,
      int n,
      long mask,
      long[] offsets,
      long[] chars,
      long[] cols,
      double[] consts,
      int[] prog,
      int[] progOff) {
    return nativeReduceMasked(
        stream, scratch, capacity, n, mask, offsets, chars, cols, consts, prog, progOff);
  }

  public static long[] reduceGeneral(
      long stream,
      long scratch,
      long capacity,
      int n,
      int[] kinds,
      long[] data1,
      long[] data2,
      long[] terms) {
    return nativeReduceGeneral(stream, scratch, capacity, n, kinds, data1, data2, terms);
  }

  public static long[] reduceGeneralMasked(
      long stream,
      long scratch,
      long capacity,
      int n,
      long mask,
      int[] kinds,
      long[] data1,
      long[] data2,
      long[] cols,
      double[] consts,
      int[] prog,
      int[] progOff) {
    return nativeReduceGeneralMasked(
        stream, scratch, capacity, n, mask, kinds, data1, data2, cols, consts, prog, progOff);
  }

  private static native void nativeFilterRanges(long stream, int rows, long[] bounds, long output);

  private static native void nativeFilterPredicateTree(
      long stream, int rows, long[] program, long output);

  private static native int nativeRuns(
      long stream, long scratch, int n, long keys, long values, long output, long stride);

  private static native int nativeRuns2(
      long stream,
      long scratch,
      int n,
      long keys0,
      long keys1,
      long values,
      long output,
      long stride);

  private static native long[] nativeReduce(
      long stream, long scratch, long capacity, int n, long[] offsets, long[] chars, long[] terms);

  private static native long[] nativeReduceMasked(
      long stream,
      long scratch,
      long capacity,
      int n,
      long mask,
      long[] offsets,
      long[] chars,
      long[] cols,
      double[] consts,
      int[] prog,
      int[] progOff);

  private static native long[] nativeReduceGeneral(
      long stream,
      long scratch,
      long capacity,
      int n,
      int[] kinds,
      long[] data1,
      long[] data2,
      long[] terms);

  private static native long[] nativeReduceGeneralMasked(
      long stream,
      long scratch,
      long capacity,
      int n,
      long mask,
      int[] kinds,
      long[] data1,
      long[] data2,
      long[] cols,
      double[] consts,
      int[] prog,
      int[] progOff);
}

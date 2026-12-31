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
import ai.rapids.cudf.Table;

import java.lang.ref.Reference;

/**
 * JNI bindings for the unified {@code cudf_spark::StagePlanExecutor} and 3-tier
 * {@code NVIDIA/cuCascade} {@code CuCascadeSpillPool} in {@code cudf_spark_lib}.
 *
 * <p>Input {@link Table} arguments are borrowed for the duration of each native call and pinned
 * via {@link Reference#reachabilityFence(Object)}. Callers own the returned {@link StageResult}
 * and {@link SpillPool} handles and must close them via {@code try-with-resources} even when an
 * earlier call throws.
 */
public final class NativeStageExecutor {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  public static final int JOIN_ENGINE_NONE = 0;
  public static final int JOIN_ENGINE_DENSE_KEY_LUT = 1;
  public static final int JOIN_ENGINE_CUCO_HASH = 2;
  public static final int JOIN_ENGINE_OUT_OF_CORE_CUCASCADE = 3;

  public static final int AGG_ENGINE_NONE = 0;
  public static final int AGG_ENGINE_STREAMING_PRE_AGG = 1;
  public static final int AGG_ENGINE_IN_CORE_HASH = 2;
  public static final int AGG_ENGINE_OUT_OF_CORE_CUCASCADE = 3;

  private NativeStageExecutor() {}

  /** Immutable snapshot of {@code CuCascadeSpillPool} reservations and 3-tier spill counters. */
  public static final class SpillPoolStats {
    public final long tasksExecuted;
    public final long liveBatches;
    public final long activeReservations;
    public final long reservedBytes;
    public final long gpuCharged;
    public final long hostCharged;
    public final long diskCharged;
    public final long peakTaskGpuBytes;
    public final long gpuToHostBytes;
    public final long hostToDiskBytes;
    public final long diskToHostBytes;
    public final long hostToGpuBytes;
    public final boolean odirectSupported;
    public final boolean bufferedFallbackActive;
    public final boolean realCuCascadeLinked;
    public final long errors;

    private SpillPoolStats(long[] raw) {
      this.tasksExecuted = raw[0];
      this.liveBatches = raw[1];
      this.activeReservations = raw[2];
      this.reservedBytes = raw[3];
      this.gpuCharged = raw[4];
      this.hostCharged = raw[5];
      this.diskCharged = raw[6];
      this.peakTaskGpuBytes = raw[7];
      this.gpuToHostBytes = raw[8];
      this.hostToDiskBytes = raw[9];
      this.diskToHostBytes = raw[10];
      this.hostToGpuBytes = raw[11];
      this.odirectSupported = raw[12] != 0L;
      this.bufferedFallbackActive = raw[13] != 0L;
      this.realCuCascadeLinked = raw[14] != 0L;
      this.errors = raw[15];
    }

    public boolean isZeroLeak() {
      return liveBatches == 0L && activeReservations == 0L && diskCharged == 0L;
    }
  }

  /**
   * Thread-safe {@link AutoCloseable} handle managing a native 3-tier {@code CuCascadeSpillPool}.
   *
   * <p>Idempotent {@link #close()} releases all GPU, pinned host, and {@code io_uring} disk spaces
   * cleanly even if an earlier stage execution threw inside {@code try-with-resources}.
   */
  public static final class SpillPool implements AutoCloseable {
    private long handle;

    public SpillPool(
        int deviceId,
        long gpuCapacityBytes,
        long hostCapacityBytes,
        long diskCapacityBytes,
        int concurrentSlots,
        String spillDirectory,
        long gpuHighWatermarkBytes,
        long hostHighWatermarkBytes,
        boolean preferODirect) {
      long created =
          nativeCreateSpillPool(
              deviceId,
              gpuCapacityBytes,
              hostCapacityBytes,
              diskCapacityBytes,
              concurrentSlots,
              spillDirectory,
              gpuHighWatermarkBytes,
              hostHighWatermarkBytes,
              preferODirect);
      if (created == 0L) {
        throw new IllegalStateException("Failed to create native CuCascadeSpillPool");
      }
      this.handle = created;
    }

    public synchronized long getNativeHandle() {
      if (handle == 0L) {
        throw new IllegalStateException("SpillPool is closed");
      }
      return handle;
    }

    public synchronized SpillPoolStats snapshot() {
      long[] raw = nativeGetSpillPoolStats(getNativeHandle());
      if (raw == null) {
        throw new IllegalStateException("Native SpillPool stats returned null");
      }
      return new SpillPoolStats(raw);
    }

    public synchronized String statsJson() {
      return nativeGetSpillPoolStatsJson(getNativeHandle());
    }

    public synchronized void resetStats() {
      nativeResetSpillPoolStats(getNativeHandle());
    }

    @Override
    public synchronized void close() {
      if (handle != 0L) {
        long toClose = handle;
        handle = 0L;
        nativeCloseSpillPool(toClose);
      }
    }
  }

  /**
   * Owning result of a unified stage subgraph execution. Closing this object closes {@link #table}
   * if present.
   */
  public static final class StageResult implements AutoCloseable {
    public final Table table;
    public final long rowsIn;
    public final long rowsOut;
    public final long elapsedUs;
    public final int lastJoinEngine;
    public final int lastAggEngine;
    public final long sinkBytesWritten;
    public final long sinkDeviceWriteCalls;
    public final long sinkChunksFlushed;
    public final int shufflePartitions;
    public final long shuffleTotalSlabBytes;

    private StageResult(Table table, long[] metrics) {
      this.table = table;
      this.rowsIn = metrics[0];
      this.rowsOut = metrics[1];
      this.elapsedUs = metrics[2];
      this.lastJoinEngine = (int) metrics[3];
      this.lastAggEngine = (int) metrics[4];
      this.sinkBytesWritten = metrics[5];
      this.sinkDeviceWriteCalls = metrics[6];
      this.sinkChunksFlushed = metrics[7];
      this.shufflePartitions = (int) metrics[8];
      this.shuffleTotalSlabBytes = metrics[9];
    }

    @Override
    public void close() {
      if (table != null) {
        table.close();
      }
    }
  }

  /** Return {@code true} if {@code cudf_spark_lib} was built with {@code NVIDIA/cuCascade}. */
  public static boolean isCuCascadeEnabled() {
    return nativeIsCuCascadeEnabled();
  }

  /** Execute a JSON-encoded Stage Subgraph Plan over zero or more input {@link Table}s. */
  public static StageResult executeStagePlan(String planJson, Table... inputs) {
    return executeStagePlan(planJson, inputs, null, 0L);
  }

  /**
   * Execute a JSON-encoded Stage Subgraph Plan using an optional shared {@link SpillPool} and
   * in-core byte budget.
   */
  public static StageResult executeStagePlan(
      String planJson, Table[] inputs, SpillPool spillPool, long inCoreBudgetBytes) {
    if (planJson == null) {
      throw new IllegalArgumentException("planJson must not be null");
    }
    long[] views = extractNativeViews(inputs);
    long poolHandle = spillPool == null ? 0L : spillPool.getNativeHandle();
    long[] metrics = new long[10];
    try {
      long[] outCols =
          nativeExecuteStageJson(planJson, views, poolHandle, inCoreBudgetBytes, metrics);
      Table outTable = outCols == null ? null : new Table(outCols);
      return new StageResult(outTable, metrics);
    } finally {
      fenceInputs(inputs, spillPool);
    }
  }

  /**
   * Execute a binary-encoded ({@code "CSPL"} v1) Stage Subgraph Plan using an optional shared
   * {@link SpillPool} and in-core byte budget.
   */
  public static StageResult executeStagePlanBinary(
      byte[] planBytes, Table[] inputs, SpillPool spillPool, long inCoreBudgetBytes) {
    if (planBytes == null) {
      throw new IllegalArgumentException("planBytes must not be null");
    }
    long[] views = extractNativeViews(inputs);
    long poolHandle = spillPool == null ? 0L : spillPool.getNativeHandle();
    long[] metrics = new long[10];
    try {
      long[] outCols =
          nativeExecuteStageBinary(planBytes, views, poolHandle, inCoreBudgetBytes, metrics);
      Table outTable = outCols == null ? null : new Table(outCols);
      return new StageResult(outTable, metrics);
    } finally {
      fenceInputs(inputs, spillPool);
    }
  }

  private static long[] extractNativeViews(Table[] inputs) {
    if (inputs == null || inputs.length == 0) {
      return new long[0];
    }
    long[] views = new long[inputs.length];
    for (int i = 0; i < inputs.length; ++i) {
      if (inputs[i] == null) {
        throw new IllegalArgumentException("Input Table at index " + i + " is null");
      }
      long view = inputs[i].getNativeView();
      if (view == 0L) {
        throw new IllegalStateException("Input Table at index " + i + " is closed");
      }
      views[i] = view;
    }
    return views;
  }

  private static void fenceInputs(Table[] inputs, SpillPool spillPool) {
    if (inputs != null) {
      for (Table t : inputs) {
        Reference.reachabilityFence(t);
      }
    }
    Reference.reachabilityFence(spillPool);
  }

  private static native boolean nativeIsCuCascadeEnabled();

  private static native long nativeCreateSpillPool(
      int deviceId,
      long gpuCapacityBytes,
      long hostCapacityBytes,
      long diskCapacityBytes,
      int concurrentSlots,
      String spillDirectory,
      long gpuHighBytes,
      long hostHighBytes,
      boolean preferODirect);

  private static native void nativeCloseSpillPool(long poolHandle);

  private static native long[] nativeGetSpillPoolStats(long poolHandle);

  private static native String nativeGetSpillPoolStatsJson(long poolHandle);

  private static native void nativeResetSpillPoolStats(long poolHandle);

  private static native long[] nativeExecuteStageJson(
      String planJson,
      long[] inputViews,
      long poolHandle,
      long inCoreBudgetBytes,
      long[] outMetrics);

  private static native long[] nativeExecuteStageBinary(
      byte[] planBytes,
      long[] inputViews,
      long poolHandle,
      long inCoreBudgetBytes,
      long[] outMetrics);
}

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
 * JNI bindings for zero-configuration GPU calibration, analytical/FPM offload routing,
 * and 3-state elastic worker lifecycle / cloud-native HTTP endpoints backed by
 * {@code cudf_spark_lib}.
 */
public final class NativeElasticRuntime {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  public static final long DEFAULT_PROBE_BYTES = 16_777_216L;

  public static final int OP_SCAN_FILTER_PROJECT = 0;
  public static final int OP_HASH_JOIN = 1;
  public static final int OP_HASH_AGGREGATE = 2;
  public static final int OP_SORT_ORDER = 3;
  public static final int OP_WINDOW_RANK = 4;
  public static final int OP_ROLLUP_EXPAND = 5;
  public static final int OP_REPARTITION_SHUFFLE = 6;

  public static final int OP_MASK_SCAN_FILTER_PROJECT = 1 << OP_SCAN_FILTER_PROJECT;
  public static final int OP_MASK_HASH_JOIN = 1 << OP_HASH_JOIN;
  public static final int OP_MASK_HASH_AGGREGATE = 1 << OP_HASH_AGGREGATE;
  public static final int OP_MASK_SORT_ORDER = 1 << OP_SORT_ORDER;
  public static final int OP_MASK_WINDOW_RANK = 1 << OP_WINDOW_RANK;
  public static final int OP_MASK_ROLLUP_EXPAND = 1 << OP_ROLLUP_EXPAND;
  public static final int OP_MASK_REPARTITION_SHUFFLE = 1 << OP_REPARTITION_SHUFFLE;

  public static final int ROUTE_CPU_SHORT_CIRCUIT = 0;
  public static final int ROUTE_HOST_PINNED_SIDECAR = 1;
  public static final int ROUTE_GPU_OFFLOAD = 2;
  public static final int ROUTE_WAKE_AND_OFFLOAD_GPU = 3;

  public static final int STATE_ACTIVE = 0;
  public static final int STATE_DRAINING = 1;
  public static final int STATE_SLEEPING = 2;

  private NativeElasticRuntime() {}

  /** Immutable snapshot of a calibrated GPU device and derived zero-config budgets. */
  public static final class DeviceCalibration {
    public final int deviceId;
    public final long totalVramBytes;
    public final long freeVramBytes;
    public final int smCount;
    public final int asyncEngineCount;
    public final long hostRamBytes;
    public final double hbmBandwidthGbps;
    public final double pcieH2dGbps;
    public final double pcieD2hGbps;
    public final double calibrationTimeMs;
    public final long recommendedPoolBytes;
    public final long deviceSpillHighWatermarkBytes;
    public final long deviceSpillLowWatermarkBytes;
    public final long hostSpillHighWatermarkBytes;
    public final long hostSpillLowWatermarkBytes;
    public final int maxConcurrentPermits;

    private DeviceCalibration(long[] raw) {
      this.deviceId = (int) raw[0];
      this.totalVramBytes = raw[1];
      this.freeVramBytes = raw[2];
      this.smCount = (int) raw[3];
      this.asyncEngineCount = (int) raw[4];
      this.hostRamBytes = raw[5];
      this.hbmBandwidthGbps = Double.longBitsToDouble(raw[6]);
      this.pcieH2dGbps = Double.longBitsToDouble(raw[7]);
      this.pcieD2hGbps = Double.longBitsToDouble(raw[8]);
      this.calibrationTimeMs = Double.longBitsToDouble(raw[9]);
      this.recommendedPoolBytes = raw[10];
      this.deviceSpillHighWatermarkBytes = raw[11];
      this.deviceSpillLowWatermarkBytes = raw[12];
      this.hostSpillHighWatermarkBytes = raw[13];
      this.hostSpillLowWatermarkBytes = raw[14];
      this.maxConcurrentPermits = (int) raw[15];
    }

    public long recommendedBatchBytes(int activeStreams) {
      return nativeRecommendedBatchBytes(recommendedPoolBytes, activeStreams);
    }

    public long recommendedCoalesceBytes(int activeWorkers) {
      return nativeRecommendedCoalesceBytes(activeWorkers);
    }
  }

  /** Operator scratch and output footprint estimate. */
  public static final class ScratchEstimate {
    public final long minScratchBytes;
    public final long optimalScratchBytes;
    public final long estimatedOutputBytes;
    public final boolean supportsChunking;

    private ScratchEstimate(long[] raw) {
      this.minScratchBytes = raw[0];
      this.optimalScratchBytes = raw[1];
      this.estimatedOutputBytes = raw[2];
      this.supportsChunking = raw[3] != 0L;
    }
  }

  /** Routing recommendation from {@code OffloadCostModel::evaluate}. */
  public static final class StageDecision {
    public final int route;
    public final double estimatedCpuSeconds;
    public final double estimatedGpuSeconds;
    public final double estimatedCpuCost;
    public final double estimatedGpuCost;
    public final double confidenceScore;

    private StageDecision(long[] raw) {
      this.route = (int) raw[0];
      this.estimatedCpuSeconds = Double.longBitsToDouble(raw[1]);
      this.estimatedGpuSeconds = Double.longBitsToDouble(raw[2]);
      this.estimatedCpuCost = Double.longBitsToDouble(raw[3]);
      this.estimatedGpuCost = Double.longBitsToDouble(raw[4]);
      this.confidenceScore = Double.longBitsToDouble(raw[5]);
    }
  }

  /** AutoCloseable handle wrapper for a native {@code OffloadCostModel}. */
  public static final class CostModel implements AutoCloseable {
    private long handle;

    public CostModel(DeviceCalibration calibration) {
      this(calibration.hbmBandwidthGbps, calibration.pcieH2dGbps, calibration.pcieD2hGbps);
    }

    public CostModel(double hbmGbps, double pcieH2dGbps, double pcieD2hGbps) {
      this.handle = createCostModel(hbmGbps, pcieH2dGbps, pcieD2hGbps);
    }

    public synchronized long getNativeHandle() {
      if (handle == 0L) {
        throw new IllegalStateException("CostModel is closed");
      }
      return handle;
    }

    public synchronized StageDecision evaluate(
        long inputBytes,
        long buildBytes,
        long estimatedOutputBytes,
        long rowCount,
        int opBitmask,
        int totalColumns,
        int unsupportedExprColumns,
        double inputResidentRatio,
        double outputResidentRatio,
        int cpuCores,
        double cpuPricePerSec,
        double gpuPricePerSec,
        double latencySlaPriority,
        int activeGpuWorkers,
        int sleepingGpuWorkers,
        long queuedWaitUs,
        double warmWakeLatencyS,
        double coldBootLatencyS) {
      return evaluateStage(
          getNativeHandle(),
          inputBytes,
          buildBytes,
          estimatedOutputBytes,
          rowCount,
          opBitmask,
          totalColumns,
          unsupportedExprColumns,
          inputResidentRatio,
          outputResidentRatio,
          cpuCores,
          cpuPricePerSec,
          gpuPricePerSec,
          latencySlaPriority,
          activeGpuWorkers,
          sleepingGpuWorkers,
          queuedWaitUs,
          warmWakeLatencyS,
          coldBootLatencyS);
    }

    public synchronized void recordSample(
        int opBitmask, long processedBytes, long decodeUs, long computeUs, long packUs) {
      recordExecutionSample(getNativeHandle(), opBitmask, processedBytes, decodeUs, computeUs, packUs);
    }

    public synchronized double operatorMultiplier(int operatorKind) {
      return nativeGetOperatorMultiplier(getNativeHandle(), operatorKind);
    }

    @Override
    public synchronized void close() {
      if (handle != 0L) {
        closeCostModel(handle);
        handle = 0L;
      }
    }
  }

  /** AutoCloseable handle wrapper for a native {@code ElasticWorkerLifecycle} + HTTP endpoint. */
  public static final class WorkerLifecycle implements AutoCloseable {
    private long handle;

    public WorkerLifecycle() {
      this.handle = createLifecycle();
    }

    public synchronized long getNativeHandle() {
      if (handle == 0L) {
        throw new IllegalStateException("WorkerLifecycle is closed");
      }
      return handle;
    }

    public synchronized boolean setDrain(boolean draining) {
      return setDrainState(getNativeHandle(), draining);
    }

    public synchronized int state() {
      return nativeGetLifecycleState(getNativeHandle());
    }

    public synchronized boolean enterTask() {
      return nativeEnterTask(getNativeHandle());
    }

    public synchronized void exitTask() {
      nativeExitTask(getNativeHandle());
    }

    public synchronized void addEphemeralBytes(long bytes) {
      nativeAddEphemeralBytes(getNativeHandle(), bytes);
    }

    public synchronized void releaseEphemeralBytes(long bytes) {
      nativeReleaseEphemeralBytes(getNativeHandle(), bytes);
    }

    public synchronized int deletionCost() {
      return getDeletionCost(getNativeHandle());
    }

    public synchronized int startHttp(CostModel model, int port) {
      long modelHandle = model == null ? 0L : model.getNativeHandle();
      return startHttpEndpoint(getNativeHandle(), modelHandle, port);
    }

    public synchronized void stopHttp() {
      stopHttpEndpoint(getNativeHandle());
    }

    @Override
    public synchronized void close() {
      if (handle != 0L) {
        closeLifecycle(handle);
        handle = 0L;
      }
    }
  }

  public static DeviceCalibration calibrateDevice(int deviceId) {
    return calibrateDevice(deviceId, DEFAULT_PROBE_BYTES);
  }

  public static DeviceCalibration calibrateDevice(int deviceId, long probeBytes) {
    long[] raw = nativeCalibrateDevice(deviceId, probeBytes);
    if (raw == null) {
      throw new IllegalStateException("Native calibration returned null");
    }
    return new DeviceCalibration(raw);
  }

  public static ScratchEstimate estimateOperatorScratch(
      int operatorKind, long inputBytes, long buildBytes, int fanoutFactor) {
    long[] raw = nativeEstimateScratch(operatorKind, inputBytes, buildBytes, fanoutFactor);
    if (raw == null) {
      throw new IllegalStateException("Native scratch estimate returned null");
    }
    return new ScratchEstimate(raw);
  }

  public static long createCostModel(DeviceCalibration calibration) {
    return createCostModel(
        calibration.hbmBandwidthGbps, calibration.pcieH2dGbps, calibration.pcieD2hGbps);
  }

  public static long createCostModel(double hbmGbps, double pcieH2dGbps, double pcieD2hGbps) {
    long handle = nativeCreateCostModel(hbmGbps, pcieH2dGbps, pcieD2hGbps);
    if (handle == 0L) {
      throw new IllegalStateException("Failed to create native OffloadCostModel");
    }
    return handle;
  }

  public static StageDecision evaluateStage(
      long modelHandle,
      long inputBytes,
      long buildBytes,
      long estimatedOutputBytes,
      long rowCount,
      int opBitmask,
      int totalColumns,
      int unsupportedExprColumns,
      double inputResidentRatio,
      double outputResidentRatio,
      int cpuCores,
      double cpuPricePerSec,
      double gpuPricePerSec,
      double latencySlaPriority,
      int activeGpuWorkers,
      int sleepingGpuWorkers,
      long queuedWaitUs,
      double warmWakeLatencyS,
      double coldBootLatencyS) {
    long[] raw =
        nativeEvaluateStage(
            modelHandle,
            inputBytes,
            buildBytes,
            estimatedOutputBytes,
            rowCount,
            opBitmask,
            totalColumns,
            unsupportedExprColumns,
            inputResidentRatio,
            outputResidentRatio,
            cpuCores,
            cpuPricePerSec,
            gpuPricePerSec,
            latencySlaPriority,
            activeGpuWorkers,
            sleepingGpuWorkers,
            queuedWaitUs,
            warmWakeLatencyS,
            coldBootLatencyS);
    if (raw == null) {
      throw new IllegalStateException("Native stage evaluation returned null");
    }
    return new StageDecision(raw);
  }

  public static void recordExecutionSample(
      long modelHandle,
      int opBitmask,
      long processedBytes,
      long decodeUs,
      long computeUs,
      long packUs) {
    nativeRecordExecutionSample(
        modelHandle, opBitmask, processedBytes, decodeUs, computeUs, packUs);
  }

  public static void closeCostModel(long modelHandle) {
    nativeCloseCostModel(modelHandle);
  }

  public static long createLifecycle() {
    long handle = nativeCreateLifecycle();
    if (handle == 0L) {
      throw new IllegalStateException("Failed to create native ElasticWorkerLifecycle");
    }
    return handle;
  }

  public static boolean setDrainState(long lifecycleHandle, boolean draining) {
    return nativeSetDrainState(lifecycleHandle, draining);
  }

  public static int getDeletionCost(long lifecycleHandle) {
    return nativeGetDeletionCost(lifecycleHandle);
  }

  public static int startHttpEndpoint(long lifecycleHandle, long costModelHandle, int port) {
    int bound = nativeStartHttpEndpoint(lifecycleHandle, costModelHandle, port);
    if (bound <= 0) {
      throw new IllegalStateException("Failed to start native CloudNativeHttpEndpoint");
    }
    return bound;
  }

  public static void stopHttpEndpoint(long lifecycleHandle) {
    nativeStopHttpEndpoint(lifecycleHandle);
  }

  public static void closeLifecycle(long lifecycleHandle) {
    nativeCloseLifecycle(lifecycleHandle);
  }

  private static native long[] nativeCalibrateDevice(int deviceId, long probeBytes);

  private static native long nativeRecommendedBatchBytes(
      long recommendedPoolBytes, int activeStreams);

  private static native long nativeRecommendedCoalesceBytes(int activeWorkers);

  private static native long[] nativeEstimateScratch(
      int operatorKind, long inputBytes, long buildBytes, int fanoutFactor);

  private static native long nativeCreateCostModel(
      double hbmGbps, double pcieH2dGbps, double pcieD2hGbps);

  private static native void nativeCloseCostModel(long handle);

  private static native long[] nativeEvaluateStage(
      long handle,
      long inputBytes,
      long buildBytes,
      long estimatedOutputBytes,
      long rowCount,
      int opBitmask,
      int totalColumns,
      int unsupportedExprColumns,
      double inputResidentRatio,
      double outputResidentRatio,
      int cpuCores,
      double cpuPricePerSec,
      double gpuPricePerSec,
      double latencySlaPriority,
      int activeGpuWorkers,
      int sleepingGpuWorkers,
      long queuedWaitUs,
      double warmWakeLatencyS,
      double coldBootLatencyS);

  private static native void nativeRecordExecutionSample(
      long handle,
      int opBitmask,
      long processedBytes,
      long decodeUs,
      long computeUs,
      long packUs);

  private static native double nativeGetOperatorMultiplier(long handle, int operatorKind);

  private static native long nativeCreateLifecycle();

  private static native void nativeCloseLifecycle(long handle);

  private static native boolean nativeSetDrainState(long handle, boolean draining);

  private static native int nativeGetLifecycleState(long handle);

  private static native boolean nativeEnterTask(long handle);

  private static native void nativeExitTask(long handle);

  private static native void nativeAddEphemeralBytes(long handle, long bytes);

  private static native void nativeReleaseEphemeralBytes(long handle, long bytes);

  private static native int nativeGetDeletionCost(long handle);

  private static native int nativeStartHttpEndpoint(
      long lifecycleHandle, long costModelHandle, int port);

  private static native void nativeStopHttpEndpoint(long lifecycleHandle);
}

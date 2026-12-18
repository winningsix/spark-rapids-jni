/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.DType;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.NativeDepsLoader;
import ai.rapids.cudf.Table;
import ai.rapids.cudf.ast.CompiledExpression;

import java.nio.ByteBuffer;
import java.util.Optional;

/**
 * Pipeline operations over borrowed cuDF table views. Keep inputs open during each call.
 * Callers own the returned objects. Row maps refer to the original input rows.
 */
public final class NativePipelineOps {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private NativePipelineOps() {}

  // Java 8 equivalent of Reference.reachabilityFence. Keep native owners live
  // until the call using their borrowed handles has finished, even on error.
  private static void keepAlive(Object owner) {
    if (owner != null) {
      synchronized (owner) {
        // The monitor operation keeps the reference reachable.
      }
    }
  }

  private static long view(Table table) {
    long handle = table.getNativeView();
    if (handle == 0) {
      throw new IllegalStateException("Table is closed");
    }
    return handle;
  }

  private static ColumnVector vector(long[] allocation) {
    if (allocation == null) {
      return ColumnVector.fromInts();
    }
    DeviceMemoryBuffer data = DeviceMemoryBuffer.fromRmm(
        allocation[0], allocation[1], allocation[2]);
    try {
      return new ColumnVector(DType.INT32, allocation[1] / 4, Optional.of(0L), data, null, null);
    } catch (Throwable t) {
      data.close();
      throw t;
    }
  }

  /** Fill partition starts and terminal row count in offsets, returning the gather map. */
  public static ColumnVector hashPartition(Table input, int[] keys, int[] offsets) {
    try {
      return vector(route(view(input), keys, 0, offsets));
    } finally {
      keepAlive(input);
    }
  }

  /** Sorted inclusive upper bounds in key order. Use one more partition than bounds. */
  public static ColumnVector rangePartition(Table input, int[] keys, Table bounds, int[] offsets) {
    try {
      return vector(route(view(input), keys, view(bounds), offsets));
    } finally {
      keepAlive(input);
      keepAlive(bounds);
    }
  }

  /**
   * Device INT32 words for minimum, maximum, non-null count, overflow flag, 32 long
   * slots (empty is -1L), then the 32768-byte Spark Bloom bit array. A single INT32
   * key uses its value. Other keys use the Spark tuple hash. Ignore slots on overflow.
   */
  public static ColumnVector buildSideFilterStats(Table input, int... keys) {
    try {
      return vector(stats(view(input), keys));
    } finally {
      keepAlive(input);
    }
  }

  /** The first half holds probe row IDs and the second half holds matching build IDs. */
  public static ColumnVector innerJoin(Table probe, int[] probeKeys, Table build, int[] buildKeys) {
    try {
      return vector(join(view(probe), probeKeys, view(build), buildKeys));
    } finally {
      keepAlive(probe);
      keepAlive(build);
    }
  }

  /**
   * Eight INT32 words per partial group. The first two hold inline INT32 keys if
   * applicable, followed by null mask, grouping ID, sum low and high words,
   * non-null count and representative input row ID for retrieving typed keys.
   * Set rollup to emit every prefix, otherwise emit only base groups.
   */
  public static ColumnVector partialSum(Table input, int[] keys, int value, boolean rollup) {
    try {
      return vector(partial(view(input), keys, value, rollup));
    } finally {
      keepAlive(input);
    }
  }

  /** Return row IDs in descending INT32 score order within each group, nulls last. */
  public static ColumnVector topK(Table input, int[] keys, int score, int k) {
    try {
      return vector(window(view(input), keys, score, k));
    } finally {
      keepAlive(input);
    }
  }

  /** Encoded host bytes. Views borrowed from this object expire at close. */
  public static final class ParquetBuffer implements AutoCloseable {
    private long handle;

    private ParquetBuffer(long[] batches, boolean zstd) {
      handle = encode(batches, zstd);
    }

    public synchronized ByteBuffer bytes() {
      if (handle == 0) {
        throw new IllegalStateException("Parquet buffer is closed");
      }
      return buffer(handle).asReadOnlyBuffer();
    }

    @Override
    public synchronized void close() {
      freeBytes(handle);
      handle = 0;
    }
  }

  /** Write one or more same-schema chunks using ZSTD when requested, Snappy otherwise. */
  public static ParquetBuffer writeParquet(boolean zstd, Table... batches) {
    long[] handles = new long[batches.length];
    for (int i = 0; i < handles.length; ++i) {
      handles[i] = view(batches[i]);
    }
    try {
      return new ParquetBuffer(handles, zstd);
    } finally {
      keepAlive(batches);
    }
  }

  /** Owns the row map and both projections. Pruned or absent projections can be null. */
  public static final class Scan implements AutoCloseable {
    public final ColumnVector rows;
    public final Table filters;
    public final Table payload;

    private Scan(long handle) {
      try {
        rows = vector(take(handle, 0));
        try {
          filters = projection(handle, 1);
          try {
            payload = projection(handle, 2);
          } catch (Throwable t) {
            if (filters != null) {
              filters.close();
            }
            throw t;
          }
        } catch (Throwable t) {
          rows.close();
          throw t;
        }
      } finally {
        freeScan(handle);
      }
    }

    private static Table projection(long handle, int field) {
      long[] columns = take(handle, field);
      return columns == null ? null : new Table(columns);
    }

    @Override
    public void close() {
      try (ColumnVector ids = rows; Table first = filters; Table second = payload) {
        // Close all three even if one close throws.
      }
    }
  }

  /** Scan the remaining bytes in a direct buffer with a default-mode cuDF AST. */
  public static Scan scanParquet(ByteBuffer bytes, CompiledExpression predicate) {
    try {
      return new Scan(read(bytes.slice(), predicate.getNativeHandle()));
    } finally {
      keepAlive(predicate);
    }
  }

  private static native long[] route(long input, int[] keys, long bounds, int[] offsets);
  private static native long[] stats(long input, int[] keys);
  private static native long[] join(long left, int[] probeKeys, long right, int[] buildKeys);
  private static native long[] partial(long input, int[] keys, int value, boolean rollup);
  private static native long[] window(long input, int[] keys, int score, int k);
  private static native long encode(long[] inputs, boolean zstd);
  private static native ByteBuffer buffer(long handle);
  private static native void freeBytes(long handle);
  private static native long read(ByteBuffer data, long predicate);
  private static native long[] take(long handle, int field);
  private static native void freeScan(long handle);
}

/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.ColumnView;
import ai.rapids.cudf.NativeDepsLoader;
import ai.rapids.cudf.Table;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.util.Objects;

/**
 * A compiled Substrait ExtendedExpression on the current CUDA device. Callers keep
 * input columns open during execution and own each returned table and this plan.
 */
public final class NativeSubstraitExpr implements AutoCloseable {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private long handle;

  private NativeSubstraitExpr(byte[] plan) {
    handle = create(plan, Cache.DIRECTORY);
  }

  // Cubins are executable. Only reuse files in this JVM's private directory.
  private static final class Cache {
    static final String DIRECTORY = directory();

    private static String directory() {
      try {
        File dir = Files.createTempDirectory("substrait-").toFile();
        Runtime.getRuntime().addShutdownHook(new Thread(() -> {
          File[] entries = dir.listFiles();
          if (entries != null) {
            for (File entry : entries) {
              entry.delete();
            }
          }
          dir.delete();
        }));
        return dir.getAbsolutePath();
      } catch (IOException e) {
        return ""; // Use the precompiled interpreter.
      }
    }
  }

  public static boolean checkSupported(byte[] plan) {
    return supported(Objects.requireNonNull(plan));
  }

  public static NativeSubstraitExpr compile(byte[] plan) {
    return new NativeSubstraitExpr(Objects.requireNonNull(plan));
  }

  public Table execute(Table input) {
    ColumnView[] columns = new ColumnView[input.getNumberOfColumns()];
    for (int i = 0; i < columns.length; ++i) {
      columns[i] = input.getColumn(i);
    }
    return execute(columns);
  }

  public Table execute(ColumnView... columns) {
    return run(columns, false);
  }

  /** Evaluate a single boolean root and compact the input in the same native call. */
  public Table filter(ColumnView... columns) {
    return run(columns, true);
  }

  private synchronized Table run(ColumnView[] columns, boolean filter) {
    if (handle == 0) {
      throw new IllegalStateException("Expression is closed");
    }
    long[] views = new long[columns.length];
    for (int i = 0; i < views.length; ++i) {
      views[i] = columns[i].getNativeView();
    }
    try {
      return new Table(evaluate(handle, views, filter));
    } finally {
      // Java 8 reachability fence for the borrowed native views.
      synchronized (columns) {
      }
    }
  }

  @Override
  public synchronized void close() {
    if (handle != 0) {
      destroy(handle);
      handle = 0;
    }
  }

  private static native boolean supported(byte[] plan);
  private static native long create(byte[] plan, String cacheDirectory);
  private static native long[] evaluate(long handle, long[] views, boolean filter);
  private static native void destroy(long handle);
}

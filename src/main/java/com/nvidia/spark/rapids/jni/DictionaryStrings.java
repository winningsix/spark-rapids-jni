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
import ai.rapids.cudf.DType;
import ai.rapids.cudf.NativeDepsLoader;
import ai.rapids.cudf.Scalar;

/**
 * Dictionary-preserving string transforms and unexpanded DICTIONARY32 string scalar predicates.
 *
 * <p>Because {@code ai.rapids.cudf.DType} does not expose {@code DICTIONARY32} on
 * {@link ColumnVector}, dictionary-encoded device columns are managed via {@link DictionaryColumn}
 * or passed zero-copy as {@code (keys, indices)} {@link ColumnView} pairs.
 */
public final class DictionaryStrings {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private DictionaryStrings() {}

  /** Owning handle to a native {@code DICTIONARY32} (or fallback flat {@code STRING}) column. */
  public static final class DictionaryColumn implements AutoCloseable {
    private long handle;

    DictionaryColumn(long handle) {
      if (handle == 0L) {
        throw new IllegalStateException("Null native dictionary column handle");
      }
      this.handle = handle;
    }

    synchronized long getHandle() {
      if (handle == 0L) {
        throw new IllegalStateException("DictionaryColumn is closed");
      }
      return handle;
    }

    public synchronized boolean isDictionaryEncoded() {
      return isDictionaryNative(getHandle());
    }

    public synchronized int getRowCount() {
      return rowCountNative(getHandle());
    }

    public synchronized int getKeysCount() {
      return keysCountNative(getHandle());
    }

    public synchronized DictionaryColumn subVector(int start, int end) {
      return new DictionaryColumn(sliceNative(getHandle(), start, end));
    }

    public synchronized ColumnVector decode() {
      return new ColumnVector(decodeNative(getHandle()));
    }

    @Override
    public synchronized void close() {
      if (handle != 0L) {
        closeNative(handle);
        handle = 0L;
      }
    }
  }

  private static void checkStringScalar(Scalar target) {
    if (target == null) {
      throw new NullPointerException("target scalar is null");
    }
    if (!DType.STRING.equals(target.getType())) {
      throw new IllegalArgumentException("Expected STRING scalar target, got " + target.getType());
    }
  }

  public static DictionaryColumn encode(ColumnView strings) {
    return new DictionaryColumn(encodeNative(strings.getNativeView()));
  }

  public static DictionaryColumn toUpper(DictionaryColumn input, int maxRetainedKeys) {
    return new DictionaryColumn(toUpperDict(input.getHandle(), maxRetainedKeys));
  }

  public static DictionaryColumn toLower(DictionaryColumn input, int maxRetainedKeys) {
    return new DictionaryColumn(toLowerDict(input.getHandle(), maxRetainedKeys));
  }

  public static DictionaryColumn trim(DictionaryColumn input, int maxRetainedKeys) {
    return new DictionaryColumn(trimDict(input.getHandle(), maxRetainedKeys));
  }

  public static ColumnVector startsWith(DictionaryColumn input, Scalar target) {
    checkStringScalar(target);
    return new ColumnVector(startsWithDict(input.getHandle(), target.getScalarHandle()));
  }

  public static ColumnVector endsWith(DictionaryColumn input, Scalar target) {
    checkStringScalar(target);
    return new ColumnVector(endsWithDict(input.getHandle(), target.getScalarHandle()));
  }

  public static ColumnVector contains(DictionaryColumn input, Scalar target) {
    checkStringScalar(target);
    return new ColumnVector(containsDict(input.getHandle(), target.getScalarHandle()));
  }

  public static ColumnVector startsWith(ColumnView keys, ColumnView indices, Scalar target) {
    checkStringScalar(target);
    return new ColumnVector(
        startsWithKeysIndices(
            keys.getNativeView(), indices.getNativeView(), target.getScalarHandle()));
  }

  public static ColumnVector endsWith(ColumnView keys, ColumnView indices, Scalar target) {
    checkStringScalar(target);
    return new ColumnVector(
        endsWithKeysIndices(
            keys.getNativeView(), indices.getNativeView(), target.getScalarHandle()));
  }

  public static ColumnVector contains(ColumnView keys, ColumnView indices, Scalar target) {
    checkStringScalar(target);
    return new ColumnVector(
        containsKeysIndices(
            keys.getNativeView(), indices.getNativeView(), target.getScalarHandle()));
  }

  private static native long encodeNative(long inputHandle);
  private static native long sliceNative(long dictHandle, int start, int end);
  private static native boolean isDictionaryNative(long dictHandle);
  private static native int rowCountNative(long dictHandle);
  private static native int keysCountNative(long dictHandle);
  private static native long decodeNative(long dictHandle);
  private static native void closeNative(long dictHandle);

  private static native long toUpperDict(long dictHandle, int maxRetainedKeys);
  private static native long toLowerDict(long dictHandle, int maxRetainedKeys);
  private static native long trimDict(long dictHandle, int maxRetainedKeys);
  private static native long startsWithDict(long dictHandle, long targetScalarHandle);
  private static native long endsWithDict(long dictHandle, long targetScalarHandle);
  private static native long containsDict(long dictHandle, long targetScalarHandle);

  private static native long startsWithKeysIndices(
      long keysHandle, long indicesHandle, long targetScalarHandle);
  private static native long endsWithKeysIndices(
      long keysHandle, long indicesHandle, long targetScalarHandle);
  private static native long containsKeysIndices(
      long keysHandle, long indicesHandle, long targetScalarHandle);
}

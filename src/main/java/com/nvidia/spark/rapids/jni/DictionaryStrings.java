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
 */
public final class DictionaryStrings {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  private DictionaryStrings() {}

  private static void checkStringScalar(Scalar target) {
    if (target == null) {
      throw new NullPointerException("target scalar is null");
    }
    if (!DType.STRING.equals(target.getType())) {
      throw new IllegalArgumentException("Expected STRING scalar target, got " + target.getType());
    }
  }

  public static ColumnVector toUpper(ColumnView input, int maxRetainedKeys) {
    return new ColumnVector(toUpper(input.getNativeView(), maxRetainedKeys));
  }

  public static ColumnVector toLower(ColumnView input, int maxRetainedKeys) {
    return new ColumnVector(toLower(input.getNativeView(), maxRetainedKeys));
  }

  public static ColumnVector trim(ColumnView input, int maxRetainedKeys) {
    return new ColumnVector(trim(input.getNativeView(), maxRetainedKeys));
  }

  public static ColumnVector startsWith(ColumnView input, Scalar target) {
    checkStringScalar(target);
    return new ColumnVector(startsWith(input.getNativeView(), target.getScalarHandle()));
  }

  public static ColumnVector endsWith(ColumnView input, Scalar target) {
    checkStringScalar(target);
    return new ColumnVector(endsWith(input.getNativeView(), target.getScalarHandle()));
  }

  public static ColumnVector contains(ColumnView input, Scalar target) {
    checkStringScalar(target);
    return new ColumnVector(contains(input.getNativeView(), target.getScalarHandle()));
  }

  private static native long toUpper(long inputHandle, int maxRetainedKeys);
  private static native long toLower(long inputHandle, int maxRetainedKeys);
  private static native long trim(long inputHandle, int maxRetainedKeys);
  private static native long startsWith(long inputHandle, long targetScalarHandle);
  private static native long endsWith(long inputHandle, long targetScalarHandle);
  private static native long contains(long inputHandle, long targetScalarHandle);
}

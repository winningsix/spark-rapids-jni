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
import ai.rapids.cudf.NativeDepsLoader;
import ai.rapids.cudf.Scalar;

/**
 * Spark SQL floating-point NaN/signed-zero comparisons, masked shifts, and binary COALESCE.
 */
public final class SparkPredicates {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  public enum BinaryOp {
    EQUAL(0),
    EQUAL_NULL_SAFE(1),
    LESS(2),
    LESS_EQUAL(3),
    GREATER(4),
    GREATER_EQUAL(5),
    SHIFT_LEFT(6),
    SHIFT_RIGHT(7),
    SHIFT_RIGHT_UNSIGNED(8),
    COALESCE(9);

    final int nativeId;

    BinaryOp(int nativeId) {
      this.nativeId = nativeId;
    }
  }

  private SparkPredicates() {}

  public static ColumnVector binaryOp(ColumnView lhs, ColumnView rhs, BinaryOp op) {
    return new ColumnVector(binaryOpColumns(lhs.getNativeView(), rhs.getNativeView(), op.nativeId));
  }

  public static ColumnVector binaryOp(ColumnView lhs, Scalar rhs, BinaryOp op) {
    return new ColumnVector(
        binaryOpScalar(lhs.getNativeView(), rhs.getScalarHandle(), op.nativeId));
  }

  public static ColumnVector binaryOp(
      ColumnView lhs, Scalar rhs, boolean rhsIsValid, BinaryOp op) {
    return new ColumnVector(
        binaryOpScalarAsync(lhs.getNativeView(), rhs.getScalarHandle(), rhsIsValid, op.nativeId));
  }

  private static native long binaryOpColumns(long lhsHandle, long rhsHandle, int opOrdinal);
  private static native long binaryOpScalar(long lhsHandle, long rhsScalarHandle, int opOrdinal);
  private static native long binaryOpScalarAsync(
      long lhsHandle, long rhsScalarHandle, boolean rhsIsValid, int opOrdinal);
}

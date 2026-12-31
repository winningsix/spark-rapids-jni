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
import ai.rapids.cudf.Scalar;
import org.junit.jupiter.api.Test;

import static ai.rapids.cudf.AssertUtils.assertColumnsAreEqual;

public class SparkPredicatesTest {

  @Test
  void testFloatNanAndSignedZeroSemantics() {
    try (ColumnVector lhs = ColumnVector.fromBoxedDoubles(
             Double.NaN, Double.NaN, -0.0d, null, Double.POSITIVE_INFINITY);
         ColumnVector rhs = ColumnVector.fromBoxedDoubles(
             Double.NaN, Double.POSITIVE_INFINITY, 0.0d, null, Double.NaN);
         ColumnVector eq = SparkPredicates.binaryOp(lhs, rhs, SparkPredicates.BinaryOp.EQUAL);
         ColumnVector eqNullSafe = SparkPredicates.binaryOp(
             lhs, rhs, SparkPredicates.BinaryOp.EQUAL_NULL_SAFE);
         ColumnVector gt = SparkPredicates.binaryOp(lhs, rhs, SparkPredicates.BinaryOp.GREATER);
         ColumnVector expEq = ColumnVector.fromBoxedBooleans(true, false, true, null, false);
         ColumnVector expEqNullSafe = ColumnVector.fromBooleans(true, false, true, true, false);
         ColumnVector expGt = ColumnVector.fromBoxedBooleans(false, true, false, null, false)) {
      assertColumnsAreEqual(expEq, eq);
      assertColumnsAreEqual(expEqNullSafe, eqNullSafe);
      assertColumnsAreEqual(expGt, gt);
    }
  }

  @Test
  void testMaskedShiftsAndCoalesce() {
    try (ColumnVector values = ColumnVector.fromBoxedInts(1, -8, null, 16);
         ColumnVector dists = ColumnVector.fromBoxedInts(33, 1, 2, 34);
         Scalar fallback = Scalar.fromInt(99);
         ColumnVector shl = SparkPredicates.binaryOp(
             values, dists, SparkPredicates.BinaryOp.SHIFT_LEFT);
         ColumnVector ushr = SparkPredicates.binaryOp(
             values, dists, SparkPredicates.BinaryOp.SHIFT_RIGHT_UNSIGNED);
         ColumnVector coal = SparkPredicates.binaryOp(
             values, fallback, true, SparkPredicates.BinaryOp.COALESCE);
         ColumnVector expShl = ColumnVector.fromBoxedInts(2, -16, null, 64);
         ColumnVector expUshr = ColumnVector.fromBoxedInts(0, 0x7fffffff, null, 4);
         ColumnVector expCoal = ColumnVector.fromInts(1, -8, 99, 16)) {
      assertColumnsAreEqual(expShl, shl);
      assertColumnsAreEqual(expUshr, ushr);
      assertColumnsAreEqual(expCoal, coal);
    }
  }
}

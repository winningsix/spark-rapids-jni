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
import ai.rapids.cudf.HostColumnVector;
import org.junit.jupiter.api.Test;

import java.math.BigDecimal;

import static ai.rapids.cudf.AssertUtils.assertColumnsAreEqual;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class MakeDecimalTest {

  @Test
  void testMakeDecimalWidthsAndNegativeScale() {
    try (ColumnVector input = ColumnVector.fromBoxedLongs(12345L, null, -99999L, 0L);
         ColumnVector dec32 = DecimalUtils.makeDecimal(input, 5, 2, false);
         ColumnVector exp32 = ColumnVector.fromDecimals(
             new BigDecimal("123.45"), null, new BigDecimal("-999.99"), new BigDecimal("0.00"));
         ColumnVector dec64 = DecimalUtils.makeDecimal(input, 15, 3, false);
         ColumnVector dec128 = DecimalUtils.makeDecimal(input, 22, 4, false);
         ColumnVector negScale = DecimalUtils.makeDecimal(input, 6, -2, false)) {
      assertEquals(DType.create(DType.DTypeEnum.DECIMAL32, -2), dec32.getType());
      assertColumnsAreEqual(exp32, dec32);
      assertEquals(DType.create(DType.DTypeEnum.DECIMAL64, -3), dec64.getType());
      assertEquals(DType.create(DType.DTypeEnum.DECIMAL128, -4), dec128.getType());
      assertEquals(DType.create(DType.DTypeEnum.DECIMAL32, 2), negScale.getType());
      try (HostColumnVector host128 = dec128.copyToHost()) {
        assertEquals(new BigDecimal("1.2345"), host128.getBigDecimal(0));
        assertTrue(host128.isNull(1));
        assertEquals(new BigDecimal("-9.9999"), host128.getBigDecimal(2));
      }
    }
  }

  @Test
  void testMakeDecimalOverflowNullAndAnsiException() {
    try (ColumnVector raw = ColumnVector.fromBoxedLongs(999999L, 123L, 100000L, -100000L, 42L);
         ColumnView sliced = raw.subVector(1, 5);
         ColumnVector nulled = DecimalUtils.makeDecimal(sliced, 5, 2, true);
         ColumnVector expected = ColumnVector.fromDecimals(
             new BigDecimal("1.23"), null, null, new BigDecimal("0.42"))) {
      assertColumnsAreEqual(expected, nulled);

      ExceptionWithRowIndex ex = assertThrows(
          ExceptionWithRowIndex.class,
          () -> DecimalUtils.makeDecimal(sliced, 5, 2, false).close());
      assertEquals(1, ex.getRowIndex());
    }
  }

  @Test
  void testRoundNegativeZeroPolicy() {
    try (ColumnVector f64 = ColumnVector.fromBoxedDoubles(-0.1, -0.0, null, 1.25);
         ColumnVector normalized = Arithmetic.round(f64, 0, RoundMode.HALF_UP, true, true);
         ColumnVector retained = Arithmetic.round(f64, 0, RoundMode.HALF_UP, true, false);
         HostColumnVector normHost = normalized.copyToHost();
         HostColumnVector retHost = retained.copyToHost()) {
      assertEquals(Double.doubleToRawLongBits(0.0d),
          Double.doubleToRawLongBits(normHost.getDouble(0)));
      assertEquals(Double.doubleToRawLongBits(0.0d),
          Double.doubleToRawLongBits(normHost.getDouble(1)));
      assertTrue(normHost.isNull(2));
      assertEquals(1.0d, normHost.getDouble(3));

      assertEquals(Double.doubleToRawLongBits(-0.0d),
          Double.doubleToRawLongBits(retHost.getDouble(0)));
      assertEquals(Double.doubleToRawLongBits(-0.0d),
          Double.doubleToRawLongBits(retHost.getDouble(1)));
    }
  }
}

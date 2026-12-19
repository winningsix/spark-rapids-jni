/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.HostColumnVector;
import ai.rapids.cudf.Table;

/** Fixtures encoded with protoc from extended_expression.proto over two i32 fields. */
public final class NativeSubstraitExprSmoke {
  private static byte[] plan(String hex) {
    byte[] bytes = new byte[hex.length() / 2];
    for (int i = 0; i < bytes.length; ++i) {
      bytes[i] = (byte) Integer.parseInt(hex.substring(2 * i, 2 * i + 2), 16);
    }
    return bytes;
  }

  public static void main(String[] args) {
    String argsAndSchema = "1a1e0a1c1a1a220a1a0812060a0212002200220c1a0a12080a04120208012200"
        + "220a12080a022a000a022a00";
    byte[] add = plan("12071a051a03616464" + argsAndSchema);
    byte[] gt = plan("12061a041a026774" + argsAndSchema);
    byte[] divide = plan("120a1a081a066469766964651a310a2f1a2d220a1a0812060a0212002200"
        + "220c1a0a12080a041202080122002a110a096576616c5f6d6f64651204414e5349"
        + "220a12080a022a000a022a00");
    assert !NativeSubstraitExpr.checkSupported(new byte[]{-1});
    assert NativeSubstraitExpr.checkSupported(add);
    NativeSubstraitExpr closed;
    try (ColumnVector a = ColumnVector.fromBoxedInts(2, null, 7, 9);
         ColumnVector b = ColumnVector.fromInts(3, 0, 0, 0);
         Table input = new Table(a, b);
         NativeSubstraitExpr sum = NativeSubstraitExpr.compile(add);
         NativeSubstraitExpr pred = NativeSubstraitExpr.compile(gt);
         NativeSubstraitExpr ansi = NativeSubstraitExpr.compile(divide);
         Table first = sum.execute(input);
         Table second = sum.execute(a, b);
         Table filtered = pred.filter(a, b);
         HostColumnVector result = first.getColumn(0).copyToHost();
         HostColumnVector kept = filtered.getColumn(0).copyToHost()) {
      closed = sum;
      assert result.getInt(0) == 5 && result.isNull(1);
      assert second.getRowCount() == 4 && second.getColumn(0).getNullCount() == 1;
      assert filtered.getRowCount() == 2 && kept.getInt(0) == 7 && kept.getInt(1) == 9;
      try (Table ignored = ansi.execute(input)) {
        throw new AssertionError("Expected ANSI division failure");
      } catch (ExceptionWithRowIndex e) {
        assert e.getRowIndex() == 2;
      }
    }
    try (Table ignored = closed.execute()) {
      throw new AssertionError("Expected closed plan rejection");
    } catch (IllegalStateException expected) {
      assert expected.getMessage().contains("closed");
    }
  }
}

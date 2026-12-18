/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.ColumnVector;
import ai.rapids.cudf.HostColumnVector;
import ai.rapids.cudf.Table;
import ai.rapids.cudf.ast.BinaryOperation;
import ai.rapids.cudf.ast.BinaryOperator;
import ai.rapids.cudf.ast.ColumnReference;
import ai.rapids.cudf.ast.CompiledExpression;
import ai.rapids.cudf.ast.Literal;

import java.util.Arrays;

/** Standalone JVM integration test for the CMake JNI build. Run with assertions enabled. */
public final class NativePipelineOpsSmoke {
  private static int[] host(ColumnVector input) {
    try (HostColumnVector copy = input.copyToHost()) {
      int[] result = new int[(int) copy.getRowCount()];
      for (int i = 0; i < result.length; ++i) {
        result[i] = copy.getInt(i);
      }
      return result;
    }
  }

  private static CompiledExpression equalTo(int value) {
    return new BinaryOperation(BinaryOperator.EQUAL, new ColumnReference(0),
        Literal.ofInt(value)).compile();
  }

  public static void main(String[] args) {
    int[] keys = {0, 1};
    int[] offsets = new int[4097];
    int[] ranges = new int[3];
    ColumnVector retained;
    try (ColumnVector key = ColumnVector.fromInts(1, 1, 1, 2);
         ColumnVector str = ColumnVector.fromStrings("a", "a", "b", "c");
         ColumnVector score = ColumnVector.fromInts(3, 8, 1, -5);
         Table input = new Table(key, str, score);
         ColumnVector bound = ColumnVector.fromInts(1);
         Table limits = new Table(bound);
         ColumnVector range = NativePipelineOps.rangePartition(input, new int[]{0}, limits, ranges);
         ColumnVector join = NativePipelineOps.innerJoin(input, keys, input, keys);
         ColumnVector stats = NativePipelineOps.buildSideFilterStats(input, 0);
         ColumnVector sums = NativePipelineOps.partialSum(input, keys, 2, false);
         ColumnVector roll = NativePipelineOps.partialSum(input, keys, 2, true);
         ColumnVector top = NativePipelineOps.topK(input, keys, 2, 1)) {
      assert Arrays.equals(ranges, new int[]{0, 3, 4});
      assert host(range)[3] == 3;
      int[] pairs = host(join);
      assert pairs.length == 12;
      for (int i = 0; i < 6; ++i) {
        assert pairs[i] == pairs[i + 6] || (pairs[i] < 2 && pairs[i + 6] < 2);
      }
      int[] record = host(stats);
      assert record.length == 8260 && record[0] == 1 && record[1] == 2 && record[2] == 4;
      assert record[3] == 0;
      int[] partials = host(sums);
      assert partials.length == 24 && partials[4] + partials[12] + partials[20] == 7;
      assert roll.getRowCount() == 72;
      int[] winners = host(top);
      Arrays.sort(winners);
      assert Arrays.equals(winners, new int[]{1, 2, 3});
      for (boolean zstd : new boolean[]{false, true}) {
        try (NativePipelineOps.ParquetBuffer bytes = NativePipelineOps.writeParquet(zstd, input);
             CompiledExpression yes = equalTo(2);
             CompiledExpression no = equalTo(99);
             NativePipelineOps.Scan hit = NativePipelineOps.scanParquet(bytes.bytes(), yes);
             NativePipelineOps.Scan miss = NativePipelineOps.scanParquet(bytes.bytes(), no)) {
          assert hit.filters != null && hit.payload.getRowCount() == 1;
          assert host(hit.rows)[0] == 3;
          assert host(hit.payload.getColumn(1))[0] == -5;
          assert miss.rows.getRowCount() == 0 && miss.payload == null;
        }
      }
      try (NativePipelineOps.ParquetBuffer bytes =
               NativePipelineOps.writeParquet(false, limits, limits);
           CompiledExpression yes = equalTo(1);
           NativePipelineOps.Scan result = NativePipelineOps.scanParquet(bytes.bytes(), yes)) {
        assert result.payload == null && result.filters.getRowCount() == 2;
        assert Arrays.equals(host(result.rows), new int[]{0, 1});
      }
      try {
        NativePipelineOps.topK(input, keys, 2, 0).close();
        throw new AssertionError("Accepted invalid K");
      } catch (RuntimeException expected) {
        assert expected.getMessage().contains("positive K");
      }
      retained = NativePipelineOps.hashPartition(input, keys, offsets);
    }
    try (ColumnVector ids = retained) {
      int[] map = host(ids);
      Arrays.sort(map);
      assert Arrays.equals(map, new int[]{0, 1, 2, 3});
      assert offsets[0] == 0 && offsets[4096] == 4;
    }
    try (ColumnVector empty = ColumnVector.fromInts();
         Table table = new Table(empty);
         ColumnVector result = NativePipelineOps.hashPartition(table, new int[]{0}, offsets)) {
      assert result.getRowCount() == 0 && offsets[4096] == 0;
    }
    System.out.println("Pipeline JNI checks passed");
  }
}

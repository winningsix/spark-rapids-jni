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
import ai.rapids.cudf.HostColumnVector;
import ai.rapids.cudf.Table;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Comparator;

/** Standalone JVM integration test for {@link NativeStageExecutor}. Run with {@code -ea}. */
public final class NativeStageExecutorSmoke {
  private static void deleteRecursively(Path root) throws Exception {
    if (root == null || !Files.exists(root)) {
      return;
    }
    Files.walk(root)
        .sorted(Comparator.reverseOrder())
        .map(Path::toFile)
        .forEach(File::delete);
  }

  public static void main(String[] args) throws Exception {
    assert NativeStageExecutor.isCuCascadeEnabled();

    Path tempDir = Files.createTempDirectory("cudf_spark_stage_jni_");
    Path spillDir = tempDir.resolve("spill");
    Path outParquet = tempDir.resolve("nested_out.parquet");

    try (NativeStageExecutor.SpillPool pool =
        new NativeStageExecutor.SpillPool(
            0,
            256L * 1_048_576L,
            128L * 1_048_576L,
            2L * 1_073_741_824L,
            1,
            spillDir.toString(),
            96L * 1_048_576L,
            80L * 1_048_576L,
            true)) {

      NativeStageExecutor.SpillPoolStats initial = pool.snapshot();
      assert initial.realCuCascadeLinked;
      assert initial.isZeroLeak();

      // 1. Bounded INT32 dimension join -> auto-selects DENSE_KEY_LUT (1) -> Aggregate -> Sort
      int probeRows = 4_096;
      int[] probeKeys = new int[probeRows];
      long[] probeMeasure = new long[probeRows];
      for (int i = 0; i < probeRows; ++i) {
        probeKeys[i] = 100 + (i % 16);
        probeMeasure[i] = (i % 16) + 1L;
      }
      int[] dimKeys = new int[16];
      int[] dimGroup = new int[16];
      for (int i = 0; i < 16; ++i) {
        dimKeys[i] = 100 + i;
        dimGroup[i] = i % 4;
      }

      try (ColumnVector fkVec = ColumnVector.fromInts(probeKeys);
           ColumnVector mVec = ColumnVector.fromLongs(probeMeasure);
           Table fact = new Table(fkVec, mVec);
           ColumnVector dkVec = ColumnVector.fromInts(dimKeys);
           ColumnVector dgVec = ColumnVector.fromInts(dimGroup);
           Table dim = new Table(dkVec, dgVec)) {

        String joinAggSortJson =
            "{"
                + "\"kind\":\"EXTERNAL_SORT\","
                + "\"order_keys\":[0],"
                + "\"column_orders\":[0],"
                + "\"null_precedence\":[0],"
                + "\"top_k_limit\":-1,"
                + "\"inputs\":[{"
                + "  \"kind\":\"AGGREGATE\","
                + "  \"group_keys\":[3],"
                + "  \"aggregates\":[{\"kind\":0,\"col\":1}],"
                + "  \"enable_streaming_pre_agg\":true,"
                + "  \"inputs\":[{"
                + "    \"kind\":\"HASH_JOIN\","
                + "    \"join_kind\":0,"
                + "    \"left_keys\":[0],"
                + "    \"right_keys\":[0],"
                + "    \"allow_dense_lut\":true,"
                + "    \"inputs\":["
                + "      {\"kind\":\"TABLE_INPUT\",\"input_slot\":0},"
                + "      {\"kind\":\"TABLE_INPUT\",\"input_slot\":1}"
                + "    ]"
                + "  }]"
                + "}]"
                + "}";

        try (NativeStageExecutor.StageResult res =
            NativeStageExecutor.executeStagePlan(
                joinAggSortJson, new Table[] {fact, dim}, pool, 0L)) {
          assert res.table != null;
          assert res.table.getRowCount() == 4L;
          assert res.lastJoinEngine == NativeStageExecutor.JOIN_ENGINE_DENSE_KEY_LUT;
          assert res.lastAggEngine == NativeStageExecutor.AGG_ENGINE_STREAMING_PRE_AGG;

          try (HostColumnVector gCol = res.table.getColumn(0).copyToHost();
               HostColumnVector sCol = res.table.getColumn(1).copyToHost()) {
            // Each of the 16 keys appears 256 times; group g in {0,1,2,3} has keys g, g+4, g+8, g+12
            // with measures (g+1)+(g+5)+(g+9)+(g+13) = 4*g + 28, multiplied by 256!
            for (int g = 0; g < 4; ++g) {
              assert gCol.getInt(g) == g;
              assert sCol.getLong(g) == 256L * (4L * g + 28L);
            }
          }
        }

        // 2. Forced out-of-core join + NestedParquetSink + ParquetScan round-trip
        String sinkJson =
            "{"
                + "\"kind\":\"NESTED_PARQUET_SINK\","
                + "\"sink_path\":\"" + outParquet.toString().replace("\\", "\\\\") + "\","
                + "\"sink_format\":0,"
                + "\"sink_max_chunk_rows\":1024,"
                + "\"sink_columns\":[\"fk\",\"measure\",\"dk\",\"grp\"],"
                + "\"inputs\":[{"
                + "  \"kind\":\"HASH_JOIN\","
                + "  \"join_kind\":0,"
                + "  \"left_keys\":[0],"
                + "  \"right_keys\":[0],"
                + "  \"force_out_of_core\":true,"
                + "  \"inputs\":["
                + "    {\"kind\":\"TABLE_INPUT\",\"input_slot\":0},"
                + "    {\"kind\":\"TABLE_INPUT\",\"input_slot\":1}"
                + "  ]"
                + "}]"
                + "}";

        try (NativeStageExecutor.StageResult sinkRes =
            NativeStageExecutor.executeStagePlan(
                sinkJson, new Table[] {fact, dim}, pool, 0L)) {
          assert sinkRes.lastJoinEngine == NativeStageExecutor.JOIN_ENGINE_OUT_OF_CORE_CUCASCADE;
          assert sinkRes.sinkBytesWritten > 0L;
          assert sinkRes.sinkChunksFlushed == 4L;
        }

        String scanJson =
            "{"
                + "\"kind\":\"PARQUET_SCAN\","
                + "\"parquet_paths\":[\"" + outParquet.toString().replace("\\", "\\\\") + "\"],"
                + "\"scan_columns\":[\"fk\",\"measure\"]"
                + "}";
        try (NativeStageExecutor.StageResult scanRes =
            NativeStageExecutor.executeStagePlan(scanJson, new Table[0], pool, 0L)) {
          assert scanRes.table != null;
          assert scanRes.table.getRowCount() == probeRows;
          assert scanRes.table.getNumberOfColumns() == 2;
        }
      }

      NativeStageExecutor.SpillPoolStats after = pool.snapshot();
      assert after.tasksExecuted >= 3L;
      assert after.isZeroLeak() : "Expected zero leak, got: " + pool.statsJson();
    } finally {
      deleteRecursively(tempDir);
    }

    System.out.println("NativeStageExecutor JNI checks passed");
  }
}

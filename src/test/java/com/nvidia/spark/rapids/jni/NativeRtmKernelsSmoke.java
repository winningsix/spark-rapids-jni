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
import ai.rapids.cudf.Cuda;
import ai.rapids.cudf.DType;
import ai.rapids.cudf.DeviceMemoryBuffer;
import ai.rapids.cudf.HostColumnVector;
import ai.rapids.cudf.HostMemoryBuffer;
import ai.rapids.cudf.Schema;
import ai.rapids.cudf.Table;
import com.nvidia.spark.rapids.jni.kudo.KudoGpuSerializer;

/**
 * Standalone JVM JNI integration test for {@link ExactReduction}, {@link PackedPages} +
 * {@code HybridBloom}, and {@link KudoGpuSerializer#assembleFromDeviceFrames}. Run with {@code -ea}.
 */
public final class NativeRtmKernelsSmoke {
  private NativeRtmKernelsSmoke() {}

  public static void main(String[] args) {
    assert PackedPages.initNvcomp(null);

    // 1. ExactReduction sorted runs + range predicate filter via JNI
    try (ColumnVector keys = ColumnVector.fromLongs(10L, 10L, 20L, 30L, 30L, 30L);
        ColumnVector vals = ColumnVector.fromDoubles(1.25, 2.75, 5.5, 0.5, 1.5, 2.0);
        DeviceMemoryBuffer scratch = DeviceMemoryBuffer.allocate(16L);
        DeviceMemoryBuffer outBuf = DeviceMemoryBuffer.allocate(8L * 7L * 8L)) {
      long stream = Cuda.DEFAULT_STREAM.getStream();
      int runCount =
          ExactReduction.runs(
              stream,
              scratch.getAddress(),
              6,
              keys.getData().getAddress(),
              vals.getData().getAddress(),
              outBuf.getAddress(),
              8L);
      assert runCount == 3 : "Expected 3 sorted runs, got " + runCount;

      long[] rangeDesc =
          new long[] {
            keys.getData().getAddress(), 0L, 8L, 15L, 30L,
          };
      try (DeviceMemoryBuffer maskDev = DeviceMemoryBuffer.allocate(6L);
          HostMemoryBuffer maskHost = HostMemoryBuffer.allocate(6L, false)) {
        ExactReduction.filterRanges(stream, 6, rangeDesc, maskDev.getAddress());
        maskHost.copyFromDeviceBuffer(maskDev);
        assert maskHost.getByte(0) == 0;
        assert maskHost.getByte(1) == 0;
        assert maskHost.getByte(2) == 1;
        assert maskHost.getByte(3) == 1;
        assert maskHost.getByte(4) == 1;
        assert maskHost.getByte(5) == 1;
      }
    }

    // 2. PackedPages unit offsets + HybridBloom fused GPU build, probe & two-stage mask expand
    try (DeviceMemoryBuffer offDev = DeviceMemoryBuffer.allocate(5L * 4L);
        HostMemoryBuffer offHost = HostMemoryBuffer.allocate(5L * 4L, false)) {
      PackedPages.initOffsets(Cuda.DEFAULT_STREAM.getStream(), offDev.getAddress(), 4);
      offHost.copyFromDeviceBuffer(offDev);
      for (int i = 0; i <= 4; ++i) {
        assert offHost.getInt(i * 4L) == i;
      }
    }

    try (ColumnVector buildCol = ColumnVector.fromBoxedLongs(100L, 200L, null, 300L);
        ColumnVector probeCol = ColumnVector.fromBoxedLongs(200L, 999L, null, 100L);
        DeviceMemoryBuffer bloom =
            PackedPages.buildHybridBloom(buildCol, 2, 7, 65_536L, 0, 42L, false);
        ColumnVector hits = PackedPages.probeHybridBloom(bloom, probeCol, 42L, false);
        HostColumnVector hostHits = hits.copyToHost()) {
      assert hostHits.getRowCount() == 4;
      assert hostHits.getBoolean(0);
      assert !hostHits.getBoolean(1);
      assert !hostHits.getBoolean(2);
      assert hostHits.getBoolean(3);
    }

    try (ColumnVector parentMask = ColumnVector.fromBooleans(true, false, true, false, true);
        ColumnVector compactHits = ColumnVector.fromBooleans(true, false, true);
        ColumnVector expanded = PackedPages.expandHybridBloomMask(parentMask, compactHits);
        HostColumnVector hostExp = expanded.copyToHost()) {
      assert hostExp.getBoolean(0);
      assert !hostExp.getBoolean(1);
      assert !hostExp.getBoolean(2);
      assert !hostExp.getBoolean(3);
      assert hostExp.getBoolean(4);
    }

    // 3. KudoGpuSerializer multi-frame zero-extra-concat assemble from disjoint device slices
    Schema schema =
        Schema.builder()
            .column(DType.INT32, "k")
            .column(DType.STRING, "s")
            .build();
    try (ColumnVector c0 = ColumnVector.fromBoxedInts(1, null, 3, 4, 5);
        ColumnVector c1 = ColumnVector.fromStrings("alpha", "beta", null, "delta", "epsilon");
        Table src = new Table(c0, c1)) {
      DeviceMemoryBuffer[] splitRes = KudoGpuSerializer.splitAndSerializeToDevice(src, 2, 4);
      try (DeviceMemoryBuffer allParts = splitRes[0];
          DeviceMemoryBuffer devOffs = splitRes[1];
          HostMemoryBuffer hostOffs = HostMemoryBuffer.allocate(devOffs.getLength(), false)) {
        hostOffs.copyFromDeviceBuffer(devOffs);
        long o0 = hostOffs.getLong(0L);
        long o1 = hostOffs.getLong(8L);
        long o2 = hostOffs.getLong(16L);
        long o3 = hostOffs.getLong(24L);
        try (DeviceMemoryBuffer f2 = allParts.slice(o2, o3 - o2);
            DeviceMemoryBuffer f0 = allParts.slice(o0, o1 - o0);
            Table assembled = KudoGpuSerializer.assembleFromDeviceFrames(schema, f2, f0);
            HostColumnVector outInt = assembled.getColumn(0).copyToHost();
            HostColumnVector outStr = assembled.getColumn(1).copyToHost()) {
          assert assembled.getRowCount() == 3;
          assert outInt.getInt(0) == 5;
          assert outInt.getInt(1) == 1;
          assert outInt.isNull(2);
          assert "epsilon".equals(outStr.getJavaString(0));
          assert "alpha".equals(outStr.getJavaString(1));
          assert "beta".equals(outStr.getJavaString(2));
        }
      }
    }
  }
}

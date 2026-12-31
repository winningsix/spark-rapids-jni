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

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

/** Standalone JVM integration test for {@link NativeElasticRuntime}. Run with {@code -ea}. */
public final class NativeElasticRuntimeSmoke {
  private static final class HttpResult {
    final int status;
    final String body;

    HttpResult(int status, String body) {
      this.status = status;
      this.body = body;
    }
  }

  private static HttpResult request(String method, int port, String path) throws Exception {
    URL url = new URL("http://127.0.0.1:" + port + path);
    HttpURLConnection conn = (HttpURLConnection) url.openConnection();
    conn.setRequestMethod(method);
    conn.setConnectTimeout(2_000);
    conn.setReadTimeout(5_000);
    int code = conn.getResponseCode();
    InputStream stream = code >= 400 ? conn.getErrorStream() : conn.getInputStream();
    StringBuilder sb = new StringBuilder();
    if (stream != null) {
      try (BufferedReader reader =
          new BufferedReader(new InputStreamReader(stream, StandardCharsets.UTF_8))) {
        String line;
        while ((line = reader.readLine()) != null) {
          sb.append(line).append('\n');
        }
      }
    }
    conn.disconnect();
    return new HttpResult(code, sb.toString());
  }

  public static void main(String[] args) throws Exception {
    NativeElasticRuntime.DeviceCalibration cal =
        NativeElasticRuntime.calibrateDevice(0, 8L * 1_048_576L);
    assert cal.totalVramBytes > 0L;
    assert cal.freeVramBytes > 0L && cal.freeVramBytes <= cal.totalVramBytes;
    assert cal.smCount > 0 && cal.asyncEngineCount >= 1;
    assert cal.hbmBandwidthGbps > 1.0;
    assert cal.pcieH2dGbps > 0.5 && cal.pcieD2hGbps > 0.5;
    assert cal.recommendedPoolBytes > 0L;
    assert cal.deviceSpillLowWatermarkBytes == cal.deviceSpillHighWatermarkBytes / 2L;
    assert cal.maxConcurrentPermits >= 2 && cal.maxConcurrentPermits <= 8;

    long b1 = cal.recommendedBatchBytes(1);
    long b4 = cal.recommendedBatchBytes(4);
    long b8 = cal.recommendedBatchBytes(8);
    assert b1 >= b4 && b4 >= b8 && b8 >= 64L * 1_048_576L && b1 <= 549L * 1_048_576L;

    long c12 = cal.recommendedCoalesceBytes(12);
    long c4 = cal.recommendedCoalesceBytes(4);
    long c1 = cal.recommendedCoalesceBytes(1);
    assert c12 == 128L * 1_048_576L && c4 > c12 && c1 == 256L * 1_048_576L;

    NativeElasticRuntime.ScratchEstimate joinEst =
        NativeElasticRuntime.estimateOperatorScratch(
            NativeElasticRuntime.OP_HASH_JOIN, 256L * 1_048_576L, 64L * 1_048_576L, 2);
    assert joinEst.minScratchBytes > 0L
        && joinEst.optimalScratchBytes >= joinEst.minScratchBytes
        && joinEst.supportsChunking;

    try (NativeElasticRuntime.CostModel model = new NativeElasticRuntime.CostModel(cal);
         NativeElasticRuntime.WorkerLifecycle lifecycle =
             new NativeElasticRuntime.WorkerLifecycle()) {
      int heavyOps =
          NativeElasticRuntime.OP_MASK_HASH_JOIN | NativeElasticRuntime.OP_MASK_HASH_AGGREGATE;

      // 1. Tiny stage (< 16 MiB) -> CPU_SHORT_CIRCUIT
      NativeElasticRuntime.StageDecision tiny =
          model.evaluate(
              4L * 1_048_576L, 0L, 2L * 1_048_576L, 50_000L, heavyOps, 8, 0,
              0.0, 0.0, 8, 0.00012, 0.00085, 0.5, 1, 0, 0L, 0.35, 10.0);
      assert tiny.route == NativeElasticRuntime.ROUTE_CPU_SHORT_CIRCUIT;

      // 2. Compute-heavy stage -> GPU_OFFLOAD
      NativeElasticRuntime.StageDecision gpu =
          model.evaluate(
              512L * 1_048_576L, 128L * 1_048_576L, 128L * 1_048_576L, 8_000_000L, heavyOps, 12, 0,
              0.0, 0.0, 8, 0.00012, 0.00085, 0.5, 1, 0, 0L, 0.35, 10.0);
      assert gpu.route == NativeElasticRuntime.ROUTE_GPU_OFFLOAD;

      // 3. Narrow 1..2 unsupported columns -> HOST_PINNED_SIDECAR
      NativeElasticRuntime.StageDecision sidecar =
          model.evaluate(
              512L * 1_048_576L, 128L * 1_048_576L, 128L * 1_048_576L, 8_000_000L, heavyOps, 12, 2,
              0.0, 0.0, 8, 0.00012, 0.00085, 0.5, 1, 0, 0L, 0.35, 10.0);
      assert sidecar.route == NativeElasticRuntime.ROUTE_HOST_PINNED_SIDECAR;

      // 4. 0-GPU cold wakeup break-even -> WAKE_AND_OFFLOAD_GPU
      NativeElasticRuntime.StageDecision wake =
          model.evaluate(
              16L * 1_073_741_824L, 2L * 1_073_741_824L, 1_073_741_824L, 200_000_000L, heavyOps, 12,
              0, 0.0, 0.0, 8, 0.00012, 0.00085, 0.5, 0, 0, 0L, 0.35, 8.0);
      assert wake.route == NativeElasticRuntime.ROUTE_WAKE_AND_OFFLOAD_GPU;

      // FPM cold-spike step-down check
      model.recordSample(NativeElasticRuntime.OP_MASK_HASH_JOIN, 256L * 1_048_576L, 1_000L, 40_000L, 1_000L);
      double coldMult = model.operatorMultiplier(NativeElasticRuntime.OP_HASH_JOIN);
      model.recordSample(NativeElasticRuntime.OP_MASK_HASH_JOIN, 256L * 1_048_576L, 500L, 2_000L, 500L);
      double warmMult = model.operatorMultiplier(NativeElasticRuntime.OP_HASH_JOIN);
      assert warmMult > coldMult * 2.0;

      // Lifecycle + CloudNativeHttpEndpoint live verification
      assert lifecycle.deletionCost() == 0;
      int port = lifecycle.startHttp(model, 0);
      assert port > 0;

      HttpResult health = request("GET", port, "/healthz");
      assert health.status == 200 && health.body.contains("\"ok\"");

      HttpResult ready = request("GET", port, "/readyz");
      assert ready.status == 200 && ready.body.contains("\"ready\":true");

      HttpResult metrics = request("GET", port, "/metrics");
      assert metrics.status == 200 && metrics.body.contains("cudf_spark_fpm_samples_total 2");

      lifecycle.addEphemeralBytes(10L * 1_048_576L);
      assert lifecycle.deletionCost() == 10;
      HttpResult costResp = request("GET", port, "/deletion-cost");
      assert costResp.status == 200 && costResp.body.contains("\"pod_deletion_cost\":10");

      // Concurrent POST /preStop?mode=drain blocks until ephemeral bytes drop to 0
      CompletableFuture<HttpResult> preStopFuture =
          CompletableFuture.supplyAsync(
              () -> {
                try {
                  return request("POST", port, "/preStop?mode=drain&timeout_ms=3000");
                } catch (Exception ex) {
                  throw new RuntimeException(ex);
                }
              });

      // Wait until /readyz flips to 503 while /preStop is still blocked on ephemeral bytes
      long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
      boolean sawNotReady = false;
      while (System.nanoTime() < deadline) {
        if (request("GET", port, "/readyz").status == 503) {
          sawNotReady = true;
          break;
        }
        Thread.sleep(10L);
      }
      assert sawNotReady && !preStopFuture.isDone();

      lifecycle.releaseEphemeralBytes(10L * 1_048_576L);
      HttpResult drained = preStopFuture.get(3, TimeUnit.SECONDS);
      assert drained.status == 200 && drained.body.contains("\"drained\":true");

      // Instant drain cancellation -> /readyz returns to 200
      assert lifecycle.setDrain(false);
      assert request("GET", port, "/readyz").status == 200;

      lifecycle.stopHttp();
    }

    System.out.println("Elastic Runtime JNI checks passed");
  }
}

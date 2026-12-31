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

import org.junit.jupiter.api.Test;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

public class NativeElasticRuntimeTest {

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
    conn.setConnectTimeout(2000);
    conn.setReadTimeout(5000);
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

  @Test
  void testCalibratorCostModelAndLifecycleHttp() throws Exception {
    NativeElasticRuntime.DeviceCalibration cal =
        NativeElasticRuntime.calibrateDevice(0, 8L * 1048576L);
    assertTrue(cal.totalVramBytes > 0L);
    assertTrue(cal.freeVramBytes > 0L && cal.freeVramBytes <= cal.totalVramBytes);
    assertTrue(cal.smCount > 0 && cal.asyncEngineCount >= 1);
    assertTrue(cal.hbmBandwidthGbps > 1.0);
    assertTrue(cal.pcieH2dGbps > 0.5 && cal.pcieD2hGbps > 0.5);
    assertTrue(cal.recommendedPoolBytes > 0L);

    NativeElasticRuntime.ScratchEstimate joinEst =
        NativeElasticRuntime.estimateOperatorScratch(
            NativeElasticRuntime.OP_HASH_JOIN, 256L * 1048576L, 64L * 1048576L, 2);
    assertTrue(joinEst.minScratchBytes > 0L);
    assertTrue(joinEst.optimalScratchBytes >= joinEst.minScratchBytes);
    assertTrue(joinEst.supportsChunking);

    try (NativeElasticRuntime.CostModel model = new NativeElasticRuntime.CostModel(cal);
         NativeElasticRuntime.WorkerLifecycle lifecycle =
             new NativeElasticRuntime.WorkerLifecycle()) {
      int heavyOps =
          NativeElasticRuntime.OP_MASK_HASH_JOIN | NativeElasticRuntime.OP_MASK_HASH_AGGREGATE;

      NativeElasticRuntime.StageDecision tiny =
          model.evaluate(
              4L * 1048576L, 0L, 2L * 1048576L, 50000L, heavyOps, 8, 0,
              0.0, 0.0, 8, 0.00012, 0.00085, 0.5, 1, 0, 0L, 0.35, 10.0);
      assertEquals(NativeElasticRuntime.ROUTE_CPU_SHORT_CIRCUIT, tiny.route);

      NativeElasticRuntime.StageDecision gpu =
          model.evaluate(
              512L * 1048576L, 128L * 1048576L, 128L * 1048576L, 8000000L, heavyOps, 12, 0,
              0.0, 0.0, 8, 0.00012, 0.00085, 0.5, 1, 0, 0L, 0.35, 10.0);
      assertEquals(NativeElasticRuntime.ROUTE_GPU_OFFLOAD, gpu.route);

      model.recordSample(
          NativeElasticRuntime.OP_MASK_HASH_JOIN, 256L * 1048576L, 1000L, 40000L, 1000L);
      double coldMult = model.operatorMultiplier(NativeElasticRuntime.OP_HASH_JOIN);
      model.recordSample(
          NativeElasticRuntime.OP_MASK_HASH_JOIN, 256L * 1048576L, 500L, 2000L, 500L);
      double warmMult = model.operatorMultiplier(NativeElasticRuntime.OP_HASH_JOIN);
      assertTrue(warmMult > coldMult * 2.0);

      int port = lifecycle.startHttp(model, 0);
      assertTrue(port > 0);
      assertEquals(200, request("GET", port, "/healthz").status);
      assertEquals(200, request("GET", port, "/readyz").status);

      lifecycle.addEphemeralBytes(10L * 1048576L);
      assertEquals(10, lifecycle.deletionCost());

      CompletableFuture<HttpResult> preStopFuture =
          CompletableFuture.supplyAsync(
              () -> {
                try {
                  return request("POST", port, "/preStop?mode=drain&timeout_ms=3000");
                } catch (Exception ex) {
                  throw new RuntimeException(ex);
                }
              });

      long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
      boolean sawNotReady = false;
      while (System.nanoTime() < deadline) {
        if (request("GET", port, "/readyz").status == 503) {
          sawNotReady = true;
          break;
        }
        Thread.sleep(10L);
      }
      assertTrue(sawNotReady);
      assertFalse(preStopFuture.isDone());

      lifecycle.releaseEphemeralBytes(10L * 1048576L);
      HttpResult drained = preStopFuture.get(3, TimeUnit.SECONDS);
      assertEquals(200, drained.status);
      assertTrue(lifecycle.setDrain(false));
      assertEquals(200, request("GET", port, "/readyz").status);
      lifecycle.stopHttp();
    }
  }
}

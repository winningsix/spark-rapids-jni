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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;

import static com.nvidia.spark.rapids.jni.TaskPriority.*;
import static org.junit.jupiter.api.Assertions.*;

class TaskPriorityTest {
  @AfterEach
  void cleanup() {
    taskDone(1);
    taskDone(2);
    taskDone(3);
  }

  @Test
  void downstreamFirst() {
    long producer = registerTaskTopologyDepth(3, 2);
    long intermediate = registerTaskTopologyDepth(2, 1);
    long consumer = getTaskPriority(1);
    assertTrue(consumer > intermediate);
    assertTrue(intermediate > producer);
    assertEquals(producer, getTaskPriority(3));
  }

  @Test
  void updatesPreserveFifoUntilDone() {
    long first = getTaskPriority(2);
    assertEquals(first, registerTaskTopologyDepth(2, 0));
    assertEquals(first - 1, registerTaskTopologyDepth(1, 0));
    long second = registerTaskTopologyDepth(1, 1);
    assertEquals(second + 1, registerTaskTopologyDepth(2, 1));
    assertEquals(second, registerTaskTopologyDepth(1, 1));
    assertEquals(first, registerTaskTopologyDepth(2, 0));
    taskDone(1);
    assertEquals(first - 2, getTaskPriority(1));
  }

  @Test
  void depthBoundsAndNonTaskThreads() {
    long base = getTaskPriority(1);
    assertEquals(base - (4095L << 40), registerTaskTopologyDepth(1, Integer.MAX_VALUE));
    assertEquals(base, registerTaskTopologyDepth(1, Integer.MIN_VALUE));
    assertEquals(Long.MAX_VALUE, registerTaskTopologyDepth(-1, 2));
    assertEquals(Long.MAX_VALUE, getTaskPriority(-1));
    assertEquals(base - 1, getTaskPriority(2));
  }
}

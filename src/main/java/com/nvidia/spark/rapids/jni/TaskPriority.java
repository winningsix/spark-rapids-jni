/*
 *
 *  Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 *  Licensed under the Apache License, Version 2.0 (the "License");
 *  you may not use this file except in compliance with the License.
 *  You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *  Unless required by applicable law or agreed to in writing, software
 *  distributed under the License is distributed on an "AS IS" BASIS,
 *  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *  See the License for the specific language governing permissions and
 *  limitations under the License.
 *
 */

package com.nvidia.spark.rapids.jni;

import ai.rapids.cudf.NativeDepsLoader;

/**
 * Thread-safe task priorities shared with SparkResourceAdaptor. Larger values get resources
 * first. The first lookup or registration assigns the FIFO position. Task ID -1 always gets
 * {@link Long#MAX_VALUE}.
 */
public class TaskPriority {
  static {
    NativeDepsLoader.loadNativeDeps();
  }

  /** Get the current priority, using depth zero if no depth has been registered. */
  public static native long getTaskPriority(long taskAttemptId);

  /**
   * Set the number of stages upstream of the terminal consumer and return the new priority.
   * Use zero for the consumer and for blocking stages. Depth is clamped to [0, 4095].
   * Shallower tasks outrank deeper tasks; updates preserve FIFO order within a depth.
   * Register before scheduling, since previously returned values do not change.
   */
  public static native long registerTaskTopologyDepth(long taskAttemptId, int upstreamDepth);

  /** Forget both the FIFO position and depth when the task finishes. */
  public static native void taskDone(long taskAttemptId);
}

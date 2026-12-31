/*
 * Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#pragma once

#include <optional>

namespace cudf_spark_jni {

/**
 * Get the priority for a task. Larger priorities mean the task
 * should get priority access to resources compared to smaller
 * priority numbers.
 * Supplying a depth registers or updates it (clamped to [0, 4095]) without
 * changing FIFO order. Otherwise use the registered depth, initially zero.
 */
long get_task_priority(long attempt_id, std::optional<int> upstream_depth = std::nullopt);

/**
 * Inform the system that a particular task is finished.
 */
void task_done(long attempt_id);

}  // namespace cudf_spark_jni

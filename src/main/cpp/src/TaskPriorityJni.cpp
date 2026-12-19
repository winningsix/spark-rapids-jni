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

#include "cudf_jni_apis.hpp"
#include "jni_utils.hpp"
#include "task_priority.hpp"

#include <algorithm>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace {

constexpr long depth_stride = 1L << 40;
constexpr int max_depth     = 4095;
constexpr long min_fifo     = std::numeric_limits<long>::min() + max_depth * depth_stride;

constexpr bool fits(long fifo, long oldest)
{
  return fifo >= min_fifo && fifo > oldest - depth_stride;
}
static_assert(fits(min_fifo, min_fifo + depth_stride - 1));
static_assert(!fits(min_fifo - 1, min_fifo));
static_assert(!fits(min_fifo, min_fifo + depth_stride));

class task_priority_tracker {
 public:
  long get(long attempt_id, std::optional<int> upstream_depth)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = attempt_priorities_.find(attempt_id);
    if (it == attempt_priorities_.end()) {
      check_fifo_range();
      it = attempt_priorities_.emplace(attempt_id, priority{next_task_priority_}).first;
      --next_task_priority_;
    }
    auto& task = it->second;
    if (upstream_depth) { task.depth = std::clamp(*upstream_depth, 0, max_depth); }
    return task.fifo - task.depth * depth_stride;
  }

  void done(long attempt_id)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    attempt_priorities_.erase(attempt_id);
  }

 private:
  struct priority {
    long fifo;
    int depth = 0;
  };

  // Refresh the oldest live FIFO only when two depth bands could overlap.
  void check_fifo_range()
  {
    if (fits(next_task_priority_, oldest_fifo_)) { return; }
    oldest_fifo_ = next_task_priority_;
    for (auto const& [id, task] : attempt_priorities_) {
      oldest_fifo_ = std::max(oldest_fifo_, task.fifo);
    }
    if (!fits(next_task_priority_, oldest_fifo_)) {
      throw std::runtime_error("Task priority range exhausted");
    }
  }

  long next_task_priority_ = std::numeric_limits<long>::max() - 1;
  long oldest_fifo_        = next_task_priority_;
  std::mutex mutex_;
  std::unordered_map<long, priority> attempt_priorities_;
};

task_priority_tracker& get_task_priority_tracker()
{
  static task_priority_tracker tracker;
  return tracker;
}

}  // namespace

namespace cudf_spark_jni {

long get_task_priority(long attempt_id, std::optional<int> upstream_depth)
{
  if (attempt_id == -1) {
    // Special case: -1 always gets highest priority
    return std::numeric_limits<long>::max();
  }

  return get_task_priority_tracker().get(attempt_id, upstream_depth);
}

void task_done(long attempt_id)
{
  if (attempt_id == -1) {
    return;  // Nothing to do for special case
  }

  get_task_priority_tracker().done(attempt_id);
}

}  // namespace cudf_spark_jni

extern "C" {

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_TaskPriority_getTaskPriority(
  JNIEnv* env, jclass, jlong task_attempt_id)
{
  JNI_TRY { return cudf_spark_jni::get_task_priority(task_attempt_id); }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_TaskPriority_registerTaskTopologyDepth(
  JNIEnv* env, jclass, jlong task_attempt_id, jint upstream_depth)
{
  JNI_TRY { return cudf_spark_jni::get_task_priority(task_attempt_id, upstream_depth); }
  JNI_CATCH(env, 0);
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_TaskPriority_taskDone(JNIEnv* env,
                                                                              jclass,
                                                                              jlong task_attempt_id)
{
  JNI_TRY { cudf_spark_jni::task_done(task_attempt_id); }
  JNI_CATCH(env, );
}
}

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

#include "task_priority.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>

TEST(TaskPriority, AllArrivalOrders)
{
  using namespace cudf_spark_jni;
  std::array depths{0, 1, 2};
  do {
    for (auto depth : depths) {
      get_task_priority(depth, depth);
    }
    EXPECT_GT(get_task_priority(0), get_task_priority(1));
    EXPECT_GT(get_task_priority(1), get_task_priority(2));
    for (auto depth : depths) {
      task_done(depth);
    }
  } while (std::next_permutation(depths.begin(), depths.end()));
}

/*
 * Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include "json_parser.cuh"
#include <cudf_spark/json_path.hpp>
#include <cudf/strings/string_view.cuh>
#include <cudf/utilities/span.hpp>
#include <cuda/atomic>
namespace cudf_spark_jni::json_rows {
__device__ inline void set_device_flag(int8_t* flag)
{
  cuda::atomic_ref<int8_t, cuda::thread_scope_device> ref(*flag);
  ref.store(1, cuda::memory_order_relaxed);
}

enum class write_style : int8_t { RAW, QUOTED, FLATTEN };

struct path_instruction {
  __host__ __device__ inline path_instruction(path_instruction_type _type) : type(_type) {}

  cudf::string_view name;  // used when type is named type
  int index{-1};           // used when type is index
  path_instruction_type type;
};

// Objects are copied whole; arrays and root-level values need separators.
class json_generator {
 public:
  // Trivial default constructor keeps context stack frames uninitialized until pushed, avoiding
  // per-row local-memory stores across unused slots.
  __device__ json_generator() = default;
  __device__ explicit json_generator(int _offset)
    : offset(_offset), output_len(0), array_depth(0), is_curr_array_empty(true)
  {
  }

  // The child writes after this generator in the shared output buffer.
  __device__ json_generator new_child_generator() const
  {
    return json_generator(offset + output_len);
  }

  __device__ void write_start_array(char* out_begin)
  {
    try_write_separator(out_begin);
    // Starting an array after `[[1,2,3]` yields `[[1,2,3],[`.

    if (out_begin) out_begin[offset + output_len] = '[';
    output_len++;
    array_depth++;
    is_curr_array_empty = true;
  }

  __device__ void write_end_array(char* out_begin)
  {
    if (out_begin) out_begin[offset + output_len] = ']';
    output_len++;
    array_depth--;
    is_curr_array_empty = false;
  }

  // Delay outer brackets until the wildcard match count is known.
  __device__ void write_first_start_array_without_output()
  {
    array_depth++;
    is_curr_array_empty = true;
  }

  // True when a value follows another at the same level: inside a non-empty array, or at the
  // root once a value has been written.
  __device__ inline bool need_separator() const
  {
    return array_depth > 0 ? !is_curr_array_empty : output_len > 0;
  }

  // Jackson separates array items with a comma and root-level values with a single space. Both
  // are one byte, so sizing is the same either way.
  __device__ inline char separator_char() const { return array_depth > 0 ? ',' : ' '; }

  __device__ void try_write_separator(char* out_begin)
  {
    if (need_separator()) {
      if (out_begin) out_begin[offset + output_len] = separator_char();
      output_len++;
    }
  }

  // Both parser variants validate children through the matching close.
  __device__ bool copy_current_structure(json_parser& parser, char* out_begin)
  {
    try_write_separator(out_begin);

    if (array_depth > 0) { is_curr_array_empty = false; }

    auto [b, copy_len] = parser.copy_current_structure(out_begin ? out_begin + offset + output_len : nullptr);
    output_len += copy_len;
    return b;
  }

  // String escapes must be decoded into output rather than exposed as a source span.
  __device__ void write_raw(json_parser& parser, char* out_begin)
  {
    if (array_depth > 0) { is_curr_array_empty = false; }

    auto copied = parser.write_token_text(out_begin ? out_begin + offset + output_len : nullptr, escape_style::UNESCAPED);
    output_len += copied;
  }

  /**
   * Make room before the in-place child for deferred punctuation: [1 + 2,3,4 becomes
   * [1,2,3,4 or [1,[2,3,4]. A single wildcard match stays unwrapped.
   */
  __device__ void write_child_raw_value(char* child_block_begin,
                                        int child_block_len,
                                        bool write_outer_array_tokens)
  {
    // Read before the state update below, which would make `need_separator()` report a preceding
    // item even for this array's first one.
    bool const insert_separator = need_separator();
    char const separator        = separator_char();

    if (array_depth > 0) { is_curr_array_empty = false; }

    if (child_block_begin && write_outer_array_tokens) {
      if (insert_separator) {
        *(child_block_begin + child_block_len + 2) = ']';
        move_forward(child_block_begin, child_block_len, 2);
        *(child_block_begin + 1) = '[';
        *(child_block_begin)     = separator;
      } else {
        *(child_block_begin + child_block_len + 1) = ']';
        move_forward(child_block_begin, child_block_len, 1);
        *(child_block_begin) = '[';
      }
    } else {
      if (child_block_begin && insert_separator) {
        move_forward(child_block_begin, child_block_len, 1);
        *(child_block_begin) = separator;
      } else {
        // do not need separator && do not need write outer array tokens
        // do nothing, because child generator buff is directly after the
        // parent generator
      }
    }

    if (insert_separator) { output_len++; }
    if (write_outer_array_tokens) { output_len += 2; }
    output_len += child_block_len;
  }

  // Copy overlapping bytes backward: shifting 1 2 0 0 by one yields 1 1 2 0.
  static __device__ void move_forward(char* begin, size_t len, int forward)
  {
    char* pos = begin + len + forward - 1;
    char* e   = begin + forward - 1;
    while (pos > e) {
      *pos = *(pos - forward);
      pos--;
    }
  }

  __device__ inline int get_offset() const { return offset; }
  __device__ inline int get_output_len() const { return output_len; }

  // Discard failed output logically; stale bytes in the shared buffer are not erased.
  __device__ inline void set_output_len_zero() { output_len = 0; }

  __device__ inline void set_output_len(size_t len) { output_len = len; }

 private:
  int offset;  // global buffer offset
  int output_len;
  int array_depth;
  // Closing an inner array makes its parent non-empty, so one emptiness flag suffices.
  bool is_curr_array_empty;
};

__device__ inline bool path_is_empty(size_t path_size) { return path_size == 0; }

__device__ inline bool path_match_element(cudf::device_span<path_instruction const> path,
                                          path_instruction_type path_type0)
{
  if (path.size() < 1) { return false; }
  return path.data()[0].type == path_type0;
}

__device__ inline bool path_match_elements(cudf::device_span<path_instruction const> path,
                                           path_instruction_type path_type0,
                                           path_instruction_type path_type1)
{
  if (path.size() < 2) { return false; }
  return path.data()[0].type == path_type0 && path.data()[1].type == path_type1;
}

__device__ inline cuda::std::tuple<bool, int> path_match_index(
  cudf::device_span<path_instruction const> path)
{
  auto match = path_match_element(path, path_instruction_type::INDEX);
  if (match) {
    return cuda::std::make_tuple(true, path.data()[0].index);
  } else {
    return cuda::std::make_tuple(false, 0);
  }
}

__device__ inline cuda::std::tuple<bool, int> path_match_index_wildcard(
  cudf::device_span<path_instruction const> path)
{
  auto match =
    path_match_elements(path, path_instruction_type::INDEX, path_instruction_type::WILDCARD);
  if (match) {
    return cuda::std::make_tuple(true, path.data()[0].index);
  } else {
    return cuda::std::make_tuple(false, 0);
  }
}

// Spark JSONPath cases determine how parents resume after a child returns.
enum class evaluation_case_path : int8_t {
  INVALID                                           = -1,
  START_ARRAY___EMPTY_PATH___FLATTEN_STYLE          = 2,
  START_OBJECT___MATCHED_NAME_PATH                  = 4,
  START_ARRAY___MATCHED_DOUBLE_WILDCARD             = 5,
  START_ARRAY___MATCHED_WILDCARD___STYLE_NOT_QUOTED = 6,
  START_ARRAY___MATCHED_WILDCARD                    = 7,
  START_ARRAY___MATCHED_INDEX_AND_WILDCARD          = 8,
  START_ARRAY___MATCHED_INDEX                       = 9
};

struct context {
  json_generator g;
  // Saved across returns from children in case 6.
  json_generator child_g;
  cudf::device_span<path_instruction const> path;
  // Match count for case 6's wrap decision; every child contribution is clamped to one match.
  int dirty;
  evaluation_case_path case_path;
  json_token token;
  write_style style;
  // One-time setup must not repeat when a child returns to this context.
  bool is_first_enter;
  bool task_is_done;
};

/**
 * @brief Evaluates the command buffer against one row.
 * @return {success, result bytes on success or write extent on failure, maximum write extent}
 *
 * The extent includes discarded child writes so retry slots cover every touched byte.
 */
__device__ cuda::std::tuple<bool, cudf::size_type, cudf::size_type> evaluate_path(
  json_parser& p,
  cudf::device_span<path_instruction const> path_commands,
  char* out_buf,
  int8_t* max_path_depth_exceeded)
{
  // The root needs a frame in addition to the path frames.
  context stack[MAX_JSON_PATH_DEPTH + 1];
  int stack_size = 0;

  // Include abandoned wildcard writes.
  int max_footprint = 0;

  auto const parse_failure = [&](json_generator const& g) {
    auto const extent = g.get_offset() + g.get_output_len();
    return cuda::std::tuple{false, extent, cuda::std::max(extent, max_footprint)};
  };
  // A failed wildcard may already have written beyond the parent.
  auto const parse_failure_with_child = [&](json_generator const& g,
                                            json_generator const& child_g) {
    auto const extent = cuda::std::max(g.get_offset() + g.get_output_len(),
                                       child_g.get_offset() + child_g.get_output_len());
    return cuda::std::tuple{false, extent, cuda::std::max(extent, max_footprint)};
  };

  p.next_token();
  if (json_token::ERROR == p.get_current_token()) { return parse_failure(json_generator{0}); }

  auto const push_context = [&](evaluation_case_path _case_path,
                                json_generator _g,
                                write_style _style,
                                cudf::device_span<path_instruction const> _path) {
    if (stack_size > MAX_JSON_PATH_DEPTH) {
      set_device_flag(max_path_depth_exceeded);
      // The host rejects this batch, so partial output need not be repaired.
      return;
    }
    auto& ctx          = stack[stack_size++];
    ctx.g              = cuda::std::move(_g);
    ctx.path           = cuda::std::move(_path);
    ctx.dirty          = 0;
    ctx.case_path      = _case_path;
    ctx.token          = p.get_current_token();
    ctx.style          = _style;
    ctx.is_first_enter = true;
    ctx.task_is_done   = false;
  };

  push_context(evaluation_case_path::INVALID, json_generator{0}, write_style::RAW, path_commands);

  while (stack_size > 0) {
    auto& ctx = stack[stack_size - 1];
    if (!ctx.task_is_done) {
      // Case 1: terminal string with raw output.
      if (json_token::VALUE_STRING == ctx.token && path_is_empty(ctx.path.size()) &&
          ctx.style == write_style::RAW) {
        ctx.g.write_raw(p, out_buf);
        ctx.dirty        = 1;
        ctx.task_is_done = true;
      }
      // Case 2: flatten a terminal array.
      else if (json_token::START_ARRAY == ctx.token && path_is_empty(ctx.path.size()) &&
               ctx.style == write_style::FLATTEN) {
        if (json_token::END_ARRAY != p.next_token()) {
          if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }
          push_context(evaluation_case_path::START_ARRAY___EMPTY_PATH___FLATTEN_STYLE,
                       ctx.g,
                       ctx.style,
                       cudf::device_span<path_instruction const>{});
        } else {
          ctx.task_is_done = true;
        }
      }
      // Case 3: terminal value.
      else if (path_is_empty(ctx.path.size())) {
        if (!(ctx.g.copy_current_structure(p, out_buf))) { return parse_failure(ctx.g); }
        ctx.dirty        = 1;
        ctx.task_is_done = true;
      }
      // Case 4: named object field.
      else if (json_token::START_OBJECT == ctx.token &&
               ctx.path.front().type == path_instruction_type::NAMED) {
        if (ctx.dirty > 0) {
          // A field already produced output, so skip every remaining field of this object.
          while (json_token::END_OBJECT != p.next_token()) {
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

            p.next_token();
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

            if (!p.try_skip_children()) { return parse_failure(ctx.g); }
          }
          ctx.task_is_done = true;
        } else {
          // Nothing matched yet: scan on entry, and again after a matched child produced no
          // output, so a later field with a duplicate name still gets its chance.
          bool found_expected_child = false;
          auto const to_match_name  = ctx.path.front().name;
          while (true) {
            auto const is_name_matched = p.parse_next_token_with_matching(to_match_name);
            if (json_token::END_OBJECT == p.get_current_token()) { break; }

            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

            // current token is FIELD_NAME; skip it so both arms start on the field's value
            p.next_token();
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

            if (is_name_matched) {
              // A null value fails only this field, so keep scanning the rest of the object.
              if (json_token::VALUE_NULL == p.get_current_token()) { continue; }

              // push sub task; sub task will update the result of path 4
              push_context(evaluation_case_path::START_OBJECT___MATCHED_NAME_PATH,
                           ctx.g,
                           ctx.style,
                           {ctx.path.data() + 1, ctx.path.size() - 1});
              found_expected_child = true;
              break;
            }

            // current child is not expected, skip current child
            if (!p.try_skip_children()) {
              // JSON validation check
              return parse_failure(ctx.g);
            }
          }
          if (!found_expected_child) {
            ctx.task_is_done = true;
            ctx.dirty        = 0;
          }
        }
      }
      // Case 5: consecutive array wildcards.
      else if (json_token::START_ARRAY == ctx.token &&
               path_match_elements(
                 ctx.path, path_instruction_type::WILDCARD, path_instruction_type::WILDCARD)) {
        // Consecutive wildcards flatten terminal arrays to match Hive rather than preserve nesting.
        if (ctx.is_first_enter) {
          ctx.is_first_enter = false;
          ctx.g.write_start_array(out_buf);
        }

        if (p.next_token() != json_token::END_ARRAY) {
          if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }
          push_context(evaluation_case_path::START_ARRAY___MATCHED_DOUBLE_WILDCARD,
                       ctx.g,
                       write_style::FLATTEN,
                       {ctx.path.data() + 2, ctx.path.size() - 2});
        } else {
          ctx.g.write_end_array(out_buf);
          ctx.task_is_done = true;
        }
      }
      // Case 6: array wildcard outside quoted output.
      else if (json_token::START_ARRAY == ctx.token &&
               path_match_element(ctx.path, path_instruction_type::WILDCARD) &&
               ctx.style != write_style::QUOTED) {
        // Raw strings would make multiple matches invalid JSON array items.
        write_style next_style = write_style::RAW;
        switch (ctx.style) {
          case write_style::RAW: next_style = write_style::QUOTED; break;
          case write_style::FLATTEN: next_style = write_style::FLATTEN; break;
          case write_style::QUOTED: next_style = write_style::QUOTED;  // unreachable
        }

        // Hive leaves one wildcard match unwrapped; multiple matches need outer brackets.
        json_generator child_g;
        if (ctx.is_first_enter) {
          ctx.is_first_enter = false;
          child_g            = ctx.g.new_child_generator();
          child_g.write_first_start_array_without_output();
        } else {
          child_g = ctx.child_g;
        }

        if (p.next_token() != json_token::END_ARRAY) {
          if (json_token::ERROR == p.get_current_token()) {
            // Include child writes or retry can miss the true overrun.
            return parse_failure_with_child(ctx.g, child_g);
          }
          push_context(evaluation_case_path::START_ARRAY___MATCHED_WILDCARD___STYLE_NOT_QUOTED,
                       child_g,
                       next_style,
                       {ctx.path.data() + 1, ctx.path.size() - 1});
        } else {
          char* child_g_start = out_buf ? out_buf + child_g.get_offset() : nullptr;
          int child_g_len     = child_g.get_output_len();
          if (ctx.dirty > 1) {
            ctx.g.write_child_raw_value(
              child_g_start, child_g_len, /* write_outer_array_tokens */ true);
          } else if (ctx.dirty == 1) {
            ctx.g.write_child_raw_value(
              child_g_start, child_g_len, /* write_outer_array_tokens */ false);
          }

          ctx.task_is_done = true;
        }
      }
      // Case 7: array wildcard with quoted output.
      else if (json_token::START_ARRAY == ctx.token &&
               path_match_element(ctx.path, path_instruction_type::WILDCARD)) {
        if (ctx.is_first_enter) {
          ctx.is_first_enter = false;
          ctx.g.write_start_array(out_buf);
        }
        if (p.next_token() != json_token::END_ARRAY) {
          if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

          push_context(evaluation_case_path::START_ARRAY___MATCHED_WILDCARD,
                       ctx.g,
                       write_style::QUOTED,
                       {ctx.path.data() + 1, ctx.path.size() - 1});
        } else {
          ctx.g.write_end_array(out_buf);
          ctx.task_is_done = true;
        }
      }
      // Case 8: array index followed by a wildcard.
      else if (json_token::START_ARRAY == ctx.token &&
               cuda::std::get<0>(path_match_index_wildcard(ctx.path))) {
        int idx = cuda::std::get<1>(path_match_index_wildcard(ctx.path));

        ctx.is_first_enter = false;
        p.next_token();
        if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

        for (int i = idx; i > 0 && json_token::END_ARRAY != p.get_current_token(); --i) {
          if (!p.try_skip_children()) { return parse_failure(ctx.g); }

          p.next_token();
          if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }
        }

        if (json_token::END_ARRAY == p.get_current_token()) {
          // Running past the last element fails only this subscript; the pop arm's own fold
          // skips to this array's end, so an enclosing loop can still match a later element.
          ctx.dirty        = 0;
          ctx.task_is_done = true;
        } else {
          // Reached element idx.
          push_context(evaluation_case_path::START_ARRAY___MATCHED_INDEX_AND_WILDCARD,
                       ctx.g,
                       write_style::QUOTED,
                       {ctx.path.data() + 1, ctx.path.size() - 1});
        }
      }
      // Case 9: array index.
      else if (json_token::START_ARRAY == ctx.token &&
               cuda::std::get<0>(path_match_index(ctx.path))) {
        int idx = cuda::std::get<1>(path_match_index(ctx.path));

        p.next_token();
        if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }

        for (int i = idx; i > 0 && json_token::END_ARRAY != p.get_current_token(); --i) {
          if (!p.try_skip_children()) { return parse_failure(ctx.g); }

          p.next_token();
          if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }
        }

        if (json_token::END_ARRAY == p.get_current_token()) {
          // Running past the last element fails only this subscript; the pop arm's own fold
          // skips to this array's end, so an enclosing loop can still match a later element.
          ctx.dirty        = 0;
          ctx.task_is_done = true;
        } else {
          // Reached element idx.
          push_context(evaluation_case_path::START_ARRAY___MATCHED_INDEX,
                       ctx.g,
                       ctx.style,
                       {ctx.path.data() + 1, ctx.path.size() - 1});
        }
      }
      // Case 12: no match.
      else {
        if (!p.try_skip_children()) { return parse_failure(ctx.g); }
        ctx.dirty        = 0;
        ctx.task_is_done = true;
      }
    } else {
      stack_size--;

      if (stack_size == 0) { break; }

      auto& p_ctx = stack[stack_size - 1];

      switch (ctx.case_path) {
          // Cases 2, 5, 7: only case 6 needs a match count rather than a success flag.
        case evaluation_case_path::START_ARRAY___EMPTY_PATH___FLATTEN_STYLE:
        case evaluation_case_path::START_ARRAY___MATCHED_DOUBLE_WILDCARD:
        case evaluation_case_path::START_ARRAY___MATCHED_WILDCARD: {
          p_ctx.dirty += ctx.dirty;
          if (p_ctx.dirty > 0) { p_ctx.dirty = 1; }
          p_ctx.g = ctx.g;
          break;
        }

        case evaluation_case_path::START_OBJECT___MATCHED_NAME_PATH: {
          // A field contributes whether it produced output, never how many items; an enclosing
          // wildcard counts matching elements.
          p_ctx.dirty = (ctx.dirty > 0) ? 1 : 0;

          p_ctx.g = ctx.g;

          break;
        }

        case evaluation_case_path::START_ARRAY___MATCHED_WILDCARD___STYLE_NOT_QUOTED: {
          // Count one per matching element, not the child's item count, or the wrap decision
          // below would keep outer array tokens for a single matching element and over-nest.
          p_ctx.dirty += (ctx.dirty > 0) ? 1 : 0;
          p_ctx.child_g = ctx.g;
          max_footprint =
            cuda::std::max(max_footprint, ctx.g.get_offset() + ctx.g.get_output_len());
          break;
        }

          // The indexed child returned; validate the rest of the array.
        case evaluation_case_path::START_ARRAY___MATCHED_INDEX_AND_WILDCARD:
        case evaluation_case_path::START_ARRAY___MATCHED_INDEX: {
          p_ctx.dirty += ctx.dirty;

          while (p.next_token() != json_token::END_ARRAY) {
            if (json_token::ERROR == p.get_current_token()) { return parse_failure(ctx.g); }
            if (!p.try_skip_children()) { return parse_failure(ctx.g); }
          }
          p_ctx.task_is_done = true;
          p_ctx.g            = ctx.g;
          break;
        }

        default:;
      }
    }
  }

  auto const success = stack[0].dirty > 0;

  auto const root_extent     = stack[0].g.get_offset() + stack[0].g.get_output_len();
  auto const write_footprint = cuda::std::max(max_footprint, root_extent);
  // Discarded writes affect retry sizing, never a valid result's length.
  return {success, success ? root_extent : write_footprint, write_footprint};
}

struct named_path_selection {
  bool valid;
  char_range value;
};

// Null duplicates preserve an earlier value; serialize only the final selection.
__device__ named_path_selection select_last_non_null(json_parser& p,
                                                     cudf::string_view name,
                                                     int8_t* max_path_depth_exceeded)
{
  auto selected = char_range::null();
  auto token    = p.next_token();
  if (token == json_token::ERROR) {
    if (p.max_nesting_depth_exceeded()) { set_device_flag(max_path_depth_exceeded); }
    return {false, selected};
  }

  if (token != json_token::START_OBJECT) { return {false, selected}; }

  while (true) {
    auto const is_name_matched = p.parse_next_token_with_matching(name);
    token                      = p.get_current_token();
    if (token == json_token::ERROR) {
      if (p.max_nesting_depth_exceeded()) { set_device_flag(max_path_depth_exceeded); }
      return {false, char_range::null()};
    }
    // The first object is validated to its end; trailing input is ignored.
    if (token == json_token::END_OBJECT) { return {true, selected}; }

    token = p.next_token();
    if (token == json_token::ERROR) {
      if (p.max_nesting_depth_exceeded()) { set_device_flag(max_path_depth_exceeded); }
      return {false, char_range::null()};
    }
    auto const value_begin = p.current_range().data();
    if (!p.try_skip_children()) {
      if (p.max_nesting_depth_exceeded()) { set_device_flag(max_path_depth_exceeded); }
      return {false, char_range::null()};
    }
    if (is_name_matched && token != json_token::VALUE_NULL) {
      auto const value_end_range = p.current_range();
      auto const value_end       = value_end_range.data() + value_end_range.size();
      selected = char_range{value_begin, static_cast<cudf::size_type>(value_end - value_begin)};
    }
  }
}

}  // namespace cudf_spark_jni::json_rows

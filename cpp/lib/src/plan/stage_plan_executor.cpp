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

#include <cudf_spark/plan/stage_plan_ir.hpp>

#include "definitions.hpp"
#include "nvtx_ranges.hpp"

#include <cudf_spark/dense_key_join.hpp>
#include <cudf_spark/expr/engine.hpp>
#include <cudf_spark/streaming_pre_agg.hpp>

#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/join/filtered_join.hpp>
#include <cudf/join/join.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/sorting.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace cudf_spark {

namespace {

constexpr uint32_t kBinaryPlanMagic   = 0x4C50'5343U;  // "CSPL" little-endian
constexpr uint32_t kBinaryPlanVersion = 1U;

// =============================================================================
// Binary Serializer / Deserializer
// =============================================================================

class BinaryWriter {
 public:
  void u8(uint8_t v) { buf_.push_back(v); }
  void b(bool v) { u8(v ? 1U : 0U); }

  template <typename T>
  void pod(T v)
  {
    static_assert(std::is_trivially_copyable_v<T>);
    auto const* p = reinterpret_cast<uint8_t const*>(&v);
    buf_.insert(buf_.end(), p, p + sizeof(T));
  }

  void str(std::string const& s)
  {
    pod<uint32_t>(static_cast<uint32_t>(s.size()));
    auto const* p = reinterpret_cast<uint8_t const*>(s.data());
    buf_.insert(buf_.end(), p, p + s.size());
  }

  void bytes(std::vector<uint8_t> const& v)
  {
    pod<uint32_t>(static_cast<uint32_t>(v.size()));
    buf_.insert(buf_.end(), v.begin(), v.end());
  }

  template <typename T>
  void vec_pod(std::vector<T> const& v)
  {
    pod<uint32_t>(static_cast<uint32_t>(v.size()));
    for (T const& item : v) { pod<T>(item); }
  }

  void vec_str(std::vector<std::string> const& v)
  {
    pod<uint32_t>(static_cast<uint32_t>(v.size()));
    for (auto const& s : v) { str(s); }
  }

  void expr(StageScalarExpr const& e)
  {
    u8(static_cast<uint8_t>(e.kind));
    pod<int32_t>(e.col_index);
    pod<int64_t>(e.i64_val);
    pod<double>(e.f64_val);
    str(e.str_val);
    pod<int32_t>(static_cast<int32_t>(e.target_type));
    pod<uint32_t>(static_cast<uint32_t>(e.children.size()));
    for (auto const& ch : e.children) { expr(ch); }
  }

  void node(StagePlanNode const& n)
  {
    u8(static_cast<uint8_t>(n.kind));
    pod<uint32_t>(static_cast<uint32_t>(n.inputs.size()));
    for (auto const& child : n.inputs) {
      JNI_EXPECTS(child != nullptr, "Null child in StagePlanNode::inputs", std::invalid_argument);
      node(*child);
    }
    pod<int32_t>(n.input_slot);
    vec_str(n.parquet_paths);
    vec_str(n.scan_columns);
    bytes(n.substrait_bytes);
    expr(n.filter_expr);
    pod<uint32_t>(static_cast<uint32_t>(n.project_exprs.size()));
    for (auto const& pe : n.project_exprs) { expr(pe); }

    u8(static_cast<uint8_t>(n.join_kind));
    vec_pod(n.left_keys);
    vec_pod(n.right_keys);
    b(n.null_safe_equal);
    b(n.allow_dense_lut);
    b(n.force_out_of_core);

    vec_pod(n.group_keys);
    pod<uint32_t>(static_cast<uint32_t>(n.aggregates.size()));
    for (auto const& ag : n.aggregates) {
      u8(static_cast<uint8_t>(ag.kind));
      pod<int32_t>(ag.input_col);
    }
    pod<uint32_t>(static_cast<uint32_t>(n.distinct_measures.size()));
    for (auto const& dm : n.distinct_measures) {
      u8(static_cast<uint8_t>(dm.kind));
      pod<int32_t>(dm.input_col);
    }
    u8(static_cast<uint8_t>(n.expand_mode));
    vec_pod(n.explicit_grouping_ids);
    b(n.enable_streaming_pre_agg);

    vec_pod(n.order_keys);
    pod<uint32_t>(static_cast<uint32_t>(n.column_orders.size()));
    for (auto const co : n.column_orders) { u8(co == cudf::order::ASCENDING ? 0U : 1U); }
    pod<uint32_t>(static_cast<uint32_t>(n.null_precedence.size()));
    for (auto const np : n.null_precedence) { u8(np == cudf::null_order::BEFORE ? 0U : 1U); }
    pod<uint32_t>(static_cast<uint32_t>(n.rank_ops.size()));
    for (auto const ro : n.rank_ops) { u8(static_cast<uint8_t>(ro)); }
    pod<int64_t>(n.top_k_limit);
    pod<int64_t>(n.dense_low_key);
    pod<int64_t>(n.dense_high_key);
    b(n.reject_ties);
    b(n.sort_winners);

    pod<int32_t>(n.shuffle_partitions);
    pod<uint64_t>(static_cast<uint64_t>(n.target_slab_bytes));

    str(n.sink_path);
    u8(static_cast<uint8_t>(n.sink_options.format));
    pod<int32_t>(static_cast<int32_t>(n.sink_options.compression));
    pod<int32_t>(n.sink_options.max_chunk_rows);
    vec_str(n.sink_options.column_names);
  }

  std::vector<uint8_t> finish() { return std::move(buf_); }

 private:
  std::vector<uint8_t> buf_{};
};

class BinaryReader {
 public:
  explicit BinaryReader(std::span<uint8_t const> data) : data_{data} {}

  uint8_t u8()
  {
    require(1);
    return data_[pos_++];
  }

  bool b() { return u8() != 0U; }

  template <typename T>
  T pod()
  {
    static_assert(std::is_trivially_copyable_v<T>);
    require(sizeof(T));
    T out{};
    std::memcpy(&out, data_.data() + pos_, sizeof(T));
    pos_ += sizeof(T);
    return out;
  }

  std::string str()
  {
    uint32_t const len = pod<uint32_t>();
    require(len);
    std::string s(reinterpret_cast<char const*>(data_.data() + pos_), len);
    pos_ += len;
    return s;
  }

  std::vector<uint8_t> bytes()
  {
    uint32_t const len = pod<uint32_t>();
    require(len);
    std::vector<uint8_t> out(data_.begin() + static_cast<std::ptrdiff_t>(pos_),
                             data_.begin() + static_cast<std::ptrdiff_t>(pos_ + len));
    pos_ += len;
    return out;
  }

  template <typename T>
  std::vector<T> vec_pod()
  {
    uint32_t const len = pod<uint32_t>();
    JNI_EXPECTS(len <= 65'536U, "Binary vector length exceeds limit", std::invalid_argument);
    std::vector<T> out(len);
    for (uint32_t i = 0; i < len; ++i) { out[i] = pod<T>(); }
    return out;
  }

  std::vector<std::string> vec_str()
  {
    uint32_t const len = pod<uint32_t>();
    JNI_EXPECTS(len <= 65'536U, "Binary string vector length exceeds limit", std::invalid_argument);
    std::vector<std::string> out{};
    out.reserve(len);
    for (uint32_t i = 0; i < len; ++i) { out.push_back(str()); }
    return out;
  }

  StageScalarExpr expr()
  {
    StageScalarExpr e{};
    e.kind        = static_cast<StageScalarExpr::Kind>(u8());
    e.col_index   = pod<int32_t>();
    e.i64_val     = pod<int64_t>();
    e.f64_val     = pod<double>();
    e.str_val     = str();
    e.target_type = static_cast<cudf::type_id>(pod<int32_t>());
    uint32_t const n = pod<uint32_t>();
    JNI_EXPECTS(n <= 1'024U, "Expression child count exceeds limit", std::invalid_argument);
    e.children.reserve(n);
    for (uint32_t i = 0; i < n; ++i) { e.children.push_back(expr()); }
    return e;
  }

  StagePlanNodePtr node()
  {
    auto n               = std::make_shared<StagePlanNode>();
    n->kind              = static_cast<StagePlanNodeKind>(u8());
    uint32_t const n_in  = pod<uint32_t>();
    JNI_EXPECTS(n_in <= 64U, "StagePlanNode input count exceeds limit", std::invalid_argument);
    n->inputs.reserve(n_in);
    for (uint32_t i = 0; i < n_in; ++i) { n->inputs.push_back(node()); }

    n->input_slot       = pod<int32_t>();
    n->parquet_paths    = vec_str();
    n->scan_columns     = vec_str();
    n->substrait_bytes  = bytes();
    n->filter_expr      = expr();
    uint32_t const n_pe = pod<uint32_t>();
    JNI_EXPECTS(n_pe <= 4'096U, "Project expression count exceeds limit", std::invalid_argument);
    n->project_exprs.reserve(n_pe);
    for (uint32_t i = 0; i < n_pe; ++i) { n->project_exprs.push_back(expr()); }

    n->join_kind         = static_cast<OutOfCoreJoinKind>(u8());
    n->left_keys         = vec_pod<int32_t>();
    n->right_keys        = vec_pod<int32_t>();
    n->null_safe_equal   = b();
    n->allow_dense_lut   = b();
    n->force_out_of_core = b();

    n->group_keys       = vec_pod<int32_t>();
    uint32_t const n_ag = pod<uint32_t>();
    JNI_EXPECTS(n_ag <= 1'024U, "Aggregate count exceeds limit", std::invalid_argument);
    n->aggregates.reserve(n_ag);
    for (uint32_t i = 0; i < n_ag; ++i) {
      auto const ak  = static_cast<OutOfCoreAggKind>(u8());
      auto const col = pod<int32_t>();
      n->aggregates.push_back(OutOfCoreAggSpec{ak, col});
    }
    uint32_t const n_dm = pod<uint32_t>();
    JNI_EXPECTS(n_dm <= 1'024U, "Distinct measure count exceeds limit", std::invalid_argument);
    n->distinct_measures.reserve(n_dm);
    for (uint32_t i = 0; i < n_dm; ++i) {
      auto const dk  = static_cast<OutOfCoreAggKind>(u8());
      auto const col = pod<int32_t>();
      n->distinct_measures.push_back(DistinctMeasureSpec{dk, col});
    }
    n->expand_mode              = static_cast<GroupingExpandMode>(u8());
    n->explicit_grouping_ids    = vec_pod<int32_t>();
    n->enable_streaming_pre_agg = b();

    n->order_keys       = vec_pod<int32_t>();
    uint32_t const n_co = pod<uint32_t>();
    n->column_orders.reserve(n_co);
    for (uint32_t i = 0; i < n_co; ++i) {
      n->column_orders.push_back(u8() == 0U ? cudf::order::ASCENDING : cudf::order::DESCENDING);
    }
    uint32_t const n_np = pod<uint32_t>();
    n->null_precedence.reserve(n_np);
    for (uint32_t i = 0; i < n_np; ++i) {
      n->null_precedence.push_back(u8() == 0U ? cudf::null_order::BEFORE : cudf::null_order::AFTER);
    }
    uint32_t const n_ro = pod<uint32_t>();
    n->rank_ops.reserve(n_ro);
    for (uint32_t i = 0; i < n_ro; ++i) { n->rank_ops.push_back(static_cast<OutOfCoreRankKind>(u8())); }
    n->top_k_limit    = pod<int64_t>();
    n->dense_low_key  = pod<int64_t>();
    n->dense_high_key = pod<int64_t>();
    n->reject_ties    = b();
    n->sort_winners   = b();

    n->shuffle_partitions = pod<int32_t>();
    n->target_slab_bytes  = static_cast<std::size_t>(pod<uint64_t>());

    n->sink_path                 = str();
    n->sink_options.format       = static_cast<NestedSinkFormat>(u8());
    n->sink_options.compression  = static_cast<cudf::io::compression_type>(pod<int32_t>());
    n->sink_options.max_chunk_rows = pod<int32_t>();
    n->sink_options.column_names = vec_str();
    return n;
  }

  [[nodiscard]] bool eof() const noexcept { return pos_ == data_.size(); }

 private:
  void require(std::size_t n) const
  {
    if (pos_ + n > data_.size()) {
      throw std::invalid_argument("Truncated StagePlan binary payload");
    }
  }

  std::span<uint8_t const> data_;
  std::size_t pos_{0};
};

// =============================================================================
// Minimal Self-Contained JSON Value / Serializer / Parser
// =============================================================================

struct JsonVal {
  enum class Type : uint8_t { NUL, BOOL, INT, DOUBLE, STR, ARR, OBJ };
  Type type{Type::NUL};
  bool b_val{false};
  int64_t i_val{0};
  double d_val{0.0};
  std::string s_val{};
  std::vector<JsonVal> arr{};
  std::map<std::string, JsonVal> obj{};

  [[nodiscard]] bool has(std::string const& k) const { return obj.find(k) != obj.end(); }
  [[nodiscard]] JsonVal const& at(std::string const& k) const { return obj.at(k); }
  [[nodiscard]] int64_t get_i64(std::string const& k, int64_t def = 0) const
  {
    auto it = obj.find(k);
    return it == obj.end() ? def : it->second.i_val;
  }
  [[nodiscard]] double get_f64(std::string const& k, double def = 0.0) const
  {
    auto it = obj.find(k);
    if (it == obj.end()) { return def; }
    return it->second.type == Type::DOUBLE ? it->second.d_val
                                           : static_cast<double>(it->second.i_val);
  }
  [[nodiscard]] bool get_bool(std::string const& k, bool def = false) const
  {
    auto it = obj.find(k);
    return it == obj.end() ? def : it->second.b_val;
  }
  [[nodiscard]] std::string get_str(std::string const& k, std::string def = {}) const
  {
    auto it = obj.find(k);
    return it == obj.end() ? std::move(def) : it->second.s_val;
  }
};

void escape_json_str(std::ostringstream& os, std::string_view sv)
{
  os << '"';
  for (unsigned char const c : sv) {
    switch (c) {
      case '"': os << "\\\""; break;
      case '\\': os << "\\\\"; break;
      case '\n': os << "\\n"; break;
      case '\r': os << "\\r"; break;
      case '\t': os << "\\t"; break;
      default:
        if (c < 0x20U) {
          os << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c)
             << std::dec;
        } else {
          os << static_cast<char>(c);
        }
    }
  }
  os << '"';
}

char const* node_kind_to_str(StagePlanNodeKind k)
{
  switch (k) {
    case StagePlanNodeKind::TABLE_INPUT: return "TABLE_INPUT";
    case StagePlanNodeKind::PARQUET_SCAN: return "PARQUET_SCAN";
    case StagePlanNodeKind::SUBSTRAIT_FILTER: return "SUBSTRAIT_FILTER";
    case StagePlanNodeKind::SUBSTRAIT_PROJECT: return "SUBSTRAIT_PROJECT";
    case StagePlanNodeKind::HASH_JOIN: return "HASH_JOIN";
    case StagePlanNodeKind::AGGREGATE: return "AGGREGATE";
    case StagePlanNodeKind::ROLLUP_EXPAND: return "ROLLUP_EXPAND";
    case StagePlanNodeKind::WINDOW_RANK: return "WINDOW_RANK";
    case StagePlanNodeKind::PARTIAL_RANK_MERGE: return "PARTIAL_RANK_MERGE";
    case StagePlanNodeKind::DENSE_RANK: return "DENSE_RANK";
    case StagePlanNodeKind::EXTERNAL_SORT: return "EXTERNAL_SORT";
    case StagePlanNodeKind::PUSH_CONCAT_SHUFFLE_SINK: return "PUSH_CONCAT_SHUFFLE_SINK";
    case StagePlanNodeKind::NESTED_PARQUET_SINK: return "NESTED_PARQUET_SINK";
    default: JNI_FAIL("Unknown StagePlanNodeKind");
  }
}

StagePlanNodeKind str_to_node_kind(std::string const& s)
{
  if (s == "TABLE_INPUT") { return StagePlanNodeKind::TABLE_INPUT; }
  if (s == "PARQUET_SCAN") { return StagePlanNodeKind::PARQUET_SCAN; }
  if (s == "SUBSTRAIT_FILTER") { return StagePlanNodeKind::SUBSTRAIT_FILTER; }
  if (s == "SUBSTRAIT_PROJECT") { return StagePlanNodeKind::SUBSTRAIT_PROJECT; }
  if (s == "HASH_JOIN") { return StagePlanNodeKind::HASH_JOIN; }
  if (s == "AGGREGATE") { return StagePlanNodeKind::AGGREGATE; }
  if (s == "ROLLUP_EXPAND") { return StagePlanNodeKind::ROLLUP_EXPAND; }
  if (s == "WINDOW_RANK") { return StagePlanNodeKind::WINDOW_RANK; }
  if (s == "PARTIAL_RANK_MERGE") { return StagePlanNodeKind::PARTIAL_RANK_MERGE; }
  if (s == "DENSE_RANK") { return StagePlanNodeKind::DENSE_RANK; }
  if (s == "EXTERNAL_SORT") { return StagePlanNodeKind::EXTERNAL_SORT; }
  if (s == "PUSH_CONCAT_SHUFFLE_SINK") { return StagePlanNodeKind::PUSH_CONCAT_SHUFFLE_SINK; }
  if (s == "NESTED_PARQUET_SINK") { return StagePlanNodeKind::NESTED_PARQUET_SINK; }
  throw std::invalid_argument("Unknown StagePlanNodeKind string: " + s);
}

std::string hex_encode(std::span<uint8_t const> bytes)
{
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out{};
  out.reserve(bytes.size() * 2ULL);
  for (uint8_t const b : bytes) {
    out.push_back(kHex[b >> 4U]);
    out.push_back(kHex[b & 0x0FU]);
  }
  return out;
}

std::vector<uint8_t> hex_decode(std::string_view hex)
{
  JNI_EXPECTS(hex.size() % 2ULL == 0ULL, "Odd-length hex string in stage plan", std::invalid_argument);
  auto const nibble = [](char c) -> uint8_t {
    if (c >= '0' && c <= '9') { return static_cast<uint8_t>(c - '0'); }
    if (c >= 'a' && c <= 'f') { return static_cast<uint8_t>(10 + (c - 'a')); }
    if (c >= 'A' && c <= 'F') { return static_cast<uint8_t>(10 + (c - 'A')); }
    throw std::invalid_argument("Invalid hex digit in stage plan");
  };
  std::vector<uint8_t> out{};
  out.reserve(hex.size() / 2ULL);
  for (std::size_t i = 0; i < hex.size(); i += 2ULL) {
    out.push_back(static_cast<uint8_t>((nibble(hex[i]) << 4U) | nibble(hex[i + 1ULL])));
  }
  return out;
}

class JsonParser {
 public:
  explicit JsonParser(std::string_view sv) : sv_{sv} {}

  JsonVal parse_root()
  {
    skip_ws();
    auto v = parse_val();
    skip_ws();
    JNI_EXPECTS(pos_ == sv_.size(), "Unexpected trailing characters in JSON stage plan", std::invalid_argument);
    return v;
  }

 private:
  void skip_ws() noexcept
  {
    while (pos_ < sv_.size() && std::isspace(static_cast<unsigned char>(sv_[pos_]))) { ++pos_; }
  }

  char peek() const
  {
    if (pos_ >= sv_.size()) { throw std::invalid_argument("Unexpected EOF in JSON stage plan"); }
    return sv_[pos_];
  }

  void consume(char expected)
  {
    skip_ws();
    if (peek() != expected) {
      throw std::invalid_argument(std::string{"Expected '"} + expected + "' in JSON stage plan");
    }
    ++pos_;
  }

  std::string parse_string()
  {
    consume('"');
    std::string out{};
    while (pos_ < sv_.size()) {
      char const c = sv_[pos_++];
      if (c == '"') { return out; }
      if (c == '\\') {
        JNI_EXPECTS(pos_ < sv_.size(), "Unterminated escape in JSON string", std::invalid_argument);
        char const esc = sv_[pos_++];
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': {
            JNI_EXPECTS(pos_ + 4 <= sv_.size(), "Short \\u escape", std::invalid_argument);
            unsigned int code = 0;
            for (int i = 0; i < 4; ++i) {
              code <<= 4U;
              char const h = sv_[pos_++];
              if (h >= '0' && h <= '9') {
                code |= static_cast<unsigned int>(h - '0');
              } else if (h >= 'a' && h <= 'f') {
                code |= static_cast<unsigned int>(10 + h - 'a');
              } else if (h >= 'A' && h <= 'F') {
                code |= static_cast<unsigned int>(10 + h - 'A');
              }
            }
            out.push_back(static_cast<char>(code & 0xFFU));
            break;
          }
          default: out.push_back(esc); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::invalid_argument("Unterminated string in JSON stage plan");
  }

  JsonVal parse_val()
  {
    skip_ws();
    char const c = peek();
    if (c == '"') {
      JsonVal v{};
      v.type  = JsonVal::Type::STR;
      v.s_val = parse_string();
      return v;
    }
    if (c == '{') {
      consume('{');
      JsonVal v{};
      v.type = JsonVal::Type::OBJ;
      skip_ws();
      if (peek() == '}') {
        ++pos_;
        return v;
      }
      for (;;) {
        std::string key = parse_string();
        consume(':');
        v.obj.emplace(std::move(key), parse_val());
        skip_ws();
        if (peek() == '}') {
          ++pos_;
          break;
        }
        consume(',');
      }
      return v;
    }
    if (c == '[') {
      consume('[');
      JsonVal v{};
      v.type = JsonVal::Type::ARR;
      skip_ws();
      if (peek() == ']') {
        ++pos_;
        return v;
      }
      for (;;) {
        v.arr.push_back(parse_val());
        skip_ws();
        if (peek() == ']') {
          ++pos_;
          break;
        }
        consume(',');
      }
      return v;
    }
    if (sv_.substr(pos_, 4) == "true") {
      pos_ += 4;
      JsonVal v{};
      v.type  = JsonVal::Type::BOOL;
      v.b_val = true;
      return v;
    }
    if (sv_.substr(pos_, 5) == "false") {
      pos_ += 5;
      JsonVal v{};
      v.type  = JsonVal::Type::BOOL;
      v.b_val = false;
      return v;
    }
    if (sv_.substr(pos_, 4) == "null") {
      pos_ += 4;
      return JsonVal{};
    }

    std::size_t const start = pos_;
    bool is_float           = false;
    if (sv_[pos_] == '-') { ++pos_; }
    while (pos_ < sv_.size() &&
           (std::isdigit(static_cast<unsigned char>(sv_[pos_])) || sv_[pos_] == '.' ||
            sv_[pos_] == 'e' || sv_[pos_] == 'E' || sv_[pos_] == '+' || sv_[pos_] == '-')) {
      if (sv_[pos_] == '.' || sv_[pos_] == 'e' || sv_[pos_] == 'E') { is_float = true; }
      ++pos_;
    }
    JNI_EXPECTS(pos_ > start, "Invalid JSON token in stage plan", std::invalid_argument);
    std::string const num_str{sv_.substr(start, pos_ - start)};
    JsonVal v{};
    if (is_float) {
      v.type  = JsonVal::Type::DOUBLE;
      v.d_val = std::stod(num_str);
    } else {
      v.type  = JsonVal::Type::INT;
      v.i_val = std::stoll(num_str);
    }
    return v;
  }

  std::string_view sv_;
  std::size_t pos_{0};
};

// =============================================================================
// Scalar Expression Evaluator (when substrait_bytes is empty)
// =============================================================================

std::unique_ptr<cudf::column> eval_scalar_expr(StageScalarExpr const& expr,
                                               cudf::table_view input,
                                               ExecContext& ctx)
{
  using Kind                 = StageScalarExpr::Kind;
  cudf::size_type const rows = input.num_rows();

  switch (expr.kind) {
    case Kind::COL_REF:
      JNI_EXPECTS(expr.col_index >= 0 && expr.col_index < input.num_columns(),
                  "COL_REF index out of range",
                  std::invalid_argument);
      return std::make_unique<cudf::column>(input.column(expr.col_index), ctx.stream, ctx.mr);

    case Kind::LITERAL_I64: {
      if (expr.target_type == cudf::type_id::INT32) {
        cudf::numeric_scalar<int32_t> sc{static_cast<int32_t>(expr.i64_val), true, ctx.stream, ctx.mr};
        return cudf::make_column_from_scalar(sc, rows, ctx.stream, ctx.mr);
      }
      cudf::numeric_scalar<int64_t> sc{expr.i64_val, true, ctx.stream, ctx.mr};
      return cudf::make_column_from_scalar(sc, rows, ctx.stream, ctx.mr);
    }

    case Kind::LITERAL_F64: {
      cudf::numeric_scalar<double> sc{expr.f64_val, true, ctx.stream, ctx.mr};
      return cudf::make_column_from_scalar(sc, rows, ctx.stream, ctx.mr);
    }

    case Kind::LITERAL_STR: {
      cudf::string_scalar sc{expr.str_val, true, ctx.stream, ctx.mr};
      return cudf::make_column_from_scalar(sc, rows, ctx.stream, ctx.mr);
    }

    case Kind::IS_NOT_NULL: {
      JNI_EXPECTS(expr.children.size() == 1, "IS_NOT_NULL expects 1 child", std::invalid_argument);
      auto child = eval_scalar_expr(expr.children[0], input, ctx);
      return cudf::is_valid(child->view(), ctx.stream, ctx.mr);
    }

    case Kind::CAST: {
      JNI_EXPECTS(expr.children.size() == 1, "CAST expects 1 child", std::invalid_argument);
      auto child = eval_scalar_expr(expr.children[0], input, ctx);
      return cudf::cast(child->view(), cudf::data_type{expr.target_type}, ctx.stream, ctx.mr);
    }

    case Kind::ADD:
    case Kind::SUB:
    case Kind::MUL:
    case Kind::EQ:
    case Kind::NE:
    case Kind::LT:
    case Kind::LE:
    case Kind::GT:
    case Kind::GE:
    case Kind::AND:
    case Kind::OR: {
      JNI_EXPECTS(expr.children.size() == 2, "Binary expr expects 2 children", std::invalid_argument);
      auto lhs = eval_scalar_expr(expr.children[0], input, ctx);
      auto rhs = eval_scalar_expr(expr.children[1], input, ctx);
      cudf::binary_operator op = cudf::binary_operator::ADD;
      bool is_predicate        = false;
      switch (expr.kind) {
        case Kind::ADD: op = cudf::binary_operator::ADD; break;
        case Kind::SUB: op = cudf::binary_operator::SUB; break;
        case Kind::MUL: op = cudf::binary_operator::MUL; break;
        case Kind::EQ:
          op           = cudf::binary_operator::EQUAL;
          is_predicate = true;
          break;
        case Kind::NE:
          op           = cudf::binary_operator::NOT_EQUAL;
          is_predicate = true;
          break;
        case Kind::LT:
          op           = cudf::binary_operator::LESS;
          is_predicate = true;
          break;
        case Kind::LE:
          op           = cudf::binary_operator::LESS_EQUAL;
          is_predicate = true;
          break;
        case Kind::GT:
          op           = cudf::binary_operator::GREATER;
          is_predicate = true;
          break;
        case Kind::GE:
          op           = cudf::binary_operator::GREATER_EQUAL;
          is_predicate = true;
          break;
        case Kind::AND:
          op           = cudf::binary_operator::LOGICAL_AND;
          is_predicate = true;
          break;
        case Kind::OR:
          op           = cudf::binary_operator::LOGICAL_OR;
          is_predicate = true;
          break;
        default: break;
      }
      cudf::data_type out_dt =
        is_predicate
          ? cudf::data_type{cudf::type_id::BOOL8}
          : (cudf::size_of(lhs->type()) >= cudf::size_of(rhs->type()) ? lhs->type() : rhs->type());
      return cudf::binary_operation(lhs->view(), rhs->view(), op, out_dt, ctx.stream, ctx.mr);
    }
    default: JNI_FAIL("Unsupported StageScalarExpr::Kind");
  }
}

// =============================================================================
// Physical Fast-Path Try Helpers: dense_key_join LUT & streaming_pre_agg
// =============================================================================

std::unique_ptr<cudf::table> try_dense_key_lut_join(cudf::table_view left,
                                                    cudf::table_view right,
                                                    cudf::size_type left_key_idx,
                                                    cudf::size_type right_key_idx,
                                                    ExecContext& ctx)
{
  if (left.num_rows() == 0 || right.num_rows() == 0) { return nullptr; }
  auto const lkey = left.column(left_key_idx);
  auto const rkey = right.column(right_key_idx);
  if (lkey.type().id() != cudf::type_id::INT32 || rkey.type().id() != cudf::type_id::INT32 ||
      lkey.offset() != 0 || rkey.offset() != 0 || rkey.has_nulls()) {
    return nullptr;
  }

  auto const scratch_mr = cudf::get_current_device_resource_ref();
  dense_key_join desc{};
  desc.key_count      = 1;
  desc.keys[0].values = lkey.data<int32_t>();
  desc.keys[0].domain = rkey.data<int32_t>();
  desc.keys[0].valid  = lkey.null_mask();
  desc.keys[0].rows   = rkey.size();

  rmm::device_uvector<dense_key_domain> dev_dom(1, ctx.stream, scratch_mr);
  JNI_CUDA_TRY(inspect_domains(desc, dev_dom.data(), ctx.stream));
  dense_key_domain host_dom{};
  JNI_CUDA_TRY(cudaMemcpyAsync(
    &host_dom, dev_dom.data(), sizeof(dense_key_domain), cudaMemcpyDeviceToHost, ctx.stream.get()));
  ctx.stream.sync();

  int64_t const slots = host_dom.slots();
  if (slots < 0 || slots > dense_key_domain::max_span) { return nullptr; }

  desc.keys[0].minimum = host_dom.minimum;
  rmm::device_uvector<int32_t> lookup_buf(
    static_cast<std::size_t>(std::max<int64_t>(0, slots)), ctx.stream, scratch_mr);
  if (slots > 0) {
    desc.keys[0].lookup = lookup_buf.data();
    desc.keys[0].extent = static_cast<int32_t>(slots);
    rmm::device_uvector<int32_t> invalid_flag(1, ctx.stream, scratch_mr);
    JNI_CUDA_TRY(build_dense_index(desc.keys[0], invalid_flag.data(), ctx.stream));
    int32_t host_invalid = 0;
    JNI_CUDA_TRY(cudaMemcpyAsync(
      &host_invalid, invalid_flag.data(), sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream.get()));
    ctx.stream.sync();
    if (host_invalid != 0) { return nullptr; }
  } else {
    // Contiguous domain `[minimum, minimum + rows - 1]` — still verify uniqueness via dense index!
    int64_t const contig_span = static_cast<int64_t>(host_dom.maximum) - host_dom.minimum + 1LL;
    if (contig_span != rkey.size() || contig_span > dense_key_domain::max_span) { return nullptr; }
    lookup_buf.resize(static_cast<std::size_t>(contig_span), ctx.stream);
    desc.keys[0].lookup = lookup_buf.data();
    desc.keys[0].extent = static_cast<int32_t>(contig_span);
    rmm::device_uvector<int32_t> invalid_flag(1, ctx.stream, scratch_mr);
    JNI_CUDA_TRY(build_dense_index(desc.keys[0], invalid_flag.data(), ctx.stream));
    int32_t host_invalid = 0;
    JNI_CUDA_TRY(cudaMemcpyAsync(
      &host_invalid, invalid_flag.data(), sizeof(int32_t), cudaMemcpyDeviceToHost, ctx.stream.get()));
    ctx.stream.sync();
    if (host_invalid != 0) { return nullptr; }
  }

  auto build_map_col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, left.num_rows(), cudf::mask_state::UNALLOCATED, ctx.stream, scratch_mr);
  rmm::device_uvector<uint32_t> misses(1, ctx.stream, scratch_mr);
  JNI_CUDA_TRY(lookup_dense_index(
    desc.keys[0], left.num_rows(), build_map_col->mutable_view().data<int32_t>(), misses.data(), ctx.stream));

  cudf::numeric_scalar<int32_t> zero_sc{0, true, ctx.stream, scratch_mr};
  auto matched_mask = cudf::binary_operation(build_map_col->view(),
                                             zero_sc,
                                             cudf::binary_operator::GREATER_EQUAL,
                                             cudf::data_type{cudf::type_id::BOOL8},
                                             ctx.stream,
                                             scratch_mr);
  auto compact_left  = cudf::apply_retention_mask(left, matched_mask->view(), ctx.stream, ctx.mr);
  auto compact_bmap  = cudf::apply_retention_mask(
    cudf::table_view{{build_map_col->view()}}, matched_mask->view(), ctx.stream, scratch_mr);
  auto compact_right = cudf::gather(
    right, compact_bmap->view().column(0), cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, ctx.mr);

  auto out_cols   = compact_left->release();
  auto right_cols = compact_right->release();
  out_cols.insert(out_cols.end(),
                  std::make_move_iterator(right_cols.begin()),
                  std::make_move_iterator(right_cols.end()));
  return std::make_unique<cudf::table>(std::move(out_cols));
}

std::unique_ptr<cudf::table> try_streaming_pre_agg_reduce(
  cudf::table_view input,
  std::vector<cudf::size_type> const& group_keys,
  std::vector<OutOfCoreAggSpec> const& aggregates,
  ExecContext& ctx)
{
  if (input.num_rows() < 256 || group_keys.empty() ||
      group_keys.size() > static_cast<std::size_t>(partial_batch::capacity) ||
      aggregates.empty() ||
      aggregates.size() > static_cast<std::size_t>(partial_batch::capacity)) {
    return nullptr;
  }

  auto const scratch_mr = cudf::get_current_device_resource_ref();
  partial_batch batch{};
  batch.key_count   = static_cast<int>(group_keys.size());
  batch.value_count = static_cast<int>(aggregates.size());
  batch.hash_key    = -1;

  for (int i = 0; i < batch.key_count; ++i) {
    auto const col = input.column(group_keys[static_cast<std::size_t>(i)]);
    if (col.offset() != 0) { return nullptr; }
    auto const tid = col.type().id();
    if (tid == cudf::type_id::INT32 || tid == cudf::type_id::INT64) {
      batch.keys[i].data  = col.head<uint8_t>();
      batch.keys[i].valid = col.null_mask();
      batch.keys[i].wide  = (tid == cudf::type_id::INT64);
      if (batch.hash_key < 0) { batch.hash_key = i; }
    } else if (tid == cudf::type_id::STRING && col.num_children() == 1 &&
               col.child(0).type().id() == cudf::type_id::INT32) {
      batch.keys[i].data    = col.head<uint8_t>();
      batch.keys[i].offsets = col.child(0).data<int32_t>();
      batch.keys[i].valid   = col.null_mask();
    } else {
      return nullptr;
    }
  }
  if (batch.hash_key < 0) { return nullptr; }

  std::vector<std::unique_ptr<cudf::column>> work_values{};
  work_values.reserve(aggregates.size());
  for (int i = 0; i < batch.value_count; ++i) {
    auto const& spec = aggregates[static_cast<std::size_t>(i)];
    auto const src   = input.column(spec.input_col);
    if (src.offset() != 0) { return nullptr; }
    auto const tid = src.type().id();
    if (tid != cudf::type_id::INT32 && tid != cudf::type_id::INT64) { return nullptr; }

    std::unique_ptr<cudf::column> owned{};
    if ((spec.kind == OutOfCoreAggKind::SUM || spec.kind == OutOfCoreAggKind::COUNT_VALID ||
         spec.kind == OutOfCoreAggKind::COUNT_ALL) &&
        tid == cudf::type_id::INT32) {
      owned = cudf::cast(src, cudf::data_type{cudf::type_id::INT64}, ctx.stream, scratch_mr);
    } else {
      owned = std::make_unique<cudf::column>(src, ctx.stream, scratch_mr);
    }
    if (spec.kind == OutOfCoreAggKind::COUNT_ALL && owned->has_nulls()) {
      owned->set_null_mask(
        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, ctx.stream, scratch_mr), 0);
    }
    if (!owned->nullable() && spec.kind != OutOfCoreAggKind::COUNT_VALID &&
        spec.kind != OutOfCoreAggKind::COUNT_ALL) {
      owned->set_null_mask(
        cudf::create_null_mask(owned->size(), cudf::mask_state::ALL_VALID, ctx.stream, scratch_mr),
        0);
    }

    auto mview            = owned->mutable_view();
    batch.values[i].data  = mview.head<uint8_t>();
    batch.values[i].valid = mview.null_mask();
    batch.values[i].wide  = (owned->type().id() == cudf::type_id::INT64);
    switch (spec.kind) {
      case OutOfCoreAggKind::SUM: batch.values[i].op = partial_op::sum; break;
      case OutOfCoreAggKind::COUNT_VALID:
      case OutOfCoreAggKind::COUNT_ALL: batch.values[i].op = partial_op::count; break;
      case OutOfCoreAggKind::MIN: batch.values[i].op = partial_op::minimum; break;
      case OutOfCoreAggKind::MAX: batch.values[i].op = partial_op::maximum; break;
      default: return nullptr;
    }
    work_values.push_back(std::move(owned));
  }

  rmm::device_uvector<int32_t> reps(partial_batch::slots, ctx.stream, scratch_mr);
  rmm::device_uvector<partial_state> states(
    static_cast<std::size_t>(partial_batch::slots) * static_cast<std::size_t>(batch.value_count),
    ctx.stream,
    scratch_mr);
  rmm::device_uvector<int32_t> indices(
    static_cast<std::size_t>(input.num_rows()), ctx.stream, scratch_mr);
  rmm::device_uvector<int32_t> counters(2, ctx.stream, scratch_mr);

  JNI_CUDA_TRY(streaming_pre_aggregate(
    batch, input.num_rows(), reps.data(), states.data(), indices.data(), counters.data(), ctx.stream));

  int32_t host_counters[2]{0, 0};
  JNI_CUDA_TRY(cudaMemcpyAsync(
    host_counters, counters.data(), sizeof(host_counters), cudaMemcpyDeviceToHost, ctx.stream.get()));
  ctx.stream.sync();

  int32_t const surviving = host_counters[0];
  cudf::column_view const map_view{
    cudf::data_type{cudf::type_id::INT32}, surviving, indices.data(), nullptr, 0};

  auto compact_keys = cudf::gather(
    input.select(group_keys), map_view, cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, scratch_mr);
  std::vector<cudf::column_view> val_views{};
  val_views.reserve(work_values.size());
  for (auto const& wv : work_values) { val_views.push_back(wv->view()); }
  auto compact_vals = cudf::gather(
    cudf::table_view{val_views}, map_view, cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, scratch_mr);

  // Finalize surviving L2 partial states via `cudf::groupby` so any hash-collision pass-throughs
  // merge into exact per-key totals.
  cudf::groupby::groupby gb{compact_keys->view(), cudf::null_policy::INCLUDE};
  std::vector<cudf::groupby::aggregation_request> requests{};
  requests.reserve(aggregates.size());
  for (std::size_t i = 0; i < aggregates.size(); ++i) {
    cudf::groupby::aggregation_request req{};
    req.values = compact_vals->view().column(static_cast<cudf::size_type>(i));
    switch (aggregates[i].kind) {
      case OutOfCoreAggKind::SUM:
      case OutOfCoreAggKind::COUNT_VALID:
      case OutOfCoreAggKind::COUNT_ALL:
        req.aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
        break;
      case OutOfCoreAggKind::MIN:
        req.aggregations.push_back(cudf::make_min_aggregation<cudf::groupby_aggregation>());
        break;
      case OutOfCoreAggKind::MAX:
        req.aggregations.push_back(cudf::make_max_aggregation<cudf::groupby_aggregation>());
        break;
      default: break;
    }
    requests.push_back(std::move(req));
  }
  auto [final_keys, final_aggs] = gb.aggregate(requests, ctx.stream, ctx.mr);
  auto out_cols                 = final_keys->release();
  for (auto& res : final_aggs) { out_cols.push_back(std::move(res.results.front())); }
  return std::make_unique<cudf::table>(std::move(out_cols));
}

// =============================================================================
// Compact Columnar Frame Serializer for PushConcatShuffleSink
// =============================================================================

std::vector<uint8_t> encode_partition_table_frame(cudf::table_view part, cuda::stream_ref stream)
{
  // Header: [uint32_t num_cols | uint32_t num_rows | per-col: int32_t type_id, uint32_t data_bytes, raw_bytes]
  std::vector<uint8_t> out{};
  auto const append_u32 = [&out](uint32_t v) {
    auto const* p = reinterpret_cast<uint8_t const*>(&v);
    out.insert(out.end(), p, p + sizeof(uint32_t));
  };
  append_u32(static_cast<uint32_t>(part.num_columns()));
  append_u32(static_cast<uint32_t>(part.num_rows()));

  for (cudf::size_type c = 0; c < part.num_columns(); ++c) {
    auto const col = part.column(c);
    append_u32(static_cast<uint32_t>(static_cast<int32_t>(col.type().id())));
    if (cudf::is_fixed_width(col.type()) && part.num_rows() > 0) {
      std::size_t const elem_sz = cudf::size_of(col.type());
      std::size_t const nbytes  = static_cast<std::size_t>(part.num_rows()) * elem_sz;
      append_u32(static_cast<uint32_t>(nbytes));
      std::size_t const start = out.size();
      out.resize(start + nbytes);
      JNI_CUDA_TRY(cudaMemcpyAsync(out.data() + start,
                                   col.head<uint8_t>() + static_cast<std::size_t>(col.offset()) * elem_sz,
                                   nbytes,
                                   cudaMemcpyDeviceToHost,
                                   stream.get()));
    } else if (col.type().id() == cudf::type_id::STRING && part.num_rows() > 0) {
      cudf::strings_column_view const scv{col};
      int64_t const chars_sz = scv.chars_size(stream);
      append_u32(static_cast<uint32_t>(chars_sz));
      if (chars_sz > 0) {
        std::size_t const start = out.size();
        out.resize(start + static_cast<std::size_t>(chars_sz));
        JNI_CUDA_TRY(cudaMemcpyAsync(out.data() + start,
                                     col.head<uint8_t>(),
                                     static_cast<std::size_t>(chars_sz),
                                     cudaMemcpyDeviceToHost,
                                     stream.get()));
      }
    } else {
      append_u32(0U);
    }
  }
  stream.sync();
  return out;
}

// =============================================================================
// JSON Helpers for StageScalarExpr & StagePlanNode
// =============================================================================

void write_expr_json(std::ostringstream& os, StageScalarExpr const& e)
{
  os << "{\"k\":" << static_cast<int>(e.kind) << ",\"col\":" << e.col_index
     << ",\"i64\":" << e.i64_val << ",\"f64\":" << e.f64_val << ",\"s\":";
  escape_json_str(os, e.str_val);
  os << ",\"dt\":" << static_cast<int32_t>(e.target_type) << ",\"ch\":[";
  for (std::size_t i = 0; i < e.children.size(); ++i) {
    if (i > 0) { os << ','; }
    write_expr_json(os, e.children[i]);
  }
  os << "]}";
}

StageScalarExpr parse_expr_json(JsonVal const& v)
{
  StageScalarExpr e{};
  e.kind        = static_cast<StageScalarExpr::Kind>(v.get_i64("k", 0));
  e.col_index   = static_cast<cudf::size_type>(v.get_i64("col", 0));
  e.i64_val     = v.get_i64("i64", 0);
  e.f64_val     = v.get_f64("f64", 0.0);
  e.str_val     = v.get_str("s");
  e.target_type = static_cast<cudf::type_id>(v.get_i64("dt", static_cast<int64_t>(cudf::type_id::INT64)));
  if (v.has("ch")) {
    for (auto const& item : v.at("ch").arr) { e.children.push_back(parse_expr_json(item)); }
  }
  return e;
}

void write_i32_array(std::ostringstream& os, std::vector<int32_t> const& vals)
{
  os << '[';
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (i > 0) { os << ','; }
    os << vals[i];
  }
  os << ']';
}

void write_str_array(std::ostringstream& os, std::vector<std::string> const& vals)
{
  os << '[';
  for (std::size_t i = 0; i < vals.size(); ++i) {
    if (i > 0) { os << ','; }
    escape_json_str(os, vals[i]);
  }
  os << ']';
}

std::vector<int32_t> read_i32_array(JsonVal const& obj, std::string const& key)
{
  std::vector<int32_t> out{};
  if (!obj.has(key)) { return out; }
  for (auto const& item : obj.at(key).arr) { out.push_back(static_cast<int32_t>(item.i_val)); }
  return out;
}

std::vector<std::string> read_str_array(JsonVal const& obj, std::string const& key)
{
  std::vector<std::string> out{};
  if (!obj.has(key)) { return out; }
  for (auto const& item : obj.at(key).arr) { out.push_back(item.s_val); }
  return out;
}

void write_node_json(std::ostringstream& os, StagePlanNode const& n)
{
  os << "{\"kind\":";
  escape_json_str(os, node_kind_to_str(n.kind));
  os << ",\"input_slot\":" << n.input_slot << ",\"parquet_paths\":";
  write_str_array(os, n.parquet_paths);
  os << ",\"scan_columns\":";
  write_str_array(os, n.scan_columns);
  os << ",\"substrait_hex\":";
  escape_json_str(os, hex_encode(n.substrait_bytes));
  os << ",\"filter_expr\":";
  write_expr_json(os, n.filter_expr);
  os << ",\"project_exprs\":[";
  for (std::size_t i = 0; i < n.project_exprs.size(); ++i) {
    if (i > 0) { os << ','; }
    write_expr_json(os, n.project_exprs[i]);
  }
  os << "],\"join_kind\":" << static_cast<int>(n.join_kind) << ",\"left_keys\":";
  write_i32_array(os, n.left_keys);
  os << ",\"right_keys\":";
  write_i32_array(os, n.right_keys);
  os << ",\"null_safe_equal\":" << (n.null_safe_equal ? "true" : "false")
     << ",\"allow_dense_lut\":" << (n.allow_dense_lut ? "true" : "false")
     << ",\"force_out_of_core\":" << (n.force_out_of_core ? "true" : "false")
     << ",\"group_keys\":";
  write_i32_array(os, n.group_keys);
  os << ",\"aggregates\":[";
  for (std::size_t i = 0; i < n.aggregates.size(); ++i) {
    if (i > 0) { os << ','; }
    os << "{\"kind\":" << static_cast<int>(n.aggregates[i].kind)
       << ",\"col\":" << n.aggregates[i].input_col << '}';
  }
  os << "],\"distinct_measures\":[";
  for (std::size_t i = 0; i < n.distinct_measures.size(); ++i) {
    if (i > 0) { os << ','; }
    os << "{\"kind\":" << static_cast<int>(n.distinct_measures[i].kind)
       << ",\"col\":" << n.distinct_measures[i].input_col << '}';
  }
  os << "],\"expand_mode\":" << static_cast<int>(n.expand_mode) << ",\"explicit_grouping_ids\":";
  write_i32_array(os, n.explicit_grouping_ids);
  os << ",\"enable_streaming_pre_agg\":" << (n.enable_streaming_pre_agg ? "true" : "false")
     << ",\"order_keys\":";
  write_i32_array(os, n.order_keys);
  os << ",\"column_orders\":[";
  for (std::size_t i = 0; i < n.column_orders.size(); ++i) {
    if (i > 0) { os << ','; }
    os << (n.column_orders[i] == cudf::order::ASCENDING ? 0 : 1);
  }
  os << "],\"null_precedence\":[";
  for (std::size_t i = 0; i < n.null_precedence.size(); ++i) {
    if (i > 0) { os << ','; }
    os << (n.null_precedence[i] == cudf::null_order::BEFORE ? 0 : 1);
  }
  os << "],\"rank_ops\":[";
  for (std::size_t i = 0; i < n.rank_ops.size(); ++i) {
    if (i > 0) { os << ','; }
    os << static_cast<int>(n.rank_ops[i]);
  }
  os << "],\"top_k_limit\":" << n.top_k_limit << ",\"dense_low_key\":" << n.dense_low_key
     << ",\"dense_high_key\":" << n.dense_high_key
     << ",\"reject_ties\":" << (n.reject_ties ? "true" : "false")
     << ",\"sort_winners\":" << (n.sort_winners ? "true" : "false")
     << ",\"shuffle_partitions\":" << n.shuffle_partitions
     << ",\"target_slab_bytes\":" << n.target_slab_bytes << ",\"sink_path\":";
  escape_json_str(os, n.sink_path);
  os << ",\"sink_format\":" << static_cast<int>(n.sink_options.format)
     << ",\"sink_compression\":" << static_cast<int32_t>(n.sink_options.compression)
     << ",\"sink_max_chunk_rows\":" << n.sink_options.max_chunk_rows << ",\"sink_columns\":";
  write_str_array(os, n.sink_options.column_names);
  os << ",\"inputs\":[";
  for (std::size_t i = 0; i < n.inputs.size(); ++i) {
    if (i > 0) { os << ','; }
    write_node_json(os, *n.inputs[i]);
  }
  os << "]}";
}

StagePlanNodePtr parse_node_json_val(JsonVal const& v)
{
  auto n                  = std::make_shared<StagePlanNode>();
  n->kind                 = str_to_node_kind(v.get_str("kind", "TABLE_INPUT"));
  n->input_slot           = static_cast<int32_t>(v.get_i64("input_slot", 0));
  n->parquet_paths        = read_str_array(v, "parquet_paths");
  n->scan_columns         = read_str_array(v, "scan_columns");
  n->substrait_bytes      = hex_decode(v.get_str("substrait_hex"));
  if (v.has("filter_expr")) { n->filter_expr = parse_expr_json(v.at("filter_expr")); }
  if (v.has("project_exprs")) {
    for (auto const& pe : v.at("project_exprs").arr) {
      n->project_exprs.push_back(parse_expr_json(pe));
    }
  }
  n->join_kind         = static_cast<OutOfCoreJoinKind>(v.get_i64("join_kind", 0));
  n->left_keys         = read_i32_array(v, "left_keys");
  n->right_keys        = read_i32_array(v, "right_keys");
  n->null_safe_equal   = v.get_bool("null_safe_equal", false);
  n->allow_dense_lut   = v.get_bool("allow_dense_lut", true);
  n->force_out_of_core = v.get_bool("force_out_of_core", false);

  n->group_keys = read_i32_array(v, "group_keys");
  if (v.has("aggregates")) {
    for (auto const& ag : v.at("aggregates").arr) {
      n->aggregates.push_back(OutOfCoreAggSpec{static_cast<OutOfCoreAggKind>(ag.get_i64("kind", 0)),
                                               static_cast<cudf::size_type>(ag.get_i64("col", 0))});
    }
  }
  if (v.has("distinct_measures")) {
    for (auto const& dm : v.at("distinct_measures").arr) {
      n->distinct_measures.push_back(
        DistinctMeasureSpec{static_cast<OutOfCoreAggKind>(dm.get_i64("kind", 1)),
                            static_cast<cudf::size_type>(dm.get_i64("col", 0))});
    }
  }
  n->expand_mode              = static_cast<GroupingExpandMode>(v.get_i64("expand_mode", 0));
  n->explicit_grouping_ids    = read_i32_array(v, "explicit_grouping_ids");
  n->enable_streaming_pre_agg = v.get_bool("enable_streaming_pre_agg", true);

  n->order_keys = read_i32_array(v, "order_keys");
  for (int32_t const ord : read_i32_array(v, "column_orders")) {
    n->column_orders.push_back(ord == 0 ? cudf::order::ASCENDING : cudf::order::DESCENDING);
  }
  for (int32_t const np : read_i32_array(v, "null_precedence")) {
    n->null_precedence.push_back(np == 0 ? cudf::null_order::BEFORE : cudf::null_order::AFTER);
  }
  for (int32_t const ro : read_i32_array(v, "rank_ops")) {
    n->rank_ops.push_back(static_cast<OutOfCoreRankKind>(ro));
  }
  n->top_k_limit    = v.get_i64("top_k_limit", -1);
  n->dense_low_key  = v.get_i64("dense_low_key", 0);
  n->dense_high_key = v.get_i64("dense_high_key", -1);
  n->reject_ties    = v.get_bool("reject_ties", false);
  n->sort_winners   = v.get_bool("sort_winners", true);

  n->shuffle_partitions            = static_cast<int32_t>(v.get_i64("shuffle_partitions", 4));
  n->target_slab_bytes             = static_cast<std::size_t>(
    v.get_i64("target_slab_bytes", static_cast<int64_t>(kDefaultPushConcatSlabBytes)));
  n->sink_path                     = v.get_str("sink_path");
  n->sink_options.format           = static_cast<NestedSinkFormat>(v.get_i64("sink_format", 0));
  n->sink_options.compression      = static_cast<cudf::io::compression_type>(
    v.get_i64("sink_compression", static_cast<int64_t>(cudf::io::compression_type::ZSTD)));
  n->sink_options.max_chunk_rows   = static_cast<cudf::size_type>(v.get_i64("sink_max_chunk_rows", 250'000));
  n->sink_options.column_names     = read_str_array(v, "sink_columns");

  if (v.has("inputs")) {
    for (auto const& ch : v.at("inputs").arr) { n->inputs.push_back(parse_node_json_val(ch)); }
  }
  return n;
}

// =============================================================================
// Recursive DAG Node Evaluator
// =============================================================================

struct DagRunner {
  static constexpr std::size_t kMaxParquetFilesPerRead = 16ULL;
  static constexpr std::size_t kMaxGatherTileRows      = 4'194'304ULL;

  std::span<cudf::table_view const> external_inputs;
  ExecContext& ctx;
  SpillTaskScope* spill_scope;
  std::size_t in_core_budget;
  StageExecutionResult& result;

  bool prefers_streaming_batches(StagePlanNode const& node) const noexcept
  {
    if (spill_scope == nullptr) { return false; }
    if (node.force_out_of_core) { return true; }
    if (node.kind == StagePlanNodeKind::PARQUET_SCAN) {
      return node.parquet_paths.size() > kMaxParquetFilesPerRead;
    }
    if (node.kind == StagePlanNodeKind::HASH_JOIN) {
      return std::any_of(node.inputs.begin(), node.inputs.end(), [this](auto const& ch) {
        return ch != nullptr && prefers_streaming_batches(*ch);
      });
    }
    return false;
  }

  std::vector<SpillBatchId> eval_spilled_batches(StagePlanNode const& node)
  {
    JNI_EXPECTS(spill_scope != nullptr,
                "eval_spilled_batches requires an active SpillTaskScope",
                std::logic_error);
    if (node.kind == StagePlanNodeKind::PARQUET_SCAN) {
      JNI_EXPECTS(!node.parquet_paths.empty(),
                  "PARQUET_SCAN requires at least one file path",
                  std::invalid_argument);
      std::vector<SpillBatchId> batches{};
      for (std::size_t start = 0ULL; start < node.parquet_paths.size();
           start += kMaxParquetFilesPerRead) {
        spill_scope->trim_to_fit(spill_scope->gpu_budget() / 2ULL);
        std::size_t const end =
          std::min<std::size_t>(node.parquet_paths.size(), start + kMaxParquetFilesPerRead);
        std::vector<std::string> group_paths(
          node.parquet_paths.begin() + static_cast<std::ptrdiff_t>(start),
          node.parquet_paths.begin() + static_cast<std::ptrdiff_t>(end));
        auto builder =
          cudf::io::parquet_reader_options::builder(cudf::io::source_info{group_paths});
        if (!node.scan_columns.empty()) { builder.column_names(node.scan_columns); }
        auto loaded = cudf::io::read_parquet(builder.build(), ctx.stream, ctx.mr);
        result.metrics.rows_in += static_cast<uint64_t>(loaded.tbl->num_rows());
        auto chunk_ids = spill_scope->put_chunked(std::move(loaded.tbl));
        batches.insert(batches.end(), chunk_ids.begin(), chunk_ids.end());
      }
      return batches;
    }
    if (node.kind == StagePlanNodeKind::HASH_JOIN && prefers_streaming_batches(node)) {
      JNI_EXPECTS(node.inputs.size() == 2, "HASH_JOIN expects 2 inputs", std::invalid_argument);
      JNI_EXPECTS(!node.left_keys.empty() && node.left_keys.size() == node.right_keys.size(),
                  "HASH_JOIN requires matching non-empty key lists",
                  std::invalid_argument);
      cudf::null_equality const neq =
        node.null_safe_equal ? cudf::null_equality::EQUAL : cudf::null_equality::UNEQUAL;
      auto l_ids   = eval_spilled_batches(*node.inputs[0]);
      auto r_ids   = eval_spilled_batches(*node.inputs[1]);
      auto out_ids = out_of_core_hash_join(*spill_scope,
                                           std::move(l_ids),
                                           std::move(r_ids),
                                           node.left_keys,
                                           node.right_keys,
                                           node.join_kind,
                                           neq);
      result.metrics.last_join_engine = JoinEngineChoice::OUT_OF_CORE_CUCASCADE;
      ++result.metrics.out_of_core_join_hits;
      return out_ids;
    }
    auto tbl = eval_table(node);
    return spill_scope->put_chunked(std::move(tbl));
  }

  std::unique_ptr<cudf::table> eval_table(StagePlanNode const& node)
  {
    using Kind = StagePlanNodeKind;
    switch (node.kind) {
      case Kind::TABLE_INPUT: {
        JNI_EXPECTS(node.input_slot >= 0 &&
                      static_cast<std::size_t>(node.input_slot) < external_inputs.size(),
                    "TABLE_INPUT slot out of bounds",
                    std::invalid_argument);
        auto const view = external_inputs[static_cast<std::size_t>(node.input_slot)];
        result.metrics.rows_in += static_cast<uint64_t>(view.num_rows());
        return std::make_unique<cudf::table>(view, ctx.stream, ctx.mr);
      }

      case Kind::PARQUET_SCAN: {
        JNI_EXPECTS(!node.parquet_paths.empty(),
                    "PARQUET_SCAN requires at least one file path",
                    std::invalid_argument);
        if (node.parquet_paths.size() <= kMaxParquetFilesPerRead) {
          auto builder = cudf::io::parquet_reader_options::builder(
            cudf::io::source_info{node.parquet_paths});
          if (!node.scan_columns.empty()) { builder.column_names(node.scan_columns); }
          auto loaded = cudf::io::read_parquet(builder.build(), ctx.stream, ctx.mr);
          result.metrics.rows_in += static_cast<uint64_t>(loaded.tbl->num_rows());
          return std::move(loaded.tbl);
        }

        // Coalesce >16 Parquet files (e.g. 76+ high-compression RLE/dict files) in bounded
        // windows so multi-source descriptor uploads stay <=32 buffers and 64-bit row counts are
        // verified before cudf::concatenate!
        if (spill_scope != nullptr) {
          auto chunk_ids = eval_spilled_batches(node);
          return concat_spilled_batches(*spill_scope, chunk_ids);
        }

        std::vector<std::unique_ptr<cudf::table>> sub_tables{};
        std::vector<cudf::table_view> sub_views{};
        uint64_t total_rows = 0ULL;
        for (std::size_t start = 0ULL; start < node.parquet_paths.size();
             start += kMaxParquetFilesPerRead) {
          std::size_t const end =
            std::min<std::size_t>(node.parquet_paths.size(), start + kMaxParquetFilesPerRead);
          std::vector<std::string> group_paths(
            node.parquet_paths.begin() + static_cast<std::ptrdiff_t>(start),
            node.parquet_paths.begin() + static_cast<std::ptrdiff_t>(end));
          auto builder =
            cudf::io::parquet_reader_options::builder(cudf::io::source_info{group_paths});
          if (!node.scan_columns.empty()) { builder.column_names(node.scan_columns); }
          auto loaded = cudf::io::read_parquet(builder.build(), ctx.stream, ctx.mr);
          uint64_t const chunk_rows = static_cast<uint64_t>(loaded.tbl->num_rows());
          result.metrics.rows_in += chunk_rows;
          total_rows += chunk_rows;
          JNI_EXPECTS(
            total_rows <= static_cast<uint64_t>(std::numeric_limits<cudf::size_type>::max()),
            "Multi-file PARQUET_SCAN row count exceeds 32-bit cuDF column limit",
            std::overflow_error);
          sub_tables.push_back(std::move(loaded.tbl));
          sub_views.push_back(sub_tables.back()->view());
        }
        return sub_views.size() == 1ULL ? std::move(sub_tables.front())
                                        : cudf::concatenate(sub_views, ctx.stream, ctx.mr);
      }

      case Kind::SUBSTRAIT_FILTER: {
        JNI_EXPECTS(node.inputs.size() == 1, "SUBSTRAIT_FILTER expects 1 input", std::invalid_argument);
        auto child = eval_table(*node.inputs[0]);
        if (!node.substrait_bytes.empty()) {
          std::string_view const sv{
            reinterpret_cast<char const*>(node.substrait_bytes.data()),
            node.substrait_bytes.size()};
          auto compiled = expr::compile(sv, expr::Options{ctx.default_eval_mode});
          return expr::execute_table(compiled, child->view(), ctx, true);
        }
        auto mask = eval_scalar_expr(node.filter_expr, child->view(), ctx);
        return cudf::apply_retention_mask(child->view(), mask->view(), ctx.stream, ctx.mr);
      }

      case Kind::SUBSTRAIT_PROJECT: {
        JNI_EXPECTS(node.inputs.size() == 1, "SUBSTRAIT_PROJECT expects 1 input", std::invalid_argument);
        auto child = eval_table(*node.inputs[0]);
        if (!node.substrait_bytes.empty()) {
          std::string_view const sv{
            reinterpret_cast<char const*>(node.substrait_bytes.data()),
            node.substrait_bytes.size()};
          auto compiled = expr::compile(sv, expr::Options{ctx.default_eval_mode});
          return expr::execute_table(compiled, child->view(), ctx, false);
        }
        std::vector<std::unique_ptr<cudf::column>> cols{};
        cols.reserve(node.project_exprs.size());
        for (auto const& pe : node.project_exprs) {
          cols.push_back(eval_scalar_expr(pe, child->view(), ctx));
        }
        return std::make_unique<cudf::table>(std::move(cols));
      }

      case Kind::HASH_JOIN: {
        JNI_EXPECTS(node.inputs.size() == 2, "HASH_JOIN expects 2 inputs", std::invalid_argument);
        JNI_EXPECTS(!node.left_keys.empty() && node.left_keys.size() == node.right_keys.size(),
                    "HASH_JOIN requires matching non-empty key lists",
                    std::invalid_argument);
        cudf::null_equality const neq =
          node.null_safe_equal ? cudf::null_equality::EQUAL : cudf::null_equality::UNEQUAL;

        if (spill_scope != nullptr &&
            (node.force_out_of_core ||
             (node.inputs[0]->kind == Kind::PARQUET_SCAN &&
              node.inputs[0]->parquet_paths.size() > kMaxParquetFilesPerRead))) {
          auto l_ids   = eval_spilled_batches(*node.inputs[0]);
          auto r_ids   = eval_spilled_batches(*node.inputs[1]);
          auto out_ids = out_of_core_hash_join(*spill_scope,
                                               std::move(l_ids),
                                               std::move(r_ids),
                                               node.left_keys,
                                               node.right_keys,
                                               node.join_kind,
                                               neq);
          result.metrics.last_join_engine = JoinEngineChoice::OUT_OF_CORE_CUCASCADE;
          ++result.metrics.out_of_core_join_hits;
          return concat_spilled_batches(*spill_scope, out_ids);
        }

        auto left_tbl              = eval_table(*node.inputs[0]);
        auto right_tbl             = eval_table(*node.inputs[1]);
        std::size_t const combined = left_tbl->alloc_size() + right_tbl->alloc_size();
        bool const must_spill =
          spill_scope != nullptr && (node.force_out_of_core || combined > in_core_budget);

        if (!must_spill && node.allow_dense_lut && node.join_kind == OutOfCoreJoinKind::INNER &&
            !node.null_safe_equal && node.left_keys.size() == 1) {
          if (auto dense = try_dense_key_lut_join(
                left_tbl->view(), right_tbl->view(), node.left_keys[0], node.right_keys[0], ctx)) {
            result.metrics.last_join_engine = JoinEngineChoice::DENSE_KEY_LUT;
            ++result.metrics.dense_lut_hits;
            return dense;
          }
        }

        if (must_spill) {
          auto l_ids   = spill_scope->put_chunked(std::move(left_tbl));
          auto r_ids   = spill_scope->put_chunked(std::move(right_tbl));
          auto out_ids = out_of_core_hash_join(*spill_scope,
                                               std::move(l_ids),
                                               std::move(r_ids),
                                               node.left_keys,
                                               node.right_keys,
                                               node.join_kind,
                                               neq);
          result.metrics.last_join_engine = JoinEngineChoice::OUT_OF_CORE_CUCASCADE;
          ++result.metrics.out_of_core_join_hits;
          return concat_spilled_batches(*spill_scope, out_ids);
        }

        // In-core `cuco` hash join path with 64-bit size_type overflow check & tiled gather!
        result.metrics.last_join_engine = JoinEngineChoice::CUCO_HASH;
        ++result.metrics.cuco_join_hits;
        auto const lk = left_tbl->view().select(node.left_keys);
        auto const rk = right_tbl->view().select(node.right_keys);
        auto const materialize_pair = [&left_tbl, &right_tbl, this](
                                        cuda::device_buffer<cudf::size_type> const& li,
                                        cuda::device_buffer<cudf::size_type> const& ri,
                                        cudf::out_of_bounds_policy lp,
                                        cudf::out_of_bounds_policy rp) {
          std::size_t const total_matches = li.size();
          JNI_EXPECTS(
            total_matches <= static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()),
            "In-core join row count exceeds 32-bit cuDF column limit",
            std::overflow_error);
          if (total_matches <= kMaxGatherTileRows) {
            auto const cnt = static_cast<cudf::size_type>(total_matches);
            cudf::column_view const lm{
              cudf::data_type{cudf::type_id::INT32}, cnt, li.data(), nullptr, 0};
            cudf::column_view const rm{
              cudf::data_type{cudf::type_id::INT32}, cnt, ri.data(), nullptr, 0};
            auto lc = cudf::gather(left_tbl->view(), lm, lp, ctx.stream, ctx.mr)->release();
            auto rc = cudf::gather(right_tbl->view(), rm, rp, ctx.stream, ctx.mr)->release();
            lc.insert(
              lc.end(), std::make_move_iterator(rc.begin()), std::make_move_iterator(rc.end()));
            return std::make_unique<cudf::table>(std::move(lc));
          }
          std::vector<std::unique_ptr<cudf::table>> tiles{};
          std::vector<cudf::table_view> tile_views{};
          for (std::size_t off = 0ULL; off < total_matches; off += kMaxGatherTileRows) {
            auto const cnt = static_cast<cudf::size_type>(
              std::min<std::size_t>(kMaxGatherTileRows, total_matches - off));
            cudf::column_view const lm{
              cudf::data_type{cudf::type_id::INT32}, cnt, li.data() + off, nullptr, 0};
            cudf::column_view const rm{
              cudf::data_type{cudf::type_id::INT32}, cnt, ri.data() + off, nullptr, 0};
            auto lc = cudf::gather(left_tbl->view(), lm, lp, ctx.stream, ctx.mr)->release();
            auto rc = cudf::gather(right_tbl->view(), rm, rp, ctx.stream, ctx.mr)->release();
            lc.insert(
              lc.end(), std::make_move_iterator(rc.begin()), std::make_move_iterator(rc.end()));
            tiles.push_back(std::make_unique<cudf::table>(std::move(lc)));
            tile_views.push_back(tiles.back()->view());
          }
          return cudf::concatenate(tile_views, ctx.stream, ctx.mr);
        };
        switch (node.join_kind) {
          case OutOfCoreJoinKind::INNER: {
            auto [li, ri] = cudf::inner_join(lk, rk, neq, ctx.stream, ctx.mr);
            return materialize_pair(
              *li, *ri, cudf::out_of_bounds_policy::DONT_CHECK, cudf::out_of_bounds_policy::DONT_CHECK);
          }
          case OutOfCoreJoinKind::LEFT_OUTER: {
            auto [li, ri] = cudf::left_join(lk, rk, neq, ctx.stream, ctx.mr);
            return materialize_pair(
              *li, *ri, cudf::out_of_bounds_policy::DONT_CHECK, cudf::out_of_bounds_policy::NULLIFY);
          }
          case OutOfCoreJoinKind::FULL_OUTER: {
            auto [li, ri] = cudf::full_join(lk, rk, neq, ctx.stream, ctx.mr);
            return materialize_pair(
              *li, *ri, cudf::out_of_bounds_policy::NULLIFY, cudf::out_of_bounds_policy::NULLIFY);
          }
          case OutOfCoreJoinKind::LEFT_SEMI: {
            cudf::filtered_join fj{rk, neq, ctx.stream, ctx.mr};
            auto idx = fj.semi_join(lk, ctx.stream, ctx.mr);
            cudf::column_view const m{cudf::data_type{cudf::type_id::INT32},
                                      static_cast<cudf::size_type>(idx->size()),
                                      idx->data(),
                                      nullptr,
                                      0};
            return cudf::gather(
              left_tbl->view(), m, cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, ctx.mr);
          }
          case OutOfCoreJoinKind::LEFT_ANTI: {
            cudf::filtered_join fj{rk, neq, ctx.stream, ctx.mr};
            auto idx = fj.anti_join(lk, ctx.stream, ctx.mr);
            cudf::column_view const m{cudf::data_type{cudf::type_id::INT32},
                                      static_cast<cudf::size_type>(idx->size()),
                                      idx->data(),
                                      nullptr,
                                      0};
            return cudf::gather(
              left_tbl->view(), m, cudf::out_of_bounds_policy::DONT_CHECK, ctx.stream, ctx.mr);
          }
          default: JNI_FAIL("Unsupported join kind in StagePlanExecutor");
        }
      }

      case Kind::AGGREGATE: {
        JNI_EXPECTS(node.inputs.size() == 1, "AGGREGATE expects 1 input", std::invalid_argument);
        if (spill_scope != nullptr &&
            (node.force_out_of_core || prefers_streaming_batches(*node.inputs[0]))) {
          auto ids = eval_spilled_batches(*node.inputs[0]);
          std::vector<SpillBatchId> out_ids =
            node.distinct_measures.empty()
              ? out_of_core_hash_aggregate(
                  *spill_scope, std::move(ids), node.group_keys, node.aggregates)
              : out_of_core_multi_distinct(*spill_scope,
                                           std::move(ids),
                                           node.group_keys,
                                           node.distinct_measures,
                                           node.aggregates);
          result.metrics.last_agg_engine = AggEngineChoice::OUT_OF_CORE_CUCASCADE;
          ++result.metrics.out_of_core_agg_hits;
          return concat_spilled_batches(*spill_scope, out_ids);
        }

        auto child = eval_table(*node.inputs[0]);
        bool const must_spill =
          spill_scope != nullptr &&
          (node.force_out_of_core || !node.distinct_measures.empty() ||
           child->alloc_size() > in_core_budget);

        if (!must_spill && node.enable_streaming_pre_agg && node.distinct_measures.empty()) {
          if (auto fast =
                try_streaming_pre_agg_reduce(child->view(), node.group_keys, node.aggregates, ctx)) {
            result.metrics.last_agg_engine = AggEngineChoice::STREAMING_PRE_AGG;
            ++result.metrics.streaming_pre_agg_hits;
            return fast;
          }
        }

        JNI_EXPECTS(spill_scope != nullptr,
                    "Out-of-core or general multi-distinct AGGREGATE requires a CuCascadeSpillPool",
                    std::invalid_argument);
        auto ids = spill_scope->put_chunked(std::move(child));
        std::vector<SpillBatchId> out_ids =
          node.distinct_measures.empty()
            ? out_of_core_hash_aggregate(
                *spill_scope, std::move(ids), node.group_keys, node.aggregates)
            : out_of_core_multi_distinct(*spill_scope,
                                         std::move(ids),
                                         node.group_keys,
                                         node.distinct_measures,
                                         node.aggregates);
        result.metrics.last_agg_engine =
          must_spill ? AggEngineChoice::OUT_OF_CORE_CUCASCADE : AggEngineChoice::IN_CORE_HASH;
        if (must_spill) { ++result.metrics.out_of_core_agg_hits; }
        return concat_spilled_batches(*spill_scope, out_ids);
      }

      case Kind::ROLLUP_EXPAND: {
        JNI_EXPECTS(node.inputs.size() == 1 && spill_scope != nullptr,
                    "ROLLUP_EXPAND requires 1 input and an active CuCascadeSpillPool",
                    std::invalid_argument);
        auto child   = eval_table(*node.inputs[0]);
        auto ids     = spill_scope->put_chunked(std::move(child));
        auto out_ids = out_of_core_rollup_cube(*spill_scope,
                                               std::move(ids),
                                               node.group_keys,
                                               node.aggregates,
                                               node.expand_mode,
                                               node.explicit_grouping_ids);
        return concat_spilled_batches(*spill_scope, out_ids);
      }

      case Kind::WINDOW_RANK: {
        JNI_EXPECTS(node.inputs.size() == 1 && spill_scope != nullptr,
                    "WINDOW_RANK requires 1 input and an active CuCascadeSpillPool",
                    std::invalid_argument);
        auto child = eval_table(*node.inputs[0]);
        auto ids   = spill_scope->put_chunked(std::move(child));
        OutOfCoreWindowRankSpec wspec{
          node.group_keys, node.order_keys, node.column_orders, node.null_precedence, node.rank_ops};
        auto out_ids = out_of_core_window_rank(*spill_scope, std::move(ids), wspec);
        return concat_spilled_batches(*spill_scope, out_ids);
      }

      case Kind::PARTIAL_RANK_MERGE: {
        JNI_EXPECTS(node.inputs.size() == 1, "PARTIAL_RANK_MERGE expects 1 input", std::invalid_argument);
        JNI_EXPECTS(!node.order_keys.empty(),
                    "PARTIAL_RANK_MERGE requires an order key",
                    std::invalid_argument);
        auto child = eval_table(*node.inputs[0]);
        PartialRankConfig pr_cfg{};
        pr_cfg.partition_key_indices = node.group_keys;
        pr_cfg.order_key_index       = node.order_keys[0];
        pr_cfg.ascending =
          node.column_orders.empty() || node.column_orders[0] == cudf::order::ASCENDING;
        pr_cfg.reject_ties              = node.reject_ties;
        pr_cfg.sort_output_by_partition = node.sort_winners;
        if (auto winners = select_partial_rank_winners(child->view(), pr_cfg, ctx.stream, ctx.mr)) {
          ++result.metrics.partial_rank_fastpath_hits;
          return winners;
        }
        JNI_EXPECTS(spill_scope != nullptr,
                    "PARTIAL_RANK_MERGE fallback requires CuCascadeSpillPool",
                    std::invalid_argument);
        cudf::size_type const orig_cols = child->num_columns();
        auto ids                        = spill_scope->put_chunked(std::move(child));
        OutOfCoreWindowRankSpec wspec{node.group_keys,
                                      node.order_keys,
                                      node.column_orders,
                                      node.null_precedence,
                                      {node.reject_ties ? OutOfCoreRankKind::RANK
                                                        : OutOfCoreRankKind::ROW_NUMBER}};
        auto ranked = concat_spilled_batches(
          *spill_scope, out_of_core_window_rank(*spill_scope, std::move(ids), wspec));
        cudf::numeric_scalar<int32_t> one{1, true, ctx.stream, ctx.mr};
        auto keep = cudf::binary_operation(ranked->view().column(orig_cols),
                                           one,
                                           cudf::binary_operator::LESS_EQUAL,
                                           cudf::data_type{cudf::type_id::BOOL8},
                                           ctx.stream,
                                           ctx.mr);
        std::vector<cudf::size_type> keep_cols(static_cast<std::size_t>(orig_cols));
        std::iota(keep_cols.begin(), keep_cols.end(), 0);
        return cudf::apply_retention_mask(
          ranked->view().select(keep_cols), keep->view(), ctx.stream, ctx.mr);
      }

      case Kind::DENSE_RANK: {
        JNI_EXPECTS(node.inputs.size() == 1, "DENSE_RANK expects 1 input", std::invalid_argument);
        auto child = eval_table(*node.inputs[0]);
        if (node.group_keys.size() == 1 && !node.order_keys.empty() &&
            node.dense_low_key <= node.dense_high_key) {
          std::vector<cudf::column_view> key_views{child->view().column(node.group_keys[0])};
          std::vector<cudf::order> ords{cudf::order::ASCENDING};
          std::vector<cudf::null_order> nuls{cudf::null_order::BEFORE};
          for (std::size_t i = 0; i < node.order_keys.size(); ++i) {
            key_views.push_back(child->view().column(node.order_keys[i]));
            ords.push_back(
              i < node.column_orders.size() ? node.column_orders[i] : cudf::order::ASCENDING);
            nuls.push_back(
              i < node.null_precedence.size() ? node.null_precedence[i] : cudf::null_order::BEFORE);
          }
          if (auto idx = dense_rank_first_indices(
                key_views, ords, nuls, node.dense_low_key, node.dense_high_key, ctx.stream, ctx.mr)) {
            int64_t singleton_hits = 0;
            ++result.metrics.dense_rank_fastpath_hits;
            return gather_rank_winners(
              child->view(), idx->view(), singleton_hits, ctx.stream, ctx.mr);
          }
        }
        JNI_EXPECTS(spill_scope != nullptr,
                    "DENSE_RANK fallback requires CuCascadeSpillPool",
                    std::invalid_argument);
        cudf::size_type const orig_cols = child->num_columns();
        auto ids                        = spill_scope->put_chunked(std::move(child));
        OutOfCoreWindowRankSpec wspec{node.group_keys,
                                      node.order_keys,
                                      node.column_orders,
                                      node.null_precedence,
                                      {OutOfCoreRankKind::ROW_NUMBER}};
        auto ranked = concat_spilled_batches(
          *spill_scope, out_of_core_window_rank(*spill_scope, std::move(ids), wspec));
        cudf::numeric_scalar<int32_t> one{1, true, ctx.stream, ctx.mr};
        auto keep = cudf::binary_operation(ranked->view().column(orig_cols),
                                           one,
                                           cudf::binary_operator::EQUAL,
                                           cudf::data_type{cudf::type_id::BOOL8},
                                           ctx.stream,
                                           ctx.mr);
        std::vector<cudf::size_type> keep_cols(static_cast<std::size_t>(orig_cols));
        std::iota(keep_cols.begin(), keep_cols.end(), 0);
        return cudf::apply_retention_mask(
          ranked->view().select(keep_cols), keep->view(), ctx.stream, ctx.mr);
      }

      case Kind::EXTERNAL_SORT: {
        JNI_EXPECTS(node.inputs.size() == 1 && spill_scope != nullptr,
                    "EXTERNAL_SORT requires 1 input and an active CuCascadeSpillPool",
                    std::invalid_argument);
        auto child = eval_table(*node.inputs[0]);
        auto ids   = spill_scope->put_chunked(std::move(child));
        OutOfCoreSortSpec sspec{
          node.order_keys, node.column_orders, node.null_precedence, node.top_k_limit};
        auto out_ids = out_of_core_external_sort(*spill_scope, std::move(ids), sspec);
        return concat_spilled_batches(*spill_scope, out_ids);
      }

      case Kind::PUSH_CONCAT_SHUFFLE_SINK: {
        JNI_EXPECTS(node.inputs.size() == 1,
                    "PUSH_CONCAT_SHUFFLE_SINK expects 1 input",
                    std::invalid_argument);
        JNI_EXPECTS(node.shuffle_partitions > 0,
                    "shuffle_partitions must be positive",
                    std::invalid_argument);
        auto child                 = eval_table(*node.inputs[0]);
        cudf::size_type const rows = child->num_rows();
        result.metrics.rows_out    = static_cast<uint64_t>(rows);

        std::vector<PushConcatSlabBuilder> builders{};
        builders.reserve(static_cast<std::size_t>(node.shuffle_partitions));
        std::size_t const clamped_slab = std::clamp<std::size_t>(
          node.target_slab_bytes, kMinPushConcatSlabBytes, kMaxPushConcatSlabBytes);
        for (int32_t p = 0; p < node.shuffle_partitions; ++p) {
          builders.emplace_back(clamped_slab);
        }

        if (rows > 0) {
          auto [partitioned, offsets] = cudf::hash_partition(child->view(),
                                                             child->view().select(node.group_keys),
                                                             node.shuffle_partitions,
                                                             cudf::hash_id::HASH_MURMUR3,
                                                             9'137U,
                                                             ctx.stream,
                                                             ctx.mr);
          offsets.push_back(rows);
          for (int32_t p = 0; p < node.shuffle_partitions; ++p) {
            auto const start = offsets[static_cast<std::size_t>(p)];
            auto const end   = offsets[static_cast<std::size_t>(p + 1)];
            if (start == end) { continue; }
            auto part_view = cudf::slice(partitioned->view(), {start, end}, ctx.stream).front();
            auto frame     = encode_partition_table_frame(part_view, ctx.stream);
            builders[static_cast<std::size_t>(p)].append_block(
              frame, static_cast<uint32_t>(end - start));
          }
        }

        result.shuffle_partition_slabs.resize(static_cast<std::size_t>(node.shuffle_partitions));
        for (int32_t p = 0; p < node.shuffle_partitions; ++p) {
          result.shuffle_partition_slabs[static_cast<std::size_t>(p)] =
            builders[static_cast<std::size_t>(p)].finish();
        }
        return child;
      }

      case Kind::NESTED_PARQUET_SINK: {
        JNI_EXPECTS(node.inputs.size() == 1,
                    "NESTED_PARQUET_SINK expects 1 input",
                    std::invalid_argument);
        auto child              = eval_table(*node.inputs[0]);
        result.metrics.rows_out = static_cast<uint64_t>(child->num_rows());
        if (node.sink_path.empty()) {
          NestedColumnarSink sink{&result.sink_bytes, node.sink_options, ctx};
          sink.write(child->view());
          result.nested_sink_stats = sink.close();
        } else {
          NestedColumnarSink sink{node.sink_path, node.sink_options, ctx};
          sink.write(child->view());
          result.nested_sink_stats = sink.close();
        }
        return child;
      }

      default: JNI_FAIL("Unsupported StagePlanNodeKind");
    }
  }
};

}  // namespace

std::vector<uint8_t> serialize_stage_plan_binary(StagePlanNode const& root)
{
  SRJ_FUNC_RANGE();
  BinaryWriter w{};
  w.pod<uint32_t>(kBinaryPlanMagic);
  w.pod<uint32_t>(kBinaryPlanVersion);
  w.node(root);
  return w.finish();
}

StagePlanNodePtr deserialize_stage_plan_binary(std::span<uint8_t const> bytes)
{
  SRJ_FUNC_RANGE();
  BinaryReader r{bytes};
  uint32_t const magic = r.pod<uint32_t>();
  uint32_t const ver   = r.pod<uint32_t>();
  JNI_EXPECTS(magic == kBinaryPlanMagic && ver == kBinaryPlanVersion,
              "Invalid StagePlan binary header magic or version",
              std::invalid_argument);
  auto out = r.node();
  JNI_EXPECTS(r.eof(), "Trailing unread bytes in StagePlan binary payload", std::invalid_argument);
  return out;
}

std::string serialize_stage_plan_json(StagePlanNode const& root)
{
  SRJ_FUNC_RANGE();
  std::ostringstream os{};
  write_node_json(os, root);
  return os.str();
}

StagePlanNodePtr parse_stage_plan_json(std::string_view json)
{
  SRJ_FUNC_RANGE();
  JNI_EXPECTS(!json.empty(), "Empty JSON stage plan", std::invalid_argument);
  JsonParser parser{json};
  return parse_node_json_val(parser.parse_root());
}

StageExecutionResult StagePlanExecutor::execute(StagePlanNode const& root,
                                                std::span<cudf::table_view const> inputs,
                                                ExecContext& ctx,
                                                CuCascadeSpillPool* spill_pool,
                                                std::size_t in_core_budget_bytes)
{
  SRJ_FUNC_RANGE();
  auto const t0 = std::chrono::steady_clock::now();
  StageExecutionResult res{};

  std::unique_ptr<CuCascadeSpillPool> ephemeral_pool{};
  std::string ephemeral_dir{};
  if (spill_pool == nullptr && CuCascadeSpillPool::is_cucascade_enabled()) {
    // Provide a lightweight automatic spill pool when a stage executes operators (Sort / Window /
    // Rollup / Multi-Distinct) without an externally supplied CuCascadeSpillPool!
    bool const needs_pool =
      (root.kind == StagePlanNodeKind::EXTERNAL_SORT ||
       root.kind == StagePlanNodeKind::WINDOW_RANK ||
       root.kind == StagePlanNodeKind::ROLLUP_EXPAND ||
       root.kind == StagePlanNodeKind::AGGREGATE ||
       root.kind == StagePlanNodeKind::PARTIAL_RANK_MERGE ||
       root.kind == StagePlanNodeKind::DENSE_RANK || root.force_out_of_core);
    if (needs_pool) {
      auto const tmp_base = std::filesystem::temp_directory_path();
      std::string tmpl    = (tmp_base / "cudf_spark_stage_XXXXXX").string();
      if (char* created = ::mkdtemp(tmpl.data())) {
        ephemeral_dir = created;
        CuCascadePoolConfig pcfg{};
        pcfg.device_id           = 0;
        pcfg.gpu_capacity_bytes  = 256ULL * 1'048'576ULL;
        pcfg.host_capacity_bytes = 128ULL * 1'048'576ULL;
        pcfg.concurrent_slots    = 1;
        pcfg.spill_directory     = ephemeral_dir;
        ephemeral_pool           = std::make_unique<CuCascadeSpillPool>(pcfg);
        spill_pool               = ephemeral_pool.get();
      }
    }
  }

  std::size_t const resolved_budget =
    in_core_budget_bytes > 0
      ? in_core_budget_bytes
      : (spill_pool != nullptr ? spill_pool->gpu_high_bytes()
                               : std::numeric_limits<std::size_t>::max());

  if (spill_pool != nullptr) {
    // Materialize the final output table on the caller's original `ctx.mr` after `SpillTaskScope`
    // exits so `SpillTaskScope`'s reservation resets to 0 allocated bytes on exit!
    auto const caller_mr = ctx.mr;
    std::unique_ptr<cudf::table> scoped_out{};
    {
      SpillTaskScope scope{*spill_pool, ctx};
      DagRunner runner{inputs, ctx, &scope, resolved_budget, res};
      auto inner_tbl = runner.eval_table(root);
      if (inner_tbl) {
        scoped_out = std::make_unique<cudf::table>(inner_tbl->view(), ctx.stream, caller_mr);
      }
    }
    res.output_table = std::move(scoped_out);
  } else {
    DagRunner runner{inputs, ctx, nullptr, resolved_budget, res};
    res.output_table = runner.eval_table(root);
  }

  if (ephemeral_pool) {
    ephemeral_pool.reset();
    std::error_code ec{};
    std::filesystem::remove_all(ephemeral_dir, ec);
  }

  if (res.output_table && res.metrics.rows_out == 0) {
    res.metrics.rows_out = static_cast<uint64_t>(res.output_table->num_rows());
  }
  res.metrics.elapsed_us = static_cast<uint64_t>(
    std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0)
      .count());
  if (ctx.telemetry != nullptr) {
    ctx.telemetry->rows_in += res.metrics.rows_in;
    ctx.telemetry->rows_out += res.metrics.rows_out;
  }
  return res;
}

StageExecutionResult StagePlanExecutor::execute_binary(std::span<uint8_t const> plan_bytes,
                                                       std::span<cudf::table_view const> inputs,
                                                       ExecContext& ctx,
                                                       CuCascadeSpillPool* spill_pool,
                                                       std::size_t in_core_budget_bytes)
{
  SRJ_FUNC_RANGE();
  auto root = deserialize_stage_plan_binary(plan_bytes);
  return execute(*root, inputs, ctx, spill_pool, in_core_budget_bytes);
}

StageExecutionResult StagePlanExecutor::execute_json(std::string_view plan_json,
                                                     std::span<cudf::table_view const> inputs,
                                                     ExecContext& ctx,
                                                     CuCascadeSpillPool* spill_pool,
                                                     std::size_t in_core_budget_bytes)
{
  SRJ_FUNC_RANGE();
  auto root = parse_stage_plan_json(plan_json);
  return execute(*root, inputs, ctx, spill_pool, in_core_budget_bytes);
}

}  // namespace cudf_spark

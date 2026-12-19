/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "extended_expression.pb.h"
#include "program.hpp"

#include <cudf_spark/json_path.hpp>

#include <algorithm>
#include <bit>
#include <map>
#include <tuple>

namespace cudf_spark::expr {
namespace {
void require(bool ok)
{
  if (!ok) throw std::invalid_argument("Unsupported or malformed Substrait expression");
}
struct Function {
  std::string_view name;
  int op, arity;
};
constexpr Function SparkFunctionRegistry[] = {{"add", Add, 2},
                                              {"subtract", Sub, 2},
                                              {"multiply", Mul, 2},
                                              {"divide", Div, 2},
                                              {"remainder", Rem, 2},
                                              {"bitwise_and", BitAnd, 2},
                                              {"bitwise_or", BitOr, 2},
                                              {"bitwise_xor", BitXor, 2},
                                              {"bitwise_not", BitNot, 1},
                                              {"equal", Equal, 2},
                                              {"lt", Less, 2},
                                              {"gt", Greater, 2},
                                              {"is_null", IsNull, 1},
                                              {"is_nan", IsNan, 1},
                                              {"not", Not, 1},
                                              {"and", LogicalAnd, 2},
                                              {"or", LogicalOr, 2},
                                              {"negate", Negate, 1},
                                              {"abs", Abs, 1},
                                              {"like", Like, 2},
                                              {"concat", Concat, 2},
                                              {"date_format", DateFormat, 2},
                                              {"to_date", ToDate, 1},
                                              {"make_decimal", MakeDecimal, 1},
                                              {"round", Round, 2},
                                              {"bround", BRound, 2},
                                              {"coalesce", Coalesce, 2},
                                              {"reverse", Reverse, 1},
                                              {"char_length", Length, 1},
                                              {"cast", ScalarCast, 1},
                                              {"get_json_object", None, 2}};
int type(wire::Type const& t)
{
  switch (t.kind_case()) {
#define PRIMITIVE(Case, field, kind) \
  case wire::Type::k##Case: require(!t.field().variation()); return kind
    PRIMITIVE(Boolean, boolean, Bool);
    PRIMITIVE(I8, i8, I8);
    PRIMITIVE(I16, i16, I16);
    PRIMITIVE(I32, i32, I32);
    PRIMITIVE(I64, i64, I64);
    PRIMITIVE(Fp32, fp32, F32);
    PRIMITIVE(Fp64, fp64, F64);
    PRIMITIVE(Text, text, Text);
    PRIMITIVE(Date, date, Date);
    case wire::Type::kTimestamp:
      require(t.timestamp().precision() == 6 && !t.timestamp().variation());
      return Timestamp;
    case wire::Type::kTimestampTz:
      require(t.timestamp_tz().precision() == 6 && !t.timestamp_tz().variation());
      return TimestampTZ;
    case wire::Type::kDecimal: {
      auto const& d = t.decimal();
      require(!d.variation() && d.precision() >= 1 && d.precision() <= 38 && d.scale() >= -38 &&
              d.scale() <= d.precision());
      return (d.precision() << 8) | (d.scale() + 38);
    }
#undef PRIMITIVE
    default: throw std::invalid_argument("Unsupported Substrait type");
  }
}
struct Builder {
  Program result;
  Plan& plan = result.plan;
  std::map<unsigned, std::string> functions;
  int mode;
  int guard = -1;
  int intern(ExprIR node, std::string zone = {})
  {
    node.guard = guard;
    auto key   = [](ExprIR const& n) {
      return std::tie(n.kind, n.op, n.type, n.source, n.mode, n.guard, n.a, n.b, n.c, n.imm);
    };
    for (int i = 0; i < plan.count; ++i)
      if (key(node) == key(plan.nodes[i]) && zone == result.zones[i]) return i;
    require(plan.count < max_nodes);
    result.ansi |= node.mode == Ansi;
    result.zones.push_back(std::move(zone));
    plan.nodes[plan.count] = node;
    return plan.count++;
  }
  int kind(int id) const { return plan.nodes[id].type; }
  int literal(wire::Literal const& l)
  {
    int t;
    long long x = 0;
    switch (l.value_case()) {
      case wire::Literal::kBoolean:
        t = Bool;
        x = l.boolean();
        break;
      case wire::Literal::kI8:
        t = I8;
        x = l.i8();
        require(x >= -128 && x <= 127);
        break;
      case wire::Literal::kI16:
        t = I16;
        x = l.i16();
        require(x >= -32768 && x <= 32767);
        break;
      case wire::Literal::kI32:
        t = I32;
        x = l.i32();
        break;
      case wire::Literal::kI64:
        t = I64;
        x = l.i64();
        break;
      case wire::Literal::kFp32:
        t = F32;
        x = std::bit_cast<int>(l.fp32());
        break;
      case wire::Literal::kFp64:
        t = F64;
        x = std::bit_cast<long long>(l.fp64());
        break;
      case wire::Literal::kDate:
        t = Date;
        x = l.date();
        break;
      case wire::Literal::kDecimal: {
        // Literal immediates are signed 64-bit. A wider declared precision
        // is fine if the 16-byte little-endian value is sign-extended.
        auto const& d = l.decimal();
        require(d.value().size() == 16);
        uint64_t bits = 0;
        for (int i = 0; i < 8; ++i)
          bits |= uint64_t(uint8_t(d.value()[i])) << (8 * i);
        x = std::bit_cast<long long>(bits);
        for (int i = 8; i < 16; ++i)
          require(uint8_t(d.value()[i]) == (x < 0 ? 255 : 0));
        wire::Type declared;
        declared.mutable_decimal()->set_precision(d.precision());
        declared.mutable_decimal()->set_scale(d.scale());
        t = type(declared);
        if (d.precision() <= 18) {
          long long limit = 1;
          for (int i = 0; i < d.precision(); ++i)
            limit *= 10;
          require(x > -limit && x < limit);
        }
        break;
      }
      case wire::Literal::kNullValue:
        t = type(l.null_value());
        require(t != Text);
        break;
      default: throw std::invalid_argument("Unsupported literal");
    }
    return intern({Literal, None, t, 0, 0, 0, !l.has_null_value(), 0, 0, x});
  }
  int call(wire::Call const& f)
  {
    auto it = functions.find(f.function_reference());
    require(it != functions.end());
    auto func = std::find_if(std::begin(SparkFunctionRegistry),
                             std::end(SparkFunctionRegistry),
                             [&](auto entry) { return entry.name == it->second; });
    require(func != std::end(SparkFunctionRegistry) && f.arguments_size() == func->arity);
    int m = mode;
    std::string zone;
    for (auto const& opt : f.options()) {
      require(opt.preference_size() == 1);
      auto const& v = opt.preference(0);
      if (opt.name() == "eval_mode") {
        require(v == "ANSI" || v == "LEGACY" || v == "TRY");
        m = v == "ANSI" ? Ansi : v == "TRY" ? Try : Legacy;
      } else {
        require(opt.name() == "timezone" && !v.empty());
        zone = v;
      }
    }
    int a = lower(f.arguments(0).value()), t = kind(a), op = func->op;
    if (op >= Like) {
      require(guard == -1 && plan.nodes[a].kind == Input);
      int b = 0, out = Text;
      if (op == Round || op == BRound) {
        auto const& places = f.arguments(1).value().literal();
        require(places.has_i32() && ((t >= I8 && t <= F64) || t > TimestampTZ));
        b   = places.i32();
        out = t;
        if (t > TimestampTZ && f.has_output_type()) {
          out = type(f.output_type());
          require(out > TimestampTZ);
        }
      }
      if (op == Coalesce) {
        b = lower(f.arguments(1).value());
        require(plan.nodes[b].kind == Input && kind(b) == t && (t <= Text || t > TimestampTZ));
        out = t;
      }
      if (op == Reverse || op == Length) {
        require(t == Text);
        out = op == Length ? I32 : Text;
      }
      if (op == ScalarCast) {
        require(f.has_output_type());
        out = type(f.output_type());
        require((t >= I8 && t <= Text) || t > TimestampTZ);
        require((out >= I8 && out <= Text) || out > TimestampTZ);
      }
      if (op == Like || op == DateFormat) {
        auto const& value = f.arguments(1).value().literal();
        require(value.has_text());
        b = result.paths.size();
        result.paths.push_back(value.text());
      }
      if (op == Like) {
        require(t == Text);
        out = Bool;
      }
      if (op == Concat) {
        b = lower(f.arguments(1).value());
        require(t == Text && kind(b) == Text && plan.nodes[b].kind == Input);
      }
      if (op == DateFormat || op == ToDate) {
        require(t >= Date && t <= TimestampTZ);
        if (zone.empty()) zone = "UTC";
        if (op == ToDate) out = Date;
      }
      if (op == MakeDecimal) {
        require(t >= I8 && t <= I64 && f.has_output_type());
        out = type(f.output_type());
        require(out > TimestampTZ);
      }
      require(!f.has_output_type() || type(f.output_type()) == out);
      return intern({func->arity == 1 ? Unary : Binary, op, out, t, m, 0, a, b, 0, 0}, zone);
    }
    if (op == None) {
      auto const& l = f.arguments(1).value().literal();
      require(t == Text && plan.nodes[a].kind == Input && guard == -1 && l.has_text() &&
              (!f.has_output_type() || type(f.output_type()) == Text));
      auto parsed = cudf_spark_jni::inspect_json_path(l.text());
      require(parsed.status == cudf_spark_jni::json_path_status::OK);
      auto& paths = result.paths;
      auto idx    = std::find(paths.begin(), paths.end(), l.text()) - paths.begin();
      if (size_t(idx) == paths.size()) paths.push_back(l.text());
      return intern({Json, None, Text, t, m, 0, a, int(idx), 0, 0}, zone);
    }
    int b = func->arity == 2 ? lower(f.arguments(1).value()) : 0;
    bool comparison = op == Equal || op == Greater || op == Less;
    bool same_scale = comparison && t > TimestampTZ && kind(b) > TimestampTZ &&
                      (t & 255) == (kind(b) & 255);
    require(t != Text && (func->arity == 1 || t == kind(b) || same_scale));
    require(t < Text || t > TimestampTZ || (t == Date && (comparison || op == IsNull)));
    if (t > TimestampTZ)
      require(op == Add || op == Sub || op == Equal || op == Greater || op == Less ||
              op == IsNull || op == Abs || op == Negate);
    if (op == Not || op == LogicalAnd || op == LogicalOr)
      require(t == Bool);
    else if (op == IsNan)
      require(t == F32 || t == F64);
    else if (op != IsNull && op != Equal)
      require(t != Bool);
    if (op == BitAnd || op == BitOr || op == BitXor || op == BitNot || op == Rem) require(t <= I64);
    int out = (op >= Equal && op <= Not) ? Bool : t;
    require(!f.has_output_type() || type(f.output_type()) == out);
    return intern({func->arity == 1 ? Unary : Binary, op, out, t, m, 0, a, b, 0, 0}, zone);
  }
  template <class Branch>
  int branch(Branch const& e, int match = -1)
  {
    constexpr bool sw = std::is_same_v<Branch, wire::Switch>;
    require(e.ifs_size() > 0 && e.has_otherwise());
    auto parent = guard;
    std::vector<std::tuple<int, int, int>> clauses;
    for (auto const& clause : e.ifs()) {
      int cond;
      if constexpr (sw) {
        int key = literal(clause.condition());
        require(kind(match) == kind(key));
        cond = intern({Binary, Equal, Bool, kind(key), 0, 0, match, key, 0, 0});
      } else
        cond = lower(clause.condition());
      require(kind(cond) == Bool);
      int outer = guard;
      guard     = intern({Guard, None, Bool, 0, 0, 0, cond, 0, 0, 0});
      clauses.emplace_back(outer, cond, lower(clause.then()));
      guard = outer;
      guard = intern({Guard, None, Bool, 0, 0, 0, cond, 1, 0, 0});
    }
    int tail = lower(e.otherwise());
    for (auto it = clauses.rbegin(); it != clauses.rend(); ++it) {
      auto [outer, cond, yes] = *it;
      guard                   = outer;
      require(kind(yes) == kind(tail) && kind(tail) != Text);
      tail = intern({sw ? Switch : IfThen, None, kind(tail), 0, 0, 0, cond, yes, tail, 0});
    }
    guard = parent;
    return tail;
  }
  int lower(wire::Expression const& e)
  {
    if (e.has_selection()) {
      auto const& s = e.selection();
      auto const& f = s.direct_reference().struct_field();
      require(s.has_root_reference() && s.direct_reference().has_struct_field() && !f.has_child() &&
              f.field() >= 0 && size_t(f.field()) < result.fields.size());
      return intern({Input, None, result.fields[f.field()], 0, 0, 0, f.field(), 0, 0, 0});
    }
    if (e.has_literal()) return literal(e.literal());
    if (e.has_scalar_function()) return call(e.scalar_function());
    if (e.has_if_then()) return branch(e.if_then());
    if (e.has_switch_expression())
      return branch(e.switch_expression(), lower(e.switch_expression().match()));
    if (e.has_cast()) {
      auto const& c = e.cast();
      int a = lower(c.input()), t = type(c.type()), m = c.failure_behavior();
      if (kind(a) == Text || t == Text || kind(a) > TimestampTZ || t > TimestampTZ) {
        require(guard == -1 && plan.nodes[a].kind == Input && m >= 0 && m <= 2);
        require((kind(a) >= I8 && kind(a) <= Text) || kind(a) > TimestampTZ);
        require((t >= I8 && t <= Text) || t > TimestampTZ);
        return intern({Cast,
                       ScalarCast,
                       t,
                       kind(a),
                       m == 1   ? Try
                       : m == 2 ? Ansi
                                : mode,
                       0,
                       a,
                       0,
                       0,
                       0});
      }
      require(kind(a) > Bool && t > Bool && kind(a) < Text && t < Text && m >= 0 && m <= 2);
      return intern({Cast, None, t, kind(a), m == 1 ? Try : m == 2 ? Ansi : mode, 0, a, 0, 0, 0});
    }
    throw std::invalid_argument("Unsupported expression");
  }
  Program build(std::string_view bytes, EvalMode default_mode)
  {
    mode = int(default_mode);
    wire::ExtendedExpression e;
    require(bytes.size() <= INT32_MAX && e.ParseFromArray(bytes.data(), bytes.size()) &&
            e.advanced_extensions().empty() && e.referred_expr_size() > 0 &&
            e.referred_expr_size() <= max_fields);
    for (auto const& d : e.extensions()) {
      auto const& f = d.extension_function();
      require(
        d.has_extension_function() &&
        functions.emplace(f.function_anchor(), f.name().substr(0, f.name().find(':'))).second);
    }
    for (auto const& t : e.base_schema().structure().types())
      result.fields.push_back(type(t));
    require(result.fields.size() <= max_fields);
    for (auto const& ref : e.referred_expr()) {
      int root         = lower(ref.expression());
      auto const& node = plan.nodes[root];
      bool projection  = node.kind == Json || node.op >= Like;
      require(projection || kind(root) < Text || kind(root) > TimestampTZ);
      require(!plan.outputs || projection == result.projections);
      result.projections         = projection;
      plan.roots[plan.outputs++] = root;
    }
    // Materialized projections must be roots. Do not silently evaluate a
    // nested host operation as an instruction in the numeric interpreter.
    for (int i = 0; i < plan.count; ++i) {
      auto const& n = plan.nodes[i];
      if (result.projections)
        require(n.kind == Input || n.kind == Json || n.op >= Like);
      else
        require(n.kind != Json && n.op < Like &&
                (n.type < Text || n.type == Date || n.type > TimestampTZ));
    }
    return std::move(result);
  }
};
}  // namespace
bool check_supported(std::string_view bytes)
{
  try {
    Builder{}.build(bytes, EvalMode::LEGACY);
    return true;
  } catch (std::invalid_argument const&) {
    return false;
  }
}
CompiledExpression compile(std::string_view bytes, Options options)
{
  auto p = std::make_shared<Program>(Builder{}.build(bytes, options.default_mode));
  bool hit =
    !options.cache_directory.empty() && !p->projections && specialize(*p, options.cache_directory);
  return {p, p->plan.count, hit};
}
}  // namespace cudf_spark::expr

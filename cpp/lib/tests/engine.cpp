/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "extended_expression.pb.h"

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/binaryop.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/expr/engine.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <random>

namespace {
using namespace cudf_spark;
using namespace cudf_spark::expr;
using E    = wire::Expression;
using Ints = cudf::test::fixed_width_column_wrapper<int>;
E field()
{
  E e;
  auto s = e.mutable_selection();
  s->mutable_root_reference();
  s->mutable_direct_reference()->mutable_struct_field()->set_field(0);
  return e;
}
E number(int i)
{
  E e;
  e.mutable_literal()->set_i32(i);
  return e;
}
E call(int id, E const& x, E const& y, std::string mode = "LEGACY")
{
  E e;
  auto f = e.mutable_scalar_function();
  f->set_function_reference(id);
  *f->add_arguments()->mutable_value() = x;
  *f->add_arguments()->mutable_value() = y;
  auto opt                             = f->add_options();
  opt->set_name("eval_mode");
  opt->add_preference(mode);
  opt = f->add_options();
  opt->set_name("timezone");
  opt->add_preference("UTC");
  return e;
}
std::string encode(std::vector<E> const& outputs, bool text = false)
{
  wire::ExtendedExpression e;
  auto t = e.mutable_base_schema()->mutable_structure()->add_types();
  if (text)
    t->mutable_text();
  else
    t->mutable_i32();
  int id = 0;
  for (auto name : {"add:i32_i32",
                    "multiply",
                    "equal",
                    "get_json_object",
                    "divide",
                    "subtract",
                    "bitwise_xor",
                    "is_nan",
                    "like",
                    "concat",
                    "date_format",
                    "round",
                    "bround",
                    "coalesce",
                    "reverse",
                    "char_length",
                    "cast"}) {
    auto f = e.add_extensions()->mutable_extension_function();
    f->set_function_anchor(id++);
    f->set_name(name);
  }
  for (auto const& expr : outputs)
    *e.add_referred_expr()->mutable_expression() = expr;
  return e.SerializeAsString();
}

struct Engine : cudf::test::BaseFixture {
  LogicalType type{LogicalKind::INT32};
  ExecTelemetry telemetry;
  ExecContext ctx;
  Options jit;
  Engine()
  {
    // Initialize the runtime context even when a benchmark runs in isolation.
    int device;
    CUDF_CUDA_TRY(cudaGetDevice(&device));
    CUDF_CUDA_TRY(cudaSetDevice(device));
    ctx.telemetry = &telemetry;
    jit.cache_directory =
      std::filesystem::current_path() / ("test-cache-" + std::to_string(std::random_device{}()));
    if (!std::filesystem::create_directory(jit.cache_directory))
      throw std::runtime_error("test cache collision");
  }
  ~Engine() override { std::filesystem::remove_all(jit.cache_directory); }
};
TEST_F(Engine, Reject)
{
  EXPECT_FALSE(check_supported("bad"));
  EXPECT_FALSE(check_supported(encode({call(42, field(), number(2))})));
  EXPECT_FALSE(check_supported(encode({call(0, field(), number(2), "bad")})));
  EXPECT_FALSE(check_supported(encode({call(0, field(), number(2))}, true)));
}
TEST_F(Engine, Dictionary)
{
  Ints keys{{3, INT32_MAX, 4}}, idx{{0, 1, 2, 1, 1}}, selection{{3, 1, 0, 2}}, flags{{5}};
  auto dict = ColumnHandle::from_dictionary(
    type, idx, std::make_shared<ColumnHandle>(ColumnHandle::from_flat(type, keys)));
  BatchView batch{5, {dict}, {{cudf::column_view(selection).data<int>(), 4}}};
  auto wire = encode({call(0, field(), number(1), "ANSI")});
  for (auto opts : {Options{}, jit}) {
    auto plan = compile(wire, opts);
    try {
      static_cast<void>(execute(plan, batch, ctx));
      FAIL();
    } catch (cudf_spark_jni::exception_with_row_index const& ex) {
      EXPECT_EQ(ex.get_row_index(), 1);
    }
    auto result = execute(plan, batch, ctx, {cudf::column_view(flags).head<unsigned>(), 5, false});
    Ints expected{{0, 0, 4, 5}, {0, 0, 1, 1}};
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.columns()[0].flat_view(), expected);
  }
  EXPECT_EQ(telemetry.dict_fastpath_hits, 4);
  auto attempt = execute(compile(encode({call(0, field(), number(1), "TRY")})), batch, ctx);
  Ints expected{{0, 0, 4, 5}, {0, 0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(attempt.columns()[0].flat_view(), expected);
}
TEST_F(Engine, BranchesAndCache)
{
  Ints base{{8, 0, 2, 4, 0}};
  BatchView batch{4, {ColumnHandle::from_flat(type, cudf::slice(base, {1, 5})[0])}};
  auto div = call(4, number(16), field(), "ANSI");
  E cond, sw;
  auto c                                       = cond.mutable_if_then()->add_ifs();
  *c->mutable_condition()                      = call(2, field(), number(0));
  *c->mutable_then()                           = number(7);
  *cond.mutable_if_then()->mutable_otherwise() = div;
  auto s                                       = sw.mutable_switch_expression();
  *s->mutable_match()                          = field();
  auto clause                                  = s->add_ifs();
  clause->mutable_condition()->set_i32(0);
  *clause->mutable_then() = number(7);
  *s->mutable_otherwise() = div;
  auto bytes              = encode({cond, sw, cond});
  ASSERT_TRUE(check_supported(bytes));
  auto simple = compile(bytes);
  EXPECT_EQ(simple.nodes, compile(encode({cond, sw})).nodes);
  auto cold = compile(bytes, jit);
  EXPECT_FALSE(cold.cache_hit);
  auto warm = compile(bytes, jit);
  EXPECT_TRUE(warm.cache_hit);
  Ints expected{{7, 8, 4, 7}};
  for (auto plan : {simple, cold, warm}) {
    auto out = execute(plan, batch, ctx);
    for (auto const& col : out.columns())
      CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(col.flat_view(), expected);
  }
}
TEST_F(Engine, Json)
{
  cudf::test::strings_column_wrapper data{"{\"a\":21,\"b\":\"x\"}", "{\"b\":\"y\"}", "{\"a\":7}"};
  BatchView batch{3, {ColumnHandle::from_flat({LogicalKind::STRING}, data)}};
  E a, b;
  a.mutable_literal()->set_text("$.a");
  b.mutable_literal()->set_text("$.b");
  auto out =
    execute(compile(encode({call(3, field(), a), call(3, field(), b), call(3, field(), a)}, true)),
            batch,
            ctx);
  cudf::test::strings_column_wrapper x{{"21", "", "7"}, {1, 0, 1}}, y{{"x", "y", ""}, {1, 1, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[0].flat_view(), x);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[1].flat_view(), y);
  EXPECT_EQ(out.columns()[0].flat_view().head(), out.columns()[2].flat_view().head());
  EXPECT_EQ(telemetry.kernel_launches, 1);
}

TEST_F(Engine, TenMillion)
{
  rmm::mr::cuda_async_memory_resource pool{0, 1024ULL << 20};
  ctx.mr             = pool;
  constexpr int rows = 10000000;
  cudf::numeric_scalar<int> initial(-5000000), k(3);
  auto input =
    ColumnHandle::from_owned_column(type, cudf::sequence(rows, initial, ctx.stream, ctx.mr));
  BatchView batch{rows, {input}};
  E tree              = field();
  constexpr int calls = 8;
  for (int i = 0; i < calls; ++i)
    tree = call(i % 2, tree, number(3));
  auto bytes    = encode({tree});
  auto plan     = compile(bytes, jit);
  auto baseline = [&] {
    ColumnHandle r = input;
    for (int i = 0; i < calls; ++i)
      r = ColumnHandle::from_owned_column(
        type,
        cudf::binary_operation(r.flat_view(),
                               k,
                               i % 2 ? cudf::binary_operator::MUL : cudf::binary_operator::ADD,
                               type.to_physical_cudf_type(),
                               ctx.stream,
                               ctx.mr));
    return r;
  };
  auto fused    = [&] { return execute(plan, batch, ctx); };
  auto expected = baseline();
  auto out      = fused();
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[0].flat_view(), expected.flat_view());
  auto time = [&](auto&& fn) {
    ctx.stream.sync();
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i)
      fn();
    ctx.stream.sync();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
             .count() /
           20;
  };
  double a = time(baseline), b = time(fused);
  std::cout << "10M INT32 8 calls " << a << " ms fused " << b << " ms speedup " << a / b << "x\n";
}
}  // namespace

// Compare floating-point payload bits, including the sign of zero.
static cudf::column_view bits(cudf::column_view c)
{
  auto id = c.type().id();
  if (id != cudf::type_id::FLOAT32 && id != cudf::type_id::FLOAT64) return c;
  auto t = id == cudf::type_id::FLOAT32 ? cudf::type_id::INT32 : cudf::type_id::INT64;
  return {cudf::data_type{t}, c.size(), c.head(), c.null_mask(), c.null_count(), c.offset()};
}

TEST_F(Engine, Widths)
{
  using Kind = LogicalKind;
  rmm::mr::cuda_async_memory_resource pool{0, 1024ULL << 20};
  ctx.mr             = pool;
  constexpr int rows = 10000000;
  auto source = cudf::sequence(rows + 1, cudf::numeric_scalar<int>(-5000000), ctx.stream, ctx.mr);
  for (LogicalType t : std::vector<LogicalType>{{Kind::INT8},
                                                {Kind::INT16},
                                                {Kind::INT32},
                                                {Kind::INT64},
                                                {Kind::FLOAT32},
                                                {Kind::FLOAT64},
                                                {Kind::DECIMAL, true, false, 9, 0},
                                                {Kind::DECIMAL, true, false, 18, 0},
                                                {Kind::DECIMAL, true, false, 38, 0}}) {
    auto const dtype = t.to_physical_cudf_type();
    SCOPED_TRACE(int(dtype.id()));
    auto storage = cudf::cast(source->view(), dtype, ctx.stream, ctx.mr);
    auto input   = ColumnHandle::from_flat(t, cudf::slice(storage->view(), {1, rows + 1})[0]);
    BatchView batch{rows, {input}};
    E tree              = field();
    constexpr int calls = 8;
    for (int i = 0; i < calls; ++i)
      tree = call(i % 3 == 2 ? 5 : 0, tree, field());
    wire::ExtendedExpression e;
    ASSERT_TRUE(e.ParseFromString(encode({tree})));
    auto schema = e.mutable_base_schema()->mutable_structure()->mutable_types(0);
    switch (t.kind) {
      case Kind::INT8: schema->mutable_i8(); break;
      case Kind::INT16: schema->mutable_i16(); break;
      case Kind::INT32: break;
      case Kind::INT64: schema->mutable_i64(); break;
      case Kind::FLOAT32: schema->mutable_fp32(); break;
      case Kind::FLOAT64: schema->mutable_fp64(); break;
      case Kind::DECIMAL: schema->mutable_decimal()->set_precision(t.precision); break;
      default: FAIL();
    }
    auto bytes    = e.SerializeAsString();
    auto compiled = compile(bytes, jit);
    auto baseline = [&] {
      ColumnHandle r = input;
      for (int i = 0; i < calls; ++i)
        r = ColumnHandle::from_owned_column(
          t,
          cudf::binary_operation(
            r.flat_view(),
            input.flat_view(),
            i % 3 == 2 ? cudf::binary_operator::SUB : cudf::binary_operator::ADD,
            dtype,
            ctx.stream,
            ctx.mr));
      return r;
    };
    auto fused    = [&] { return execute(compiled, batch, ctx); };
    auto expected = baseline();
    auto actual   = fused();
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(bits(actual.columns()[0].flat_view()),
                                        bits(expected.flat_view()));
    auto interpreted = execute(compile(bytes), batch, ctx);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(bits(interpreted.columns()[0].flat_view()),
                                        bits(expected.flat_view()));
    auto measure = [&](auto fn) {
      ctx.stream.sync();
      auto start = std::chrono::steady_clock::now();
      for (int i = 0; i < 5; ++i)
        fn();
      ctx.stream.sync();
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
               .count() /
             5;
    };
    std::array<double, 21> baseline_ms, fused_ms;
    for (size_t i = 0; i < baseline_ms.size(); ++i) {
      baseline_ms[i] = measure(baseline);
      fused_ms[i]    = measure(fused);
    }
    std::sort(baseline_ms.begin(), baseline_ms.end());
    std::sort(fused_ms.begin(), fused_ms.end());
    double a = baseline_ms[10], b = fused_ms[10];
    std::cout << "10M " << cudf::type_to_name(dtype) << " 8 calls " << a << " ms fused " << b
              << " ms speedup " << a / b << "x\n";
  }
}

TEST_F(Engine, PredicatesAndBitwise)
{
  E predicate;
  auto f = predicate.mutable_scalar_function();
  f->set_function_reference(7);
  *f->add_arguments()->mutable_value() = field();
  wire::ExtendedExpression e;
  ASSERT_TRUE(e.ParseFromString(encode({predicate})));
  e.mutable_base_schema()->mutable_structure()->mutable_types(0)->mutable_fp32();
  cudf::test::fixed_width_column_wrapper<float> values{{0.f, NAN, 1.f, NAN}, {1, 1, 1, 0}};
  BatchView batch{4, {ColumnHandle::from_flat({LogicalKind::FLOAT32}, values)}};
  cudf::test::fixed_width_column_wrapper<bool> expected{false, true, false, false};
  auto scalar =
    ColumnHandle::from_constant(type, std::make_shared<cudf::numeric_scalar<int>>(12), 4);
  Ints bits_expected{{9, 9, 9, 9}};
  for (auto opts : {Options{}, jit}) {
    auto result = execute(compile(e.SerializeAsString(), opts), batch, ctx);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.columns()[0].flat_view(), expected);
    auto bitwise =
      execute(compile(encode({call(6, field(), number(5))}), opts), BatchView{4, {scalar}}, ctx);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(bitwise.columns()[0].flat_view(), bits_expected);
  }
}

TEST_F(Engine, ScalarProjections)
{
  cudf::test::strings_column_wrapper values{"7", "bad", "16", "overflow"};
  Ints selection{{3, 1, 2, 0}}, flags{{5}};
  BatchView batch{4,
                  {ColumnHandle::from_flat({LogicalKind::STRING}, values)},
                  {{cudf::column_view(selection).data<int>(), 4}}};
  E cast, pattern;
  pattern.mutable_literal()->set_text("1_");
  auto c = cast.mutable_cast();
  c->mutable_type()->mutable_i8();
  *c->mutable_input() = field();
  c->set_failure_behavior(2);
  auto compiled =
    compile(encode({cast, call(8, field(), pattern), call(9, field(), field())}, true));
  try {
    static_cast<void>(execute(compiled, batch, ctx));
    FAIL();
  } catch (cudf_spark_jni::exception_with_row_index const& ex) {
    EXPECT_EQ(ex.get_row_index(), 1);
  }
  auto out = execute(compiled, batch, ctx, {cudf::column_view(flags).head<unsigned>(), 4, false});
  cudf::test::fixed_width_column_wrapper<int8_t> nums{{0, 0, 16, 7}, {0, 0, 1, 1}};
  cudf::test::fixed_width_column_wrapper<bool> matches{{0, 0, 1, 0}, {0, 0, 1, 1}};
  cudf::test::strings_column_wrapper concat{{"", "", "1616", "77"}, {0, 0, 1, 1}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[0].flat_view(), nums);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[1].flat_view(), matches);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[2].flat_view(), concat);
}

TEST_F(Engine, ScalarRegistry)
{
  Ints values{25, -25, 35};
  BatchView numbers{3, {ColumnHandle::from_flat(type, values)}};
  auto rounded = execute(compile(encode({call(11, field(), number(-1)),
                                         call(12, field(), number(-1))})), numbers, ctx);
  Ints half_up{30, -30, 40}, half_even{20, -20, 40};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(rounded.columns()[0].flat_view(), half_up);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(rounded.columns()[1].flat_view(), half_even);
  EXPECT_FALSE(check_supported(encode({call(11, field(), field())})));

  auto unary = [](int id) {
    E e;
    auto f = e.mutable_scalar_function();
    f->set_function_reference(id);
    *f->add_arguments()->mutable_value() = field();
    return e;
  };
  auto cast = unary(16);
  cast.mutable_scalar_function()->mutable_output_type()->mutable_i32();
  auto fallback = field();
  fallback.mutable_selection()->mutable_direct_reference()->mutable_struct_field()->set_field(1);
  wire::ExtendedExpression plan;
  ASSERT_TRUE(plan.ParseFromString(encode({unary(14), unary(15), cast, call(13, field(), fallback)},
                                          true)));
  plan.mutable_base_schema()->mutable_structure()->add_types()->mutable_text();
  cudf::test::strings_column_wrapper first{{"12", "éa", ""}, {1, 1, 0}}, second{"x", "y", "z"};
  LogicalType text{LogicalKind::STRING};
  BatchView strings{3, {ColumnHandle::from_flat(text, first), ColumnHandle::from_flat(text, second)}};
  auto out = execute(compile(plan.SerializeAsString()), strings, ctx);
  cudf::test::strings_column_wrapper reversed{{"21", "aé", ""}, {1, 1, 0}}, filled{"12", "éa", "z"};
  Ints lengths{{2, 2, 0}, {1, 1, 0}}, parsed{{12, 0, 0}, {1, 0, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[0].flat_view(), reversed);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[1].flat_view(), lengths);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[2].flat_view(), parsed);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[3].flat_view(), filled);
}

TEST_F(Engine, TimeZoneOption)
{
  E fmt;
  fmt.mutable_literal()->set_text("yyyy-MM-dd HH:mm");
  auto expr = call(10, field(), fmt);
  expr.mutable_scalar_function()->mutable_options(1)->set_preference(0, "America/Los_Angeles");
  wire::ExtendedExpression e;
  ASSERT_TRUE(e.ParseFromString(encode({expr})));
  e.mutable_base_schema()
    ->mutable_structure()
    ->mutable_types(0)
    ->mutable_timestamp_tz()
    ->set_precision(6);
  cudf::test::fixed_width_column_wrapper<cudf::timestamp_us> input{0LL};
  BatchView batch{1, {ColumnHandle::from_flat({LogicalKind::TIMESTAMP_LTZ}, input)}};
  auto out = execute(compile(e.SerializeAsString()), batch, ctx);
  cudf::test::strings_column_wrapper expected{"1969-12-31 16:00"};
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[0].flat_view(), expected);
}

TEST_F(Engine, FloatCast)
{
  E expr;
  auto c              = expr.mutable_cast();
  *c->mutable_input() = field();
  c->mutable_type()->mutable_i8();
  c->set_failure_behavior(1);
  wire::ExtendedExpression e;
  ASSERT_TRUE(e.ParseFromString(encode({expr})));
  e.mutable_base_schema()->mutable_structure()->mutable_types(0)->mutable_fp64();
  cudf::test::fixed_width_column_wrapper<double> values{
    double(NAN), double(INFINITY), -128.75, 127.99, 128.0};
  BatchView batch{5, {ColumnHandle::from_flat({LogicalKind::FLOAT64}, values)}};
  cudf::test::fixed_width_column_wrapper<int8_t> expected{{0, 0, -128, 127, 0}, {0, 0, 1, 1, 0}};
  for (auto opts : {Options{}, jit}) {
    auto result = execute(compile(e.SerializeAsString(), opts), batch, ctx);
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(result.columns()[0].flat_view(), expected);
  }
}

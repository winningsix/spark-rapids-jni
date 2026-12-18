/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cudf_test/base_fixture.hpp>
#include <cudf_test/column_utilities.hpp>
#include <cudf_test/column_wrapper.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>

#include <arrow/c/abi.h>
#include <cudf_spark/data/batch_view.hpp>
#include <cudf_spark/interop/arrow_device.hpp>

#include <chrono>

namespace {
using namespace cudf_spark;
using Ints = cudf::test::fixed_width_column_wrapper<int>;
using Kind = LogicalKind;
struct Core : cudf::test::BaseFixture {
  ExecContext ctx;
  LogicalType integer{Kind::INT32};
  ColumnHandle roundtrip(ColumnHandle const& input, std::string const& format)
  {
    ArrowDeviceArray a{};
    ArrowSchema s{};
    export_device(input, s, a, ctx);
    EXPECT_EQ(s.format, format);
    EXPECT_EQ(a.array.offset, input.flat_view().offset());
    auto result = import_device(s, a, ctx);
    EXPECT_FALSE(a.array.release);
    s.release(&s);
    return result;
  }
};

struct Loader : DeferredColumnLoader {
  ColumnHandle values;
  ColumnHandle load(cudf::device_span<int const> sel, ExecContext& ctx) override
  {
    EXPECT_EQ(sel.size(), 4);
    return values.materialize_flat(sel, ctx);
  }
};

TEST_F(Core, Compact)
{
  Ints base{{7, 11, 13, 15}}, indices{{0, 1, 0, 0}, {1, 1, 0, 1}}, keys{{30, 40}},
    sel{{2, 0, 1, 2}};
  auto slice = [](cudf::column_view v) { return cudf::slice(v, {1, 4})[0]; };
  auto flat  = ColumnHandle::from_flat(integer, slice(base));
  auto dict  = ColumnHandle::from_dictionary(
    integer,
    slice(indices),
    std::make_shared<ColumnHandle>(ColumnHandle::from_flat(integer, keys)));
  auto scalar =
    ColumnHandle::from_constant(integer, std::make_shared<cudf::numeric_scalar<int>>(9), 3);
  auto loader    = std::make_shared<Loader>();
  loader->values = flat;
  auto deferred  = ColumnHandle::from_deferred(integer, 3, loader);
  BatchView batch(3, {flat, dict, scalar, deferred}, {{cudf::column_view(sel).data<int>(), 4}});
  auto out = batch.compact(ctx);
  EXPECT_EQ(out.physical_base_rows(), 4);
  EXPECT_TRUE(out.selection().is_trivial());
  Ints first{{15, 11, 13, 15}, {1, 1, 1, 1}}, second{{30, 40, 0, 30}, {1, 1, 0, 1}},
    third{{9, 9, 9, 9}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(out.columns()[0].flat_view(), first);
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.columns()[1].flat_view(), second);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(out.columns()[2].flat_view(), third);
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(out.columns()[3].flat_view(), first);
  EXPECT_EQ(flat.materialize_flat({}, ctx).flat_view().offset(), 1);
}

TEST_F(Core, Metadata)
{
  for (auto kind : {Kind::TIMESTAMP_LTZ, Kind::TIMESTAMP_NTZ, Kind::DECIMAL}) {
    for (uint8_t precision : {8, 17, 38}) {
      LogicalType t{kind};
      t.tz_id     = 582;
      t.precision = precision;
      t.scale     = -2;
      auto input  = ColumnHandle::from_owned_column(
        t, cudf::make_fixed_width_column(t.to_physical_cudf_type(), 3));
      auto ptr = input.flat_view().head();
      auto out =
        roundtrip(input,
                  kind == Kind::TIMESTAMP_LTZ   ? "tsu:UTC"
                  : kind == Kind::TIMESTAMP_NTZ ? "tsu:"
                                                : "d:" + std::to_string(precision) + ",-2," +
                                                    (precision == 8    ? "32"
                                                     : precision == 17 ? "64"
                                                                       : "128"));
      input = {};
      EXPECT_EQ(out.flat_view().head(), ptr);
      EXPECT_EQ(out.logical_type().kind, kind);
      if (kind == Kind::DECIMAL) {
        EXPECT_EQ(out.logical_type().scale, -2);
        EXPECT_EQ(out.logical_type().precision, precision);
      } else
        EXPECT_EQ(out.logical_type().tz_id, 582);
    }
  }
}

TEST_F(Core, BitPacked)
{
  cudf::test::fixed_width_column_wrapper<bool> base{{true, false, true, true, false},
                                                    {1, 1, 0, 1, 1}};
  auto slice = cudf::slice(base, {1, 5})[0];
  auto out   = roundtrip(ColumnHandle::from_flat({Kind::BOOLEAN}, slice), "b");
  CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.flat_view(), slice);
}

TEST_F(Core, Strings)
{
  cudf::test::strings_column_wrapper base{
    {"skip", "1234567890123", "ab", "012345678912", "", "null"}, {1, 1, 1, 1, 1, 0}};
  auto slice = cudf::slice(base, {1, 6})[0];
  for (bool views : {false, true}) {
    auto out =
      roundtrip(ColumnHandle::from_flat({Kind::STRING, true, views}, slice), views ? "vu" : "u");
    CUDF_TEST_EXPECT_COLUMNS_EQUIVALENT(out.flat_view(), slice);
    if (views)
      EXPECT_EQ(out.stats().cached_chars_bytes, 27);
    else
      EXPECT_EQ(out.flat_view().head(), slice.head());
  }
}

TEST_F(Core, TenMillionRoundTrip)
{
  auto input = ColumnHandle::from_owned_column(
    integer, cudf::make_fixed_width_column(integer.to_physical_cudf_type(), 10000000));
  ctx.stream.sync();
  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < 100; ++i) {
    auto output = roundtrip(input, "i");
    ASSERT_EQ(input.flat_view().head(), output.flat_view().head());
  }
  ctx.stream.sync();
  auto us =
    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
  std::cout << "10M INT32 round trip mean " << us / 100 << " us\n";
}
}  // namespace

TEST_F(Core, ViewPaddingAndOwnership)
{
  cudf::test::strings_column_wrapper input({"ab", "skip"}, {true, false});
  ArrowSchema s{};
  ArrowDeviceArray a{};
  export_device(ColumnHandle::from_flat({Kind::STRING, true, true}, input), s, a, ctx);
  cudf::column_view words{cudf::data_type{cudf::type_id::INT32}, 8, a.array.buffers[1], nullptr, 0};
  Ints expected{{2, 0x6261, 0, 0, 0, 0, 0, 0}};
  CUDF_TEST_EXPECT_COLUMNS_EQUAL(words, expected);
  ++a.device_id;
  EXPECT_THROW(import_device(s, a, ctx), cudf::logic_error);
  ASSERT_NE(a.array.release, nullptr);
  --a.device_id;
  a.array.null_count = -1;
  auto out           = import_device(s, a, ctx);
  s.release(&s);
  EXPECT_EQ(out.stats().cached_null_count, 1);
  EXPECT_EQ(out.stats().cached_chars_bytes, 2);
}

// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#include <cudf_spark/datetime.hpp>
#include "../strings/evaluate.cuh"
#include <cuda/std/cmath>

namespace cudf_spark
{
using namespace evaluate;
namespace
{
using Wide = __int128_t;

template <class T>
__device__ Result<T> narrow(Wide v, EvalMode mode)
{
  bool overflow = sizeof(T) == 4 ? v < INT32_MIN || v > INT32_MAX : v < INT64_MIN || v > INT64_MAX;
  if (overflow && mode != EvalMode::LEGACY)
    return {0, false, true};
  return {static_cast<T>(v), true};
}

struct Seconds {
  Input col;
  Id type;
  int exponent;
  EvalMode mode;

  __device__ Result<int64_t> operator()(int i) const
  {
    int k = col.position(i);
    if (k < 0)
      return {};
    Wide v;
    switch (type) {
      case Id::FLOAT32:
      case Id::FLOAT64: {
        double x =
            type == Id::FLOAT32 ? static_cast<double>(col.get<float>(k)) : col.get<double>(k);
        if (!cuda::std::isfinite(x))
          return {};
        x *= 1000000;
        if (x >= 0x1p63 || x < -0x1p63) {
          if (mode != EvalMode::LEGACY)
            return {0, false, true};
          return {x < 0 ? INT64_MIN : INT64_MAX, true};
        }
        return {static_cast<int64_t>(x), true};
      }
      case Id::INT8:
        v = col.get<int8_t>(k);
        break;
      case Id::INT16:
        v = col.get<int16_t>(k);
        break;
      case Id::INT32:
      case Id::DECIMAL32:
        v = col.get<int32_t>(k);
        break;
      case Id::INT64:
      case Id::DECIMAL64:
        v = col.get<int64_t>(k);
        break;
      default:
        v = col.get<Wide>(k);
        break;
    }
    // Decimal conversion is exact. Discarding non-zero sub-microseconds is an error.
    for (int p = exponent; p < 0; ++p) {
      if (v % 10)
        return {0, false, true};
      v /= 10;
    }
    auto result = narrow<int64_t>(v, mode);
    for (int p = 0; p < exponent && result.present; ++p)
      result = narrow<int64_t>(static_cast<Wide>(result.value) * 10, mode);
    return result;
  }
};

int64_t resolution(DateUnit unit)
{
  switch (unit) {
    case DateUnit::HOUR:
      return 3600000000LL;
    case DateUnit::MINUTE:
      return 60000000;
    case DateUnit::SECOND:
      return 1000000;
    case DateUnit::MILLISECOND:
      return 1000;
    case DateUnit::MICROSECOND:
      return 1;
    default:
      return row::day_us;
  }
}

bool date_kind(LogicalKind kind)
{
  require(kind == LogicalKind::DATE32 || kind == LogicalKind::TIMESTAMP_LTZ ||
              kind == LogicalKind::TIMESTAMP_NTZ,
          "Expected date or timestamp");
  return kind == LogicalKind::DATE32;
}

__device__ inline Result<int64_t> truncate_us(int64_t us, DateUnit unit, int64_t tick,
                                              EvalMode mode)
{
  if (unit >= DateUnit::DAY)
    return narrow<int64_t>(Wide(row::floor_div(us, tick)) * tick, mode);
  auto days = row::truncate_day(row::floor_div(us, row::day_us), unit);
  return narrow<int64_t>(Wide(days) * row::day_us, mode);
}

struct Zone {
  TimeZoneTable::Entry const* ptr;
  int n, initial;
  EvalMode mode;

  Zone(TimeZoneTable const& table, EvalMode mode)
      : ptr(table.data()), n(table.size()), initial(table.initial_offset()), mode(mode)
  {
  }

  __device__ Result<int64_t> convert(int64_t us, bool to_utc) const
  {
    auto offset = row::zone_offset(us, ptr, n, initial, to_utc);
    return narrow<int64_t>(Wide(us) + offset * (to_utc ? -1000000LL : 1000000LL), mode);
  }
};

struct ConvertZone {
  Input col;
  Zone zone;
  bool to_utc;

  __device__ Result<int64_t> operator()(int i) const
  {
    int k = col.position(i);
    return k < 0 ? Result<int64_t>{} : zone.convert(col.get<int64_t>(k), to_utc);
  }
};

struct ZonedTrunc {
  Input col;
  DateUnit unit;
  int64_t tick;
  Zone zone;

  __device__ Result<int64_t> operator()(int i) const
  {
    int k = col.position(i);
    if (k < 0)
      return {};
    auto local = zone.convert(col.get<int64_t>(k), false);
    if (!local.present)
      return local;
    auto truncated = truncate_us(local.value, unit, tick, zone.mode);
    return truncated.present ? zone.convert(truncated.value, true) : truncated;
  }
};

template <class T>
struct CalendarOp {
  Input col;
  DateUnit unit;
  int64_t tick;
  EvalMode mode;
  bool rebase, to_julian;

  __device__ Result<T> operator()(int i) const
  {
    int k = col.position(i);
    if (k < 0)
      return {};
    auto value = col.get<T>(k);
    if constexpr (sizeof(T) == 4) {
      if (!rebase && unit > DateUnit::WEEK)
        return {};
      return narrow<T>(rebase ? row::rebase_day(value, to_julian) : row::truncate_day(value, unit),
                       mode);
    } else {
      if (!rebase)
        return truncate_us(value, unit, tick, mode);
      int d = row::floor_div(value, row::day_us);
      auto days = row::rebase_day(d, to_julian);
      return narrow<T>(Wide(days) * row::day_us + row::within_day(value), mode);
    }
  }
};

ColumnHandle calendar(ColumnHandle const& h, DateUnit unit, bool rebase, bool to_julian,
                      ExecContext& ctx, ActiveRowMask active)
{
  auto kind = h.logical_type().kind;
  auto col = input(h, ctx);
  auto mode = ctx.default_eval_mode;
  if (date_kind(kind))
    return by_key<int>(kind, active, ctx, CalendarOp<int>{col, unit, 0, mode, rebase, to_julian});
  return by_key<int64_t>(
      kind, active, ctx, CalendarOp<int64_t>{col, unit, resolution(unit), mode, rebase, to_julian});
}
}  // namespace

ColumnHandle timestamp_seconds(ColumnHandle const& h, ExecContext& ctx, ActiveRowMask active)
{
  auto const& logical = h.logical_type();
  require(logical.kind >= LogicalKind::INT8 && logical.kind <= LogicalKind::DECIMAL,
          "Expected numeric seconds");
  auto type = logical.to_physical_cudf_type();
  return by_key<int64_t>(
      LogicalKind::TIMESTAMP_LTZ, active, ctx,
      Seconds{input(h, ctx), type.id(), 6 + type.scale(), ctx.default_eval_mode});
}

ColumnHandle date_trunc(ColumnHandle const& h, DateUnit unit, ExecContext& ctx,
                        ActiveRowMask active)
{
  return calendar(h, unit, false, false, ctx, active);
}
ColumnHandle date_trunc(ColumnHandle const& h, DateUnit unit, TimeZoneTable const& zone,
                        ExecContext& ctx, ActiveRowMask active)
{
  auto kind = h.logical_type().kind;
  require(!date_kind(kind), "Expected timestamp");
  auto col = input(h, ctx);
  return by_key<int64_t>(kind, active, ctx,
                         ZonedTrunc{col, unit, resolution(unit), {zone, ctx.default_eval_mode}});
}

ColumnHandle rebase_calendar(ColumnHandle const& h, bool to_julian, ExecContext& ctx,
                             ActiveRowMask active)
{
  return calendar(h, DateUnit::DAY, true, to_julian, ctx, active);
}
ColumnHandle convert_timezone(ColumnHandle const& h, TimeZoneTable const& zone, bool to_utc,
                              ExecContext& ctx, ActiveRowMask active)
{
  auto kind = h.logical_type().kind;
  require(!date_kind(kind), "Expected timestamp");
  auto col = input(h, ctx);
  return by_key<int64_t>(kind, active, ctx,
                         ConvertZone{col, {zone, ctx.default_eval_mode}, to_utc});
}
}  // namespace cudf_spark

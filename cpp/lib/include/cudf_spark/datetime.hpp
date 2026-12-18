// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cudf_spark/strings.hpp>
#include <rmm/device_uvector.hpp>

#include <string_view>

namespace cudf_spark
{

// One zone's explicit transitions, in increasing UTC epoch seconds. Each offset
// applies until the next transition. Supply transitions covering the query range.
struct ZoneTransition {
  int64_t utc_seconds;
  int32_t offset_seconds;
};

class TimeZoneTable
{
 public:
  struct Entry {
    int64_t utc_seconds;
    int64_t local_seconds;
    int32_t offset;
  };
  TimeZoneTable(int32_t initial_offset_seconds, std::span<ZoneTransition const> transitions,
                ExecContext& ctx);
  [[nodiscard]] auto data() const { return entries_.data(); }
  [[nodiscard]] int32_t size() const { return static_cast<int32_t>(entries_.size()); }
  [[nodiscard]] int32_t initial_offset() const { return initial_; }

 private:
  int32_t initial_;
  rmm::device_uvector<Entry> entries_;
};

enum class DateUnit {
  YEAR,
  QUARTER,
  MONTH,
  WEEK,
  DAY,
  HOUR,
  MINUTE,
  SECOND,
  MILLISECOND,
  MICROSECOND
};

// Date32 and timestamp inputs use day and microsecond units respectively.
ColumnHandle date_trunc(ColumnHandle const& input, DateUnit unit, ExecContext& ctx,
                        ActiveRowMask active = {});
// Equivalent to converting UTC to local time, truncating, then converting back
// with this table's gap and overlap rules.
ColumnHandle date_trunc(ColumnHandle const& input, DateUnit unit, TimeZoneTable const& zone,
                        ExecContext& ctx, ActiveRowMask active = {});
ColumnHandle rebase_calendar(ColumnHandle const& input, bool to_julian, ExecContext& ctx,
                             ActiveRowMask active = {});
ColumnHandle convert_timezone(ColumnHandle const& timestamps, TimeZoneTable const& zone,
                              bool to_utc, ExecContext& ctx, ActiveRowMask active = {});
ColumnHandle timestamp_seconds(ColumnHandle const& seconds, ExecContext& ctx,
                               ActiveRowMask active = {});

// Spark patterns with yyyy, MM, dd, HH, mm, ss, S (1-9 digits), a (AM/PM),
// punctuation and quoted literals.
ColumnHandle date_format(ColumnHandle const& input, std::string_view pattern, ExecContext& ctx,
                         ActiveRowMask active = {});
// Parsing treats yyyy as a proleptic year. Positive years wider than
// four digits require a leading '+'. Negative zero is invalid.
// A single a without HH resolves AM/PM case-insensitively to hour 0 or 12.
// Supply a complete date, or omit all date fields with a to use 1970-01-01.
// X (±HH or ±HHmm), XX (±HHmm) and XXX (±HH:mm) also accept Z or z.
// An explicit offset produces TIMESTAMP_LTZ in UTC. Otherwise the result is TIMESTAMP_NTZ.
ColumnHandle parse_timestamp(StringInput const& input, std::string_view pattern, ExecContext& ctx,
                             ActiveRowMask active = {});

}  // namespace cudf_spark

#ifdef __CUDACC__
namespace cudf_spark::row
{
inline constexpr int64_t day_us = 86400000000LL;

// Offset rules from parse_timestamp_with_format.cu, without optional seconds.
// Leave the cursor unchanged on failure.
__device__ inline bool read_offset(Utf8View s, int& pos, int width, int& seconds)
{
  if (pos < 0 || pos >= s.bytes || width < 1 || width > 3)
    return false;
  char sign = s.data[pos];
  if (sign == 'Z' || sign == 'z') {
    seconds = 0;
    ++pos;
    return true;
  }
  if (sign != '+' && sign != '-')
    return false;
  int i = pos + 1;
  auto pair = [&]() {
    if (s.bytes - i < 2)
      return -1;
    int a = s.data[i] - '0', b = s.data[i + 1] - '0';
    return a >= 0 && a <= 9 && b >= 0 && b <= 9 ? a * 10 + b : -1;
  };
  int hours = pair();
  if (hours < 0 || hours > 18)
    return false;
  i += 2;
  if (width == 3 && (i == s.bytes || s.data[i++] != ':'))
    return false;
  int minutes = pair();
  if (minutes >= 0 && minutes <= 59)
    i += 2;
  else if (width == 1)
    minutes = 0;
  else
    return false;
  if (hours == 18 && minutes)
    return false;
  seconds = (hours * 60 + minutes) * (sign == '-' ? -60 : 60);
  pos = i;
  return true;
}

__device__ inline int64_t floor_div(int64_t a, int64_t b) { return a / b - (a % b < 0); }
__device__ inline int64_t within_day(int64_t us)
{
  auto r = us % day_us;
  return r < 0 ? r + day_us : r;
}

// Civil calendar arithmetic from datetime_utils.cuh supports the full Date32 range.
struct Calendar {
  __device__ static bool is_leap_year(int year)
  {
    return (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
  }

  /**
   * @brief Get the number of days in a month.
   * @param year the year
   * @param month the month
   * @return the number of days in the month
   */
  __device__ static int days_in_month(int year, int month)
  {
    if (month == 2) {
      return is_leap_year(year) ? 29 : 28;
    }
    return (month == 4 || month == 6 || month == 9 || month == 11) ? 30 : 31;
  }

  /**
   * @brief Calculate the number of days since epoch 1970-01-01 from date.
   * Refer to https://howardhinnant.github.io/date_algorithms.html#days_from_civil.
   * Unlike cuda::std::chrono::year_month_day only supports year range [-32,767 , 32,767],
   * this implementation supports all int years.
   */
  __device__ static int64_t to_epoch_day(int year, int month, int day)
  {
    int32_t y = year - (month <= 2);
    int32_t const era = (y >= 0 ? y : y - 399) / 400;
    uint32_t const yoe = static_cast<uint32_t>(y - era * 400);                           // [0, 399]
    uint32_t const doy = (153 * (month > 2 ? month - 3 : month + 9) + 2) / 5 + day - 1;  // [0, 365]
    uint32_t const doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;  // [0, 146096]
    return era * 146097L + doe - 719468L;
  }

  /**
   * @brief Calculate year/month/day from the number of days since epoch 1970-01-01.
   * Refer to https://howardhinnant.github.io/date_algorithms.html#civil_from_days.
   * This implementation supports all int values as `epoch_day`.
   * @param epoch_day the number of days since 1970-01-01
   * @param year[out]      year output year
   * @param month[out]     month output month
   * @param day[out]       day output day
   */
  __device__ static void to_date(int32_t const epoch_day, int& year, int& month, int& day)
  {
    int64_t z = static_cast<int64_t>(epoch_day);
    z += 719468;
    int32_t const era = static_cast<int32_t>((z >= 0 ? z : z - 146096) / 146097);
    uint32_t const doe = static_cast<uint32_t>(z - era * 146097);                // [0, 146096]
    uint32_t const yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;  // [0, 399]
    int32_t const y = static_cast<uint32_t>(yoe) + era * 400;
    uint32_t const doy = doe - (365 * yoe + yoe / 4 - yoe / 100);  // [0, 365]
    uint32_t const mp = (5 * doy + 2) / 153;                       // [0, 11]
    day = doy - (153 * mp + 2) / 5 + 1;                            // [1, 31]
    month = mp < 10 ? mp + 3 : mp - 9;                             // [1, 12]
    year = y + (month <= 2);
  }

  /**
   * @brief If the month/day is valid.
   */
  __device__ static bool is_valid_month_day(int year, int month, int day)
  {
    if (month < 1 || month > 12 || day < 1) {
      return false;  // Invalid month or day
    }

    // Check against the standard days
    return (day <= days_in_month(year, month));
  }
};

// March-based Julian eras from datetime_rebase.cu. Widen the intermediate
// arithmetic to cover ancient dates beyond the range of chrono::year.
__device__ inline int64_t rebase_day(int days, bool to_julian)
{
  if (days >= -141427)
    return days;
  if (to_julian) {
    if (days >= -141437)
      return -141427;
    int y, m, d;
    Calendar::to_date(days, y, m, d);
    y -= m <= 2;
    auto era = floor_div(y, 4);
    return era * 1461 + (y - era * 4) * 365 + (153 * (m + (m > 2 ? -3 : 9)) + 2) / 5 + d - 1 -
           719470;
  }
  int64_t z = days + 719470LL;
  auto era = floor_div(z, 1461);
  int doe = z - era * 1461;
  int yoe = (doe - doe / 1460) / 365;
  int doy = doe - 365 * yoe;
  int mp = (5 * doy + 2) / 153;
  int m = mp + (mp < 10 ? 3 : -9);
  return Calendar::to_epoch_day(era * 4 + yoe + (m <= 2), m, doy - (153 * mp + 2) / 5 + 1);
}

__device__ inline int64_t truncate_day(int days, DateUnit unit)
{
  if (unit == DateUnit::WEEK)
    return days - ((days + 3LL) % 7 + 7) % 7;
  if (unit >= DateUnit::DAY)
    return days;
  int y, m, d;
  Calendar::to_date(days, y, m, d);
  if (unit == DateUnit::YEAR)
    m = 1;
  if (unit == DateUnit::QUARTER)
    m = ((m - 1) / 3) * 3 + 1;
  return Calendar::to_epoch_day(y, m, 1);
}

__device__ inline int zone_offset(int64_t micros, TimeZoneTable::Entry const* entries, int n,
                                  int initial, bool to_utc)
{
  auto seconds = floor_div(micros, 1000000);
  int lo = 0, hi = n;
  while (lo < hi) {
    int mid = lo + (hi - lo) / 2;
    auto boundary = to_utc ? entries[mid].local_seconds : entries[mid].utc_seconds;
    if (seconds < boundary)
      hi = mid;
    else
      lo = mid + 1;
  }
  return lo ? entries[lo - 1].offset : initial;
}
}  // namespace cudf_spark::row
#endif

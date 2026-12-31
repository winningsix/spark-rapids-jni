/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cudf/version_config.hpp>
#include <cudf_spark/ops/io_parquet.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/experimental/hybrid_scan.hpp>
#include <cudf/io/parquet_io_utils.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/utilities/error.hpp>
#include <limits>
#include <stdexcept>
#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/system/cuda/execution_policy.h>

namespace cudf_spark::ops
{
namespace io = cudf::io;
namespace pq = io::parquet;
namespace xp = pq::experimental;

ScanResult HybridParquetScan::read(io::datasource& source, cudf::ast::expression const& predicate,
                                   ExecContext& c)
{
  auto options =
      io::parquet_reader_options::builder(io::source_info{&source}).filter(predicate).build();
  auto footer = pq::fetch_footer_to_host(source);
  xp::hybrid_scan_reader reader(*footer, options);
  auto s = c.stream;
  cudf::memory_resources mr{c.mr, c.mr};
  constexpr auto policy = pq::io_submission_policy::SERIALIZE;
  ScanResult result;
  auto& groups = result.row_groups;
#if CUDF_VERSION_LT(27, 2, 0)
  groups = reader.filter_row_groups_with_stats(reader.all_row_groups(options), options, s);
#else
  groups = reader.filter_row_groups_with_stats(reader.all_row_groups(options), options, s, mr);
#endif
  if (groups.empty()) return result;
  auto ranges = reader.bloom_filters_byte_ranges(groups, options);
  // Older writers store only the offset. Read the header first so cuDF can
  // fetch the remaining bitset. A zero offset and length mean no filter.
  for (auto& range : ranges) {
    auto offset = range.offset();
    if (offset && !range.size()) {
      CUDF_EXPECTS(offset > 0 && size_t(offset) < source.size(), "Invalid Bloom offset");
      range = {offset, int64_t(std::min<size_t>(256, source.size() - offset))};
    }
  }
  if (!ranges.empty()) {
    auto [storage, bits] = pq::fetch_bloom_filters_to_device(source, ranges, policy, s, mr);
#if CUDF_VERSION_LT(27, 2, 0)
    groups = reader.filter_row_groups_with_bloom_filters(bits, groups, options, s);
#else
    groups = reader.filter_row_groups_with_bloom_filters(bits, groups, options, s, mr);
#endif
    if (groups.empty()) return result;
  }
  auto const candidate_rows = reader.total_rows_in_row_groups(groups);
  CUDF_EXPECTS(candidate_rows <= static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()),
               "HybridParquetScan candidate rows exceed 32-bit cuDF column limit",
               std::overflow_error);
  auto mask = reader.build_all_true_row_mask(groups, s, mr);
  constexpr auto skip_pages = xp::use_data_page_mask::YES;
  {
    auto [storage, chunks, done] = pq::fetch_byte_ranges_to_device_async(
        source, reader.filter_column_chunks_byte_ranges(groups, options), policy, s, mr);
    done.get();
    auto view = mask->mutable_view();
    result.filters =
        reader.materialize_filter_columns(groups, chunks, view, skip_pages, options, s, mr).tbl;
  }
  // Keep the sparse selection for consumers and the equivalent dense mask for cuDF.
  auto ids = std::make_shared<rmm::device_uvector<int>>(mask->size(), s, c.mr);
  auto begin = thrust::make_counting_iterator(0);
  auto flags = mask->view().data<bool>();
  auto end = thrust::copy_if(thrust::cuda::par.on(s.get()), begin, begin + mask->size(),
                             ids->data(), [flags] __device__(int i) { return flags[i]; });
  result.matches = end - ids->data();
  if (!result.matches) return result;
  result.selection = {{ids->data(), static_cast<size_t>(result.matches)}, ids};
  // cuDF rejects an empty payload projection for filter-only files.
#if CUDF_VERSION_LT(27, 2, 0)
  if (result.filters->num_columns() == reader.parquet_metadata().schema.front().num_children)
#else
  if (result.filters->num_columns() == reader.parquet_metadata()->schema.front().num_children)
#endif
    return result;
  auto payload_ranges = reader.payload_column_chunks_byte_ranges(groups, options);
  if (!payload_ranges.empty()) {
    auto [storage, chunks, done] =
        pq::fetch_byte_ranges_to_device_async(source, payload_ranges, policy, s, mr);
    done.get();
    result.payload =
        reader.materialize_payload_columns(groups, chunks, mask->view(), skip_pages, options, s, mr)
            .tbl;
  }
  return result;
}
}  // namespace cudf_spark::ops

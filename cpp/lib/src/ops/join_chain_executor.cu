// SPDX-License-Identifier: Apache-2.0
#include <cudf/copying.hpp>
#include <cudf/utilities/error.hpp>

#include <cuda/atomic>

#include <cudf_spark/ops/join_chain_executor.hpp>

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace cudf_spark {
namespace {
using Row             = cudf::size_type;
using Count           = unsigned long long;
using Map             = rmm::device_uvector<Row>;
constexpr int threads = 256;

unsigned blocks(Row n) { return (static_cast<unsigned>(n) + threads - 1) / threads; }

struct Keys {
  void const* data;
  cudf::bitmask_type const* mask;
  Row offset;
  Row size;
  bool wide;

  __device__ bool valid(Row i) const
  {
    auto bit = static_cast<unsigned>(i) + offset;
    return !mask || (mask[bit / 32] & (1u << (bit % 32)));
  }

  __device__ int64_t operator[](Row i) const
  {
    return wide ? static_cast<int64_t const*>(data)[i] : static_cast<int32_t const*>(data)[i];
  }
};

Keys keys(BatchView const& batch, Row index)
{
  if (index < 0 || index >= batch.num_columns()) throw std::out_of_range("Invalid join key");
  if (batch.selection().indices.size() > INT32_MAX)
    throw std::overflow_error("Selection too large");
  auto const& handle = batch.columns()[index];
  auto const view    = handle.flat_view();
  auto const kind    = handle.logical_type().kind;
  if (handle.encoding() != ColumnEncoding::FLAT || view.size() != batch.physical_base_rows() ||
      (kind != LogicalKind::INT32 && kind != LogicalKind::INT64) ||
      view.type() != handle.logical_type().to_physical_cudf_type()) {
    throw std::invalid_argument("Expected a flat INT32 or INT64 key matching the batch");
  }
  bool wide       = kind == LogicalKind::INT64;
  void const* ptr = wide ? static_cast<void const*>(view.data<int64_t>()) : view.data<int32_t>();
  return {ptr, view.null_mask(), view.offset(), view.size(), wide};
}

Row const* selection(BatchView const& b)
{
  return b.selection().is_trivial() ? nullptr : b.selection().indices.data();
}

template <typename T>
T read_scalar(rmm::device_uvector<T> const& device, ExecContext ctx)
{
  T host;
  CUDF_CUDA_TRY(
    cudaMemcpyAsync(&host, device.data(), sizeof(T), cudaMemcpyDeviceToHost, ctx.stream.get()));
  ctx.stream.sync();
  return host;
}

__device__ uint32_t bucket(uint64_t key, uint32_t mask)
{
  key ^= key >> 33;
  key *= 0xff51afd7ed558ccdULL;
  return static_cast<uint32_t>(key >> 32) & mask;
}

struct Status {
  Count matches;
  int invalid;
};

__device__ Row resolve(Row const* ids, Row i, Row size, int* invalid)
{
  Row row = ids ? ids[i] : i;
  if (row < 0 || row >= size) {
    atomicExch(invalid, 1);
    return -1;
  }
  return row;
}

// Nodes are selection positions, so repeated physical build IDs remain distinct.
__global__ void build_index(
  Keys keys, Row const* ids, Row n, Row* heads, uint32_t mask, Row* next, Status* state)
{
  int64_t const tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= static_cast<int64_t>(n)) return;
  Row const i = static_cast<Row>(tid);
  Row row     = resolve(ids, i, keys.size, &state->invalid);
  if (row >= 0 && keys.valid(row)) { next[i] = atomicExch(heads + bucket(keys[row], mask), i); }
}

__global__ void probe_index(Keys probe,
                            Row const* ids,
                            Row n,
                            Keys build,
                            Row const* build_ids,
                            Row const* heads,
                            uint32_t mask,
                            Row const* next,
                            Row capacity,
                            Row* left,
                            Row* right,
                            Status* state)
{
  int64_t const tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= static_cast<int64_t>(n)) return;
  Row const i = static_cast<Row>(tid);
  Row row     = resolve(ids, i, probe.size, &state->invalid);
  if (row < 0 || !probe.valid(row)) return;
  auto key = probe[row];
  for (Row j = heads[bucket(key, mask)]; j >= 0; j = next[j]) {
    Row other = resolve(build_ids, j, build.size, &state->invalid);
    if (other >= 0 && build[other] == key) {
      auto pos = atomicAdd(&state->matches, 1ULL);
      if (capacity > 0 && pos < static_cast<Count>(capacity)) {
        left[pos]  = i;
        right[pos] = other;
      }
    }
  }
}

__global__ void compose(Row const* source, Row const* positions, Row n, Row* out)
{
  int64_t const tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid < static_cast<int64_t>(n)) {
    Row const i = static_cast<Row>(tid);
    Row pos     = positions ? positions[i] : i;
    out[i]      = source ? source[pos] : pos;
  }
}

__global__ void validate_gather_map(Row const* map, Row map_len, Row upper_bound, int* invalid)
{
  int64_t const tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= static_cast<int64_t>(map_len)) return;
  Row const idx = map[tid];
  if (idx < 0 || idx >= upper_bound) { atomicExch(invalid, 1); }
}

std::pair<Map, Map> join(
  Keys probe, Row const* probe_ids, Row n, Keys build, BatchView const& batch, ExecContext ctx)
{
  auto stream = ctx.stream;
  Row m       = batch.num_rows();
  if (!m || !n) return {Map(0, stream, ctx.mr), Map(0, stream, ctx.mr)};
  // A lower load factor avoids repeated random loads when many rows probe
  // a small dimension. Keep large indexes bounded by the next power of two.
  auto buckets = std::bit_ceil(static_cast<uint32_t>(m));
  if (buckets <= (1u << 20) && n / m >= 4) buckets *= 2;
  Map heads(buckets, stream, ctx.mr);
  Map next(m, stream, ctx.mr);
  rmm::device_uvector<Status> state(1, stream, ctx.mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(heads.data(), 0xff, heads.size() * sizeof(Row), stream.get()));
  CUDF_CUDA_TRY(cudaMemsetAsync(state.data(), 0, sizeof(Status), stream.get()));
  build_index<<<blocks(m), threads, 0, stream.get()>>>(
    build, selection(batch), m, heads.data(), buckets - 1, next.data(), state.data());
  CUDF_CUDA_TRY(cudaGetLastError());

  // One pass for many-to-one joins. If fanout exceeds capacity, replay with
  // the exact count, keeping the index and avoiding any partial output.
  Row capacity = n;
  while (true) {
    Map left(capacity, stream, ctx.mr);
    Map right(capacity, stream, ctx.mr);
    probe_index<<<blocks(n), threads, 0, stream.get()>>>(probe,
                                                         probe_ids,
                                                         n,
                                                         build,
                                                         selection(batch),
                                                         heads.data(),
                                                         buckets - 1,
                                                         next.data(),
                                                         capacity,
                                                         left.data(),
                                                         right.data(),
                                                         state.data());
    CUDF_CUDA_TRY(cudaGetLastError());
    auto result = read_scalar(state, ctx);
    if (result.invalid) throw std::out_of_range("Invalid selection");
    if (result.matches > INT32_MAX) throw std::overflow_error("Join exceeds cuDF row limit");
    if (result.matches <= static_cast<Count>(capacity)) {
      left.resize(result.matches, stream);
      right.resize(result.matches, stream);
      return {std::move(left), std::move(right)};
    }
    capacity = static_cast<Row>(result.matches);
    CUDF_CUDA_TRY(cudaMemsetAsync(state.data(), 0, sizeof(Status), stream.get()));
  }
}

}  // namespace

JoinChainExecutor::RowMaps JoinChainExecutor::execute(BatchView const& probe,
                                                      std::span<JoinStep const> steps,
                                                      ExecContext ctx) const
{
  RowMaps maps;
  maps.reserve(steps.size() + 1);
  Row n = probe.num_rows();
  if (n < 0 || probe.selection().indices.size() > INT32_MAX)
    throw std::invalid_argument("Invalid probe size");
  if (steps.empty()) {
    maps.emplace_back(n, ctx.stream, ctx.mr);
    if (n) {
      compose<<<blocks(n), threads, 0, ctx.stream.get()>>>(
        selection(probe), nullptr, n, maps[0].data());
      CUDF_CUDA_TRY(cudaGetLastError());
    }
  }
  for (auto const& step : steps) {
    if (step.probe_table >= (maps.empty() ? 1 : maps.size()))
      throw std::out_of_range("Invalid probe table");
    auto const& source = step.probe_table ? steps[step.probe_table - 1].build : probe;
    auto pk            = keys(source, step.probe_key);
    auto bk            = keys(step.build, step.build_key);
    if (pk.wide != bk.wide) throw std::invalid_argument("Mismatched key types");
    auto ids                  = maps.empty() ? selection(probe) : maps[step.probe_table].data();
    auto [positions, matches] = join(pk, ids, n, bk, step.build, ctx);
    n                         = static_cast<Row>(matches.size());
    if (maps.empty()) {
      if (ids && n) {
        compose<<<blocks(n), threads, 0, ctx.stream.get()>>>(
          ids, positions.data(), n, positions.data());
        CUDF_CUDA_TRY(cudaGetLastError());
      }
      maps.push_back(std::move(positions));
    } else {
      for (auto& map : maps) {
        Map updated(n, ctx.stream, ctx.mr);
        if (n) {
          compose<<<blocks(n), threads, 0, ctx.stream.get()>>>(
            map.data(), positions.data(), n, updated.data());
          CUDF_CUDA_TRY(cudaGetLastError());
        }
        map = std::move(updated);
      }
    }
    maps.push_back(std::move(matches));
  }
  if (ctx.telemetry) {
    ctx.telemetry->rows_in += probe.num_rows();
    ctx.telemetry->rows_out += n;
    if (!steps.empty()) ctx.telemetry->deferred_gathers_saved += steps.size() - 1;
  }
  return maps;
}

std::unique_ptr<cudf::table> JoinChainExecutor::materialize(BatchView const& probe,
                                                            std::span<JoinStep const> steps,
                                                            RowMaps const& maps,
                                                            ExecContext ctx) const
{
  if (maps.size() != steps.size() + 1) throw std::invalid_argument("Wrong number of maps");
  std::vector<std::unique_ptr<cudf::column>> columns;
  for (size_t i = 0; i < maps.size(); ++i) {
    auto const& batch = i ? steps[i - 1].build : probe;
    auto const& map   = maps[i];
    if (map.size() != maps.front().size())
      throw std::invalid_argument("Invalid map size");
    if (map.size() > static_cast<std::size_t>(INT32_MAX))
      throw std::overflow_error("Join gather map exceeds 32-bit cuDF row limit");
    std::vector<cudf::column_view> views;
    for (auto const& col : batch.columns()) {
      if (col.size() != batch.physical_base_rows() || col.encoding() != ColumnEncoding::FLAT)
        throw std::invalid_argument("Expected flat payloads matching batch size");
      views.push_back(col.flat_view());
    }
    if (!map.is_empty() && !views.empty()) {
      rmm::device_uvector<int> bad_map(1, ctx.stream, cudf::get_current_device_resource_ref());
      CUDF_CUDA_TRY(cudaMemsetAsync(bad_map.data(), 0, sizeof(int), ctx.stream.get()));
      Row const map_rows = static_cast<Row>(map.size());
      validate_gather_map<<<blocks(map_rows), threads, 0, ctx.stream.get()>>>(
        map.data(), map_rows, batch.physical_base_rows(), bad_map.data());
      CUDF_CUDA_TRY(cudaGetLastError());
      if (read_scalar(bad_map, ctx) != 0) {
        throw std::out_of_range("Out-of-bounds row index in JoinChainExecutor::materialize");
      }
    }
    auto gathered =
      cudf::gather(cudf::table_view{views},
                   cudf::column_view{cudf::device_span<Row const>{map.data(), map.size()}},
                   cudf::out_of_bounds_policy::DONT_CHECK,
                   ctx.stream,
                   ctx.mr);
    for (auto& col : gathered->release())
      columns.push_back(std::move(col));
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

namespace {

// Spark Murmur3_x86_32 for the low and high 32-bit blocks of a long.
// Unsigned arithmetic gives Java's two's-complement wraparound.
__device__ uint32_t hash_long(uint64_t key, uint32_t h)
{
  for (int i = 0; i < 2; ++i) {
    uint32_t k = static_cast<uint32_t>(key) * 0xcc9e2d51u;
    h ^= ((k << 15) | (k >> 17)) * 0x1b873593u;
    h = ((h << 13) | (h >> 19)) * 5 + 0xe6546b64u;
    key >>= 32;
  }
  h ^= 8;
  h = (h ^ (h >> 16)) * 0x85ebca6bu;
  h = (h ^ (h >> 13)) * 0xc2b2ae35u;
  return h ^ (h >> 16);
}

struct Summary {
  long long low, high;
  Count slots[128];
  int distinct, zero, invalid;
};

__global__ void initialize(Summary* s, uint32_t* header, int words, int hashes)
{
  s->low    = INT64_MAX;
  s->high   = INT64_MIN;
  header[0] = __byte_perm(1, 0, 0x0123);
  header[1] = __byte_perm(hashes, 0, 0x0123);
  header[2] = __byte_perm(words, 0, 0x0123);
}

// Zero is the empty slot marker, so track the value zero separately.
// Once the threshold is crossed no further set inserts are needed.
__device__ void insert_small(Summary* s, Count key, uint32_t hash)
{
  cuda::atomic_ref<int, cuda::thread_scope_device> distinct(s->distinct);
  if (distinct.load(cuda::memory_order_relaxed) > 64) return;
  if (key == 0) {
    if (!atomicExch(&s->zero, 1)) atomicAdd(&s->distinct, 1);
    return;
  }
  for (unsigned i = 0; i < 128; ++i) {
    auto prev = atomicCAS(s->slots + ((hash + i) & 127), 0ULL, key);
    if (!prev) atomicAdd(&s->distinct, 1);
    if (!prev || prev == key || distinct.load(cuda::memory_order_relaxed) > 64) return;
  }
}

__global__ void summarize(
  Keys keys, Row const* ids, Row n, Summary* s, uint32_t* bloom, uint32_t bits, int hashes)
{
  Row i          = blockIdx.x * blockDim.x + threadIdx.x;
  Row row        = i < n ? resolve(ids, i, keys.size, &s->invalid) : -1;
  long long low  = INT64_MAX;
  long long high = INT64_MIN;
  if (row >= 0 && keys.valid(row)) {
    low = high = keys[row];
    auto h     = hash_long(low, 0);
    auto delta = hash_long(low, h);
    insert_small(s, low, h);
    for (int j = 0; j < hashes; ++j) {
      h += delta;
      uint32_t bit = ((h >> 31) ? ~h : h) % bits;
      // Byte-reverse each 64-bit Spark word directly in the GPU buffer.
      atomicOr(bloom + ((bit / 32) ^ 1u), 1u << ((bit % 32) ^ 24u));
    }
  }
  for (int delta = 16; delta; delta /= 2) {
    low  = min(low, __shfl_down_sync(0xffffffff, low, delta));
    high = max(high, __shfl_down_sync(0xffffffff, high, delta));
  }
  if (threadIdx.x % 32 == 0) {
    atomicMin(&s->low, low);
    atomicMax(&s->high, high);
  }
}

}  // namespace

BuildSideFilterStats build_side_filter_stats(
  BatchView const& build, Row key, int32_t bloom_words, int32_t hashes, ExecContext ctx)
{
  auto input = keys(build, key);
  if (bloom_words <= 0 || bloom_words > (1 << 25) || hashes <= 0)
    throw std::invalid_argument("Invalid Spark V1 Bloom dimensions");
  auto stream = ctx.stream;
  rmm::device_uvector<uint8_t> bytes(12 + 8 * bloom_words, stream, ctx.mr);
  rmm::device_uvector<Summary> scratch(1, stream, ctx.mr);
  CUDF_CUDA_TRY(cudaMemsetAsync(bytes.data(), 0, bytes.size(), stream.get()));
  CUDF_CUDA_TRY(cudaMemsetAsync(scratch.data(), 0, sizeof(Summary), stream.get()));
  auto header = reinterpret_cast<uint32_t*>(bytes.data());
  initialize<<<1, 1, 0, stream.get()>>>(scratch.data(), header, bloom_words, hashes);
  CUDF_CUDA_TRY(cudaGetLastError());
  if (build.num_rows()) {
    summarize<<<blocks(build.num_rows()), threads, 0, stream.get()>>>(input,
                                                                      selection(build),
                                                                      build.num_rows(),
                                                                      scratch.data(),
                                                                      header + 3,
                                                                      64u * bloom_words,
                                                                      hashes);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
  auto s = read_scalar(scratch, ctx);
  if (s.invalid) throw std::out_of_range("Invalid selection");
  BuildSideFilterStats result{{}, {}, {}, {std::move(bytes)}};
  if (s.low <= s.high) {
    result.min_key = s.low;
    result.max_key = s.high;
  }
  if (s.distinct <= 64) {
    auto& values = result.small_in_values.emplace();
    if (s.zero) values.push_back(0);
    for (auto v : s.slots) {
      if (v) values.push_back(static_cast<int64_t>(v));
    }
    std::sort(values.begin(), values.end());
  }
  return result;
}

}  // namespace cudf_spark

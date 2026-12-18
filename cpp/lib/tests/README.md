# Native integration checks

Configure `cpp/lib` with `BUILD_TESTS=ON` and `PARQUET_IO_BENCHMARK=ON`.
Set `CUDF_ROOT` to the source tree matching the cuDF installation. The
Parquet sink needs its compact protocol headers. Supply Arrow C ABI headers,
Parquet C++, Protobuf with protoc, LZ4, nvCOMP, NVRTC and nvJitLink. The
standalone build and its relocated consumer require no Java installation.

Run the following commands from the standalone build directory on an idle
GPU. CTest includes the external consumer and the Arrow Parquet benchmark.
The remaining opt-in workloads run directly through GoogleTest.

```bash
set -e
CUDF_SPARK_ARITH_BENCH=1 CUDF_SPARK_BENCHMARK=1 RUN_CAST_BENCHMARK=1 JOIN_CHAIN_PERF=1 \
  ctest -j1 -V --no-tests=error
for suite in AGG_WINDOW OPS_SHUFFLE OPS_STATEFUL OPS_PARQUET
do
  "./gtests/$suite" --gtest_also_run_disabled_tests '--gtest_filter=*DISABLED*'
done
```

## Memory checks

Run timings separately from instrumentation. Use direct pinned allocations
to avoid retaining cuDF's process-wide host pool until CUDA shutdown. The
recoverable-error test deliberately requests an impossible allocation and
checks CUDA's pending error state. Keep memory and leak checks active for
that test while allowing its expected API errors. All other tests use
normal API error reporting.

```bash
set -e
export LIBCUDF_PINNED_POOL_SIZE=0
memcheck=(compute-sanitizer --tool memcheck --leak-check full --error-exitcode 99)
negative=DefinitionsTest.CudaTryThrowsAndClearsRecoverableError
for suite in ./gtests/* ./consumer_smoke_test/build/consumer_smoke
do
  if [[ $suite == ./gtests/DEFINITIONS ]]; then
    "${memcheck[@]}" "$suite" "--gtest_filter=-$negative"
    "${memcheck[@]}" --report-api-errors no "$suite" "--gtest_filter=$negative"
  else
    "${memcheck[@]}" "$suite"
  fi
done
```

## JNI

In a separate build of `src/main/cpp`, enable `BUILD_JNI` and `BUILD_TESTS`
and set `OPS_CUDF_JAVA_CLASSPATH` to the matching cuDF Java classes and
their runtime dependencies. Build the `OPS_PIPELINE_JNI` target, then run
`ctest -R '^OPS_PIPELINE_JNI$' -V --no-tests=error` in that build directory.
The JVM runs with assertions and JNI checks enabled.

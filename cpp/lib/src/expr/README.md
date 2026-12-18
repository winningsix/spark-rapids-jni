# CUDA scalar expressions

The public entry points live in `cudf_spark/expr/engine.hpp`. Pass a serialized
Substrait ExtendedExpression to `check_supported` and `compile`. The private
protobuf-lite reader uses the v0.67 wire field numbers. Include the field types
in the base schema and use root struct-field references. Function anchors
resolve through declarations in the message. The static registry uses the name
before the signature suffix and validates argument types during lowering.

A program accepts up to eight input fields, eight outputs and 48 instructions,
including branch guards. The builder shares equivalent subtrees inside the same
guard. A conditional evaluates its condition first and masks each arm. Null
conditions take the false arm. ANSI failures use the minimum active physical
input index, even if the selection repeats or reorders rows. Selection indices
must address the original batch. An empty selection means identity.

## Evaluation

An empty cache path selects the precompiled CUDA interpreter and avoids runtime
compilation. For specialization, supply a private writable directory in
`Options::cache_directory`. NVRTC generates LTO IR and nvJitLink produces a
cubin. The cache checks the generated source, compiler version and target SM
before loading an entry. Use the compiled program on the creating CUDA context.
The directory contains executable GPU code and must be trusted.

Numeric expressions support signed integers, floats, predicates, bitwise
operations, casts, IfThen and Switch. For one referenced dictionary field,
the engine evaluates keys and an extra null key before mapping selected rows.
In the interpreter and specialized evaluator, decimal add, subtract, comparison
and unary operations preserve the declared precision and scale. Use
`decimal_binary` in `scalars.hpp` for mixed widths, result scale changes,
multiplication, division and remainder. The standalone round overloads are in
`round_float.hpp`.

Field projections can mix string, JSON, temporal and MakeDecimal outputs with
the following registered operations. Fused numeric expressions require a
separate list.

* `round` and `bround` take a numeric field and a literal i32 scale.
* `coalesce` takes two fields with the same resolved type.
* `reverse` and `char_length` take a UTF-8 field.
* `cast` takes a field and a declared output type. String and decimal casts
  also accept the native Substrait cast form. ANSI evaluation uses physical
  row order before gathering the selected results.

JSON coalesces simple named fields by source column and falls back to
the Spark JSON path evaluator for complex input. LIKE and date formatting use literal
patterns. Date formatting accepts yyyy, yy, MM, dd, HH, mm, ss, fractional S
tokens and quoted literals. LTZ uses the timezone option with UTC as default.
NTZ preserves wall time. `SessionTimeZone` uses the host C++20 timezone
database. The standalone `TimeZoneTable` in `datetime.hpp` accepts explicit
transitions in epoch seconds.

## Verification

Build `cpp/lib` with `BUILD_TESTS=ON`, the installed cuDF package, Arrow C ABI
headers and a matching protobuf compiler and lite library. Run from the build
directory so generated test caches remain local.

```sh
ctest --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode=1 ./gtests/DATA_ARROW
compute-sanitizer --tool memcheck --error-exitcode=1 ./gtests/EXPRESSIONS
compute-sanitizer --tool memcheck --error-exitcode=1 ./gtests/SCALARS
./gtests/EXPRESSIONS --gtest_filter=Engine.Widths
```

Engine.Widths measures a 10,000,000-row slice at offset one. Starting at the
input, each of eight operations adds that input again, except the third and
sixth operations which subtract it. Each cuDF baseline call materializes a
column. Both paths use the same stream and CUDA asynchronous allocation pool.
Both CUDA tiers are compared with the baseline, reinterpreting float payloads
as integers for exact comparison. Timings exclude compilation and validation.
The reported speedup divides the median baseline time by the median specialized
time over 21 paired samples of five executions each. GPU contention affects
these timings. This benchmark covers numeric fusion. String, JSON and timezone
tests check expected results separately.

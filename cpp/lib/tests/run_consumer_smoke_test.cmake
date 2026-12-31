# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set(_work_root "${CUDF_SPARK_LIB_BUILD_DIR}/consumer_smoke_test")
set(_stage_dir "${_work_root}/stage")
set(_reloc_dir "${_work_root}/relocated")
set(_src_dir "${_work_root}/src")
set(_bld_dir "${_work_root}/build")

file(REMOVE_RECURSE "${_work_root}")
file(MAKE_DIRECTORY "${_stage_dir}" "${_src_dir}" "${_bld_dir}")

execute_process(
  COMMAND "${CMAKE_COMMAND}" --install "${CUDF_SPARK_LIB_BUILD_DIR}" --prefix "${_stage_dir}"
  RESULT_VARIABLE _install_rc
)
if(NOT _install_rc EQUAL 0)
  message(FATAL_ERROR "cmake --install failed with exit code ${_install_rc}")
endif()

# Relocate installed package and delete the original install staging prefix to ensure
# exported CMake config/targets contain no hardcoded install-staging paths.
file(RENAME "${_stage_dir}" "${_reloc_dir}")

# Verify the exact public allowlist and confirm private headers were not installed.
set(_expected_headers
  arithmetic.hpp
  cast.hpp
  column_codecs.hpp
  conditionals.hpp
  datetime.hpp
  dense_key_join.hpp
  json_eval.hpp
  memory_estimator.hpp
  ops/agg_window.hpp
  ops/batch.hpp
  ops/exact_reduction.hpp
  ops/io_parquet.hpp
  ops/join_chain.hpp
  ops/join_chain_executor.hpp
  ops/kudo_split_assemble.hpp
  ops/nested_parquet_sink.hpp
  ops/packed_pages.hpp
  ops/parquet_io.hpp
  ops/partial_rank.hpp
  ops/partial_stage.hpp
  ops/push_concat_slab.hpp
  ops/shuffle_router.hpp
  ops/subgraph_executor.hpp
  parquet_page_coalesce.hpp
  parquet_page_upload.hpp
  plan/stage_plan_ir.hpp
  spill/cucascade_pool.hpp
  spill/out_of_core_ops.hpp
  streaming_pre_agg.hpp
  strings.hpp
  data/logical_type.hpp
  data/batch_view.hpp
  data/column_handle.hpp
  runtime/device_calibrator.hpp
  runtime/elastic_lifecycle.hpp
  runtime/exec_context.hpp
  runtime/offload_cost_model.hpp
  runtime/stream_dma.hpp
  interop/arrow_device.hpp
  expr/engine.hpp
  expr/scalars.hpp
  decimal_utils.hpp
  exception_with_row_index.hpp
  exception_with_row_index_utilities.hpp
  json_path.hpp
  multiply.hpp
  round_float.hpp
)
file(GLOB_RECURSE _installed_paths RELATIVE "${_reloc_dir}/include/cudf_spark"
     "${_reloc_dir}/include/cudf_spark/*")
list(SORT _installed_paths)
list(SORT _expected_headers)
if(NOT "${_installed_paths}" STREQUAL "${_expected_headers}")
  message(FATAL_ERROR
    "Installed headers mismatch!\n  Expected: ${_expected_headers}\n  Actual:   ${_installed_paths}")
endif()

set(_hdr_tus "")
foreach(_hdr IN LISTS _expected_headers)
  string(MAKE_C_IDENTIFIER "hdr_${_hdr}" _id)
  set(_tu "${_src_dir}/${_id}.cpp")
  file(WRITE "${_tu}"
    "#include <cudf_spark/${_hdr}>\nint check_${_id}() { return 0; }\n")
  list(APPEND _hdr_tus "${_id}.cpp")
endforeach()

file(WRITE "${_src_dir}/main.cpp" [=[
#include <cudf_spark/column_codecs.hpp>
#include <cudf_spark/decimal_utils.hpp>
#include <cudf_spark/exception_with_row_index.hpp>
#include <cudf_spark/exception_with_row_index_utilities.hpp>
#include <cudf_spark/json_path.hpp>
#include <cudf_spark/memory_estimator.hpp>
#include <cudf_spark/multiply.hpp>
#include <cudf_spark/ops/exact_reduction.hpp>
#include <cudf_spark/ops/kudo_split_assemble.hpp>
#include <cudf_spark/ops/packed_pages.hpp>
#include <cudf_spark/ops/push_concat_slab.hpp>
#include <cudf_spark/parquet_page_coalesce.hpp>
#include <cudf_spark/round_float.hpp>
#include <cudf_spark/runtime/device_calibrator.hpp>

#include <cudf/column/column_factories.hpp>
#include <cudf/fixed_point/fixed_point.hpp>

#include <array>

int main()
{
  auto const parsed_path = cudf_spark_jni::parse_json_path("$.store.book[0]");
  if (!parsed_path.has_value() || parsed_path->size() != 3) { return 5; }
  if (cudf_spark::ScratchEstimator::aligned_column(1, 4) != 320) { return 6; }
  if (cudf_spark::assign_partition_owner_host(25, 100, 4) != 1) { return 7; }
  cudf_spark::PushConcatSlabBuilder slab_builder{};
  std::array<uint8_t, 4> const payload{1, 2, 3, 4};
  slab_builder.append_block(payload, 2);
  auto const slabs = slab_builder.finish();
  if (slabs.size() != 1 || slabs[0].total_rows != 2) { return 8; }
  auto empty_dec = cudf::make_empty_column(
    cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-4}});
  auto rounded =
    cudf_spark_jni::round(*empty_dec, 1, cudf::rounding_method::HALF_UP, /*is_ansi_mode=*/true);
  if (rounded->size() != 0) { return 1; }
  if (rounded->type() != cudf::data_type{cudf::type_id::DECIMAL128, numeric::scale_type{-1}}) {
    return 2;
  }

  auto prod_tbl = cudf::jni::multiply_decimal128(*empty_dec, *empty_dec, -2, true);
  if (prod_tbl->num_columns() != 2 || prod_tbl->num_rows() != 0) { return 3; }

  auto empty_i32 = cudf::make_empty_column(cudf::type_id::INT32);
  auto mul_col   = cudf_spark_jni::multiply(*empty_i32, *empty_i32, true, false);
  if (mul_col->size() != 0 || mul_col->type().id() != cudf::type_id::INT32) { return 4; }

  cudf_spark_jni::throw_row_error_if_any(*empty_i32, *mul_col);
  if (cudf_spark::exact_reduce_runs_scratch_bytes() == 0) { return 9; }
  auto const bloom_p = cudf_spark::compute_hybrid_bloom_params(1'024);
  if (bloom_p.num_bits < 65'536 || bloom_p.num_hashes <= 0) { return 10; }
  cudf_spark::DeviceProfile prof{};
  prof.free_vram_bytes    = std::size_t{32} << 30;
  prof.total_vram_bytes   = std::size_t{32} << 30;
  prof.sm_count           = 84;
  prof.async_engine_count = 2;
  cudf_spark::populate_derived_budgets(prof);
  if (prof.recommended_streams != 8 || prof.recommended_batch_bytes(1) != (std::size_t{549} << 20)) {
    return 11;
  }
  return 0;
}
]=])

string(JOIN " " _hdr_tus_str ${_hdr_tus})
file(WRITE "${_src_dir}/CMakeLists.txt" "
cmake_minimum_required(VERSION 4.3 FATAL_ERROR)
project(cudf_spark_lib_external_consumer LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)
find_package(cudf_spark_lib ${CUDF_SPARK_LIB_VERSION} EXACT REQUIRED CONFIG)
add_executable(consumer_smoke main.cpp ${_hdr_tus_str})
target_link_libraries(consumer_smoke PRIVATE cudf_spark::cudf_spark_lib)
")

set(_prefix "${_reloc_dir}")
if(CUDF_INSTALL_DIR)
  list(APPEND _prefix "${CUDF_INSTALL_DIR}")
endif()
if(CMAKE_PREFIX_PATH)
  list(APPEND _prefix ${CMAKE_PREFIX_PATH})
endif()
list(REMOVE_DUPLICATES _prefix)
string(REPLACE ";" "\\;" _escaped_prefix "${_prefix}")

set(_cfg_args
  "-DCMAKE_BUILD_TYPE=Release"
  "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
  "-DCMAKE_CXX_COMPILER_LAUNCHER="
  "-DCMAKE_PREFIX_PATH=${_escaped_prefix}"
)
if(CMAKE_MAKE_PROGRAM)
  list(APPEND _cfg_args "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -S "${_src_dir}" -B "${_bld_dir}" -G "${CMAKE_GENERATOR}" ${_cfg_args}
  RESULT_VARIABLE _cfg_rc
)
if(NOT _cfg_rc EQUAL 0)
  message(FATAL_ERROR "External consumer CMake configure failed with exit code ${_cfg_rc}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" --build "${_bld_dir}" --config Release
  RESULT_VARIABLE _bld_rc
)
if(NOT _bld_rc EQUAL 0)
  message(FATAL_ERROR "External consumer build failed with exit code ${_bld_rc}")
endif()

set(_consumer_exe "${_bld_dir}/consumer_smoke${CMAKE_EXECUTABLE_SUFFIX}")
if(EXISTS "${_bld_dir}/Release/consumer_smoke${CMAKE_EXECUTABLE_SUFFIX}")
  set(_consumer_exe "${_bld_dir}/Release/consumer_smoke${CMAKE_EXECUTABLE_SUFFIX}")
endif()

set(_ld_path "${_reloc_dir}/lib64:${_reloc_dir}/lib")
if(CUDF_INSTALL_DIR)
  set(_ld_path "${CUDF_INSTALL_DIR}/lib64:${CUDF_INSTALL_DIR}/lib:${_ld_path}")
endif()
if(DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
  set(_ld_path "${_ld_path}:$ENV{LD_LIBRARY_PATH}")
endif()

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env "LD_LIBRARY_PATH=${_ld_path}" "JAVA_HOME="
          "${_consumer_exe}"
  RESULT_VARIABLE _run_rc
)
if(NOT _run_rc EQUAL 0)
  message(FATAL_ERROR "External consumer execution failed with exit code ${_run_rc}")
endif()

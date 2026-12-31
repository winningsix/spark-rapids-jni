# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(cudf_spark_lib_test_common OBJECT)
target_compile_options(
  cudf_spark_lib_test_common
  PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_FLAGS}>"
          "$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_FLAGS}>"
)
target_link_libraries(
  cudf_spark_lib_test_common
  PUBLIC cudf::cudftestutil GTest::gmock GTest::gmock_main GTest::gtest GTest::gtest_main
  PRIVATE cudf::cudftestutil_impl
)

function(ConfigureNativeTest CMAKE_TEST_NAME)
  cmake_parse_arguments(_ARG "PUBLIC_HEADERS_ONLY" "" "" ${ARGN})
  add_executable(${CMAKE_TEST_NAME} ${_ARG_UNPARSED_ARGUMENTS})
  target_compile_options(
    ${CMAKE_TEST_NAME}
    PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_FLAGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_FLAGS}>"
  )
  set_target_properties(
    ${CMAKE_TEST_NAME}
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/gtests>"
               INSTALL_RPATH "\$ORIGIN/../../../lib"
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               CXX_EXTENSIONS ON
               CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON
  )
  target_compile_definitions(
    ${CMAKE_TEST_NAME} PRIVATE THRUST_FORCE_32_BIT_OFFSET_TYPE=1 CCCL_AVOID_SORT_UNROLL=1
  )
  if(_ARG_PUBLIC_HEADERS_ONLY)
    target_link_libraries(${CMAKE_TEST_NAME} PRIVATE cudf_spark_lib_test_common
                                                     cudf_spark::cudf_spark_lib)
  else()
    target_link_libraries(${CMAKE_TEST_NAME} PRIVATE cudf_spark_lib_test_common
                                                     cudf_spark::cudf_spark_lib
                                                     cudf_spark::internal_support)
  endif()
  add_test(NAME ${CMAKE_TEST_NAME} COMMAND ${CMAKE_TEST_NAME})
  install(
    TARGETS ${CMAKE_TEST_NAME}
    COMPONENT testing
    DESTINATION bin/gtests
    EXCLUDE_FROM_ALL
  )
endfunction()

ConfigureNativeTest(CUDF_SPARK_LIB PUBLIC_HEADERS_ONLY cudf_spark_lib.cpp)
ConfigureNativeTest(JSON_PATH PUBLIC_HEADERS_ONLY json_path.cpp)
ConfigureNativeTest(MULTIPLY PUBLIC_HEADERS_ONLY multiply.cpp)
ConfigureNativeTest(EXCEPTION_WITH_ROW_INDEX PUBLIC_HEADERS_ONLY exception_with_row_index.cpp)
ConfigureNativeTest(DEFINITIONS definitions.cu)
ConfigureNativeTest(UTILITIES utilities.cpp)
ConfigureNativeTest(DATA_ARROW PUBLIC_HEADERS_ONLY data_arrow.cpp)
ConfigureNativeTest(EXPRESSIONS engine.cpp)
ConfigureNativeTest(SCALARS PUBLIC_HEADERS_ONLY scalars.cpp)
add_dependencies(EXPRESSIONS expression_proto_headers)
target_include_directories(EXPRESSIONS PRIVATE "${CUDF_SPARK_LIB_BINARY_DIR}")
target_link_libraries(EXPRESSIONS PRIVATE protobuf::libprotobuf-lite)

target_include_directories(DATA_ARROW SYSTEM PRIVATE "${ARROW_ABI_INCLUDE_DIR}")
ConfigureNativeTest(AGENT_E1_DEC_ARITH PUBLIC_HEADERS_ONLY test_agent_e1_dec_arith.cpp)
ConfigureNativeTest(CONDITIONALS PUBLIC_HEADERS_ONLY test_agent_e2_pred_cond.cpp)
ConfigureNativeTest(CAST_JSON PUBLIC_HEADERS_ONLY test_agent_e3_cast_json.cpp)
ConfigureNativeTest(DATE_STRING PUBLIC_HEADERS_ONLY test_agent_e4_date_str.cpp)
ConfigureNativeTest(PARQUET_IO PUBLIC_HEADERS_ONLY test_agent_o1_parquet_io.cpp)
find_package(kvikio CONFIG QUIET)
if(TARGET kvikio::kvikio)
  find_path(CUFILE_INCLUDE_DIR cufile.h HINTS ${CUDAToolkit_INCLUDE_DIRS}
            "${CUDF_INSTALL_DIR}/targets/${CMAKE_SYSTEM_PROCESSOR}-linux/include")
  if(CUFILE_INCLUDE_DIR)
    target_include_directories(PARQUET_IO SYSTEM PRIVATE "${CUFILE_INCLUDE_DIR}")
  endif()
  target_link_libraries(PARQUET_IO PRIVATE kvikio::kvikio)
  target_compile_definitions(PARQUET_IO PRIVATE HAVE_KVIKIO)
endif()
option(PARQUET_IO_BENCHMARK "Enable Arrow parity and throughput tests" OFF)
if(PARQUET_IO_BENCHMARK)
  find_package(Parquet CONFIG REQUIRED)
  target_link_libraries(PARQUET_IO PRIVATE Parquet::parquet_shared)
  target_compile_definitions(PARQUET_IO PRIVATE PARQUET_IO_BENCHMARK)
  add_test(NAME PARQUET_IO_10M COMMAND PARQUET_IO --gtest_also_run_disabled_tests
           --gtest_filter=ParquetIO.DISABLED_TenMillion)
endif()
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
  pkg_check_modules(BROTLIENC QUIET IMPORTED_TARGET libbrotlienc)
  if(TARGET PkgConfig::BROTLIENC)
    target_compile_definitions(PARQUET_IO PRIVATE HAVE_BROTLI_ENCODER)
    target_link_libraries(PARQUET_IO PRIVATE PkgConfig::BROTLIENC)
  endif()
endif()
ConfigureNativeTest(JOIN_CHAIN PUBLIC_HEADERS_ONLY test_agent_o2_join_chain.cpp)
ConfigureNativeTest(AGG_WINDOW PUBLIC_HEADERS_ONLY test_agent_o3_agg_window.cpp)
ConfigureNativeTest(OPS_SHUFFLE PUBLIC_HEADERS_ONLY ops_shuffle.cpp)
ConfigureNativeTest(OPS_PARQUET PUBLIC_HEADERS_ONLY ops_parquet.cpp)
find_library(OPS_BROTLI_LIBRARY NAMES brotlienc libbrotlienc.so.1)
if(OPS_BROTLI_LIBRARY)
  target_compile_definitions(OPS_PARQUET PRIVATE OPS_TEST_BROTLI)
  target_link_libraries(OPS_PARQUET PRIVATE "${OPS_BROTLI_LIBRARY}")
endif()
ConfigureNativeTest(OPS_STATEFUL PUBLIC_HEADERS_ONLY ops_stateful.cpp)
ConfigureNativeTest(ELASTIC_RUNTIME_TEST PUBLIC_HEADERS_ONLY elastic_runtime.cpp)
ConfigureNativeTest(STREAMING_PRIMITIVES PUBLIC_HEADERS_ONLY streaming_primitives.cpp)
ConfigureNativeTest(PUSH_CONCAT_SLAB PUBLIC_HEADERS_ONLY push_concat_slab.cpp)
ConfigureNativeTest(CUCASCADE_SPILL_OPS PUBLIC_HEADERS_ONLY cucascade_spill_ops.cpp)
ConfigureNativeTest(STAGE_PLAN_EXECUTOR PUBLIC_HEADERS_ONLY stage_plan_executor.cpp)
ConfigureNativeTest(RTM500_AND_SATURATION_OPS PUBLIC_HEADERS_ONLY rtm500_and_saturation_ops.cpp)
target_link_options(
  CUCASCADE_SPILL_OPS
  PRIVATE "LINKER:--wrap=cudaMemcpyBatchAsync" "LINKER:--wrap=cudaMemcpyBatchAsync_ptsz"
)
target_link_options(
  STAGE_PLAN_EXECUTOR
  PRIVATE "LINKER:--wrap=cudaMemcpyBatchAsync" "LINKER:--wrap=cudaMemcpyBatchAsync_ptsz"
)
target_link_options(
  RTM500_AND_SATURATION_OPS
  PRIVATE "LINKER:--wrap=cudaMemcpyBatchAsync" "LINKER:--wrap=cudaMemcpyBatchAsync_ptsz"
)
if(TARGET kvikio::kvikio)
  if(CUFILE_INCLUDE_DIR)
    target_include_directories(STAGE_PLAN_EXECUTOR SYSTEM PRIVATE "${CUFILE_INCLUDE_DIR}")
    target_include_directories(RTM500_AND_SATURATION_OPS SYSTEM PRIVATE "${CUFILE_INCLUDE_DIR}")
  endif()
  target_link_libraries(STAGE_PLAN_EXECUTOR PRIVATE kvikio::kvikio)
  target_compile_definitions(STAGE_PLAN_EXECUTOR PRIVATE HAVE_KVIKIO)
  target_link_libraries(RTM500_AND_SATURATION_OPS PRIVATE kvikio::kvikio)
  target_compile_definitions(RTM500_AND_SATURATION_OPS PRIVATE HAVE_KVIKIO)
endif()

set(_ops_bloom "${CUDF_DIR}/python/cudf/cudf/tests/data/parquet/")
if(EXISTS "${_ops_bloom}data_index_bloom_encoding_with_length.parquet"
   AND EXISTS "${_ops_bloom}data_index_bloom_encoding_stats.parquet")
  target_compile_definitions(OPS_PARQUET PRIVATE OPS_BLOOM_FIXTURE="${_ops_bloom}")
endif()

if(CUDF_SPARK_LIB_INSTALL)
  add_test(
    NAME CUDF_SPARK_LIB_CONSUMER_SMOKE
    COMMAND
      "${CMAKE_COMMAND}"
      "-DCUDF_SPARK_LIB_BUILD_DIR=${CUDF_SPARK_LIB_BINARY_DIR}"
      "-DCUDF_SPARK_LIB_SOURCE_DIR=${CUDF_SPARK_LIB_SOURCE_DIR}"
      "-DCUDF_SPARK_LIB_VERSION=${PROJECT_VERSION}"
      "-DCUDF_INSTALL_DIR=${CUDF_INSTALL_DIR}"
      "-DCMAKE_GENERATOR=${CMAKE_GENERATOR}"
      "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
      "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
      "-DCMAKE_PREFIX_PATH=${CMAKE_PREFIX_PATH}"
      -P "${CMAKE_CURRENT_SOURCE_DIR}/run_consumer_smoke_test.cmake"
  )
endif()

add_executable(STREAM_DMA stream_dma.cpp)
target_link_libraries(STREAM_DMA PRIVATE cudf_spark::cudf_spark_lib CUDA::cudart_static)
add_test(NAME STREAM_DMA COMMAND STREAM_DMA)

# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 4.3 FATAL_ERROR)

if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
  set(_default_cudf_dir "${CMAKE_CURRENT_SOURCE_DIR}/../../thirdparty/cudf")
  if(DEFINED ENV{CUDF_ROOT} AND NOT "$ENV{CUDF_ROOT}" STREQUAL "")
    set(_default_cudf_dir "$ENV{CUDF_ROOT}")
  endif()
  set(CUDF_DIR "${_default_cudf_dir}" CACHE STRING "path to cudf repository")
  set(CUDF_INSTALL_DIR "$ENV{CUDF_INSTALL_DIR}" CACHE STRING "path to libcudf install root")
  set(CUDA_STATIC_RUNTIME ON)
  include("${CUDF_DIR}/cmake/rapids_config.cmake")
  include(rapids-cmake)
  include(rapids-cpm)
  include(rapids-cuda)
  include(rapids-export)
  include(rapids-find)
  rapids_cpm_init()
  rapids_cuda_init_architectures(CUDF_SPARK_LIB)
endif()

# Record caller intent before options/dependencies populate cache variables.
set(_cudf_spark_user_set_shared FALSE)
if(DEFINED BUILD_SHARED_LIBS)
  set(_cudf_spark_user_set_shared TRUE)
  set(_cudf_spark_user_shared_val "${BUILD_SHARED_LIBS}")
endif()

if(NOT DEFINED CUDF_USE_PER_THREAD_DEFAULT_STREAM)
  set(_cudf_spark_ptds_user_set FALSE)
elseif(DEFINED CACHE{_CUDF_SPARK_PTDS_INHERITED}
       AND "${CUDF_USE_PER_THREAD_DEFAULT_STREAM}" STREQUAL "$CACHE{_CUDF_SPARK_PTDS_INHERITED}")
  set(_cudf_spark_ptds_user_set FALSE)
else()
  set(_cudf_spark_ptds_user_set TRUE)
  unset(_CUDF_SPARK_PTDS_INHERITED CACHE)
endif()

project(CUDF_SPARK_LIB VERSION 27.02.00 LANGUAGES CXX CUDA)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

option(CUDF_USE_PER_THREAD_DEFAULT_STREAM "Build with per-thread default stream" ON)
option(CUDF_SPARK_ENABLE_CUCASCADE "Enable NVIDIA/cuCascade 3-tier memory & disk spill" ON)
option(BUILD_TESTS "Configure CMake to build tests" OFF)
option(HIDE_PRIVATE_CUDA_SYMBOLS "Hide private symbols from static CUDA compiler libraries" ON)
option(CUDF_SPARK_LIB_INSTALL "Install cudf_spark_lib targets, headers, and CMake package"
       ${CUDF_SPARK_LIB_IS_TOP_LEVEL})
set(CUDF_SPARK_LIB_BUILD_SHARED "AUTO" CACHE STRING
    "Build cudf_spark_lib as a shared library (AUTO, ON, OFF)")
set(CUCASCADE_ROOT "$ENV{CUCASCADE_ROOT}" CACHE PATH
    "Optional path to NVIDIA/cuCascade source or install directory")
set(CUCASCADE_SOURCE_DIR "" CACHE PATH
    "Optional local source directory override for NVIDIA/cuCascade")
set(RMM_LOGGING_LEVEL "INFO" CACHE STRING "Choose the logging level.")

rapids_find_package(CUDAToolkit REQUIRED)
if(CUDF_SPARK_LIB_IS_TOP_LEVEL)
  rapids_cmake_build_type("Release")
endif()

if(CUDF_INSTALL_DIR)
  list(PREPEND CMAKE_PREFIX_PATH
    "${CUDF_INSTALL_DIR}" "${CUDF_INSTALL_DIR}/lib64/cmake" "${CUDF_INSTALL_DIR}/lib/cmake")
endif()

if(BUILD_TESTS AND NOT TARGET GTest::gtest)
  include(${rapids-cmake-dir}/cpm/gtest.cmake)
  rapids_cpm_gtest(BUILD_STATIC)
endif()

if(NOT TARGET cudf::cudf)
  rapids_find_package(cudf REQUIRED)
endif()

if(BUILD_TESTS AND NOT TARGET cudf::cudftestutil)
  get_target_property(_cudf_absorbed cudf::cudf CUDF_STATIC_LINKED_PROJECTS)
  if(_cudf_absorbed AND "rmm" IN_LIST _cudf_absorbed AND NOT TARGET rmm::rmm)
    add_library(rmm::rmm INTERFACE IMPORTED)
    target_link_libraries(rmm::rmm INTERFACE cudf::cudf)
  endif()
  rapids_find_package(cudf REQUIRED COMPONENTS testing)
endif()

get_target_property(_cudf_defs cudf::cudf INTERFACE_COMPILE_DEFINITIONS)
set(_cudf_has_ptds FALSE)
if(_cudf_defs AND "CUDF_USE_PER_THREAD_DEFAULT_STREAM" IN_LIST _cudf_defs)
  set(_cudf_has_ptds TRUE)
endif()
if(_cudf_spark_ptds_user_set)
  if((CUDF_USE_PER_THREAD_DEFAULT_STREAM AND NOT _cudf_has_ptds)
     OR (NOT CUDF_USE_PER_THREAD_DEFAULT_STREAM AND _cudf_has_ptds))
    message(FATAL_ERROR
      "CUDF_USE_PER_THREAD_DEFAULT_STREAM=${CUDF_USE_PER_THREAD_DEFAULT_STREAM} conflicts with "
      "the installed cudf::cudf target (PTDS=${_cudf_has_ptds}). Pass "
      "-UCUDF_USE_PER_THREAD_DEFAULT_STREAM to clear any cached value and inherit from "
      "cudf::cudf, or set it to match.")
  endif()
else()
  set(CUDF_USE_PER_THREAD_DEFAULT_STREAM ${_cudf_has_ptds} CACHE BOOL
      "Build with per-thread default stream (inherited from cudf::cudf)" FORCE)
  set(_CUDF_SPARK_PTDS_INHERITED "${CUDF_USE_PER_THREAD_DEFAULT_STREAM}" CACHE INTERNAL "" FORCE)
endif()

if(NOT TARGET nvtx3::nvtx3-cpp)
  find_package(nvtx3 QUIET)
endif()
if(NOT TARGET nvtx3::nvtx3-cpp)
  set(_nvtx3_inc "")
  get_target_property(_cudf_incs cudf::cudf INTERFACE_INCLUDE_DIRECTORIES)
  foreach(_inc_dir IN LISTS _cudf_incs)
    if(NOT _inc_dir MATCHES "^\\$<" AND EXISTS "${_inc_dir}/nvtx3/nvtx3.hpp")
      set(_nvtx3_inc "${_inc_dir}")
      break()
    endif()
  endforeach()
  if(NOT _nvtx3_inc AND CUDF_INSTALL_DIR AND EXISTS "${CUDF_INSTALL_DIR}/include/nvtx3/nvtx3.hpp")
    set(_nvtx3_inc "${CUDF_INSTALL_DIR}/include")
  endif()
  if(_nvtx3_inc)
    add_library(nvtx3::nvtx3-cpp INTERFACE IMPORTED)
    target_include_directories(nvtx3::nvtx3-cpp SYSTEM INTERFACE "${_nvtx3_inc}")
  else()
    include(${rapids-cmake-dir}/cpm/nvtx3.cmake)
    rapids_cpm_nvtx3()
  endif()
endif()

# Non-installed build-local INTERFACE targets shared between cpp/lib and JNI adapter
if(NOT TARGET cudf_spark::nvtx)
  add_library(cudf_spark_nvtx INTERFACE)
  add_library(cudf_spark::nvtx ALIAS cudf_spark_nvtx)
  target_include_directories(cudf_spark_nvtx INTERFACE
    "$<BUILD_INTERFACE:${CUDF_SPARK_LIB_SOURCE_DIR}/internal/instrumentation>")
  target_link_libraries(cudf_spark_nvtx INTERFACE nvtx3::nvtx3-cpp)
endif()

if(NOT TARGET cudf_spark::internal_support)
  add_library(cudf_spark_internal_support INTERFACE)
  add_library(cudf_spark::internal_support ALIAS cudf_spark_internal_support)
  target_include_directories(cudf_spark_internal_support INTERFACE
    "$<BUILD_INTERFACE:${CUDF_SPARK_LIB_SOURCE_DIR}/internal/support>")
endif()

if(CUDF_SPARK_ENABLE_CUCASCADE)
  find_package(Threads REQUIRED)
  find_package(OpenSSL REQUIRED)
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(_cudf_spark_uring_probe QUIET liburing)
  if(NOT _cudf_spark_uring_probe_FOUND)
    include(FetchContent)
    set(_liburing_prefix "${CMAKE_CURRENT_BINARY_DIR}/_deps/liburing-install")
    if(NOT EXISTS "${_liburing_prefix}/lib/pkgconfig/liburing.pc")
      FetchContent_Declare(
        cudf_spark_liburing
        GIT_REPOSITORY https://github.com/axboe/liburing.git
        GIT_TAG liburing-2.6
        EXCLUDE_FROM_ALL
      )
      FetchContent_GetProperties(cudf_spark_liburing)
      if(NOT cudf_spark_liburing_POPULATED)
        FetchContent_MakeAvailable(cudf_spark_liburing)
      endif()
      execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "CFLAGS=-O3 -fPIC"
                ./configure "--prefix=${_liburing_prefix}"
        WORKING_DIRECTORY "${cudf_spark_liburing_SOURCE_DIR}"
        RESULT_VARIABLE _uring_cfg_rc
      )
      if(NOT _uring_cfg_rc EQUAL 0)
        message(FATAL_ERROR "Failed to configure bundled static liburing (${_uring_cfg_rc})")
      endif()
      execute_process(
        COMMAND "${CMAKE_COMMAND}" -E env "CFLAGS=-O3 -fPIC"
                make -j8 install
        WORKING_DIRECTORY "${cudf_spark_liburing_SOURCE_DIR}"
        RESULT_VARIABLE _uring_make_rc
      )
      if(NOT _uring_make_rc EQUAL 0)
        message(FATAL_ERROR "Failed to build bundled static liburing (${_uring_make_rc})")
      endif()
      file(GLOB _uring_shared_libs "${_liburing_prefix}/lib/liburing*.so*")
      if(_uring_shared_libs)
        file(REMOVE ${_uring_shared_libs})
      endif()
    endif()
    if(DEFINED ENV{PKG_CONFIG_PATH} AND NOT "$ENV{PKG_CONFIG_PATH}" STREQUAL "")
      set(ENV{PKG_CONFIG_PATH} "${_liburing_prefix}/lib/pkgconfig:$ENV{PKG_CONFIG_PATH}")
    else()
      set(ENV{PKG_CONFIG_PATH} "${_liburing_prefix}/lib/pkgconfig")
    endif()
  endif()

  if(NOT TARGET rmm::rmm)
    find_package(rmm QUIET CONFIG)
    if(NOT TARGET rmm::rmm)
      add_library(rmm::rmm INTERFACE IMPORTED)
      target_link_libraries(rmm::rmm INTERFACE cudf::cudf)
    endif()
  endif()

  set(_cucascade_local_src "")
  if(CUCASCADE_SOURCE_DIR AND EXISTS "${CUCASCADE_SOURCE_DIR}/CMakeLists.txt")
    set(_cucascade_local_src "${CUCASCADE_SOURCE_DIR}")
  elseif(CUCASCADE_ROOT AND EXISTS "${CUCASCADE_ROOT}/CMakeLists.txt")
    set(_cucascade_local_src "${CUCASCADE_ROOT}")
  endif()

  set(CUCASCADE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
  set(CUCASCADE_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
  set(CUCASCADE_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
  set(CUCASCADE_BUILD_STATIC_LIBS ON CACHE BOOL "" FORCE)
  set(CUCASCADE_BUILD_CUDF ON CACHE BOOL "" FORCE)
  set(CUCASCADE_BUILD_IO ON CACHE BOOL "" FORCE)
  set(CUCASCADE_TOPOLOGY_ONLY OFF CACHE BOOL "" FORCE)

  if(_cucascade_local_src)
    CPMFindPackage(
      NAME cuCascade
      SOURCE_DIR "${_cucascade_local_src}"
      EXCLUDE_FROM_ALL YES
    )
  else()
    CPMFindPackage(
      NAME cuCascade
      GIT_REPOSITORY https://github.com/NVIDIA/cuCascade.git
      GIT_TAG main
      EXCLUDE_FROM_ALL YES
    )
  endif()

  if(OpenSSL_VERSION VERSION_LESS "3.3.0")
    set(_cucascade_ossl_compat "${CMAKE_CURRENT_BINARY_DIR}/cucascade_openssl_compat.hpp")
    file(WRITE "${_cucascade_ossl_compat}" [=[
#pragma once
#include <openssl/opensslv.h>
#if OPENSSL_VERSION_NUMBER < 0x30300000L
#include <openssl/ssl.h>
#include <openssl/x509_vfy.h>
#include <ctime>
inline std::time_t SSL_SESSION_get_time_ex(SSL_SESSION const* s) noexcept
{
  return static_cast<std::time_t>(SSL_SESSION_get_time(s));
}
inline STACK_OF(X509_OBJECT)* X509_STORE_get1_objects(X509_STORE* store) noexcept
{
  if (store == nullptr || !X509_STORE_lock(store)) { return nullptr; }
  STACK_OF(X509_OBJECT)* src = X509_STORE_get0_objects(store);
  int const count = src != nullptr ? sk_X509_OBJECT_num(src) : 0;
  STACK_OF(X509_OBJECT)* dst = sk_X509_OBJECT_new_reserve(nullptr, count);
  if (dst != nullptr) {
    for (int i = 0; i < count; ++i) {
      X509_OBJECT* obj = sk_X509_OBJECT_value(src, i);
      if (!X509_OBJECT_up_ref_count(obj) || sk_X509_OBJECT_push(dst, obj) <= 0) {
        sk_X509_OBJECT_pop_free(dst, X509_OBJECT_free);
        dst = nullptr;
        break;
      }
    }
  }
  X509_STORE_unlock(store);
  return dst;
}
#endif
]=])
    target_compile_options(
      cucascade_io_objects
      PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-include${_cucascade_ossl_compat}>"
    )
  endif()

  if(CUDF_USE_PER_THREAD_DEFAULT_STREAM)
    foreach(_cc_tgt IN ITEMS cucascade_objects cucascade_io_objects cucascade_cudf_objects)
      if(TARGET ${_cc_tgt})
        target_compile_definitions(
          ${_cc_tgt} PRIVATE CUDA_API_PER_THREAD_DEFAULT_STREAM CUDF_USE_PER_THREAD_DEFAULT_STREAM
        )
      endif()
    endforeach()
  endif()

  pkg_check_modules(CUDF_SPARK_LIBURING REQUIRED liburing)
  set(_cucascade_uring_libs ${CUDF_SPARK_LIBURING_LINK_LIBRARIES})
endif()

get_target_property(CUDF_CXX_FLAGS cudf::cudf CUDF_CXX_FLAGS)
get_target_property(CUDF_CUDA_FLAGS cudf::cudf CUDF_CUDA_FLAGS)
get_target_property(CUDF_CXX_DEFINITIONS cudf::cudf CUDF_CXX_DEFINITIONS)
get_target_property(CUDF_CUDA_DEFINITIONS cudf::cudf CUDF_CUDA_DEFINITIONS)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

get_target_property(_cudf_lib_type cudf::cudf TYPE)
string(TOUPPER "${CUDF_SPARK_LIB_BUILD_SHARED}" _build_shared_mode)
if(CUDF_SPARK_LIB_FORCE_STATIC_PIC)
  set(_cudf_spark_lib_type STATIC)
elseif(_build_shared_mode STREQUAL "AUTO")
  if(_cudf_spark_user_set_shared)
    if(_cudf_spark_user_shared_val)
      set(_cudf_spark_lib_type SHARED)
    else()
      set(_cudf_spark_lib_type STATIC)
    endif()
  elseif(_cudf_lib_type STREQUAL "STATIC_LIBRARY")
    set(_cudf_spark_lib_type STATIC)
  else()
    set(_cudf_spark_lib_type SHARED)
  endif()
elseif(_build_shared_mode MATCHES "^(ON|TRUE|YES|1)$")
  set(_cudf_spark_lib_type SHARED)
elseif(_build_shared_mode MATCHES "^(OFF|FALSE|NO|0)$")
  set(_cudf_spark_lib_type STATIC)
else()
  message(FATAL_ERROR
    "Invalid CUDF_SPARK_LIB_BUILD_SHARED='${CUDF_SPARK_LIB_BUILD_SHARED}'. "
    "Expected AUTO, ON/TRUE/YES/1, or OFF/FALSE/NO/0.")
endif()

if(_cudf_spark_lib_type STREQUAL "SHARED" AND _cudf_lib_type STREQUAL "STATIC_LIBRARY")
  message(FATAL_ERROR
    "Cannot build shared cudf_spark_lib against a static cudf::cudf library because cudf::cudf "
    "is linked PUBLIC, which would embed duplicate static copies of libcudf in both "
    "libcudf_spark_lib.so and downstream consumers.")
endif()

add_library(
  cudf_spark_lib ${_cudf_spark_lib_type}
  src/agg/streaming_pre_agg.cu
  src/arithmetic/arithmetic.cu
  src/codec/column_codecs.cu
  src/join/dense_key_join.cu
  src/parquet/parquet_page_coalesce.cu
  src/runtime/device_calibrator.cu
  src/runtime/elastic_lifecycle.cpp
  src/runtime/offload_cost_model.cpp
  src/runtime/stream_dma.cu
  src/cast/cast.cu
  src/conditionals/column_handle.cpp
  src/conditionals/conditionals.cu
  src/datetime/datetime.cu
  src/datetime/session_format.cu
  src/datetime/session_timezone.cpp
  src/json/json_eval.cu
  src/ops/agg_window.cu
  src/ops/exact_reduction.cu
  src/ops/frames.cu
  src/ops/io_parquet.cu
  src/ops/join_chain.cu
  src/ops/join_chain_executor.cu
  src/ops/kudo_split_assemble.cu
  src/ops/nested_parquet_sink.cu
  src/ops/packed_pages.cu
  src/ops/parquet_io.cu
  src/ops/parquet_sink.cpp
  src/ops/partial_rank.cu
  src/ops/partial_stage.cu
  src/ops/push_concat_slab.cpp
  src/ops/shuffle_router.cu
  src/ops/subgraph_executor.cu
  src/plan/stage_plan_executor.cpp
  src/spill/cucascade_pool.cpp
  src/spill/out_of_core_ops.cpp
  src/strings/strings.cu
  src/arithmetic/decimal_utils.cu
  src/cast/checked.cu
  src/strings/scalars.cpp
  src/datetime/format.cu
  src/datetime/timezone.cpp
  src/arithmetic/multiply.cu
  src/arithmetic/round_float.cu
  src/json/json_path.cpp
  src/data/materialize.cpp
  src/interop/arrow_device.cu
  src/utilities/exception_with_row_index_utilities.cu
  src/utilities/utilities.cu
)
add_library(cudf_spark::cudf_spark_lib ALIAS cudf_spark_lib)
find_library(OPS_LZ4_LIBRARY NAMES lz4 REQUIRED)
if(NOT TARGET nvcomp::nvcomp AND NOT TARGET nvcomp::nvcomp_static)
  find_package(nvcomp CONFIG REQUIRED)
endif()
find_path(NVJITLINK_INCLUDE_DIR nvJitLink.h HINTS ${CUDAToolkit_INCLUDE_DIRS} REQUIRED)
set_source_files_properties(src/expr/jit.cpp PROPERTIES INCLUDE_DIRECTORIES "${NVJITLINK_INCLUDE_DIR}")
find_path(ARROW_ABI_INCLUDE_DIR arrow/c/abi.h REQUIRED)
target_include_directories(cudf_spark_lib SYSTEM PRIVATE "${ARROW_ABI_INCLUDE_DIR}")
target_link_libraries(cudf_spark_lib PRIVATE "${OPS_LZ4_LIBRARY}")
if(TARGET nvcomp::nvcomp)
  target_link_libraries(cudf_spark_lib PRIVATE nvcomp::nvcomp)
else()
  target_link_libraries(cudf_spark_lib PRIVATE nvcomp::nvcomp_static)
endif()
# V1 page headers use the compact protocol from the matching cuDF source.
set_source_files_properties(src/ops/parquet_sink.cpp PROPERTIES
  INCLUDE_DIRECTORIES "${CUDF_DIR}/cpp/src/io/parquet")

find_package(Protobuf CONFIG REQUIRED)
protobuf_generate(LANGUAGE cpp APPEND_PATH OUT_VAR expression_proto PROTOS proto/extended_expression.proto)
if(BUILD_TESTS)
  # Tests include the private generated header directly.
  add_custom_target(expression_proto_headers DEPENDS ${expression_proto})
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS src/expr/eval.cuh)
file(READ src/expr/eval.cuh DEVICE_SOURCE)
configure_file(src/expr/source.hpp.in source.hpp @ONLY)
target_sources(cudf_spark_lib PRIVATE ${expression_proto} src/expr/engine.cpp src/expr/jit.cpp
                                      src/expr/execute.cu src/expr/json.cu)
target_include_directories(cudf_spark_lib PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(cudf_spark_lib PRIVATE protobuf::libprotobuf-lite CUDA::cuda_driver
                                             CUDA::nvrtc CUDA::nvJitLink ${CMAKE_DL_LIBS})

target_sources(
  cudf_spark_lib
  PUBLIC FILE_SET HEADERS
         BASE_DIRS "${CUDF_SPARK_LIB_SOURCE_DIR}/include"
         FILES
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/arithmetic.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/cast.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/column_codecs.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/conditionals.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/datetime.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/dense_key_join.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/json_eval.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/memory_estimator.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/agg_window.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/batch.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/exact_reduction.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/io_parquet.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/join_chain.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/join_chain_executor.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/kudo_split_assemble.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/nested_parquet_sink.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/packed_pages.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/parquet_io.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/partial_rank.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/partial_stage.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/push_concat_slab.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/shuffle_router.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/ops/subgraph_executor.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/parquet_page_coalesce.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/parquet_page_upload.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/plan/stage_plan_ir.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/spill/cucascade_pool.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/spill/out_of_core_ops.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/streaming_pre_agg.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/strings.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/decimal_utils.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/data/logical_type.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/data/column_handle.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/data/batch_view.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/runtime/device_calibrator.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/runtime/elastic_lifecycle.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/runtime/exec_context.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/runtime/offload_cost_model.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/runtime/stream_dma.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/interop/arrow_device.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/expr/engine.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/expr/scalars.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/exception_with_row_index.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/exception_with_row_index_utilities.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/json_path.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/multiply.hpp"
           "${CUDF_SPARK_LIB_SOURCE_DIR}/include/cudf_spark/round_float.hpp"
)

set_target_properties(
  cudf_spark_lib
  PROPERTIES BUILD_RPATH "\$ORIGIN"
             INSTALL_RPATH "\$ORIGIN"
             CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CXX_EXTENSIONS ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
             POSITION_INDEPENDENT_CODE ON
             INTERFACE_POSITION_INDEPENDENT_CODE ON
             CUDA_RUNTIME_LIBRARY Static
)

target_compile_options(
  cudf_spark_lib PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_FLAGS}>"
                         "$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_FLAGS}>"
)

target_include_directories(cudf_spark_lib SYSTEM PRIVATE "${CUDAToolkit_INCLUDE_DIRS}")

target_compile_definitions(
  cudf_spark_lib PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:${CUDF_CXX_DEFINITIONS}>"
                        "$<BUILD_INTERFACE:$<$<COMPILE_LANGUAGE:CUDA>:${CUDF_CUDA_DEFINITIONS}>>"
)

target_link_libraries(
  cudf_spark_lib
  PUBLIC cudf::cudf
         "$<LINK_ONLY:$<TARGET_NAME_IF_EXISTS:zstd::libzstd_static>>"
  PRIVATE "$<BUILD_LOCAL_INTERFACE:cudf_spark::nvtx>"
          "$<BUILD_LOCAL_INTERFACE:cudf_spark::internal_support>"
)

if(CUDF_SPARK_ENABLE_CUCASCADE)
  target_sources(
    cudf_spark_lib
    PRIVATE $<TARGET_OBJECTS:cucascade_topology_discovery_objects>
            $<TARGET_OBJECTS:cucascade_objects>
            $<TARGET_OBJECTS:cucascade_io_objects>
            $<TARGET_OBJECTS:cucascade_cudf_objects>
  )
  target_include_directories(
    cudf_spark_lib SYSTEM
    PRIVATE "${cuCascade_SOURCE_DIR}/include"
  )
  target_compile_definitions(
    cudf_spark_lib
    PRIVATE CUDF_SPARK_HAS_CUCASCADE=1
            CUCASCADE_MIN_LOG_LEVEL=${CUCASCADE_MIN_LOG_LEVEL}
  )
  target_link_libraries(
    cudf_spark_lib
    PRIVATE Threads::Threads
            OpenSSL::SSL
            OpenSSL::Crypto
            CUDA::nvml_static
            CUDA::cudart_static
            ${CMAKE_DL_LIBS}
            ${_cucascade_uring_libs}
  )
  if(_cudf_spark_lib_type STREQUAL "SHARED")
    target_link_options(cudf_spark_lib PRIVATE "LINKER:--exclude-libs,libnvidia-ml")
  endif()
endif()

if(_cudf_spark_lib_type STREQUAL "SHARED")
  if(HIDE_PRIVATE_CUDA_SYMBOLS)
    target_link_options(
      cudf_spark_lib
      PRIVATE "LINKER:--exclude-libs,libnvrtc_static.a"
              "LINKER:--exclude-libs,libnvrtc-builtins_static.a"
              "LINKER:--exclude-libs,libnvptxcompiler_static.a"
              "LINKER:--exclude-libs,libnvJitLink_static.a"
              "LINKER:--exclude-libs,libnvcomp_static.a"
    )
  endif()
  rapids_cuda_set_runtime(cudf_spark_lib USE_STATIC ON)
endif()

if(CUDF_SPARK_LIB_INSTALL)
  if(NOT cudf_VERSION)
    get_target_property(cudf_VERSION cudf::cudf VERSION)
  endif()
  if(NOT cudf_VERSION)
    message(FATAL_ERROR "Unable to determine installed cudf_VERSION for package config generation.")
  endif()

  install(
    TARGETS cudf_spark_lib
    EXPORT cudf_spark_lib-targets
    ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
    FILE_SET HEADERS DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )

  install(
    EXPORT cudf_spark_lib-targets
    FILE cudf_spark_lib-targets.cmake
    NAMESPACE cudf_spark::
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cudf_spark_lib"
  )

  configure_package_config_file(
    "${CUDF_SPARK_LIB_SOURCE_DIR}/cmake/cudf_spark_lib-config.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/cudf_spark_lib-config.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cudf_spark_lib"
  )

  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/cudf_spark_lib-config-version.cmake"
    VERSION "${PROJECT_VERSION}"
    COMPATIBILITY SameMinorVersion
  )

  install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/cudf_spark_lib-config.cmake"
          "${CMAKE_CURRENT_BINARY_DIR}/cudf_spark_lib-config-version.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/cudf_spark_lib"
  )
endif()

if(BUILD_TESTS)
  include(CTest)
  add_subdirectory(tests)
endif()

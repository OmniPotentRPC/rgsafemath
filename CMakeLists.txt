cmake_minimum_required(VERSION 3.22)
# [[[cog import rgsafemath_version as v; cog.outl(f"project(rgsafemath VERSION {v.MAJOR}.{v.MINOR}.{v.PATCH} LANGUAGES C CXX)")]]]
project(rgsafemath VERSION 0.13.0 LANGUAGES C CXX)
# [[[end]]]

option(RGSAFEMATH_BUILD_TESTS "Build C/C++ tests" ON)
option(RGSAFEMATH_BUILD_FORTRAN "Build Fortran 2008 bindings" ON)
option(RGSAFEMATH_WITH_HIGHWAY "Build optional Google Highway portable multi-ISA SIMD library when libhwy is available" OFF)
set(RGSAFEMATH_WITH_MPI "AUTO" CACHE STRING "Tests with MPI: AUTO, ON, or OFF")
set(RGSAFEMATH_WITH_UCX "AUTO" CACHE STRING "Test with UCX: AUTO, ON, or OFF")
set_property(CACHE RGSAFEMATH_WITH_MPI RGSAFEMATH_WITH_UCX PROPERTY STRINGS AUTO ON OFF)

find_program(CARGO_EXECUTABLE cargo REQUIRED)

set(RGSAFEMATH_CARGO_TARGET_DIR "${CMAKE_BINARY_DIR}/cargo-target")
set(RGSAFEMATH_CARGO_TARGET "$ENV{CARGO_BUILD_TARGET}" CACHE STRING "Rust target for Cargo; empty builds for the host")
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(RGSAFEMATH_CARGO_PROFILE "debug")
  set(RGSAFEMATH_CARGO_FLAGS "")
else()
  set(RGSAFEMATH_CARGO_PROFILE "release")
  set(RGSAFEMATH_CARGO_FLAGS "--release")
endif()

if(WIN32)
  set(RGSAFEMATH_LIB_NAME "rgsafemath.lib")
else()
  set(RGSAFEMATH_LIB_NAME "librgsafemath.a")
endif()
# The Ninja generator rewrites a backslash in a recorded path.
# Keep the Cargo target in a literal file and stage the library at a fixed path.
set(RGSAFEMATH_CARGO_TARGET_FILE "${CMAKE_BINARY_DIR}/rgsafemath-cargo-target.cmake")
file(WRITE "${RGSAFEMATH_CARGO_TARGET_FILE}" "set(RGSAFEMATH_RECORDED_TARGET [==[${RGSAFEMATH_CARGO_TARGET}]==])\n")
set(RGSAFEMATH_STATIC_LIB "${CMAKE_BINARY_DIR}/rgsafemath-stage/${RGSAFEMATH_LIB_NAME}")
if(CMAKE_HOST_WIN32)
  set(RGSAFEMATH_HOST_WIN32 ON)
else()
  set(RGSAFEMATH_HOST_WIN32 OFF)
endif()

add_custom_command(
  OUTPUT "${RGSAFEMATH_STATIC_LIB}"
  COMMAND "${CMAKE_COMMAND}"
          "-DRGSAFEMATH_TARGET_FILE=${RGSAFEMATH_CARGO_TARGET_FILE}"
          "-DRGSAFEMATH_TARGET_DIR=${RGSAFEMATH_CARGO_TARGET_DIR}"
          "-DRGSAFEMATH_PROFILE=${RGSAFEMATH_CARGO_PROFILE}"
          "-DRGSAFEMATH_LIB_NAME=${RGSAFEMATH_LIB_NAME}"
          "-DRGSAFEMATH_STAGED=${RGSAFEMATH_STATIC_LIB}"
          "-DRGSAFEMATH_CARGO=${CARGO_EXECUTABLE}"
          "-DRGSAFEMATH_MANIFEST=${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
          "-DRGSAFEMATH_HOST_WIN32=${RGSAFEMATH_HOST_WIN32}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/cmake_cargo_build.cmake"
  DEPENDS "${RGSAFEMATH_CARGO_TARGET_FILE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/cmake_cargo_build.cmake"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building librgsafemath via Cargo (${RGSAFEMATH_CARGO_PROFILE})"
  VERBATIM
)
add_custom_target(rgsafemath_cargo ALL DEPENDS "${RGSAFEMATH_STATIC_LIB}")

add_library(rgsafemath STATIC IMPORTED GLOBAL)
add_dependencies(rgsafemath rgsafemath_cargo)
set_target_properties(rgsafemath PROPERTIES
  IMPORTED_LOCATION "${RGSAFEMATH_STATIC_LIB}"
  INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
if(UNIX AND NOT APPLE)
  set_property(TARGET rgsafemath APPEND PROPERTY INTERFACE_LINK_LIBRARIES m pthread dl)
elseif(APPLE)
  set_property(TARGET rgsafemath APPEND PROPERTY INTERFACE_LINK_LIBRARIES m pthread)
endif()

add_library(rgsafemath::rgsafemath ALIAS rgsafemath)

if(RGSAFEMATH_BUILD_TESTS)
  enable_testing()

  add_executable(c_abi_test tests/c_abi_test.c)
  target_link_libraries(c_abi_test PRIVATE rgsafemath::rgsafemath)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(c_abi_test PRIVATE -Wall -Wextra -Werror)
  endif()
  add_test(NAME c_abi_test COMMAND c_abi_test)

  add_executable(cpp_api_test tests/cpp_api_test.cpp)
  target_compile_features(cpp_api_test PRIVATE cxx_std_20)
  target_link_libraries(cpp_api_test PRIVATE rgsafemath::rgsafemath)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(cpp_api_test PRIVATE -Wall -Wextra -Werror -O3 -ffp-contract=fast)
  endif()
  add_test(NAME cpp_api_test COMMAND cpp_api_test)

  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_library(header_linkage_wide OBJECT tests/header_linkage_wide.cpp)
    target_compile_features(header_linkage_wide PRIVATE cxx_std_20)
    target_link_libraries(header_linkage_wide PRIVATE rgsafemath::rgsafemath)
    target_compile_options(header_linkage_wide PRIVATE -O0 -march=x86-64 -mavx512f -ffp-contract=off)
    add_executable(header_linkage $<TARGET_OBJECTS:header_linkage_wide> tests/header_linkage_base.cpp)
    target_compile_features(header_linkage PRIVATE cxx_std_20)
    target_link_libraries(header_linkage PRIVATE rgsafemath::rgsafemath)
    target_compile_options(header_linkage PRIVATE -O0 -march=x86-64 -ffp-contract=off)
    add_test(NAME header_linkage COMMAND header_linkage)
  endif()

  # Needs argv (emit/verify). The Python CI job runs it with
  # tests/ordered_wire_bridge.py. Do not register it as a ctest.
  add_executable(ordered_wire_bridge tests/ordered_wire_bridge.c)
  target_link_libraries(ordered_wire_bridge PRIVATE rgsafemath::rgsafemath)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(ordered_wire_bridge PRIVATE -Wall -Wextra -Werror -UNDEBUG)
  endif()

  foreach(option RGSAFEMATH_WITH_MPI RGSAFEMATH_WITH_UCX)
    if(NOT ${option} MATCHES "^(AUTO|ON|OFF)$")
      message(FATAL_ERROR "${option} must be AUTO, ON, or OFF")
    endif()
  endforeach()
  if(NOT RGSAFEMATH_WITH_MPI STREQUAL "OFF")
    if(RGSAFEMATH_WITH_MPI STREQUAL "ON")
      find_package(MPI REQUIRED COMPONENTS C)
    else()
      find_package(MPI QUIET COMPONENTS C)
    endif()
    if(MPI_FOUND)
      set(RGSAFEMATH_MPI_LAUNCH ${MPIEXEC_NUMPROC_FLAG} 4)
      if(MPIEXEC_EXECUTABLE)
        execute_process(
          COMMAND "${MPIEXEC_EXECUTABLE}" --version
          OUTPUT_VARIABLE RGSAFEMATH_MPIEXEC_OUT
          ERROR_VARIABLE RGSAFEMATH_MPIEXEC_ERR
          OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_STRIP_TRAILING_WHITESPACE
        )
        string(TOLOWER "${RGSAFEMATH_MPIEXEC_OUT} ${RGSAFEMATH_MPIEXEC_ERR} ${MPI_C_LIBRARY_VERSION_STRING} ${MPI_C_LIBRARIES} ${MPIEXEC_EXECUTABLE}" RGSAFEMATH_MPI_PROBE)
        if(RGSAFEMATH_MPI_PROBE MATCHES "open mpi|openmpi|openrte|prrte|prte")
          set(RGSAFEMATH_MPI_LAUNCH --bind-to none --oversubscribe ${MPIEXEC_NUMPROC_FLAG} 4)
        endif()
      endif()
      foreach(name mpi_output_lattice_test mpi_collectives_test mpi_interposer_test)
        add_executable(${name} tests/${name}.c)
        target_link_libraries(${name} PRIVATE rgsafemath::rgsafemath MPI::MPI_C)
        if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
          target_compile_options(${name} PRIVATE -Wall -Wextra -Werror)
        endif()
        if(MPIEXEC_EXECUTABLE)
          add_test(
            NAME ${name}
            COMMAND "${MPIEXEC_EXECUTABLE}" ${RGSAFEMATH_MPI_LAUNCH} $<TARGET_FILE:${name}>
          )
          set_tests_properties(${name} PROPERTIES
            PROCESSORS 4
            ENVIRONMENT "PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe;OMPI_MCA_rmaps_base_oversubscribe=1"
          )
        endif()
      endforeach()
      target_sources(mpi_interposer_test PRIVATE src_mpi/rgsafemath_pmpi.c)
      add_library(mpi_header_test OBJECT tests/mpi_header_test.cpp)
      target_link_libraries(mpi_header_test PRIVATE rgsafemath::rgsafemath MPI::MPI_C)
      if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(mpi_header_test PRIVATE -Wall -Wextra -Werror)
      endif()
    endif()
  endif()

  if(NOT RGSAFEMATH_WITH_UCX STREQUAL "OFF")
    if(RGSAFEMATH_WITH_UCX STREQUAL "ON")
      find_package(PkgConfig REQUIRED)
      pkg_check_modules(UCX REQUIRED IMPORTED_TARGET ucx>=1.10)
    else()
      find_package(PkgConfig QUIET)
      if(PkgConfig_FOUND)
        pkg_check_modules(UCX QUIET IMPORTED_TARGET ucx>=1.10)
      endif()
    endif()
    if(TARGET PkgConfig::UCX)
      add_executable(ucx_collectives_test tests/ucx_collectives_test.c)
      target_link_libraries(ucx_collectives_test PRIVATE rgsafemath::rgsafemath PkgConfig::UCX)
      if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(ucx_collectives_test PRIVATE -Wall -Wextra -Werror)
      endif()
      add_test(NAME ucx_collectives_test COMMAND ucx_collectives_test)
      set_tests_properties(ucx_collectives_test PROPERTIES PROCESSORS 8)
    endif()
  endif()
endif()

if(RGSAFEMATH_BUILD_FORTRAN)
  include(CheckLanguage)
  check_language(Fortran)
  if(CMAKE_Fortran_COMPILER)
    enable_language(Fortran)
    add_library(rgsafemath_f90 STATIC
      fortran/src/rgsafemath_ffi.f90
      fortran/src/rgsafemath.f90
    )
    target_link_libraries(rgsafemath_f90 PUBLIC rgsafemath::rgsafemath)
    if(RGSAFEMATH_BUILD_TESTS)
      add_executable(test_rgsafemath_f90 fortran/test/test_rgsafemath.f90)
      target_link_libraries(test_rgsafemath_f90 PRIVATE rgsafemath_f90)
      add_test(NAME fortran_api_test COMMAND test_rgsafemath_f90)
    endif()
  endif()
endif()

if(RGSAFEMATH_WITH_HIGHWAY)
  find_package(hwy 1.0 QUIET CONFIG)
  if(NOT TARGET hwy)
    find_package(PkgConfig QUIET)
    if(PkgConfig_FOUND)
      pkg_check_modules(HWY IMPORTED_TARGET libhwy)
    endif()
  endif()
  if(TARGET hwy OR TARGET PkgConfig::HWY)
    add_library(rgsafemath_highway STATIC integrations/highway/rgsafemath_highway.cc)
    target_compile_features(rgsafemath_highway PUBLIC cxx_std_17)
    target_include_directories(rgsafemath_highway PUBLIC
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}/integrations/highway"
    )
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(rgsafemath_highway PRIVATE -O3 -ffp-contract=off)
    endif()
    if(TARGET hwy)
      target_link_libraries(rgsafemath_highway PUBLIC rgsafemath::rgsafemath hwy)
    else()
      target_link_libraries(rgsafemath_highway PUBLIC rgsafemath::rgsafemath PkgConfig::HWY)
    endif()
    add_library(rgsafemath::highway ALIAS rgsafemath_highway)
    if(RGSAFEMATH_BUILD_TESTS)
      add_executable(highway_api_test integrations/highway/test_highway_rgsafemath.cc)
      target_compile_features(highway_api_test PRIVATE cxx_std_17)
      target_link_libraries(highway_api_test PRIVATE rgsafemath::highway)
      add_test(NAME highway_api_test COMMAND highway_api_test)
    endif()
    install(TARGETS rgsafemath_highway ARCHIVE DESTINATION lib)
  else()
    message(WARNING "RGSAFEMATH_WITH_HIGHWAY=ON requested, but libhwy was not found.")
  endif()
endif()

install(FILES
  include/rgsafemath.h
  include/rgsafemath_version.h
  include/rgsafemath.hpp
  include/rgsafemath_dlpack.h
  include/rgsafemath_eigen.hpp
  include/rgsafemath_mpi.h
  include/rgsafemath_ucx.h
  include/rgsafemath_enzyme.h
  include/rgsafemath_highway.h
  DESTINATION include
)
install(FILES "${RGSAFEMATH_STATIC_LIB}" DESTINATION lib)

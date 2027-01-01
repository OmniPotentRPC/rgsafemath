cmake_minimum_required(VERSION 3.22)
project(rgsafemath VERSION 0.28.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(RGSAFEMATH_BUILD_TESTS "Build C/C++ tests" ON)
option(RGSAFEMATH_BUILD_FORTRAN "Build Fortran 2008 bindings" ON)
option(RGSAFEMATH_LOCALIZE_STATIC "Hide Rust runtime symbols in the Linux static archive" ON)
option(RGSAFEMATH_WITH_HIGHWAY "Build optional Google Highway portable multi-ISA SIMD library when libhwy is available" OFF)
set(RGSAFEMATH_WITH_MPI "AUTO" CACHE STRING "Tests with MPI: AUTO, ON, or OFF")
set(RGSAFEMATH_WITH_UCX "AUTO" CACHE STRING "Test with UCX: AUTO, ON, or OFF")
set_property(CACHE RGSAFEMATH_WITH_MPI RGSAFEMATH_WITH_UCX PROPERTY STRINGS AUTO ON OFF)

option(RGSAFEMATH_SCALAR_ONLY "Use only the standalone C++ scalar header" OFF)
add_library(rgsafemath_scalar INTERFACE)
add_library(rgsafemath::scalar ALIAS rgsafemath_scalar)
target_compile_features(rgsafemath_scalar INTERFACE cxx_std_17)
target_include_directories(rgsafemath_scalar INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
)
set_target_properties(rgsafemath_scalar PROPERTIES EXPORT_NAME scalar)
if(WIN32)
  set(RGSAFEMATH_LIB_NAME "rgsafemath.lib")
  set(RGSAFEMATH_SYSTEM_LIBS ws2_32 userenv bcrypt ntdll advapi32 synchronization)
else()
  set(RGSAFEMATH_LIB_NAME "librgsafemath.a")
  set(RGSAFEMATH_SYSTEM_LIBS m pthread ${CMAKE_DL_LIBS})
endif()
if(PROJECT_IS_TOP_LEVEL OR NOT RGSAFEMATH_SCALAR_ONLY)
  install(FILES include/rgsafemath_exp.h include/rgsafemath_scalar.hpp include/rgsafemath_log.hpp include/rgsafemath_exact.hpp
                include/rgsafemath_geometry.hpp include/rgsafemath_lanes.hpp include/rgsafemath_lanes_body.hpp
                include/rgsafemath_lanes_each.hpp
          DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  set(config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/rgsafemath")
  install(TARGETS rgsafemath_scalar EXPORT rgsafemathTargets)
  install(EXPORT rgsafemathTargets NAMESPACE rgsafemath:: DESTINATION "${config_dir}")
  configure_package_config_file(
    cmake/rgsafemathConfig.cmake.in "${CMAKE_CURRENT_BINARY_DIR}/rgsafemathConfig.cmake"
    INSTALL_DESTINATION "${config_dir}"
    PATH_VARS CMAKE_INSTALL_LIBDIR CMAKE_INSTALL_INCLUDEDIR
  )
  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/rgsafemathConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMinorVersion
  )
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/rgsafemathConfig.cmake"
                "${CMAKE_CURRENT_BINARY_DIR}/rgsafemathConfigVersion.cmake"
          DESTINATION "${config_dir}")
endif()
if(RGSAFEMATH_BUILD_TESTS)
  enable_testing()
  foreach(fn IN ITEMS exp log exact ratio)
    set(target "scalar_${fn}_test")
    add_executable(${target} tests/${target}.cpp)
    target_link_libraries(${target} PRIVATE rgsafemath::scalar)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(${target} PRIVATE -Wall -Wextra -Werror -O3 -ffp-contract=fast)
    endif()
    add_test(NAME ${target} COMMAND ${target})
  endforeach()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    foreach(name IN ITEMS geometry lanes lanes_each lanes_one)
      string(REPLACE "lanes_one" "lanes" source "${name}")
      add_executable(${name}_test tests/${source}_test.cpp)
      target_link_libraries(${name}_test PRIVATE rgsafemath::scalar)
      target_include_directories(${name}_test PRIVATE tests)
      target_compile_options(${name}_test PRIVATE -Wall -Wextra -Werror -O3 -ffp-contract=fast)
      add_test(NAME ${name}_test COMMAND ${name}_test)
    endforeach()
    target_compile_definitions(lanes_one_test PRIVATE RGSAFEMATH_LANES_SCALAR)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
      # With this instruction the compiler can fuse a product into the sum after it.
      add_executable(lanes_one_fma_test tests/lanes_test.cpp)
      target_link_libraries(lanes_one_fma_test PRIVATE rgsafemath::scalar)
      target_compile_definitions(lanes_one_fma_test PRIVATE RGSAFEMATH_LANES_SCALAR)
      target_compile_options(lanes_one_fma_test PRIVATE -Wall -Wextra -Werror -O3 -mfma -ffp-contract=fast)
      add_test(NAME lanes_one_fma_test COMMAND lanes_one_fma_test)
      set_tests_properties(lanes_one_fma_test PROPERTIES SKIP_RETURN_CODE 77)
      add_executable(geometry_fma_test tests/geometry_test.cpp)
      target_link_libraries(geometry_fma_test PRIVATE rgsafemath::scalar)
      target_compile_options(geometry_fma_test PRIVATE -Wall -Wextra -Werror -O3 -mfma -ffp-contract=fast)
      add_test(NAME geometry_fma_test COMMAND geometry_fma_test)
      set_tests_properties(geometry_fma_test PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    # Compile options only. Linking with the flag flushes subnormals.
    foreach(math strict fast unsafe)
      set(target scalar_${math}_math_test)
      add_executable(${target} tests/scalar_fast_math_test.cpp)
      target_link_libraries(${target} PRIVATE rgsafemath::scalar)
      target_compile_options(${target} PRIVATE -Wall -Wextra -Werror -O3)
      add_test(NAME ${target} COMMAND ${target})
    endforeach()
    target_compile_options(scalar_fast_math_test PRIVATE -ffast-math)
    target_compile_options(scalar_unsafe_math_test PRIVATE -funsafe-math-optimizations)
  endif()
endif()
if(RGSAFEMATH_SCALAR_ONLY)
  return()
endif()

find_program(CARGO_EXECUTABLE cargo REQUIRED)
find_package(Python3 3.7 COMPONENTS Interpreter REQUIRED)

set(RGSAFEMATH_CARGO_TARGET_DIR "${CMAKE_BINARY_DIR}/cargo-target")
set(RGSAFEMATH_CARGO_TARGET "$ENV{CARGO_BUILD_TARGET}" CACHE STRING "Rust target for Cargo; empty builds for the host")
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(RGSAFEMATH_CARGO_PROFILE "debug")
  set(RGSAFEMATH_CARGO_FLAGS "")
else()
  set(RGSAFEMATH_CARGO_PROFILE "release")
  set(RGSAFEMATH_CARGO_FLAGS "--release")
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
if(WIN32)
  set(RGSAFEMATH_SHARED_NAME "rgsafemath.dll")
elseif(APPLE)
  set(RGSAFEMATH_SHARED_NAME "librgsafemath.dylib")
else()
  set(RGSAFEMATH_SHARED_NAME "librgsafemath.so")
endif()
# find_program keeps a value that is already set, including an empty one.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND RGSAFEMATH_LOCALIZE_STATIC)
  foreach(_rgsafemath_tool RGSAFEMATH_OBJCOPY RGSAFEMATH_NM)
    if(DEFINED ${_rgsafemath_tool} AND NOT ${_rgsafemath_tool})
      unset(${_rgsafemath_tool} CACHE)
      unset(${_rgsafemath_tool})
    endif()
  endforeach()
  find_program(RGSAFEMATH_OBJCOPY NAMES objcopy llvm-objcopy REQUIRED)
  find_program(RGSAFEMATH_NM NAMES nm llvm-nm REQUIRED)
else()
  set(RGSAFEMATH_OBJCOPY "")
  set(RGSAFEMATH_NM "")
endif()

# Cargo tracks the Rust sources, build scripts and feature inputs. The
# helper leaves an unchanged staged archive in place so Ninja can restat it.
add_custom_target(rgsafemath_cargo ALL
  BYPRODUCTS "${RGSAFEMATH_STATIC_LIB}"
  COMMAND "${CMAKE_COMMAND}"
          "-DRGSAFEMATH_TARGET_FILE=${RGSAFEMATH_CARGO_TARGET_FILE}"
          "-DRGSAFEMATH_TARGET_DIR=${RGSAFEMATH_CARGO_TARGET_DIR}"
          "-DRGSAFEMATH_PROFILE=${RGSAFEMATH_CARGO_PROFILE}"
          "-DRGSAFEMATH_LIB_NAME=${RGSAFEMATH_LIB_NAME}"
          "-DRGSAFEMATH_STAGED=${RGSAFEMATH_STATIC_LIB}"
          "-DRGSAFEMATH_CARGO=${CARGO_EXECUTABLE}"
          "-DRGSAFEMATH_MANIFEST=${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
          "-DRGSAFEMATH_HOST_WIN32=${RGSAFEMATH_HOST_WIN32}"
          "-DRGSAFEMATH_PYTHON=${Python3_EXECUTABLE}"
          "-DRGSAFEMATH_SHARED_NAME=${RGSAFEMATH_SHARED_NAME}"
          "-DRGSAFEMATH_OBJCOPY=${RGSAFEMATH_OBJCOPY}"
          "-DRGSAFEMATH_NM=${RGSAFEMATH_NM}"
          -P "${CMAKE_CURRENT_SOURCE_DIR}/scripts/cmake_cargo_build.cmake"
  DEPENDS "${RGSAFEMATH_CARGO_TARGET_FILE}"
          "${CMAKE_CURRENT_SOURCE_DIR}/scripts/cmake_cargo_build.cmake"
          "${CMAKE_CURRENT_SOURCE_DIR}/scripts/meson_cargo_build.py"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building librgsafemath via Cargo (${RGSAFEMATH_CARGO_PROFILE})"
  VERBATIM
)

add_library(rgsafemath STATIC IMPORTED GLOBAL)
add_dependencies(rgsafemath rgsafemath_cargo)
set_target_properties(rgsafemath PROPERTIES
  IMPORTED_LOCATION "${RGSAFEMATH_STATIC_LIB}"
  INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
set_property(TARGET rgsafemath PROPERTY INTERFACE_LINK_LIBRARIES "${RGSAFEMATH_SYSTEM_LIBS}")

add_library(rgsafemath::rgsafemath ALIAS rgsafemath)

if(RGSAFEMATH_BUILD_TESTS)
  enable_testing()

  if(RGSAFEMATH_NM)
    add_test(
      NAME static_archive_symbols
      COMMAND "${Python3_EXECUTABLE}"
              "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_archive_symbols.py"
              "${RGSAFEMATH_NM}"
              "${RGSAFEMATH_STATIC_LIB}"
    )
    if(NOT CMAKE_CROSSCOMPILING)
      add_test(
        NAME static_archive_link
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_archive_link.py"
                "${RGSAFEMATH_STATIC_LIB}"
                "${CMAKE_C_COMPILER}"
      )
    endif()
  endif()

  add_executable(c_abi_test tests/c_abi_test.c)
  target_link_libraries(c_abi_test PRIVATE rgsafemath::rgsafemath)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(c_abi_test PRIVATE -Wall -Wextra -Werror)
  endif()
  add_test(NAME c_abi_test COMMAND c_abi_test)

  add_executable(exp_parity_test tests/exp_parity_test.c)
  target_link_libraries(exp_parity_test PRIVATE rgsafemath::rgsafemath)
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(exp_parity_test PRIVATE -O3 -ffp-contract=fast)
  endif()
  add_test(NAME exp_parity_test COMMAND exp_parity_test)

  # The header alone, without the Rust library.
  add_executable(exp_header_test tests/exp_header_test.c)
  target_include_directories(exp_header_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(exp_header_test PRIVATE -Wall -Wextra -Werror -O3 -ffp-contract=fast)
    target_link_libraries(exp_header_test PRIVATE m)
  endif()
  add_test(NAME exp_header_test COMMAND exp_header_test)

  add_executable(cpp_api_test tests/cpp_api_test.cpp)
  target_compile_features(cpp_api_test PRIVATE cxx_std_20)
  target_link_libraries(cpp_api_test PRIVATE rgsafemath::rgsafemath)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(cpp_api_test PRIVATE -Wall -Wextra -Werror -O3 -ffp-contract=fast)
  endif()
  add_test(NAME cpp_api_test COMMAND cpp_api_test)
  add_executable(rounded_solve_test tests/rounded_solve_test.cpp)
  target_compile_features(rounded_solve_test PRIVATE cxx_std_20)
  target_link_libraries(rounded_solve_test PRIVATE rgsafemath::rgsafemath)
  add_test(NAME rounded_solve_test COMMAND rounded_solve_test)
  add_executable(rounded_eigen_test tests/rounded_eigen_test.cpp)
  target_compile_features(rounded_eigen_test PRIVATE cxx_std_20)
  target_link_libraries(rounded_eigen_test PRIVATE rgsafemath::rgsafemath)
  add_test(NAME rounded_eigen_test COMMAND rounded_eigen_test)
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_executable(inline_test tests/inline_test.cpp)
    target_compile_features(inline_test PRIVATE cxx_std_20)
    target_compile_options(inline_test PRIVATE -Wall -Wextra -Werror -O3 -ffp-contract=fast)
    target_link_libraries(inline_test PRIVATE rgsafemath::rgsafemath)
    add_test(NAME inline_test COMMAND inline_test)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
      # With this instruction the compiler can fuse a product into the sum after it. GCC does so
      # in a chain of sums only when it tunes for a processor that gains from it.
      add_executable(inline_fma_test tests/inline_test.cpp)
      target_compile_features(inline_fma_test PRIVATE cxx_std_20)
      target_compile_options(inline_fma_test PRIVATE -Wall -Wextra -Werror -O3 -mfma -mtune=haswell
        -ffp-contract=fast)
      target_link_libraries(inline_fma_test PRIVATE rgsafemath::rgsafemath)
      add_test(NAME inline_fma_test COMMAND inline_fma_test)
      set_tests_properties(inline_fma_test PROPERTIES SKIP_RETURN_CODE 77)

      add_executable(rounded_solve_fma_test tests/rounded_solve_test.cpp)
      target_compile_features(rounded_solve_fma_test PRIVATE cxx_std_20)
      target_compile_options(rounded_solve_fma_test PRIVATE -O3 -mfma -mtune=haswell
        -ffp-contract=fast)
      target_link_libraries(rounded_solve_fma_test PRIVATE rgsafemath::rgsafemath)
      add_test(NAME rounded_solve_fma_test COMMAND rounded_solve_fma_test)
    endif()
    add_executable(rounded_fast_math_test tests/rounded_fast_math_test.cpp)
    target_compile_features(rounded_fast_math_test PRIVATE cxx_std_20)
    target_compile_options(rounded_fast_math_test PRIVATE -O3 -ffast-math)
    target_link_libraries(rounded_fast_math_test PRIVATE rgsafemath::rgsafemath)
    add_test(NAME rounded_fast_math_test COMMAND rounded_fast_math_test)
  endif()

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
    install(TARGETS rgsafemath_highway ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  else()
    message(WARNING "RGSAFEMATH_WITH_HIGHWAY=ON requested, but libhwy was not found.")
  endif()
endif()

install(FILES
  include/rgsafemath.h
  include/rgsafemath_version.h
  include/rgsafemath.hpp
  include/rgsafemath_solve.hpp
  include/rgsafemath_eigensystem.hpp
  include/rgsafemath_gram.h
  include/rgsafemath_gram.hpp
  include/rgsafemath_dlpack.h
  include/rgsafemath_eigen.hpp
  include/rgsafemath_mpi.h
  include/rgsafemath_ucx.h
  include/rgsafemath_enzyme.h
  include/rgsafemath_highway.h
  DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
)
install(FILES "${RGSAFEMATH_STATIC_LIB}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")

cmake_minimum_required(VERSION 3.20)
project(rgsafemath VERSION 0.3.0 LANGUAGES C CXX)

option(RGSAFEMATH_BUILD_TESTS "Build C/C++ tests" ON)
option(RGSAFEMATH_BUILD_FORTRAN "Build Fortran 2008 bindings" ON)

find_program(CARGO_EXECUTABLE cargo REQUIRED)

set(RGSAFEMATH_CARGO_TARGET_DIR "${CMAKE_BINARY_DIR}/cargo-target")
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
set(RGSAFEMATH_STATIC_LIB "${RGSAFEMATH_CARGO_TARGET_DIR}/${RGSAFEMATH_CARGO_PROFILE}/${RGSAFEMATH_LIB_NAME}")

add_custom_command(
  OUTPUT "${RGSAFEMATH_STATIC_LIB}"
  COMMAND "${CARGO_EXECUTABLE}" build ${RGSAFEMATH_CARGO_FLAGS}
          -p rgsafemath-capi
          --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
          --target-dir "${RGSAFEMATH_CARGO_TARGET_DIR}"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building librgsafemath via Cargo (${RGSAFEMATH_CARGO_PROFILE})"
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

install(FILES
  include/rgsafemath.h
  include/rgsafemath_version.h
  include/rgsafemath.hpp
  include/rgsafemath_dlpack.h
  include/rgsafemath_eigen.hpp
  include/rgsafemath_mpi.h
  include/rgsafemath_ucx.h
  include/rgsafemath_enzyme.h
  DESTINATION include
)
install(FILES "${RGSAFEMATH_STATIC_LIB}" DESTINATION lib)

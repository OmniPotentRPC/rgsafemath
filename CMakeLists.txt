cmake_minimum_required(VERSION 3.22)
# [[[cog import rgsafemath_version as v; cog.outl(f"project(rgsafemath VERSION {v.MAJOR}.{v.MINOR}.{v.PATCH} LANGUAGES C CXX)")]]]
project(rgsafemath VERSION 0.13.0 LANGUAGES C CXX)
# [[[end]]]

include(GNUInstallDirs)

option(BUILD_SHARED_LIBS "Use the shared library instead of the static one" OFF)
option(RGSAFEMATH_INSTALL "Install the library, the headers and the package files" ${PROJECT_IS_TOP_LEVEL})
option(RGSAFEMATH_BUILD_TESTS "Build C/C++ tests" ${PROJECT_IS_TOP_LEVEL})
option(RGSAFEMATH_BUILD_FORTRAN "Build Fortran 2008 bindings" ON)
option(RGSAFEMATH_WITH_HIGHWAY "Build the kernels for Google Highway; needs libhwy" OFF)
set(RGSAFEMATH_WITH_MPI "AUTO" CACHE STRING "MPI output-lattice test: AUTO, ON, or OFF")
set_property(CACHE RGSAFEMATH_WITH_MPI PROPERTY STRINGS AUTO ON OFF)

find_program(CARGO_EXECUTABLE cargo REQUIRED)
set(RGSAFEMATH_CARGO_TARGET "$ENV{CARGO_BUILD_TARGET}" CACHE STRING "Rust target for Cargo; empty builds for the host")
if(CMAKE_BUILD_TYPE STREQUAL "Debug")
  set(RGSAFEMATH_CARGO_PROFILE "debug")
else()
  set(RGSAFEMATH_CARGO_PROFILE "release")
endif()

# Releases with the same ABI version replace each other. Before 1.0 that is one minor version.
if(PROJECT_VERSION_MAJOR EQUAL 0)
  set(RGSAFEMATH_ABI_VERSION "0.${PROJECT_VERSION_MINOR}")
  set(RGSAFEMATH_COMPATIBILITY SameMinorVersion)
else()
  set(RGSAFEMATH_ABI_VERSION "${PROJECT_VERSION_MAJOR}")
  set(RGSAFEMATH_COMPATIBILITY SameMajorVersion)
endif()

# Cargo gives the library the name RGSAFEMATH_BUILT, and RGSAFEMATH_FILE is its installed name.
# A shared library on Unix has the ABI version in that name and in its header. The name of Cargo
# is then a symbolic link to it.
set(RGSAFEMATH_IMPLIB "")
set(RGSAFEMATH_LINK_ARG "")
if(BUILD_SHARED_LIBS)
  set(RGSAFEMATH_LINKAGE SHARED)
  set(RGSAFEMATH_CRATE_TYPE cdylib)
  if(WIN32)
    set(RGSAFEMATH_BUILT "rgsafemath.dll")
    set(RGSAFEMATH_FILE "${RGSAFEMATH_BUILT}")
    if(MINGW)
      set(RGSAFEMATH_IMPLIB "librgsafemath.dll.a")
    else()
      set(RGSAFEMATH_IMPLIB "rgsafemath.dll.lib")
    endif()
  elseif(APPLE)
    set(RGSAFEMATH_BUILT "librgsafemath.dylib")
    set(RGSAFEMATH_FILE "librgsafemath.${RGSAFEMATH_ABI_VERSION}.dylib")
    set(RGSAFEMATH_LINK_ARG "-Wl,-install_name,@rpath/${RGSAFEMATH_FILE}")
  else()
    set(RGSAFEMATH_BUILT "librgsafemath.so")
    set(RGSAFEMATH_FILE "librgsafemath.so.${RGSAFEMATH_ABI_VERSION}")
    set(RGSAFEMATH_LINK_ARG "-Wl,-soname,${RGSAFEMATH_FILE}")
  endif()
else()
  set(RGSAFEMATH_LINKAGE STATIC)
  set(RGSAFEMATH_CRATE_TYPE staticlib)
  if(WIN32 AND NOT MINGW)
    set(RGSAFEMATH_BUILT "rgsafemath.lib")
  else()
    set(RGSAFEMATH_BUILT "librgsafemath.a")
  endif()
  set(RGSAFEMATH_FILE "${RGSAFEMATH_BUILT}")
endif()

# Libraries of the system that the Rust standard library in a static library needs.
set(RGSAFEMATH_SYSTEM_LIBS "")
if(NOT BUILD_SHARED_LIBS)
  if(WIN32)
    set(RGSAFEMATH_SYSTEM_LIBS ws2_32 userenv bcrypt ntdll advapi32 synchronization)
  else()
    set(RGSAFEMATH_SYSTEM_LIBS m pthread ${CMAKE_DL_LIBS})
  endif()
endif()

# The Ninja generator rewrites a backslash in a recorded path, so a file holds the Cargo target.
set(RGSAFEMATH_CARGO_TARGET_FILE "${PROJECT_BINARY_DIR}/rgsafemath-cargo-target.cmake")
file(WRITE "${RGSAFEMATH_CARGO_TARGET_FILE}" "set(RGSAFEMATH_RECORDED_TARGET [==[${RGSAFEMATH_CARGO_TARGET}]==])\n")
if(CMAKE_HOST_WIN32)
  set(RGSAFEMATH_HOST_WIN32 ON)
else()
  set(RGSAFEMATH_HOST_WIN32 OFF)
endif()

# Cargo itself decides whether a source file changed, so every build runs it.
set(RGSAFEMATH_STAGE "${PROJECT_BINARY_DIR}/rgsafemath-stage")
set(RGSAFEMATH_STAGED "${RGSAFEMATH_STAGE}/${RGSAFEMATH_FILE}")
if(RGSAFEMATH_IMPLIB)
  list(APPEND RGSAFEMATH_STAGED "${RGSAFEMATH_STAGE}/${RGSAFEMATH_IMPLIB}")
endif()
add_custom_target(rgsafemath_cargo ALL
  COMMAND "${CMAKE_COMMAND}"
          "-DRGSAFEMATH_TARGET_FILE=${RGSAFEMATH_CARGO_TARGET_FILE}"
          "-DRGSAFEMATH_TARGET_DIR=${PROJECT_BINARY_DIR}/cargo-target"
          "-DRGSAFEMATH_PROFILE=${RGSAFEMATH_CARGO_PROFILE}"
          "-DRGSAFEMATH_CRATE_TYPE=${RGSAFEMATH_CRATE_TYPE}"
          "-DRGSAFEMATH_LINK_ARG=${RGSAFEMATH_LINK_ARG}"
          "-DRGSAFEMATH_BUILT=${RGSAFEMATH_BUILT}"
          "-DRGSAFEMATH_IMPLIB=${RGSAFEMATH_IMPLIB}"
          "-DRGSAFEMATH_STAGE=${RGSAFEMATH_STAGE}"
          "-DRGSAFEMATH_FILE=${RGSAFEMATH_FILE}"
          "-DRGSAFEMATH_CARGO=${CARGO_EXECUTABLE}"
          "-DRGSAFEMATH_MANIFEST=${PROJECT_SOURCE_DIR}/Cargo.toml"
          "-DRGSAFEMATH_HOST_WIN32=${RGSAFEMATH_HOST_WIN32}"
          -P "${PROJECT_SOURCE_DIR}/scripts/cmake_cargo_build.cmake"
  BYPRODUCTS ${RGSAFEMATH_STAGED}
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  COMMENT "Building librgsafemath via Cargo (${RGSAFEMATH_CARGO_PROFILE})"
  VERBATIM
)

add_library(rgsafemath::rgsafemath ${RGSAFEMATH_LINKAGE} IMPORTED GLOBAL)
add_library(rgsafemath ALIAS rgsafemath::rgsafemath)
add_dependencies(rgsafemath::rgsafemath rgsafemath_cargo)
set_target_properties(rgsafemath::rgsafemath PROPERTIES
  IMPORTED_LOCATION "${RGSAFEMATH_STAGE}/${RGSAFEMATH_FILE}"
  INTERFACE_INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/include"
  INTERFACE_LINK_LIBRARIES "${RGSAFEMATH_SYSTEM_LIBS}"
)
if(RGSAFEMATH_IMPLIB)
  set_target_properties(rgsafemath::rgsafemath PROPERTIES IMPORTED_IMPLIB "${RGSAFEMATH_STAGE}/${RGSAFEMATH_IMPLIB}")
elseif(BUILD_SHARED_LIBS)
  set_target_properties(rgsafemath::rgsafemath PROPERTIES IMPORTED_SONAME "${RGSAFEMATH_FILE}")
endif()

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

  if(NOT RGSAFEMATH_WITH_MPI MATCHES "^(AUTO|ON|OFF)$")
    message(FATAL_ERROR "RGSAFEMATH_WITH_MPI must be AUTO, ON, or OFF")
  endif()
  if(NOT RGSAFEMATH_WITH_MPI STREQUAL "OFF")
    if(RGSAFEMATH_WITH_MPI STREQUAL "ON")
      find_package(MPI REQUIRED COMPONENTS C)
    else()
      find_package(MPI QUIET COMPONENTS C)
    endif()
    if(MPI_FOUND)
      add_executable(mpi_output_lattice_test tests/mpi_output_lattice_test.c)
      target_link_libraries(mpi_output_lattice_test PRIVATE rgsafemath::rgsafemath MPI::MPI_C)
      if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(mpi_output_lattice_test PRIVATE -Wall -Wextra -Werror)
      endif()
      if(MPIEXEC_EXECUTABLE)
        execute_process(
          COMMAND "${MPIEXEC_EXECUTABLE}" --version
          OUTPUT_VARIABLE RGSAFEMATH_MPIEXEC_OUT
          ERROR_VARIABLE RGSAFEMATH_MPIEXEC_ERR
          OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_STRIP_TRAILING_WHITESPACE
        )
        string(TOLOWER "${RGSAFEMATH_MPIEXEC_OUT} ${RGSAFEMATH_MPIEXEC_ERR} ${MPI_C_LIBRARY_VERSION_STRING} ${MPI_C_LIBRARIES} ${MPIEXEC_EXECUTABLE}" RGSAFEMATH_MPI_PROBE)
        set(RGSAFEMATH_MPI_LAUNCH ${MPIEXEC_NUMPROC_FLAG} 4)
        if(RGSAFEMATH_MPI_PROBE MATCHES "open mpi|openmpi|openrte|prrte|prte")
          set(RGSAFEMATH_MPI_LAUNCH --bind-to none --oversubscribe ${MPIEXEC_NUMPROC_FLAG} 4)
        endif()
        add_test(
          NAME mpi_output_lattice_test
          COMMAND "${MPIEXEC_EXECUTABLE}" ${RGSAFEMATH_MPI_LAUNCH}
                  $<TARGET_FILE:mpi_output_lattice_test>
        )
        set_tests_properties(mpi_output_lattice_test PROPERTIES
          PROCESSORS 4
          ENVIRONMENT "PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe;OMPI_MCA_rmaps_base_oversubscribe=1"
        )
      endif()
    endif()
  endif()
endif()

set(RGSAFEMATH_EXPORTED "")
if(RGSAFEMATH_BUILD_FORTRAN)
  include(CheckLanguage)
  check_language(Fortran)
  if(CMAKE_Fortran_COMPILER)
    enable_language(Fortran)
    add_library(rgsafemath_f90 STATIC
      fortran/src/rgsafemath_ffi.f90
      fortran/src/rgsafemath.f90
    )
    add_library(rgsafemath::f90 ALIAS rgsafemath_f90)
    set_target_properties(rgsafemath_f90 PROPERTIES
      EXPORT_NAME f90
      POSITION_INDEPENDENT_CODE ON
      Fortran_MODULE_DIRECTORY "${PROJECT_BINARY_DIR}/fortran-modules"
    )
    target_include_directories(rgsafemath_f90 PUBLIC
      "$<BUILD_INTERFACE:${PROJECT_BINARY_DIR}/fortran-modules>"
      "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/rgsafemath>"
    )
    target_link_libraries(rgsafemath_f90 PUBLIC rgsafemath::rgsafemath)
    list(APPEND RGSAFEMATH_EXPORTED rgsafemath_f90)
    if(RGSAFEMATH_BUILD_TESTS)
      add_executable(test_rgsafemath_f90 fortran/test/test_rgsafemath.f90)
      target_link_libraries(test_rgsafemath_f90 PRIVATE rgsafemath_f90)
      add_test(NAME fortran_api_test COMMAND test_rgsafemath_f90)
    endif()
  endif()
endif()

if(RGSAFEMATH_WITH_HIGHWAY)
  find_package(hwy 1.0 CONFIG REQUIRED)
  add_library(rgsafemath_highway STATIC integrations/highway/rgsafemath_highway.cc)
  add_library(rgsafemath::highway ALIAS rgsafemath_highway)
  set_target_properties(rgsafemath_highway PROPERTIES EXPORT_NAME highway POSITION_INDEPENDENT_CODE ON)
  target_compile_features(rgsafemath_highway PRIVATE cxx_std_17)
  # Highway includes the source file once for each instruction set, by its name.
  target_include_directories(rgsafemath_highway PRIVATE "${PROJECT_SOURCE_DIR}/integrations/highway")
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(rgsafemath_highway PRIVATE -O3 -ffp-contract=off -fno-fast-math)
  endif()
  target_link_libraries(rgsafemath_highway PUBLIC rgsafemath::rgsafemath PRIVATE hwy::hwy)
  list(APPEND RGSAFEMATH_EXPORTED rgsafemath_highway)
  if(RGSAFEMATH_BUILD_TESTS)
    add_executable(highway_api_test integrations/highway/test_highway_rgsafemath.cc)
    target_compile_features(highway_api_test PRIVATE cxx_std_17)
    target_link_libraries(highway_api_test PRIVATE rgsafemath::highway hwy::hwy)
    add_test(NAME highway_api_test COMMAND highway_api_test)
  endif()
endif()

if(RGSAFEMATH_INSTALL)
  include(CMakePackageConfigHelpers)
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
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
  )

  # The directory of the library itself. A DLL belongs to the programs, its import library does not.
  set(RGSAFEMATH_LIB_DIR "${CMAKE_INSTALL_LIBDIR}")
  if(RGSAFEMATH_IMPLIB)
    set(RGSAFEMATH_LIB_DIR "${CMAKE_INSTALL_BINDIR}")
    install(FILES "${RGSAFEMATH_STAGE}/${RGSAFEMATH_IMPLIB}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  endif()
  if(BUILD_SHARED_LIBS)
    install(PROGRAMS "${RGSAFEMATH_STAGE}/${RGSAFEMATH_FILE}" DESTINATION "${RGSAFEMATH_LIB_DIR}")
  else()
    install(FILES "${RGSAFEMATH_STAGE}/${RGSAFEMATH_FILE}" DESTINATION "${RGSAFEMATH_LIB_DIR}")
  endif()
  if(NOT RGSAFEMATH_FILE STREQUAL RGSAFEMATH_BUILT)
    install(FILES "${RGSAFEMATH_STAGE}/${RGSAFEMATH_BUILT}" DESTINATION "${CMAKE_INSTALL_LIBDIR}")
  endif()

  # Package files for find_package. Cargo built the library, so the configuration file declares it,
  # and CMake exports the targets that it compiled itself.
  set(RGSAFEMATH_CMAKE_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/rgsafemath")
  set(RGSAFEMATH_INSTALLED_FILE "${RGSAFEMATH_LIB_DIR}/${RGSAFEMATH_FILE}")
  set(RGSAFEMATH_INSTALLED_IMPLIB "${CMAKE_INSTALL_LIBDIR}/${RGSAFEMATH_IMPLIB}")
  configure_package_config_file(cmake/rgsafemathConfig.cmake.in rgsafemathConfig.cmake
    INSTALL_DESTINATION "${RGSAFEMATH_CMAKE_DIR}"
    PATH_VARS CMAKE_INSTALL_INCLUDEDIR RGSAFEMATH_INSTALLED_FILE RGSAFEMATH_INSTALLED_IMPLIB
  )
  write_basic_package_version_file("${PROJECT_BINARY_DIR}/rgsafemathConfigVersion.cmake"
    COMPATIBILITY ${RGSAFEMATH_COMPATIBILITY}
  )
  install(FILES "${PROJECT_BINARY_DIR}/rgsafemathConfig.cmake" "${PROJECT_BINARY_DIR}/rgsafemathConfigVersion.cmake"
    DESTINATION "${RGSAFEMATH_CMAKE_DIR}"
  )
  if(RGSAFEMATH_EXPORTED)
    install(TARGETS ${RGSAFEMATH_EXPORTED} EXPORT rgsafemathTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    install(EXPORT rgsafemathTargets NAMESPACE rgsafemath:: DESTINATION "${RGSAFEMATH_CMAKE_DIR}")
  endif()

  # Package files for pkg-config. All paths start at the directory of the file, so an installed
  # tree can move, and `cmake --install --prefix` works.
  set(pc_dir "${CMAKE_INSTALL_FULL_LIBDIR}/pkgconfig")
  file(RELATIVE_PATH PC_PREFIX "${pc_dir}" "${CMAKE_INSTALL_PREFIX}")
  file(RELATIVE_PATH PC_INCLUDEDIR "${pc_dir}" "${CMAKE_INSTALL_FULL_INCLUDEDIR}")
  set(PC_NAME rgsafemath)
  set(PC_REQUIRES "")
  list(TRANSFORM RGSAFEMATH_SYSTEM_LIBS PREPEND "-l" OUTPUT_VARIABLE PC_LIBS)
  list(PREPEND PC_LIBS -lrgsafemath)
  list(JOIN PC_LIBS " " PC_LIBS)
  configure_file(cmake/package.pc.in rgsafemath.pc @ONLY)
  install(FILES "${PROJECT_BINARY_DIR}/rgsafemath.pc" DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
  if(TARGET rgsafemath_f90)
    set(PC_NAME rgsafemath_f90)
    set(PC_REQUIRES rgsafemath)
    set(PC_INCLUDEDIR "${PC_INCLUDEDIR}/rgsafemath")
    set(PC_LIBS -lrgsafemath_f90)
    configure_file(cmake/package.pc.in rgsafemath_f90.pc @ONLY)
    install(FILES "${PROJECT_BINARY_DIR}/rgsafemath_f90.pc" DESTINATION "${CMAKE_INSTALL_LIBDIR}/pkgconfig")
    install(DIRECTORY "${PROJECT_BINARY_DIR}/fortran-modules/" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/rgsafemath"
      FILES_MATCHING PATTERN "*.mod"
    )
  endif()
endif()

# Programs in C, C++ and Fortran that use rgsafemath.
#
# With an installed library:
#   cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/prefix
# With the sources, which CMake then builds as a part of this project:
#   cmake -S . -B build -DRGSAFEMATH_SOURCE=/path/to/rgsafemath
cmake_minimum_required(VERSION 3.22)
project(consumer LANGUAGES C CXX)

if(RGSAFEMATH_SOURCE)
  add_subdirectory("${RGSAFEMATH_SOURCE}" rgsafemath)
else()
  find_package(rgsafemath REQUIRED)
endif()

enable_testing()
add_executable(consumer_c consumer.c)
target_link_libraries(consumer_c PRIVATE rgsafemath::rgsafemath)
add_test(NAME c COMMAND consumer_c)

add_executable(consumer_cpp consumer.cpp)
target_compile_features(consumer_cpp PRIVATE cxx_std_20)
target_link_libraries(consumer_cpp PRIVATE rgsafemath::rgsafemath)
add_test(NAME cpp COMMAND consumer_cpp)

if(TARGET rgsafemath::f90)
  enable_language(Fortran)
  add_executable(consumer_f90 consumer.f90)
  target_link_libraries(consumer_f90 PRIVATE rgsafemath::f90)
  add_test(NAME f90 COMMAND consumer_f90)
endif()

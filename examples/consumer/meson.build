# Programs in C, C++ and Fortran that use rgsafemath.
#
# An installed library is found through pkg-config. Without one, Meson builds the sources in
# subprojects/rgsafemath, which can be a checkout, a link to one, or the target of a wrap file.
project('consumer', 'c', 'cpp', default_options: ['c_std=c11', 'cpp_std=c++20'])

rgsafemath = dependency('rgsafemath', fallback: 'rgsafemath')
test('c', executable('consumer_c', 'consumer.c', dependencies: rgsafemath))
test('cpp', executable('consumer_cpp', 'consumer.cpp', dependencies: rgsafemath))

if add_languages('fortran', required: false, native: false)
  rgsafemath_f90 = dependency('rgsafemath_f90', fallback: 'rgsafemath')
  test('f90', executable('consumer_f90', 'consumer.f90', dependencies: rgsafemath_f90))
endif

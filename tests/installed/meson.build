# SPDX-License-Identifier: MIT
project('consumer', 'cpp', default_options: ['cpp_std=c++20'])

scalar = dependency('rgsafemath_scalar', method: 'pkg-config')
archive = dependency('rgsafemath', method: 'pkg-config')
test('exact', executable(
  'exact', '../scalar_exact_test.cpp',
  dependencies: scalar, override_options: ['cpp_std=c++17'],
))
foreach name : ['solve', 'eigen']
  test(name, executable(
    name, '../rounded_' + name + '_test.cpp', dependencies: archive,
  ))
endforeach

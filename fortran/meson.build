rgsafemath_f90_sources = files(
  'src/rgsafemath_ffi.f90',
  'src/rgsafemath.f90',
)

rgsafemath_f90_lib = static_library(
  'rgsafemath_f90',
  rgsafemath_f90_sources,
  fortran_args: ['-Wno-missing-include-dirs'],
  dependencies: [rgsafemath_dep],
  pic: true,
  install: do_install,
)

rgsafemath_f90_dep = declare_dependency(
  link_with: rgsafemath_f90_lib,
  include_directories: rgsafemath_f90_lib.private_dir_include(),
  dependencies: [rgsafemath_dep],
)
meson.override_dependency('rgsafemath_f90', rgsafemath_f90_dep)

if get_option('build_tests')
  test_f90 = executable(
    'test_rgsafemath_f90',
    files('test/test_rgsafemath.f90'),
    fortran_args: ['-Wno-missing-include-dirs'],
    dependencies: [rgsafemath_f90_dep],
  )
  test('fortran_api', test_f90)
endif

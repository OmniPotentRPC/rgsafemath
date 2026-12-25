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

if do_install
  pkg.generate(
    name: 'rgsafemath_f90',
    filebase: 'rgsafemath_f90',
    description: 'Fortran modules of rgsafemath',
    requires: ['rgsafemath'],
    libraries: ['-L${libdir}', '-lrgsafemath_f90'],
    subdirs: ['rgsafemath'],
  )
  # Meson does not install module files itself.
  meson.add_install_script(
    py,
    files('../scripts/meson_install_modules.py'),
    rgsafemath_f90_lib.full_path() + '.p',
    get_option('includedir') / 'rgsafemath',
  )
endif

if build_tests
  test_f90 = executable(
    'test_rgsafemath_f90',
    files('test/test_rgsafemath.f90'),
    fortran_args: ['-Wno-missing-include-dirs'],
    dependencies: [rgsafemath_f90_dep],
    kwargs: test_kwargs,
  )
  test('fortran_api', test_f90)
endif

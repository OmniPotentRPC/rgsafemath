project(
  'rgsafemath',
  'c', 'cpp',
  # [[[cog import rgsafemath_version as v; cog.outl(f"  version: '{v.VERSION}',")]]]
  version: '0.13.0',
  # [[[end]]]
  license: 'MIT',
  meson_version: '>=1.1.0',
  default_options: [
    'c_std=c11',
    'cpp_std=c++20',
    'warning_level=3',
    'werror=true',
  ],
)

py = import('python').find_installation('python3')
cc = meson.get_compiler('c')
cpp = meson.get_compiler('cpp')
m_dep = cc.find_library('m', required: false)
thread_dep = dependency('threads')
dl_dep = cc.find_library('dl', required: false)
# libstd (and rayon, when with_par is on) imports these on Windows.
win_deps = []
if host_machine.system() == 'windows'
  foreach lib : ['ws2_32', 'userenv', 'bcrypt', 'ntdll', 'advapi32', 'synchronization']
    win_deps += cc.find_library(lib, required: false)
  endforeach
endif

cargo_profile = (get_option('buildtype') == 'debug' and not meson.is_subproject()) ? 'debug' : 'release'
do_install = not meson.is_subproject()

rgsafemath_static_name = host_machine.system() == 'windows' ? 'rgsafemath.lib' : 'librgsafemath.a'

cargo_cmd = [
  py,
  files('scripts/meson_cargo_build.py'),
  '--manifest', meson.project_source_root() / 'Cargo.toml',
  '--target-dir', meson.project_build_root() / 'cargo-target',
  '--profile', cargo_profile,
  '--output', '@OUTPUT@',
]
if not get_option('with_par')
  cargo_cmd += ['--no-default-features']
endif

rgsafemath_lib = custom_target(
  'librgsafemath',
  output: rgsafemath_static_name,
  command: cargo_cmd,
  build_always_stale: true,
  install: do_install,
  install_dir: get_option('libdir'),
)

# Pass the static archive through link_args and order consumers behind a
# generated stamp header instead of link_with: Meson promotes installed static
# consumers to link_whole, and link_whole rejects custom_targets.
rgsafemath_built_h = custom_target(
  'rgsafemath-built-h',
  input: rgsafemath_lib,
  output: 'rgsafemath_built.h',
  command: [
    py,
    '-c',
    'from pathlib import Path; Path("@OUTPUT@").write_text("#pragma once\\n")',
  ],
  build_by_default: true,
)

inc = include_directories('include')

rgsafemath_dep = declare_dependency(
  include_directories: inc,
  link_args: [rgsafemath_lib.full_path()],
  sources: rgsafemath_built_h,
  dependencies: [m_dep, thread_dep, dl_dep] + win_deps,
  version: meson.project_version(),
)
meson.override_dependency('rgsafemath', rgsafemath_dep)

if do_install
  install_headers(
    'include/rgsafemath.h',
    'include/rgsafemath_version.h',
    'include/rgsafemath.hpp',
    'include/rgsafemath_dlpack.h',
    'include/rgsafemath_eigen.hpp',
    'include/rgsafemath_mpi.h',
    'include/rgsafemath_ucx.h',
    'include/rgsafemath_enzyme.h',
    'include/rgsafemath_highway.h',
  )
endif

hwy_dep = dependency('libhwy', version: '>=1.0', required: get_option('with_highway'))
if hwy_dep.found()
  rgsafemath_hwy_lib = static_library(
    'rgsafemath_highway',
    files('integrations/highway/rgsafemath_highway.cc'),
    include_directories: [inc, include_directories('integrations/highway')],
    cpp_args: ['-O3', '-ffp-contract=off'],
    dependencies: [rgsafemath_dep, hwy_dep],
    install: do_install,
  )
  rgsafemath_hwy_dep = declare_dependency(
    include_directories: inc,
    link_with: rgsafemath_hwy_lib,
    dependencies: [rgsafemath_dep, hwy_dep],
  )
  meson.override_dependency('rgsafemath_highway', rgsafemath_hwy_dep)
  if get_option('build_tests')
    hwy_test = executable(
      'highway_api_test',
      files('integrations/highway/test_highway_rgsafemath.cc'),
      dependencies: [rgsafemath_hwy_dep],
    )
    test('highway_api', hwy_test)
  endif
endif

if get_option('build_tests')
  c_test = executable(
    'c_abi_test',
    files('tests/c_abi_test.c'),
    dependencies: [rgsafemath_dep],
  )
  test('c_abi', c_test)

  cpp_test = executable(
    'cpp_api_test',
    files('tests/cpp_api_test.cpp'),
    cpp_args: ['-O3', '-ffp-contract=fast'],
    dependencies: [rgsafemath_dep],
  )
  test('cpp_api', cpp_test)

  if host_machine.cpu_family() == 'x86_64' and cpp.get_id() in ['gcc', 'clang']
    linkage_wide = static_library(
      'header_linkage_wide',
      files('tests/header_linkage_wide.cpp'),
      cpp_args: ['-O0', '-march=x86-64', '-mavx512f', '-ffp-contract=off'],
      dependencies: [rgsafemath_dep],
    )
    linkage_test = executable(
      'header_linkage',
      files('tests/header_linkage_base.cpp'),
      cpp_args: ['-O0', '-march=x86-64', '-ffp-contract=off'],
      link_with: [linkage_wide],
      dependencies: [rgsafemath_dep],
    )
    test('header_linkage', linkage_test)
  endif

  # The bridge needs argv (emit/verify). Build it here; the Python job runs it.
  executable(
    'ordered_wire_bridge',
    files('tests/ordered_wire_bridge.c'),
    c_args: ['-Wall', '-Wextra', '-Werror', '-UNDEBUG'],
    dependencies: [rgsafemath_dep],
  )

  mpi_dep = dependency('mpi', language: 'c', required: get_option('with_mpi'))
  mpiexec = find_program('mpiexec', 'mpirun', required: get_option('with_mpi'))
  if mpi_dep.found() and mpiexec.found()
    mpi_probe = run_command(mpiexec, '--version', check: false)
    mpi_real = run_command('readlink', '-f', mpiexec.full_path(), check: false)
    mpi_banner = (mpi_probe.stdout() + ' ' + mpi_probe.stderr() + ' ' + mpiexec.full_path() + ' ' + mpi_real.stdout()).to_lower()
    mpi_args = ['-n', '4']
    if mpi_banner.contains('open mpi') or mpi_banner.contains('openmpi') or mpi_banner.contains('openrte') or mpi_banner.contains('prrte') or mpi_banner.contains('prte')
      mpi_args = ['--bind-to', 'none', '--oversubscribe', '-n', '4']
    endif
    foreach name, more : {
      'mpi_output_lattice': [],
      'mpi_collectives': [],
      'mpi_interposer': ['src_mpi/rgsafemath_pmpi.c'],
    }
      mpi_test = executable(
        name + '_test',
        files(['tests/' + name + '_test.c'] + more),
        c_args: ['-Wall', '-Wextra', '-Werror'],
        dependencies: [rgsafemath_dep, mpi_dep],
      )
      test(
        name,
        mpiexec,
        args: mpi_args + [mpi_test],
        env: {
          'PRTE_MCA_rmaps_default_mapping_policy': ':oversubscribe',
          'OMPI_MCA_rmaps_base_oversubscribe': '1',
        },
        is_parallel: false,
        timeout: 120,
      )
    endforeach
  endif

  ucx_dep = dependency('ucx', version: '>=1.10', required: get_option('with_ucx'))
  if ucx_dep.found()
    ucx_test = executable(
      'ucx_collectives_test',
      files('tests/ucx_collectives_test.c'),
      dependencies: [rgsafemath_dep, ucx_dep],
    )
    test('ucx_collectives', ucx_test, is_parallel: false, timeout: 120)
  endif
endif

if get_option('build_fortran')
  add_languages('fortran', native: false, required: true)
  subdir('fortran')
endif

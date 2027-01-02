project(
  'rgsafemath',
  'c', 'cpp',
  version: '0.29.0',
  license: 'MIT',
  meson_version: '>=1.1.0',
  default_options: [
    'c_std=c11',
    'cpp_std=c++20',
    'warning_level=3',
    'werror=true',
  ],
)

rgsafemath_scalar_inc = include_directories('include')
rgsafemath_scalar_header = files('include/rgsafemath_scalar.hpp')
rgsafemath_exp_header = files('include/rgsafemath_exp.h')
rgsafemath_exact_header = files('include/rgsafemath_exact.hpp')
rgsafemath_scalar_headers = rgsafemath_scalar_header + files(
  'include/rgsafemath_log.hpp',
  'include/rgsafemath_geometry.hpp',
  'include/rgsafemath_lanes.hpp',
  'include/rgsafemath_lanes_body.hpp',
  'include/rgsafemath_lanes_each.hpp',
) + rgsafemath_exact_header + rgsafemath_exp_header
rgsafemath_scalar_dep = declare_dependency(
  include_directories: rgsafemath_scalar_inc,
  version: meson.project_version(),
)
meson.override_dependency('rgsafemath_scalar', rgsafemath_scalar_dep)
if not meson.is_subproject()
  install_headers(rgsafemath_scalar_headers)
  pkg = import('pkgconfig')
  pkg.generate(
    name: 'rgsafemath_scalar',
    description: 'Header-only binary64 kernels and exact accumulators',
  )
endif
if get_option('build_tests')
  foreach fn : ['exp', 'log', 'exact', 'ratio']
    scalar_test = executable(
      'scalar_' + fn + '_test',
      files('tests/scalar_' + fn + '_test.cpp'),
      cpp_args: meson.get_compiler('cpp').get_supported_arguments('-O3', '-ffp-contract=fast'),
      dependencies: rgsafemath_scalar_dep,
    )
    test('scalar_' + fn, scalar_test)
  endforeach
  if meson.get_compiler('cpp').get_id() in ['gcc', 'clang']
    header_tests = {
      'geometry': [],
      'lanes': [],
      'lanes_each': [],
      'lanes_one': ['-DRGSAFEMATH_LANES_SCALAR'],
    }
    if host_machine.cpu_family() == 'x86_64'
      # With this instruction the compiler can fuse a product into the sum after it.
      header_tests += {
        'geometry_fma': ['-mfma'],
        'lanes_one_fma': ['-DRGSAFEMATH_LANES_SCALAR', '-mfma'],
      }
    endif
    foreach name, args : header_tests
      header_test = executable(
        name + '_test',
        files('tests/' + name.replace('_one', '').replace('_fma', '') + '_test.cpp'),
        cpp_args: ['-O3', '-ffp-contract=fast'] + args,
        include_directories: include_directories('tests'),
        dependencies: rgsafemath_scalar_dep,
      )
      test(name, header_test)
    endforeach
    # Compile arguments only. Linking with the flag flushes subnormals.
    foreach name, flag : {'strict': [], 'fast': '-ffast-math', 'unsafe': '-funsafe-math-optimizations'}
      fast_math_test = executable(
        'scalar_' + name + '_math_test',
        files('tests/scalar_fast_math_test.cpp'),
        cpp_args: ['-O3'] + flag,
        dependencies: rgsafemath_scalar_dep,
      )
      test('scalar_' + name + '_math', fast_math_test)
    endforeach
  endif
endif
if get_option('scalar_only')
  subdir_done()
endif

# The archive helpers use only the standard library. A separate python3
# on PATH may predate the interpreter running Meson.
py = import('python').find_installation()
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
if host_machine.system() == 'windows'
  rgsafemath_shared_name = 'rgsafemath.dll'
elif host_machine.system() == 'darwin'
  rgsafemath_shared_name = 'librgsafemath.dylib'
else
  rgsafemath_shared_name = 'librgsafemath.so'
endif

# Build the shared library beside the static archive. A static archive built
# alone keeps Rust's standard-library symbols global, and those collide with
# the same symbols from another Rust archive in one link.
cargo_cmd = [
  py,
  files('scripts/meson_cargo_build.py'),
  '--manifest', meson.project_source_root() / 'Cargo.toml',
  '--package', 'rgsafemath-capi',
  '--target-dir', meson.project_build_root() / 'cargo-target',
  '--profile', cargo_profile,
  '--locked', 'tracked-or-sdist',
  '--static-name', rgsafemath_static_name,
  '--out-static', '@OUTPUT@',
  '--shared-name', rgsafemath_shared_name,
  '--out-shared', meson.project_build_root() / rgsafemath_shared_name,
]
if not get_option('with_par')
  cargo_cmd += ['--no-default-features']
endif
# eOn links this archive beside libeon_rust_abi.a. Both carry a Rust
# runtime, so the Linux static build keeps only the C ABI global.
# localize_static=false leaves the Rust runtime symbols global.
if host_machine.system() == 'linux' and get_option('localize_static')
  _objcopy = find_program('objcopy', 'llvm-objcopy', required: true)
  _nm = find_program('nm', 'llvm-nm', required: true)
  cargo_cmd += [
    '--localize-prefix', 'rgsafemath_',
    '--objcopy', _objcopy.full_path(),
    '--nm', _nm.full_path(),
  ]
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

inc = rgsafemath_scalar_inc
system_deps = [m_dep, thread_dep, dl_dep] + win_deps
rgsafemath_dep = declare_dependency(
  include_directories: inc,
  link_args: [rgsafemath_lib.full_path()],
  sources: rgsafemath_built_h,
  dependencies: system_deps,
  version: meson.project_version(),
)
meson.override_dependency('rgsafemath', rgsafemath_dep)

# Consumers that expose the inline C++ API must install its full closure.
rgsafemath_api_headers = files(
  'include/rgsafemath.h',
  'include/rgsafemath_version.h',
  'include/rgsafemath.hpp',
  'include/rgsafemath_solve.hpp',
  'include/rgsafemath_eigensystem.hpp',
  'include/rgsafemath_gram.h',
  'include/rgsafemath_gram.hpp',
)
rgsafemath_cpp_headers = rgsafemath_scalar_headers + rgsafemath_api_headers
if do_install
  # The package installs a static library. Its system dependencies
  # belong on the link line even without pkg-config --static.
  pkg.generate(
    name: 'rgsafemath',
    description: 'Certified binary64 arithmetic and reproducible reductions',
    libraries: [rgsafemath_lib] + system_deps,
  )
  install_headers(
    rgsafemath_api_headers,
    'include/rgsafemath_dlpack.h',
    'include/rgsafemath_eigen.hpp',
    'include/rgsafemath_mpi.h',
    'include/rgsafemath_ucx.h',
    'include/rgsafemath_enzyme.h',
    'include/rgsafemath_highway.h',
  )
endif

# Highway uses compiler integer extensions in its public headers.
# Keep pedantic errors on our code when the dependency lives in a prefix.
hwy_dep = dependency(
  'libhwy',
  version: '>=1.0',
  required: get_option('with_highway'),
  include_type: 'system',
)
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
  if host_machine.system() == 'linux' and get_option('localize_static')
    _archive_nm = find_program('nm', 'llvm-nm', required: true)
    test(
      'static_archive_symbols',
      py,
      args: [
        files('scripts/check_archive_symbols.py'),
        _archive_nm.full_path(),
        rgsafemath_lib.full_path(),
      ],
      depends: rgsafemath_lib,
    )
    if not meson.is_cross_build()
      test(
        'static_archive_link',
        py,
        args: [files('scripts/check_archive_link.py'), rgsafemath_lib.full_path()] + cc.cmd_array(),
        depends: rgsafemath_lib,
        timeout: 120,
      )
    endif
  endif

  c_test = executable(
    'c_abi_test',
    files('tests/c_abi_test.c'),
    dependencies: [rgsafemath_dep],
  )
  test('c_abi', c_test)

  exp_parity_test = executable(
    'exp_parity_test',
    files('tests/exp_parity_test.c'),
    c_args: cc.get_supported_arguments('-O3', '-ffp-contract=fast'),
    dependencies: [rgsafemath_dep],
  )
  test('exp_parity', exp_parity_test)

  # The header alone, without the Rust library.
  exp_header_test = executable(
    'exp_header_test',
    files('tests/exp_header_test.c'),
    c_args: cc.get_supported_arguments('-O3', '-ffp-contract=fast'),
    include_directories: include_directories('include'),
    dependencies: [cc.find_library('m', required: false)],
  )
  test('exp_header', exp_header_test)

  cpp_test = executable(
    'cpp_api_test',
    files('tests/cpp_api_test.cpp'),
    cpp_args: ['-O3', '-ffp-contract=fast'],
    dependencies: [rgsafemath_dep],
  )
  test('cpp_api', cpp_test)

  rounded_solve_test = executable(
    'rounded_solve_test',
    files('tests/rounded_solve_test.cpp'),
    cpp_args: ['-O3', '-ffp-contract=fast'],
    dependencies: [rgsafemath_dep],
  )
  test('rounded_solve', rounded_solve_test)
  if host_machine.cpu_family() == 'x86_64' and cpp.get_id() in ['gcc', 'clang']
    rounded_solve_fma_test = executable(
      'rounded_solve_fma_test',
      files('tests/rounded_solve_test.cpp'),
      cpp_args: ['-O3', '-ffp-contract=fast', '-mfma', '-mtune=haswell'],
      dependencies: [rgsafemath_dep],
    )
    test('rounded_solve_fma', rounded_solve_fma_test)
  endif

  rounded_eigen_test = executable(
    'rounded_eigen_test',
    files('tests/rounded_eigen_test.cpp'),
    cpp_args: ['-O3', '-ffp-contract=fast'],
    dependencies: [rgsafemath_dep],
  )
  test('rounded_eigen', rounded_eigen_test)

  if cpp.get_id() in ['gcc', 'clang']
    inline_tests = {'inline': []}
    if host_machine.cpu_family() == 'x86_64'
      # With this instruction the compiler can fuse a product into the sum after it. GCC does so
      # in a chain of sums only when it tunes for a processor that gains from it.
      inline_tests += {'inline_fma': ['-mfma', '-mtune=haswell']}
    endif
    foreach name, args : inline_tests
      inline_test = executable(
        name + '_test',
        files('tests/inline_test.cpp'),
        cpp_args: ['-O3', '-ffp-contract=fast'] + args,
        dependencies: [rgsafemath_dep],
      )
      test(name, inline_test)
    endforeach
    rounded_fast_math_test = executable(
      'rounded_fast_math_test',
      files('tests/rounded_fast_math_test.cpp'),
      cpp_args: ['-O3', '-ffast-math'],
      dependencies: [rgsafemath_dep],
    )
    test('rounded_fast_math', rounded_fast_math_test)
  endif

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

  # UCX public headers expand signed/unsigned ternary macros.
  # Keep -Werror on our code when the dependency lives in a prefix.
  ucx_dep = dependency(
    'ucx',
    version: '>=1.10',
    required: get_option('with_ucx'),
    include_type: 'system',
  )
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

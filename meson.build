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
    'default_library=static',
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
build_tests = get_option('build_tests') and not meson.is_subproject()

# Releases with the same ABI version replace each other. Before 1.0 that is one minor version.
version_parts = meson.project_version().split('.')
abi_version = version_parts[0] == '0' ? '0.' + version_parts[1] : version_parts[0]
system = host_machine.system()
msvc = cc.get_argument_syntax() == 'msvc'

cargo_cmd = [
  py,
  files('scripts/meson_cargo_build.py'),
  '--manifest', meson.project_source_root() / 'Cargo.toml',
  '--target-dir', meson.project_build_root() / 'cargo-target',
  '--profile', cargo_profile,
]
if not get_option('with_par')
  cargo_cmd += ['--no-default-features']
endif

linkage = get_option('default_library')
if linkage != 'shared'
  static_name = msvc ? 'rgsafemath.lib' : 'librgsafemath.a'
  rgsafemath_static = custom_target(
    'librgsafemath',
    output: static_name,
    command: [cargo_cmd, '--crate-type', 'staticlib', '--built', static_name, '--output', '@OUTPUT@'],
    build_always_stale: true,
    install: do_install,
    install_dir: get_option('libdir'),
  )
endif
if linkage != 'static'
  # On Unix the ABI version is in the name of the file and in its header, and the name of Cargo
  # is a symbolic link to it. On Windows an import library belongs to the DLL.
  link_arg = []
  if system == 'windows'
    built = ['rgsafemath.dll', msvc ? 'rgsafemath.dll.lib' : 'librgsafemath.dll.a']
    shared_names = built
    shared_dirs = [get_option('bindir'), get_option('libdir')]
  else
    if system == 'darwin'
      built = 'librgsafemath.dylib'
      shared_names = 'librgsafemath.@0@.dylib'.format(abi_version)
      link_arg = '--link-arg=-Wl,-install_name,@rpath/' + shared_names
    else
      built = 'librgsafemath.so'
      shared_names = 'librgsafemath.so.' + abi_version
      link_arg = '--link-arg=-Wl,-soname,' + shared_names
    endif
    shared_dirs = get_option('libdir')
    if do_install
      install_symlink(built, pointing_to: shared_names, install_dir: shared_dirs)
    endif
  endif
  rgsafemath_shared = custom_target(
    'librgsafemath-shared',
    output: shared_names,
    command: [cargo_cmd, '--crate-type', 'cdylib', link_arg, '--built', built, '--output', '@OUTPUT@'],
    build_always_stale: true,
    install: do_install,
    install_dir: shared_dirs,
  )
endif

inc = include_directories('include')

# A static library does not name the libraries of the system that it needs.
system_deps = linkage == 'shared' ? [] : [m_dep, thread_dep, dl_dep] + win_deps
# A test stops at a warning, and it links again when the library changed.
test_kwargs = {'override_options': ['werror=true']}
if linkage == 'shared'
  rgsafemath_dep = declare_dependency(
    include_directories: inc,
    link_with: rgsafemath_shared[-1],
    version: meson.project_version(),
  )
else
  # Pass the static archive through link_args and order consumers behind a
  # generated stamp header instead of link_with: Meson promotes installed static
  # consumers to link_whole, and link_whole rejects custom_targets.
  rgsafemath_built_h = custom_target(
    'rgsafemath-built-h',
    input: rgsafemath_static,
    output: 'rgsafemath_built.h',
    command: [
      py,
      '-c',
      'from pathlib import Path; Path("@OUTPUT@").write_text("#pragma once\\n")',
    ],
    build_by_default: true,
  )
  rgsafemath_dep = declare_dependency(
    include_directories: inc,
    link_args: [rgsafemath_static.full_path()],
    sources: rgsafemath_built_h,
    dependencies: system_deps,
    version: meson.project_version(),
  )
  test_kwargs += {'link_depends': rgsafemath_static}
endif
meson.override_dependency('rgsafemath', rgsafemath_dep)

pkg = import('pkgconfig')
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
  pkg.generate(
    name: 'rgsafemath',
    filebase: 'rgsafemath',
    description: 'Certified floating-point kernels with a C library',
    url: 'https://github.com/OmniPotentRPC/rgsafemath',
    libraries: ['-L${libdir}', '-lrgsafemath'] + (linkage == 'static' ? system_deps : []),
    libraries_private: linkage == 'both' ? system_deps : [],
  )
endif

hwy_dep = dependency('libhwy', version: '>=1.0', required: get_option('with_highway'))
if hwy_dep.found()
  rgsafemath_hwy_lib = static_library(
    'rgsafemath_highway',
    files('integrations/highway/rgsafemath_highway.cc'),
    include_directories: [inc, include_directories('integrations/highway')],
    cpp_args: ['-O3', '-ffp-contract=off', '-fno-fast-math'],
    dependencies: [rgsafemath_dep, hwy_dep],
    install: do_install,
  )
  rgsafemath_hwy_dep = declare_dependency(
    include_directories: inc,
    link_with: rgsafemath_hwy_lib,
    dependencies: [rgsafemath_dep, hwy_dep],
  )
  meson.override_dependency('rgsafemath_highway', rgsafemath_hwy_dep)
  if build_tests
    hwy_test = executable(
      'highway_api_test',
      files('integrations/highway/test_highway_rgsafemath.cc'),
      dependencies: [rgsafemath_hwy_dep],
      kwargs: test_kwargs,
    )
    test('highway_api', hwy_test)
  endif
endif

if build_tests
  c_test = executable(
    'c_abi_test',
    files('tests/c_abi_test.c'),
    dependencies: [rgsafemath_dep],
    kwargs: test_kwargs,
  )
  test('c_abi', c_test)

  cpp_test = executable(
    'cpp_api_test',
    files('tests/cpp_api_test.cpp'),
    cpp_args: ['-O3', '-ffp-contract=fast'],
    dependencies: [rgsafemath_dep],
    kwargs: test_kwargs,
  )
  test('cpp_api', cpp_test)

  if host_machine.cpu_family() == 'x86_64' and cpp.get_id() in ['gcc', 'clang']
    linkage_wide = static_library(
      'header_linkage_wide',
      files('tests/header_linkage_wide.cpp'),
      cpp_args: ['-O0', '-march=x86-64', '-mavx512f', '-ffp-contract=off'],
      dependencies: [rgsafemath_dep],
      override_options: ['werror=true'],
    )
    linkage_test = executable(
      'header_linkage',
      files('tests/header_linkage_base.cpp'),
      cpp_args: ['-O0', '-march=x86-64', '-ffp-contract=off'],
      link_with: [linkage_wide],
      dependencies: [rgsafemath_dep],
      kwargs: test_kwargs,
    )
    test('header_linkage', linkage_test)
  endif

  # The bridge needs argv (emit/verify). Build it here; the Python job runs it.
  executable(
    'ordered_wire_bridge',
    files('tests/ordered_wire_bridge.c'),
    c_args: ['-UNDEBUG'],
    dependencies: [rgsafemath_dep],
    kwargs: test_kwargs,
  )

  mpi_dep = dependency('mpi', language: 'c', required: get_option('with_mpi'))
  mpiexec = find_program('mpiexec', 'mpirun', required: get_option('with_mpi'))
  if mpi_dep.found() and mpiexec.found()
    mpi_test = executable(
      'mpi_output_lattice_test',
      files('tests/mpi_output_lattice_test.c'),
      dependencies: [rgsafemath_dep, mpi_dep],
      kwargs: test_kwargs,
    )
    mpi_probe = run_command(mpiexec, '--version', check: false)
    mpi_real = run_command('readlink', '-f', mpiexec.full_path(), check: false)
    mpi_banner = (mpi_probe.stdout() + ' ' + mpi_probe.stderr() + ' ' + mpiexec.full_path() + ' ' + mpi_real.stdout()).to_lower()
    if mpi_banner.contains('open mpi') or mpi_banner.contains('openmpi') or mpi_banner.contains('openrte') or mpi_banner.contains('prrte') or mpi_banner.contains('prte')
      mpi_args = ['--bind-to', 'none', '--oversubscribe', '-n', '4', mpi_test]
    else
      mpi_args = ['-n', '4', mpi_test]
    endif
    test(
      'mpi_output_lattice',
      mpiexec,
      args: mpi_args,
      env: {
        'PRTE_MCA_rmaps_default_mapping_policy': ':oversubscribe',
        'OMPI_MCA_rmaps_base_oversubscribe': '1',
      },
      is_parallel: false,
      timeout: 120,
    )
  endif
endif

if get_option('build_fortran') and add_languages('fortran', native: false, required: false)
  subdir('fortran')
endif

#!/usr/bin/env bash
# Build the Enzyme LLVM 18 plugin. A missing tool or a failed build exits nonzero.
set -euo pipefail

prefix="${ENZYME_PREFIX:-${HOME}/.local}"
plugin="${prefix}/lib/LLVMEnzyme-18.so"
clang_plugin="${prefix}/lib/ClangEnzyme-18.so"
if [[ -f "${plugin}" && -f "${clang_plugin}" && "${ENZYME_REBUILD:-}" != "1" ]]; then
  printf '%s\n' "${plugin}"
  exit 0
fi

for tool in git cmake ninja llvm-config-18 clang++-18; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    printf '%s\n' "missing ${tool}" >&2
    exit 1
  fi
done

src="${ENZYME_SRC:-${HOME}/src/Enzyme}"
if [[ ! -f "${src}/enzyme/CMakeLists.txt" ]]; then
  rm -rf "${src}"
  git clone --depth 1 --branch v0.0.320 https://github.com/EnzymeAD/Enzyme.git "${src}"
fi

build="${src}/enzyme/build-llvm18"
# /usr/bin/c++ is clang, and that driver does not find the gcc libstdc++ linker script.
export CC="${CC:-gcc}"
export CXX="${CXX:-g++}"
llvm_cmake="$(llvm-config-18 --cmakedir)"
prelude="${build}-prelude.cmake"
mkdir -p "${build}"
# Included before CMake enables languages, so find_package cannot see system libs yet.
cat > "${prelude}" << 'EOF'
if(NOT TARGET ZLIB::ZLIB)
  add_library(ZLIB::ZLIB SHARED IMPORTED)
  set_target_properties(ZLIB::ZLIB PROPERTIES
    IMPORTED_LOCATION "/usr/lib/x86_64-linux-gnu/libz.so"
    INTERFACE_INCLUDE_DIRECTORIES "/usr/include")
endif()
if(NOT TARGET zstd::libzstd_shared)
  add_library(zstd::libzstd_shared SHARED IMPORTED)
  set_target_properties(zstd::libzstd_shared PROPERTIES
    IMPORTED_LOCATION "/usr/lib/x86_64-linux-gnu/libzstd.so"
    INTERFACE_INCLUDE_DIRECTORIES "/usr/include")
endif()
if(NOT TARGET Terminfo::terminfo)
  add_library(Terminfo::terminfo UNKNOWN IMPORTED)
  set_target_properties(Terminfo::terminfo PROPERTIES
    IMPORTED_LOCATION "/usr/lib/x86_64-linux-gnu/libtinfo.so")
endif()
EOF
cmake -G Ninja -S "${src}/enzyme" -B "${build}" \
  -DLLVM_DIR="${llvm_cmake}" \
  -DClang_DIR="${llvm_cmake}/../clang" \
  -DCMAKE_PROJECT_TOP_LEVEL_INCLUDES="${prelude}" \
  -DENZYME_CLANG=ON \
  -DENZYME_MLIR=OFF \
  -DENZYME_FLANG=OFF \
  -DCMAKE_BUILD_TYPE=Release >&2
ninja -C "${build}" "LLVMEnzyme-18" "ClangEnzyme-18" >&2

built_opt="$(find "${build}" -name 'LLVMEnzyme-18.so' -type f | head -n 1)"
built_clang="$(find "${build}" -name 'ClangEnzyme-18.so' -type f | head -n 1)"
if [[ -z "${built_opt}" || -z "${built_clang}" ]]; then
  printf '%s\n' "Enzyme build did not produce LLVMEnzyme-18.so and ClangEnzyme-18.so" >&2
  exit 1
fi
mkdir -p "${prefix}/lib"
cp "${built_opt}" "${plugin}"
cp "${built_clang}" "${clang_plugin}"
printf '%s\n' "${plugin}"

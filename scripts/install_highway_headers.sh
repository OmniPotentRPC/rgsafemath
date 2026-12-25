#!/usr/bin/env bash
# Install Google Highway 1.0.7 headers for the wasm Highway probe.
# The probe compiles the translation unit; it does not link the host libhwy.
# Prints the include directory that contains hwy/highway.h.
set -euo pipefail

if [[ -f /usr/include/hwy/highway.h ]]; then
  printf '%s\n' /usr/include
  exit 0
fi

prefix="${HIGHWAY_PREFIX:-${HOME}/.local/highway-1.0.7}"
if [[ -f "${prefix}/hwy/highway.h" && -f "${prefix}/hwy/targets.cc" ]]; then
  printf '%s\n' "${prefix}"
  exit 0
fi

# GitHub archive of tag 1.0.7. The hash is sha256sum of that tarball.
sha256="5434488108186c170a5e2fca5e3c9b6ef59a1caa4d520b008a9b8be6b8abe6c5"
url="https://github.com/google/highway/archive/refs/tags/1.0.7.tar.gz"
tmp="$(mktemp -d)"
trap 'rm -rf "${tmp}"' EXIT
curl -fsSL "${url}" -o "${tmp}/highway.tar.gz"
echo "${sha256}  ${tmp}/highway.tar.gz" | sha256sum -c - >&2
tar -xzf "${tmp}/highway.tar.gz" -C "${tmp}"
src="${tmp}/highway-1.0.7"
if [[ ! -f "${src}/hwy/highway.h" || ! -f "${src}/hwy/targets.cc" ]]; then
  printf '%s\n' "Highway 1.0.7 archive has no hwy/highway.h" >&2
  exit 1
fi
rm -rf "${prefix}"
mkdir -p "${prefix}"
cp -a "${src}/hwy" "${prefix}/"
if [[ ! -f "${prefix}/hwy/highway.h" ]]; then
  printf '%s\n' "Highway headers were not installed at ${prefix}/hwy/highway.h" >&2
  exit 1
fi
printf '%s\n' "${prefix}"

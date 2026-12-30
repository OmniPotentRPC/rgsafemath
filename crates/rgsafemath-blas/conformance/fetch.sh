#!/usr/bin/env bash
# Fetches the sources of the reference LAPACK, which hold the BLAS and CBLAS testers, and
# checks the archive against the digest recorded here.
#
#   crates/rgsafemath-blas/conformance/fetch.sh DIRECTORY
#
# DIRECTORY receives the archive and the unpacked lapack-VERSION directory, whose path is
# the one line on standard output. Needs curl, sha256sum and tar.

set -euo pipefail

VERSION="3.12.1"
SHA256="2ca6407a001a474d4d4d35f3a61550156050c48016d949f0da0529c0aa052422"
URL="https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v${VERSION}.tar.gz"

DEST="${1:?usage: fetch.sh DIRECTORY}"
mkdir -p "${DEST}"
DEST="$(cd "${DEST}" && pwd)"
ARCHIVE="${DEST}/lapack-${VERSION}.tar.gz"

if [[ ! -f "${ARCHIVE}" ]]; then
  curl --fail --location --silent --show-error --output "${ARCHIVE}.part" "${URL}"
  mv "${ARCHIVE}.part" "${ARCHIVE}"
fi
echo "${SHA256}  ${ARCHIVE}" | sha256sum --check --quiet >&2
tar -xzf "${ARCHIVE}" -C "${DEST}"
echo "${DEST}/lapack-${VERSION}"

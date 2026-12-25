#!/usr/bin/env bash
# Write or check every copy of the rgsafemath release version.
# Cocogitto calls this as a pre-bump hook with X.Y.Z and as a post-bump
# hook with --check. Cargo.toml is the source; cogapp and the two Python
# renderers copy it.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ "${1:-}" == "--check" ]]; then
  if [[ "$#" -ne 1 ]]; then
    echo "usage: scripts/set-version.sh --check" >&2
    exit 2
  fi
  uvx --from cogapp==3.6.0 cog -I ci/version --check @ci/version/files.txt
  python3 ci/version/sync_versions.py --check
  python3 docs/render_index.py --check
  exit 0
fi

if [[ "$#" -ne 1 ]]; then
  echo "usage: scripts/set-version.sh <X.Y.Z> | --check" >&2
  exit 2
fi

VERSION="$1"
python3 ci/version/set_cargo_version.py "$VERSION"
uvx --from cogapp==3.6.0 cog -I ci/version -r @ci/version/files.txt
python3 ci/version/sync_versions.py
python3 docs/render_index.py
if command -v rsvg-convert >/dev/null; then
  rsvg-convert -w 1200 -h 630 branding/logo/og-card.svg -o docs/source/_static/og-card.png
else
  echo "warning: rsvg-convert not found; docs/source/_static/og-card.png was not regenerated" >&2
fi
if command -v emacs >/dev/null; then
  emacs --batch -l docs/export.el
else
  echo "warning: emacs not found; docs/source/**/*.rst was not re-exported" >&2
fi

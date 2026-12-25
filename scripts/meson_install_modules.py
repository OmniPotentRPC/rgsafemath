#!/usr/bin/env python3
"""Copy the Fortran module files of a Meson target into the installation.

Usage: meson_install_modules.py BUILD_DIRECTORY INSTALL_DIRECTORY
The second path is relative to the prefix, or absolute.
"""

import os
import shutil
import sys
from pathlib import Path

build_directory, install_directory = sys.argv[1:]
target = Path(os.environ["MESON_INSTALL_DESTDIR_PREFIX"]) / install_directory
target.mkdir(parents=True, exist_ok=True)
modules = sorted(Path(build_directory).glob("*.mod"))
if not modules:
    raise SystemExit(f"no module files in {build_directory}")
for module in modules:
    shutil.copy2(module, target)

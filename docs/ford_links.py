"""Make every link on the FORD pages relative to its page.

FORD 7.0.13 writes the full path of the output folder into the return type of an interface:
https://github.com/Fortran-FOSS-Programmers/ford/issues/712
"""

from os.path import relpath
from pathlib import Path

site = Path(__file__).resolve().parent / "_build" / "ford"
for page in site.rglob("*.html"):
    text = page.read_text(encoding="utf-8")
    relative = text.replace(f"{site}/", f"{relpath(site, page.parent)}/")
    if relative != text:
        page.write_text(relative, encoding="utf-8")

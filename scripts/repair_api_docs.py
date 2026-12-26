"""Repair generated Doxygen and FORD links before the documentation site is checked."""

from __future__ import annotations

import argparse
import html
import os
import re
from pathlib import Path
from urllib.parse import unquote

HREF_INDEX = re.compile(r'href="([^"#]*)#index_([^"]+)"')
ID_INDEX = re.compile(r'(?:id|name)="(index_[^"]+)"')
LIST_ITEM = re.compile(r"<li>")
FORD_ABS = re.compile(
    r"""(?P<q>['"])(?P<prefix>(?:file://)?/[^'"]*?/_build/ford/)(?P<rest>[^'"]+)(?P=q)"""
)


def _encoded(fragment: str) -> str:
    out = []
    for ch in fragment:
        if ch.isalnum() or ch == "_":
            out.append(ch)
        else:
            out.append(f"_{ord(ch):02X}")
    return "".join(out)


def _anchor(fragment: str) -> str:
    return f'<a id="{fragment}" name="{fragment}"></a>'


def _item_key(chunk: str) -> str:
    end = chunk.find("</li>")
    body = chunk if end < 0 else chunk[:end]
    text = html.unescape(re.sub(r"<[^>]+>", "", body)).strip()
    if not text:
        return ""
    ch = text[0]
    return ch.lower() if ch.isalpha() else ch


def repair_doxygen(root: Path) -> int:
    pages = sorted(root.rglob("*.html"))
    needed: dict[Path, set[str]] = {}
    for page in pages:
        text = page.read_text(encoding="utf-8")
        for target, raw in HREF_INDEX.findall(text):
            fragment = "index_" + unquote(raw)
            dest = page if not target else (page.parent / unquote(target))
            dest = dest.resolve()
            needed.setdefault(dest, set()).add(fragment)

    changed = 0
    for dest, fragments in needed.items():
        if not dest.is_file():
            continue
        text = dest.read_text(encoding="utf-8")
        present = set(ID_INDEX.findall(text))
        original = text
        missing = []
        for fragment in sorted(fragments):
            if fragment in present:
                continue
            encoded = _encoded(fragment)
            if encoded in present:
                marker = f'<a id="{encoded}" name="{encoded}"></a>'
                if marker in text:
                    text = text.replace(marker, marker + _anchor(fragment), 1)
                    present.add(fragment)
                    continue
            missing.append(fragment)

        if missing:
            inserts: dict[int, list[str]] = {}
            items = list(LIST_ITEM.finditer(text))
            fallback = None
            qindex = text.find('<div class="qindex">')
            if qindex >= 0:
                close = text.find("</div>", qindex)
                if close >= 0:
                    fallback = close + len("</div>")
            for fragment in missing:
                key = fragment[len("index_") :]
                key = key.lower() if key.isalpha() else key
                spot = None
                for item in items:
                    if _item_key(text[item.end() :]) == key:
                        spot = item.start()
                        break
                if spot is None:
                    spot = fallback if fallback is not None else len(text)
                inserts.setdefault(spot, []).append(_anchor(fragment))
            for spot in sorted(inserts, reverse=True):
                text = text[:spot] + "".join(inserts[spot]) + text[spot:]

        if text != original:
            dest.write_text(text, encoding="utf-8")
            changed += 1
    return changed


def repair_ford(root: Path) -> int:
    root = root.resolve()
    changed = 0
    for page in sorted(root.rglob("*.html")):
        text = page.read_text(encoding="utf-8")

        def repl(match: re.Match[str], page: Path = page) -> str:
            rest = match.group("rest")
            target = root / rest.split("#", 1)[0]
            rel = os.path.relpath(target, page.parent).replace(os.sep, "/")
            if "#" in rest:
                rel += "#" + rest.split("#", 1)[1]
            return match.group("q") + rel + match.group("q")

        fixed = FORD_ABS.sub(repl, text)
        if fixed != text:
            page.write_text(fixed, encoding="utf-8")
            changed += 1
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("doxygen", "ford"))
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"{args.root} is not a directory")
    count = repair_doxygen(args.root) if args.kind == "doxygen" else repair_ford(args.root)
    print(f"repaired {count} {args.kind} pages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

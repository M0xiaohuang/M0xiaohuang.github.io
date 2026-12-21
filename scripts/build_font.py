"""Build the small, self-hosted LXGW WenKai Light webfont used by the site.

Usage:
    python scripts/build_font.py [path/to/LXGWWenKai-Light.ttf]

The glyph set contains every character currently used in the site source,
GB2312 level-1 characters (most everyday Chinese writing), ASCII, and common
punctuation. Re-run this script after adding posts with rare characters.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fontTools import subset

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "static" / "fonts" / "lxgw-wenkai-light.woff2"
DEFAULT_FONT = ROOT / ".tools" / "LXGWWenKai-Light.ttf"


def current_site_characters() -> set[str]:
    chars: set[str] = set()
    patterns = (
        "content/**/*.md",
        "layouts/**/*.html",
        "layouts/**/*.txt",
        "assets/**/*.css",
        "assets/**/*.js",
        "hugo.toml",
    )
    for pattern in patterns:
        for path in ROOT.glob(pattern):
            if path.is_file():
                chars.update(path.read_text(encoding="utf-8", errors="ignore"))
    return chars


def gb2312_level_one() -> set[str]:
    chars: set[str] = set()
    for high in range(0xB0, 0xD8):
        for low in range(0xA1, 0xFF):
            try:
                chars.add(bytes((high, low)).decode("gb2312"))
            except UnicodeDecodeError:
                pass
    return chars


def main() -> None:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(os.environ.get("LXGW_FONT", DEFAULT_FONT))
    if not source.exists():
        raise SystemExit(
            f"Font file not found: {source}\n"
            "Download LXGWWenKai-Light.ttf from https://github.com/lxgw/LxgwWenKai "
            "and pass its path as the first argument."
        )

    chars = set(" ".join(sys.argv[2:])) if len(sys.argv) > 2 else set()
    chars |= current_site_characters()
    chars |= gb2312_level_one()
    chars |= {chr(code) for code in range(0x20, 0x7F)}
    chars |= set("　·—–…“”‘’「」『』《》〈〉、。，；：？！（）【】〔〕～→←↗↑↓×÷•")

    text_file = ROOT / ".tools" / "font-chars.txt"
    text_file.parent.mkdir(parents=True, exist_ok=True)
    text_file.write_text("".join(sorted(ch for ch in chars if ch not in "\x00\r\n")), encoding="utf-8")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    subset.main(
        [
            str(source),
            f"--text-file={text_file}",
            f"--output-file={OUTPUT}",
            "--flavor=woff2",
            "--layout-features=*",
            "--name-IDs=*",
            "--name-languages=*",
            "--glyph-names",
            "--symbol-cmap",
            "--legacy-cmap",
            "--notdef-glyph",
            "--notdef-outline",
            "--recommended-glyphs",
        ]
    )
    print(f"Webfont written to {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()

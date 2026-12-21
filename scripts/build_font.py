"""Build the small, self-hosted Noto Serif SC webfont used by the site.

Usage:
    python scripts/build_font.py [path/to/NotoSerifSC-VF.ttf]

The glyph set intentionally contains:
  * every character currently used in the site source, so nothing falls back
    to a system font today;
  * GB2312 level-1 characters, which covers most everyday Chinese writing;
  * ASCII, common punctuation and typographic symbols.

If a future post uses a rarer character, the browser falls back to the next
available Chinese serif font. Re-run this script to refresh the subset.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fontTools import subset

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "static" / "fonts" / "noto-serif-sc-vf.woff2"
DEFAULT_FONT = Path(r"C:\Windows\Fonts\NotoSerifSC-VF.ttf")


def current_site_characters() -> set[str]:
    chars: set[str] = set()
    patterns = (
        "content/**/*.md",
        "layouts/**/*.html",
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
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FONT
    if not source.exists():
        raise SystemExit(f"Font file not found: {source}\nPass the path to NotoSerifSC-VF.ttf.")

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

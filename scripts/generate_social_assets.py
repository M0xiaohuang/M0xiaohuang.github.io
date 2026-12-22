"""Generate the site logo, favicon, Apple touch icon and social card.

Usage:
    python scripts/generate_social_assets.py [path/to/LXGWWenKai-Light.ttf]

Requires Pillow. The generated images are committed, so this only needs to be
re-run when the branding or typography changes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_PATH = Path(
    sys.argv[1]
    if len(sys.argv) > 1
    else os.environ.get("LXGW_FONT", str(ROOT / ".tools" / "LXGWWenKai-Light.ttf"))
)

PAPER = "#faf8f2"
SURFACE = "#f2efe6"
TEXT = "#3b3934"
TEXT_LIGHT = "#8b877c"
TEXT_FAINT = "#b3afa2"
ACCENT = "#a4563d"
BORDER = "#e5e0d2"


def font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_PATH), size)


def logo_image(size: int = 512, dark: bool = False) -> Image.Image:
    scale = 4
    width = size * scale
    background = ACCENT if dark else PAPER
    foreground = PAPER if dark else TEXT
    rule = PAPER if dark else ACCENT

    image = Image.new("RGB", (width, width), background)
    draw = ImageDraw.Draw(image)
    face = font(int(width * 0.60))
    box = draw.textbbox((0, 0), "莫", font=face)
    x = (width - (box[2] - box[0])) / 2 - box[0]
    y = (width - (box[3] - box[1])) / 2 - box[1] - width * 0.025
    draw.text((x, y), "莫", font=face, fill=foreground)

    bar_width = width * 0.30
    bar_height = max(scale * 2, width * 0.014)
    bar_y = width * 0.795
    draw.rounded_rectangle(
        ((width - bar_width) / 2, bar_y, (width + bar_width) / 2, bar_y + bar_height),
        radius=bar_height / 2,
        fill=rule,
    )
    return image.resize((size, size), Image.Resampling.LANCZOS)


def social_card() -> Image.Image:
    s = 2
    width, height = 1200 * s, 630 * s
    image = Image.new("RGB", (width, height), PAPER)
    draw = ImageDraw.Draw(image)

    margin = 88 * s
    draw.rectangle((0, 0, width, height), fill=PAPER)
    # Quiet surface plane behind the wordmark.
    draw.rounded_rectangle((86 * s, 92 * s, 1114 * s, 540 * s), radius=18 * s, fill=SURFACE)

    # Masthead.
    draw.line((margin, 152 * s, (margin + 38 * s), 152 * s), fill=ACCENT, width=2 * s)
    draw.text((margin + 54 * s, 138 * s), "MXH NOTES  /  ISSUE 01", font=font(17 * s), fill=TEXT_LIGHT)

    # Title.
    draw.text((margin - 6 * s, 184 * s), "莫小荒", font=font(152 * s), fill=TEXT)

    # Accent rule and tagline.
    draw.rectangle((margin, 370 * s, (margin + 64 * s), 374 * s), fill=ACCENT)
    draw.text((margin, 392 * s), "慢慢写，不着急。", font=font(38 * s), fill=TEXT_LIGHT)
    draw.text(
        (margin, 468 * s),
        "m0xiaohuang.github.io",
        font=font(19 * s),
        fill=TEXT_FAINT,
    )

    # Ink disc + wordmark on the right.
    cx, cy, radius = 886 * s, 318 * s, 188 * s
    draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=ACCENT)
    draw.ellipse(
        (cx - radius + 14 * s, cy - radius + 14 * s, cx + radius - 14 * s, cy + radius - 14 * s),
        outline=(250, 248, 242, 140),
        width=2 * s,
    )
    face = font(218 * s)
    box = draw.textbbox((0, 0), "莫", font=face)
    draw.text(
        (cx - (box[2] - box[0]) / 2 - box[0], cy - (box[3] - box[1]) / 2 - box[1] - 4 * s),
        "莫",
        font=face,
        fill=PAPER,
    )

    # Small bottom rule for a print-like finish.
    draw.rectangle((0, height - 10 * s, width, height), fill=ACCENT)

    return image.resize((1200, 630), Image.Resampling.LANCZOS)


def main() -> None:
    if not FONT_PATH.exists():
        raise SystemExit(
            f"Font file not found: {FONT_PATH}\n"
            "Download LXGWWenKai-Light.ttf and pass its path, or set LXGW_FONT."
        )

    images_dir = ROOT / "static" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    logo = logo_image(512)
    logo.save(images_dir / "logo.jpg", quality=92, optimize=True)
    print(f"Wrote static/images/logo.jpg ({logo.size[0]}x{logo.size[1]})")

    favicon = logo_image(64)
    favicon.save(ROOT / "static" / "favicon.png", optimize=True)
    favicon.save(
        ROOT / "static" / "favicon.ico",
        format="ICO",
        sizes=[(16, 16), (32, 32), (48, 48)],
    )
    favicon.resize((16, 16), Image.Resampling.LANCZOS).save(
        ROOT / "static" / "favicon-16x16.png", optimize=True
    )
    favicon.resize((32, 32), Image.Resampling.LANCZOS).save(
        ROOT / "static" / "favicon-32x32.png", optimize=True
    )
    print("Wrote static/favicon.png, favicon.ico, favicon-16x16.png, favicon-32x32.png")

    touch = logo_image(180, dark=True)
    touch.save(ROOT / "static" / "apple-touch-icon.png", optimize=True)
    print("Wrote static/apple-touch-icon.png (180x180)")

    og = social_card()
    og.save(images_dir / "og.png", optimize=True)
    print("Wrote static/images/og.png (1200x630)")


if __name__ == "__main__":
    main()

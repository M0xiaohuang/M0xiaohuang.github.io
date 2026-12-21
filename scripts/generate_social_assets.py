"""Generate the site's social card and Apple touch icon.

Usage:
    python scripts/generate_social_assets.py [path/to/NotoSerifSC-VF.ttf]

Requires Pillow and NumPy. These images are committed to the repository, so
this only needs to be re-run when the branding or typography changes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
FONT_PATH = Path(
    sys.argv[1]
    if len(sys.argv) > 1
    else os.environ.get("NOTO_FONT", r"C:\Windows\Fonts\NotoSerifSC-VF.ttf")
)

PAPER = "#f4efe3"
PAPER_LIGHT = "#fbf7ee"
INK = "#1c1a17"
INK_SOFT = "#3d372f"
MUTED = "#786f61"
RED = "#b63c2a"
RED_DEEP = "#8c2c1e"
OLIVE = "#68715b"
ON_RED = "#fff8ec"


def font(size: int, weight: str = "Regular") -> ImageFont.FreeTypeFont:
    face = ImageFont.truetype(str(FONT_PATH), size)
    try:
        face.set_variation_by_name(weight.encode())
    except (OSError, ValueError):
        pass
    return face


def inset_text(draw: ImageDraw.ImageDraw, xy, text, face, fill, anchor="la"):
    draw.text(xy, text, font=face, fill=fill, anchor=anchor)


def social_card() -> Image.Image:
    s = 2
    width, height = 1200 * s, 630 * s

    # Warm paper with a fine, deterministic grain.
    rng = np.random.default_rng(20261222)
    noise = rng.normal(0, 2.0, (height, width, 1)).repeat(3, axis=2)
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:] = (244, 239, 227)
    base = np.clip(base + noise, 0, 255).astype(np.uint8)
    canvas = Image.fromarray(base, "RGB").convert("RGBA")

    # Soft tonal fields, echoing the homepage background.
    glow = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse((1180, -520, 2280, 580), fill=(182, 60, 42, 17))
    gd.ellipse((1660, -560, 2620, 400), fill=(104, 113, 91, 20))
    glow = glow.filter(ImageFilter.GaussianBlur(80 * s))
    canvas = Image.alpha_composite(canvas, glow)

    d = ImageDraw.Draw(canvas)

    # Left column.
    margin = 86 * s
    d.line((margin, 94 * s, (margin + 42 * s), 94 * s), fill=RED, width=2 * s)
    inset_text(d, (margin + 58 * s, 80 * s), "MXH NOTES  /  ISSUE 01", font(17 * s, "Medium"), INK_SOFT)
    inset_text(d, (margin - 5 * s, 118 * s), "墨下集", font(176 * s, "Black"), INK)
    d.line((margin, 350 * s, (margin + 610 * s), 350 * s), fill=(28, 26, 23, 40), width=1 * s)
    inset_text(d, (margin, 378 * s), "写作，是为了", font(45 * s, "Medium"), INK_SOFT)
    inset_text(d, (margin, 438 * s), "把日子过得慢一点。", font(45 * s, "Bold"), RED)

    d.line((margin, 548 * s, (margin + 42 * s), 548 * s), fill=RED, width=2 * s)
    inset_text(d, (margin + 58 * s, 536 * s), "慢一点，写下去。", font(22 * s, "Medium"), INK_SOFT)
    inset_text(
        d,
        (margin, 580 * s),
        "Adrian 的个人博客   ·   adrian-mo61.github.io/mxhblog",
        font(15 * s, "Regular"),
        MUTED,
    )

    # Right column: the printed broadside from the homepage, rendered in layers.
    art = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ad = ImageDraw.Draw(art)
    ad.ellipse((812 * s, 24 * s, 1188 * s, 400 * s), fill=(182, 60, 42, 25))

    pad = 64 * s

    def make_panel(size, radius, fill, outline, angle, content=None):
        """Draw a paper panel (plus its shadow) and rotate the whole thing."""
        layer = Image.new("RGBA", (size[0] + 2 * pad, size[1] + 2 * pad), (0, 0, 0, 0))
        x0, y0 = pad, pad
        shadow = Image.new("RGBA", layer.size, (0, 0, 0, 0))
        sd = ImageDraw.Draw(shadow)
        sd.rounded_rectangle(
            (x0 + 4 * s, y0 + 22 * s, x0 + size[0] + 4 * s, y0 + size[1] + 22 * s),
            radius=radius,
            fill=(43, 31, 15, 86),
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(22 * s))
        layer = Image.alpha_composite(layer, shadow)
        ld = ImageDraw.Draw(layer)
        ld.rounded_rectangle(
            (x0, y0, x0 + size[0], y0 + size[1]),
            radius=radius,
            fill=fill,
            outline=outline,
            width=max(1, int(1.4 * s)),
        )
        if content:
            content(ld, x0, y0)
        return layer.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)

    def paste_center(layer, center_x, center_y):
        art.alpha_composite(
            layer,
            (round(center_x - layer.width / 2), round(center_y - layer.height / 2)),
        )

    # Olive back sheet.
    back = make_panel(
        (376 * s, 438 * s), 3 * s, (104, 113, 91, 226), (104, 113, 91, 110), 5.0
    )
    paste_center(back, 932 * s, 345 * s)

    # Front paper sheet. Everything is drawn before the sheet is rotated, so the
    # rules, type and seal stay on the paper.
    def front_content(fdraw, x0, y0):
        def fp(x, y):
            return (x0 + x, y0 + y)

        fdraw.line((*fp(26 * s, 46 * s), *fp(334 * s, 46 * s)), fill=(28, 26, 23, 38), width=1 * s)
        fdraw.line((*fp(26 * s, 422 * s), *fp(86 * s, 422 * s)), fill=RED, width=2 * s)
        fdraw.text(fp(26 * s, 17 * s), "墨下集 · 创刊号", font=font(13 * s), fill=MUTED)
        fdraw.text(fp(270 * s, 17 * s), "2026 / 冬", font=font(13 * s), fill=MUTED)
        fdraw.text(fp(26 * s, 390 * s), "一页纸", font=font(13 * s), fill=MUTED)
        fdraw.text(fp(224 * s, 390 * s), "一点不着急", font=font(13 * s), fill=MUTED)

        # Red sun/seal circle.
        fdraw.ellipse((*fp(2 * s, 114 * s), *fp(194 * s, 306 * s)), fill=RED)
        fdraw.ellipse(
            (*fp(-4 * s, 108 * s), *fp(200 * s, 312 * s)),
            outline=(28, 26, 23, 185),
            width=max(1, int(1.2 * s)),
        )
        fdraw.ellipse(
            (*fp(8 * s, 120 * s), *fp(188 * s, 300 * s)),
            outline=(251, 247, 238, 120),
            width=max(1, int(1.2 * s)),
        )
        fdraw.text(fp(98 * s, 210 * s), "墨", font=font(128 * s, "Black"), fill=ON_RED, anchor="mm")

        # Vertical couplet: right column first, as in traditional vertical setting.
        for col, phrase in enumerate(("字里行间", "自有回声")):
            x = (306 - col * 37) * s
            for row, char in enumerate(phrase):
                fdraw.text((x0 + x, y0 + (153 + row * 46) * s), char, font=font(28 * s, "Medium"), fill=INK, anchor="mm")

        # Small vermilion seal.
        fdraw.rounded_rectangle((*fp(312 * s, 352 * s), *fp(342 * s, 416 * s)), radius=2 * s, fill=RED)
        fdraw.rectangle(
            (*fp(316 * s, 356 * s), *fp(338 * s, 412 * s)),
            outline=(255, 248, 236, 95),
            width=max(1, int(1.2 * s)),
        )
        fdraw.text(fp(327 * s, 374 * s), "慢", font=font(17 * s, "Bold"), fill=ON_RED, anchor="mm")
        fdraw.text(fp(327 * s, 394 * s), "写", font=font(17 * s, "Bold"), fill=ON_RED, anchor="mm")

    front = make_panel(
        (360 * s, 458 * s),
        3 * s,
        PAPER_LIGHT,
        (28, 26, 23, 100),
        -2.4,
        content=front_content,
    )
    paste_center(front, 896 * s, 317 * s)

    canvas = Image.alpha_composite(canvas, art)
    d = ImageDraw.Draw(canvas)

    # A little of the homepage's warm red at the very bottom.
    d.line((0, height - 7 * s, width, height - 7 * s), fill=RED, width=7 * s)

    return canvas.convert("RGB").resize((1200, 630), Image.Resampling.LANCZOS)


def apple_touch_icon() -> Image.Image:
    s = 4
    size = 180 * s
    image = Image.new("RGBA", (size, size), (182, 60, 42, 255))
    d = ImageDraw.Draw(image)
    d.rounded_rectangle(
        (18 * s, 18 * s, size - 18 * s, size - 18 * s),
        radius=24 * s,
        outline=(255, 248, 236, 110),
        width=3 * s,
    )
    d.text((size / 2, size / 2 - 7 * s), "墨", font=font(104 * s, "Black"), fill=ON_RED, anchor="mm")
    return image.convert("RGB").resize((180, 180), Image.Resampling.LANCZOS)


def main() -> None:
    if not FONT_PATH.exists():
        raise SystemExit(f"Font file not found: {FONT_PATH}")

    images_dir = ROOT / "static" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    og = social_card()
    og.save(images_dir / "og.png", optimize=True)
    print(f"Wrote {(images_dir / 'og.png').relative_to(ROOT)} ({og.size[0]}x{og.size[1]})")

    icon = apple_touch_icon()
    icon.save(ROOT / "static" / "apple-touch-icon.png", optimize=True)
    print(f"Wrote static/apple-touch-icon.png ({icon.size[0]}x{icon.size[1]})")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render the toolbar icons: the black bird emoji (U+1F426 U+200D U+2B1B) from
Noto Color Emoji on a light purple disc, so the dark bird shows on dark and
light toolbars alike. Outside the disc is transparent. Needs Pillow with raqm,
which shapes the ZWJ sequence into one glyph."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf"
BLACK_BIRD = "\U0001F426‍⬛"
DISC = (186, 166, 224)  # #BAA6E0; white was too loud against a dark theme
BIRD_FILL = 0.90  # bird width as a share of the disc
SIZES = (16, 32, 48, 128)
OUT = Path(__file__).resolve().parent / "extension" / "icons"


def bird_glyph() -> Image.Image:
    font = ImageFont.truetype(FONT, 109, layout_engine=ImageFont.Layout.RAQM)  # the font's bitmap size
    canvas = Image.new("RGBA", (400, 160), (0, 0, 0, 0))
    ImageDraw.Draw(canvas).text((10, 10), BLACK_BIRD, font=font, embedded_color=True)
    return canvas.crop(canvas.getbbox())


def icon(bird: Image.Image, size: int) -> Image.Image:
    big = size * 8  # draw the disc supersampled for a smooth edge
    disc = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    ImageDraw.Draw(disc).ellipse((0, 0, big - 1, big - 1), fill=DISC)
    disc = disc.resize((size, size), Image.LANCZOS)
    scale = size * BIRD_FILL / max(bird.size)
    small = bird.resize((max(1, round(bird.width * scale)), max(1, round(bird.height * scale))), Image.LANCZOS)
    disc.alpha_composite(small, ((size - small.width) // 2, (size - small.height) // 2 + round(size * 0.02)))
    return disc


if __name__ == "__main__":
    bird = bird_glyph()
    for size in SIZES:
        icon(bird, size).save(OUT / f"icon-{size}.png")

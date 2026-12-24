#!/usr/bin/env python3
"""Lay out Russian text on procedural or photographed ruled paper with neural word masks."""

from __future__ import annotations

import argparse
import json
import random
import re
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import pyphen
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

from . import DEFAULT_SCRIPT_FONT_PATH
from ._utils import atomic_write_text, find_system_font, safe_resolve_under

DEFAULT_WIDTH = 768
DEFAULT_HEIGHT = 1376
RULES = [
    145, 188, 231, 274, 318, 362, 407, 451, 495, 539, 582, 625,
    668, 711, 754, 797, 841, 885, 930, 974, 1018, 1062, 1106,
]
LEFT = 77
RIGHT = 720
RUSSIAN_RE = re.compile(r"([А-Яа-яЁё]+-?)([^А-Яа-яЁё]*)")


def generate_ruled_paper(
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    seed: int = 37,
    rules: Sequence[int] = RULES,
    margin_x: int = 64,
) -> Image.Image:
    """Synthesize a clean ruled-notebook sheet with subtle paper grain and margin rule."""
    if width < 1 or height < 1:
        raise ValueError(f"paper dimensions must be positive, got {width}x{height}")
    rng = np.random.default_rng(seed)
    base = np.full((height, width, 3), [245, 241, 232], dtype=np.float32)

    # Subtle radial lighting falloff and fine paper fiber grain
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - width * 0.5) / (width * 0.5)
    ny = (yy - height * 0.5) / (height * 0.5)
    vignette = 1.0 - 0.045 * (nx**2 + ny**2)
    fine_grain = rng.normal(0.0, 2.2, (height, width, 1)).astype(np.float32)
    paper_arr = np.clip(base * vignette[:, :, None] + fine_grain, 0, 255).astype(np.uint8)

    page = Image.fromarray(paper_arr, mode="RGB")
    draw = ImageDraw.Draw(page, "RGBA")

    # Soft blue horizontal ruled lines
    for y in rules:
        if 0 <= y < height:
            draw.line([(20, y), (width - 20, y)], fill=(142, 175, 212, 145), width=1)

    # Classic notebook red vertical margin line
    if 0 < margin_x < width:
        draw.line([(margin_x, 0), (margin_x, height)], fill=(214, 118, 128, 140), width=2)

    return page


def rule_y(x: float, index: int, curved: bool = False) -> float:
    baseline = float(RULES[index])
    if not curved:
        return baseline - 2.0
    top_weight = 1.0 - index / (len(RULES) - 1)
    if x < 400:
        return baseline + ((400.0 - x) / 325.0) ** 2 * (32.0 * top_weight - 12.0) - 2.0
    return baseline + ((x - 400.0) / 335.0) ** 2 * (27.0 * top_weight - 13.0) - 2.0


def multiply_ink(
    page: Image.Image,
    mask: Image.Image,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(page.width, x + mask.width)
    y1 = min(page.height, y + mask.height)
    if x0 >= x1 or y0 >= y1:
        return

    mask_l = mask if mask.mode == "L" else mask.convert("L")
    if x0 != x or y0 != y or x1 != x + mask.width or y1 != y + mask.height:
        mask_l = mask_l.crop((x0 - x, y0 - y, x1 - x, y1 - y))

    box = (x0, y0, x1, y1)
    paper = page.crop(box)
    dye = Image.composite(
        Image.new("RGB", mask_l.size, color),
        Image.new("RGB", mask_l.size, "white"),
        mask_l,
    )
    page.paste(ImageChops.multiply(paper, dye), (x0, y0))


def _load_script_font(font_path: Path | None, size: int) -> ImageFont.ImageFont:
    return find_system_font(size=size, preferred_paths=(font_path, DEFAULT_SCRIPT_FONT_PATH))


def render_document(
    text: str,
    out_path: Path,
    paper_path: Path | None = None,
    words_dir: Path | None = None,
    verified_words_path: Path | None = None,
    natural_proportions: bool = False,
    font_path: Path | None = None,
    font_size: int = 30,
    ink_color: tuple[int, int, int] = (54, 72, 138),
    seed: int = 37,
    curved_rules: bool = False,
) -> list[tuple[Path, dict[str, int]]]:
    """Composite Russian text onto one or more ruled notebook pages."""
    if (
        font_size < 10
        or len(ink_color) != 3
        or any(not 0 <= channel <= 255 for channel in ink_color)
    ):
        raise ValueError("font_size must be at least 10 and ink must be 3 channels in 0..255")

    if paper_path is not None:
        with Image.open(paper_path) as opened_paper:
            paper = opened_paper.convert("RGB")
        if paper.size != (DEFAULT_WIDTH, DEFAULT_HEIGHT):
            paper = paper.resize((DEFAULT_WIDTH, DEFAULT_HEIGHT), Image.Resampling.LANCZOS)
    else:
        paper = generate_ruled_paper(DEFAULT_WIDTH, DEFAULT_HEIGHT, seed=seed)

    rng = random.Random(seed)
    grain = np.random.default_rng(seed)
    font = _load_script_font(font_path, font_size * 3)
    hyphenate = pyphen.Pyphen(lang="ru_RU", left=2, right=2)

    generated: dict[str, str] = {}
    if words_dir:
        raw_index = json.loads((words_dir / "index.json").read_text(encoding="utf-8"))
        if not isinstance(raw_index, dict):
            raise ValueError(f"Expected JSON object in {words_dir / 'index.json'}")
        generated = {str(k): str(v) for k, v in raw_index.items()}
    if verified_words_path:
        raw_verified = json.loads(verified_words_path.read_text(encoding="utf-8"))
        if not isinstance(raw_verified, list):
            raise ValueError(f"Expected JSON list in {verified_words_path}")
        checked = {str(item) for item in raw_verified}
        generated = {word: rel for word, rel in generated.items() if word in checked}

    @lru_cache(maxsize=1024)
    def font_mask(token: str) -> tuple[Image.Image, int]:
        try:
            left, top, right, bottom = font.getbbox(token, anchor="ls")
            use_anchor = True
        except ValueError:
            left, top, right, bottom = font.getbbox(token)
            use_anchor = False
        image = Image.new("L", (max(1, right - left), max(1, bottom - top)))
        draw = ImageDraw.Draw(image)
        if use_anchor:
            draw.text((-left, -top), token, 235, font, anchor="ls")
            baseline = round(-top / 3)
        else:
            draw.text((-left, -top), token, 235, font)
            baseline = round((bottom - top) * 0.8 / 3)
        resized = image.resize(
            (max(1, round(image.width / 3)), max(1, round(image.height / 3))),
            Image.Resampling.LANCZOS,
        )
        return resized, baseline

    @lru_cache(maxsize=1024)
    def word_mask(token: str) -> tuple[Image.Image, int, str]:
        fallback, fallback_base = font_mask(token)
        match = RUSSIAN_RE.fullmatch(token)
        if not match or not words_dir or match[1] not in generated:
            return fallback, fallback_base, "font"

        mask_path = safe_resolve_under(words_dir, generated[match[1]])
        with Image.open(mask_path) as opened_mask:
            image = opened_mask.convert("L")
        profile = (np.asarray(image) > 102).sum(axis=0)
        allowed = image.width if natural_proportions else min(image.width, 22 * len(match[1]) + 13)
        active = np.flatnonzero(profile[:allowed] >= 2)
        if not len(active):
            return fallback, fallback_base, "font"
        image = image.crop((int(active[0]), 0, int(active[-1]) + 1, image.height))

        box = image.point(lambda value: 255 if value > 112 else 0).getbbox()
        if not box or box[2] - box[0] < 4 or box[3] - box[1] < 5:
            return fallback, fallback_base, "font"

        image = image.crop(box).point(lambda value: max(0, min(242, round((value - 55) * 1.53))))
        if natural_proportions:
            image = Image.blend(image, image.filter(ImageFilter.MinFilter(3)), 0.55)
            scale = min(1.0, 34.0 / image.height)
            image = image.resize(
                (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
            base = round(0.79 * image.height)
        else:
            image = Image.blend(image, image.filter(ImageFilter.MaxFilter(3)), 0.32)
            reference, base = font_mask(match[1])
            image = image.resize(reference.size, Image.Resampling.LANCZOS)

        if match[2]:
            suffix, suffix_base = font_mask(match[2])
            combined_base = max(base, suffix_base) if natural_proportions else fallback_base
            height = (
                combined_base + max(image.height - base, suffix.height - suffix_base)
                if natural_proportions
                else fallback.height
            )
            combined = Image.new("L", (image.width + suffix.width + 1, height))
            combined.paste(image, (0, combined_base - base))
            combined.paste(suffix, (image.width + 1, combined_base - suffix_base))
            return combined, combined_base, "neural"

        return image, base, "neural"

    source = text.strip()
    paragraphs = [line.split() for line in re.split(r"\n\s*\n", source) if line.strip()]
    if not paragraphs:
        raise ValueError("empty text")

    gap = 13 if natural_proportions else max(4, round(font_size * 0.20))
    line_capacity = RIGHT - LEFT - 12
    lines: list[list[str]] = []

    for words in paragraphs:
        current: list[str] = []
        width = 0
        while words:
            token = words.pop(0)
            mask_width = word_mask(token)[0].width
            separator = gap if current else 0
            if width + separator + mask_width <= line_capacity:
                current.append(token)
                width += separator + mask_width
                continue
            options = []
            if token.isalpha():
                options = [
                    (a + "-", b)
                    for a, b in hyphenate.iterate(token)
                    if width + separator + word_mask(a + "-")[0].width <= line_capacity
                ]
            if options:
                prefix, token = options[0]
                current.append(prefix)
            if not current:
                raise ValueError(f"token is wider than a line: {token}")
            lines.append(current)
            current, width = [], 0
            words.insert(0, token)
        lines.append(current)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    outputs: list[tuple[Path, dict[str, int]]] = []

    for offset in range(0, len(lines), len(RULES)):
        page = paper.copy()
        stats = {"neural": 0, "font": 0}
        page_lines = lines[offset : offset + len(RULES)]
        for index, words in enumerate(page_lines):
            x = LEFT + rng.randint(-4, 7)
            lean = rng.uniform(-0.0025, 0.0025)
            for token in words:
                mask, base, method = word_mask(token)
                stretch = rng.uniform(1.02, 1.24)
                mask = mask.resize(
                    (mask.width, max(1, round(mask.height * stretch))),
                    Image.Resampling.BICUBIC,
                )
                base_scaled = base * stretch
                advance = mask.width
                mask = ImageOps.expand(mask, border=2)
                mask = mask.rotate(rng.uniform(-1.8, 1.8), resample=Image.Resampling.BICUBIC)
                y = round(
                    rule_y(x + advance / 2.0, index, curved=curved_rules)
                    + lean * (x - LEFT)
                    + rng.uniform(-1.8, 1.8)
                    - base_scaled
                )
                darkness = rng.uniform(0.86, 1.0)
                opacity = np.asarray(mask, dtype=np.float32)
                pressure = darkness * grain.normal(1.0, 0.035, opacity.shape)
                mask = Image.fromarray(np.uint8(np.clip(opacity * pressure, 0, 255)))
                multiply_ink(page, mask, x - 2, y - 2, ink_color)
                stats[method] += 1
                x += advance + gap

        idx = offset // len(RULES) + 1
        path = (
            out_path
            if idx == 1
            else out_path.with_name(f"{out_path.stem}_p{idx:02}{out_path.suffix}")
        )
        if path.suffix.lower() in {".jpg", ".jpeg"}:
            page.save(path, quality=95, subsampling=0)
        else:
            page.save(path)
        atomic_write_text(
            path.with_suffix(".txt"),
            "\n".join(" ".join(line) for line in page_lines) + "\n",
        )
        print(
            f"{path.name}: {len(page_lines)} ruled lines, "
            f"{stats['neural']} neural words, {stats['font']} font words"
        )
        outputs.append((path, stats))

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path, help="Input UTF-8 text file")
    parser.add_argument("--out", type=Path, default=Path("rendered_page.jpg"))
    parser.add_argument(
        "--paper",
        type=Path,
        default=None,
        help="Optional custom paper background image (default: procedural ruled paper)",
    )
    parser.add_argument(
        "--words",
        type=Path,
        default=None,
        help="Directory containing generated word masks and index.json",
    )
    parser.add_argument(
        "--verified-words",
        type=Path,
        default=None,
        help="Optional JSON array of visually checked neural words",
    )
    parser.add_argument(
        "--natural-proportions",
        action="store_true",
        help="Preserve the aspect ratio and relative size of neural word masks",
    )
    parser.add_argument("--font", type=Path, default=None, help="Fallback cursive font (.ttf)")
    parser.add_argument("--font-size", type=int, default=30)
    parser.add_argument(
        "--ink",
        type=int,
        nargs=3,
        default=(54, 72, 138),
        metavar=("R", "G", "B"),
    )
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument(
        "--curved-rules",
        action="store_true",
        help="Apply lens-curve baseline offsets for photographed notebook pages",
    )
    args = parser.parse_args()
    if not args.text.is_file():
        parser.error(f"input text file not found: {args.text}")

    render_document(
        text=args.text.read_text(encoding="utf-8-sig"),
        out_path=args.out,
        paper_path=args.paper,
        words_dir=args.words,
        verified_words_path=args.verified_words,
        natural_proportions=args.natural_proportions,
        font_path=args.font,
        font_size=args.font_size,
        ink_color=tuple(args.ink),
        seed=args.seed,
        curved_rules=args.curved_rules,
    )


if __name__ == "__main__":
    main()

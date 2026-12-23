#!/usr/bin/env python3
"""Render an A/B contact sheet comparing two checkpoints or sampling schedules on fixed words."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageChops, ImageDraw, ImageFont

from .generate_words import generate_masks
from .model import T, get_device, load_checkpoint, load_system_font


def compose_comparison_sheet(
    words: Sequence[str],
    label_a: str,
    label_b: str,
    masks_a: Sequence[Image.Image],
    masks_b: Sequence[Image.Image],
    label_font: ImageFont.ImageFont | None = None,
) -> Image.Image:
    """Compose a labeled side-by-side contact sheet from two sets of word masks."""
    if not words:
        raise ValueError("words must not be empty")
    if len(masks_a) != len(words) or len(masks_b) != len(words):
        raise ValueError("masks_a and masks_b must match the length of words")

    col_word = 14
    col_a = 190
    col_b = 500
    row_h = 84
    header_h = 52
    sheet = Image.new("RGB", (810, header_h + row_h * len(words)), "white")
    draw = ImageDraw.Draw(sheet)
    active_font = label_font or load_system_font(size=18)

    for x, heading in [(col_word, "Word"), (col_a, label_a), (col_b, label_b)]:
        draw.text((x, 14), heading, fill="black", font=active_font)

    for index, (word, mask_a, mask_b) in enumerate(zip(words, masks_a, masks_b)):
        y = header_h + row_h * index
        draw.line((0, y, sheet.width, y), fill="#e2e5e9")
        draw.text((col_word, y + 26), word, fill="black", font=active_font)
        sheet.paste(ImageChops.invert(mask_a.convert("L")), (col_a, y + 10))
        sheet.paste(ImageChops.invert(mask_b.convert("L")), (col_b, y + 10))

    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-a", type=Path, required=True, help="First checkpoint path")
    parser.add_argument("--ckpt-b", type=Path, required=True, help="Second checkpoint path")
    parser.add_argument(
        "--words",
        nargs="+",
        required=True,
        help="List of Cyrillic words to synthesize and compare",
    )
    parser.add_argument("--out", type=Path, default=Path("comparison.png"))
    parser.add_argument("--label-a", default="Checkpoint A")
    parser.add_argument("--label-b", default="Checkpoint B")
    parser.add_argument("--steps-a", type=int, default=32)
    parser.add_argument("--steps-b", type=int, default=32)
    parser.add_argument("--ancestral-a", action="store_true")
    parser.add_argument("--ancestral-b", action="store_true")
    parser.add_argument("--guidance", type=float, default=2.1)
    parser.add_argument("--seed", type=int, default=715)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    args = parser.parse_args()

    if not args.ancestral_a and not 2 <= args.steps_a <= T:
        parser.error(f"--steps-a must be in 2..{T}")
    if not args.ancestral_b and not 2 <= args.steps_b <= T:
        parser.error(f"--steps-b must be in 2..{T}")
    if not math.isfinite(args.guidance) or args.guidance < 0:
        parser.error("--guidance must be finite and nonnegative")
    for flag, path in (("--ckpt-a", args.ckpt_a), ("--ckpt-b", args.ckpt_b)):
        if not path.is_file():
            parser.error(f"{flag} not found: {path}")

    device = get_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    cond_font = load_system_font(size=40)
    runs = [
        (args.label_a, args.ckpt_a, args.steps_a, args.ancestral_a),
        (args.label_b, args.ckpt_b, args.steps_b, args.ancestral_b),
    ]
    results: list[list[Image.Image]] = []
    for name, checkpoint, steps, ancestral in runs:
        started = time.monotonic()
        model, _, c2i = load_checkpoint(checkpoint, device=device)
        model.eval()
        actual_steps = T if ancestral else steps
        masks = generate_masks(
            model,
            args.words,
            c2i=c2i,
            steps=actual_steps,
            guidance=args.guidance,
            seed=args.seed,
            device=device,
            ancestral=ancestral,
            font=cond_font,
        )
        results.append(masks)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"{name}: {len(masks)} words in {time.monotonic() - started:.1f} s", flush=True)

    sheet = compose_comparison_sheet(
        args.words,
        label_a=args.label_a,
        label_b=args.label_b,
        masks_a=results[0],
        masks_b=results[1],
        label_font=load_system_font(size=18),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"Saved comparison sheet to {args.out}")


if __name__ == "__main__":
    main()

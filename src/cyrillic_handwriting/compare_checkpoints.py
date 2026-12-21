#!/usr/bin/env python3
"""Render an A/B contact sheet comparing two checkpoints or sampling schedules on fixed words."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from PIL import Image, ImageChops, ImageDraw

from .generate_words import generate_masks
from .model import T, get_device, load_checkpoint, load_system_font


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
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    words = args.words
    col_word = 14
    col_a = 190
    col_b = 500
    row_h = 84
    header_h = 52
    sheet = Image.new("RGB", (810, header_h + row_h * len(words)), "white")
    draw = ImageDraw.Draw(sheet)
    label_font = load_system_font(size=18)

    for x, heading in [(col_word, "Word"), (col_a, args.label_a), (col_b, args.label_b)]:
        draw.text((x, 14), heading, fill="black", font=label_font)

    for index, word in enumerate(words):
        y = header_h + row_h * index
        draw.line((0, y, sheet.width, y), fill="#e2e5e9")
        draw.text((col_word, y + 26), word, fill="black", font=label_font)

    cond_font = load_system_font(size=40)
    runs = [
        (args.label_a, args.ckpt_a, args.steps_a, args.ancestral_a, col_a),
        (args.label_b, args.ckpt_b, args.steps_b, args.ancestral_b, col_b),
    ]
    for name, checkpoint, steps, ancestral, x_pos in runs:
        started = time.monotonic()
        model, _, c2i = load_checkpoint(checkpoint, device=device)
        model.eval()
        actual_steps = T if ancestral else steps
        masks = generate_masks(
            model,
            words,
            c2i=c2i,
            steps=actual_steps,
            guidance=args.guidance,
            seed=args.seed,
            device=device,
            ancestral=ancestral,
            font=cond_font,
        )
        for index, mask in enumerate(masks):
            y = header_h + row_h * index + 10
            sheet.paste(ImageChops.invert(mask), (x_pos, y))
        del model
        print(f"{name}: {len(masks)} words in {time.monotonic() - started:.1f} s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"Saved comparison sheet to {args.out}")


if __name__ == "__main__":
    main()

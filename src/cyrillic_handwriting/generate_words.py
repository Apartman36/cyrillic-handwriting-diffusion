#!/usr/bin/env python3
"""Generate Cyrillic word masks via 32-step DDIM or 1000-step ancestral CFG sampling."""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image, ImageFont

from ._utils import atomic_write_text
from .model import (
    PPC,
    T,
    UNet,
    W,
    autocast_context,
    encode_text,
    get_device,
    load_checkpoint,
    load_system_font,
    make_cosine_schedule,
    render_content,
)


@torch.inference_mode()
def generate_masks(
    model: UNet,
    texts: Sequence[str],
    c2i: dict[str, int],
    steps: int = 32,
    guidance: float = 2.1,
    seed: int = 37,
    device: torch.device | str = "auto",
    ancestral: bool = False,
    font: ImageFont.ImageFont | None = None,
) -> list[Image.Image]:
    """Generate ink-opacity masks (0=paper, 255=ink) for each word in `texts`."""
    if not texts:
        return []
    if not ancestral and not 1 <= steps <= T:
        raise ValueError(f"steps must be in 1..{T}, got {steps}")
    if not math.isfinite(guidance) or guidance < 0:
        raise ValueError(f"guidance must be finite and nonnegative, got {guidance}")

    target_device = device if isinstance(device, torch.device) else get_device(device)
    schedule = make_cosine_schedule(T, device=target_device)
    active_font = font or load_system_font(size=40)
    generator = torch.Generator(device=target_device).manual_seed(seed)

    glyphs = []
    for text in texts:
        width = min(W, max(12, len(text) * PPC))
        ink = np.asarray(render_content(text, width, font=active_font), dtype=np.float32)
        glyphs.append(torch.from_numpy(ink / 127.5 - 1.0))

    condition = torch.stack(glyphs).unsqueeze(1).to(target_device)
    ids = torch.tensor([encode_text(text, c2i) for text in texts], device=target_device)
    conditions = torch.cat((torch.zeros_like(condition), condition))
    ids_cat = torch.cat((torch.zeros_like(ids), ids))
    sample = torch.randn(condition.shape, device=target_device, generator=generator)

    actual_steps = T if ancestral else steps
    step_schedule = torch.linspace(T - 1, 0, actual_steps).long().tolist()

    for step, next_step in zip(step_schedule, step_schedule[1:] + [-1]):
        time_tensor = torch.full(
            (2 * len(texts),), step, device=target_device, dtype=torch.long
        )
        with autocast_context(target_device, allow_fp16=True):
            plain, conditioned = (
                model(torch.cat((sample, sample)), conditions, ids_cat, time_tensor)
                .float()
                .chunk(2)
            )
        noise = plain + guidance * (conditioned - plain)
        current_alpha = schedule.abar[step]

        if ancestral:
            beta = schedule.betas[step]
            sample = (
                sample - beta / (1.0 - current_alpha).sqrt() * noise
            ) / schedule.alpha[step].sqrt()
            if step > 0:
                noise_draw = torch.randn(sample.shape, device=target_device, generator=generator)
                sample = sample + beta.sqrt() * noise_draw
            continue

        clean = ((sample - (1.0 - current_alpha).sqrt() * noise) / current_alpha.sqrt()).clamp(
            -1.0, 1.0
        )
        if next_step < 0:
            sample = clean
        else:
            next_alpha = schedule.abar[next_step]
            sample = next_alpha.sqrt() * clean + (1.0 - next_alpha).sqrt() * noise

    ink_arr = ((1.0 - sample[:, 0]).clamp(0.0, 2.0) * 127.5).byte().cpu().numpy()
    return [Image.fromarray(row, mode="L") for row in ink_arr]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", type=Path, help="Input UTF-8 text file to extract Cyrillic words")
    parser.add_argument("--out", type=Path, default=Path("generated_words"))
    parser.add_argument("--checkpoint", type=Path, default=Path("models/v9pre_fp16.pt"))
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument(
        "--steps", type=int, default=32, help="Step count for deterministic DDIM sampling"
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--guidance", type=float, default=2.1)
    parser.add_argument("--extra", type=Path, help="Optional extra text with hyphenation variants")
    parser.add_argument(
        "--ancestral",
        action="store_true",
        help="Use the original 1000-step ancestral DDPM sampling schedule",
    )
    args = parser.parse_args()

    steps = T if args.ancestral else args.steps
    if not 2 <= steps <= T or args.batch < 1:
        parser.error("use 2 to 1000 diffusion steps and at least one sample per batch")
    if not math.isfinite(args.guidance) or args.guidance < 0:
        parser.error("--guidance must be finite and nonnegative")
    if not args.text.is_file():
        parser.error(f"input text file not found: {args.text}")
    if args.extra and not args.extra.is_file():
        parser.error(f"extra text file not found: {args.extra}")

    device = get_device(args.device)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    model, _, c2i = load_checkpoint(args.checkpoint, device=device)
    model.eval()
    font = load_system_font(size=40)

    corpus = args.text.read_text(encoding="utf-8-sig")
    if args.extra:
        corpus += "\n" + args.extra.read_text(encoding="utf-8-sig")
    words = sorted(set(re.findall(r"[А-Яа-яЁё]+-?", corpus)))
    words = [
        word for word in words
        if 2 <= len(word) <= 15 and all(char in c2i for char in word)
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    entries: dict[str, str] = {}
    for offset in range(0, len(words), args.batch):
        batch = words[offset : offset + args.batch]
        masks = generate_masks(
            model,
            batch,
            c2i=c2i,
            steps=steps,
            guidance=args.guidance,
            seed=args.seed + offset,
            device=device,
            ancestral=args.ancestral,
            font=font,
        )
        for index, (word, image) in enumerate(zip(batch, masks)):
            name = f"word_{offset + index:04}.png"
            image.save(args.out / name)
            entries[word] = name
        print(f"{len(entries)}/{len(words)}", flush=True)

    atomic_write_text(
        args.out / "index.json",
        json.dumps(entries, ensure_ascii=False, indent=2),
    )


if __name__ == "__main__":
    main()

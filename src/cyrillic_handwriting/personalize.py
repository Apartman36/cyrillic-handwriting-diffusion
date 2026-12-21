#!/usr/bin/env python3
"""Warm-start fine-tuning of the Cyrillic word diffusion model on reviewed handwriting crops."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .model import (
    PPC,
    DiffusionSchedule,
    H,
    T,
    UNet,
    W,
    encode_text,
    get_device,
    load_checkpoint,
    load_system_font,
    make_cosine_schedule,
    place_on_canvas,
    qsample,
    render_content,
    trim_ink,
)


def load_examples(
    dataset_dir: Path,
    split: str,
    c2i: dict[str, int],
    device: torch.device,
    normalize_width: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pairs = json.loads((dataset_dir / f"{split}.json").read_text(encoding="utf-8"))
    font = load_system_font(size=40)
    targets: list[np.ndarray] = []
    conditions: list[np.ndarray] = []
    labels: list[list[int]] = []
    texts: list[str] = []

    for pair in pairs:
        text = pair["text"]
        raw = Image.open(dataset_dir / "img" / pair["img"]).convert("L")
        if normalize_width:
            original = trim_ink(raw)
            width = min(W, max(12, len(text) * PPC))
            height = min(54, original.height)
            resized = original.resize((width, height), Image.Resampling.BICUBIC)
            canvas_img = Image.new("L", (W, H), 255)
            canvas_img.paste(resized, (0, (H - height) // 2))
            wnat = width
        else:
            canvas_img, wnat = place_on_canvas(raw)
        targets.append(np.asarray(canvas_img, dtype=np.uint8))
        conditions.append(np.asarray(render_content(text, wnat, font=font), dtype=np.uint8))
        labels.append(encode_text(text, c2i))
        texts.append(text)

    good = [i for i, text in enumerate(texts) if all(char in c2i for char in text)]
    if not good:
        empty_img = torch.empty((0, 1, H, W), device=device, dtype=torch.float32)
        seq_len = len(labels[0]) if labels else 16
        empty_ids = torch.empty((0, seq_len), device=device, dtype=torch.long)
        return empty_img, empty_img, empty_ids

    target = torch.from_numpy(np.stack([targets[i] for i in good]))[:, None]
    condition = torch.from_numpy(np.stack([conditions[i] for i in good]))[:, None]
    ids = torch.tensor([labels[i] for i in good], dtype=torch.long)
    return (
        target.to(device).float() / 127.5 - 1.0,
        condition.to(device).float() / 127.5 - 1.0,
        ids.to(device),
    )


@torch.no_grad()
def validation_loss(
    model: UNet,
    data: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    schedule: DiffusionSchedule,
    device: torch.device,
) -> float:
    model.eval()
    targets, conditions, ids = data
    generator = torch.Generator(device=device).manual_seed(813)
    losses: list[tuple[float, int]] = []
    use_autocast = device.type == "cuda"

    for target, condition, char_ids in zip(targets.split(4), conditions.split(4), ids.split(4)):
        step = torch.randint(0, T, (len(target),), device=device, generator=generator)
        noise = torch.randn(target.shape, device=device, generator=generator)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
            estimate = model(
                qsample(target, step, noise, schedule.abar), condition, char_ids, step
            )
        losses.append((F.mse_loss(estimate.float(), noise).item(), len(target)))

    model.train()
    return sum(value * count for value, count in losses) / len(targets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("dataset/words"))
    parser.add_argument("--init", type=Path, default=Path("models/v9pre_fp16.pt"))
    parser.add_argument("--out", type=Path, default=Path("models/personalized.pt"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--normalize-width", action="store_true")
    parser.add_argument("--ink-weight", type=float, default=0.0)
    parser.add_argument("--eval-every", type=int, default=40)
    parser.add_argument("--seed", type=int, default=37)
    args = parser.parse_args()

    if min(args.steps, args.batch, args.eval_every) < 1 or args.ink_weight < 0:
        parser.error("steps, batch, and eval-every must be positive and ink-weight nonnegative")

    device = get_device(args.device)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model, chars, c2i = load_checkpoint(args.init, device=device)
    schedule = make_cosine_schedule(T, device=device)

    train_data = load_examples(args.dataset_dir, "train", c2i, device, args.normalize_width)
    validation_data = load_examples(
        args.dataset_dir, "validation", c2i, device, args.normalize_width
    )
    n = len(train_data[0])
    if n < 20 or not len(validation_data[0]):
        parser.error("insufficient reviewed training (>=20) or validation (>=1) crops")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    baseline = validation_loss(model, validation_data, schedule, device)
    best = float("inf")
    print(
        f"device={device} train={n} validation={len(validation_data[0])} base_mse={baseline:.6f}",
        flush=True,
    )

    started = time.monotonic()
    metrics_path = args.out.with_suffix(".csv")
    use_autocast = device.type == "cuda"

    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "validation_mse", "elapsed_seconds"])
        writer.writerow([0, baseline, 0.0])

        for iteration in range(1, args.steps + 1):
            index = torch.randint(n, (args.batch,), device=device)
            target, condition, ids = (data[index] for data in train_data)
            drop = torch.rand(args.batch, device=device) >= 0.1
            condition = condition * drop[:, None, None, None]
            ids = ids * drop[:, None]
            noise = torch.randn_like(target)
            steps = torch.randint(T, (args.batch,), device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                estimate = model(
                    qsample(target, steps, noise, schedule.abar), condition, ids, steps
                )
                error = F.mse_loss(estimate, noise, reduction="none")
                weights = 1.0 + args.ink_weight * ((1.0 - target) / 2.0)
                loss = (error * weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if iteration % args.eval_every == 0 or iteration == args.steps:
                score = validation_loss(model, validation_data, schedule, device)
                elapsed = time.monotonic() - started
                print(
                    f"step={iteration} batch_mse={loss.item():.6f} "
                    f"validation_mse={score:.6f} seconds={elapsed:.1f}",
                    flush=True,
                )
                writer.writerow([iteration, score, elapsed])
                stream.flush()
                if score < best:
                    best = score
                    pending = args.out.with_suffix(".tmp")
                    torch.save(
                        {
                            "e": {
                                k: v.detach().cpu().half()
                                for k, v in model.state_dict().items()
                            },
                            "chars": chars,
                            "step": iteration,
                            "baseline_mse": baseline,
                            "validation_mse": score,
                        },
                        pending,
                    )
                    pending.replace(args.out)

    if device.type == "cuda":
        print(f"peak_vram_mib={torch.cuda.max_memory_reserved() / 1024**2:.0f}")


if __name__ == "__main__":
    main()

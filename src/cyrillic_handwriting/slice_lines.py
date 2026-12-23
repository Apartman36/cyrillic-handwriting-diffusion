#!/usr/bin/env python3
"""Deskew and slice handwritten Russian notebook photos into clean line crops."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def extract_ink_mask(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Return (ink_strength_0_255, binary_mask) focusing on blue ballpoint ink."""
    rgb = img.convert("RGB")
    arr = np.asarray(rgb, dtype=np.float32)
    bg = np.asarray(rgb.filter(ImageFilter.BoxBlur(radius=18)), dtype=np.float32)
    diff = np.clip(bg - arr, 0, 255)

    darkness = 0.45 * diff[:, :, 0] + 0.40 * diff[:, :, 1] + 0.15 * diff[:, :, 2]
    red_margin = (diff[:, :, 1] + diff[:, :, 2]) * 0.5 - diff[:, :, 0]
    not_red = red_margin < 15.0

    ink = np.where(not_red, darkness, 0.0)
    mask = ink > 26.0
    ink_u8 = np.clip(ink * 3.5, 0, 255).astype(np.uint8)
    return ink_u8, mask


def estimate_skew_angle(mask: np.ndarray) -> float:
    """Find rotation angle (-18..+18 deg) that maximizes horizontal projection variance."""
    if not mask.any():
        return 0.0
    h, w = mask.shape
    small = Image.fromarray((mask.astype(np.uint8) * 255), mode="L").resize(
        (max(1, w // 3), max(1, h // 3)), Image.Resampling.BILINEAR
    )
    sw, sh = small.size
    x0, x1 = int(sw * 0.12), max(int(sw * 0.88), int(sw * 0.12) + 1)
    y0, y1 = int(sh * 0.08), max(int(sh * 0.82), int(sh * 0.08) + 1)

    best_angle = 0.0
    best_score = 0.0
    for angle in np.arange(-18.0, 18.5, 1.0):
        rot = small.rotate(float(angle), resample=Image.Resampling.BILINEAR, fillcolor=0)
        crop = np.asarray(rot, dtype=np.float32)[y0:y1, x0:x1]
        score = float(np.var(crop.sum(axis=1)))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    if best_score <= 0.0:
        return 0.0

    center = best_angle
    for angle in np.arange(center - 1.0, center + 1.05, 0.25):
        rot = small.rotate(float(angle), resample=Image.Resampling.BILINEAR, fillcolor=0)
        crop = np.asarray(rot, dtype=np.float32)[y0:y1, x0:x1]
        score = float(np.var(crop.sum(axis=1)))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return best_angle


def find_lines(mask: np.ndarray) -> list[tuple[int, int]]:
    """Find (y0, y1) spans for handwritten lines using horizontal projection."""
    h, w = mask.shape
    x0, x1 = int(w * 0.08), int(w * 0.94)
    y_top, y_bot = int(h * 0.03), int(h * 0.88)

    proj = mask[y_top:y_bot, x0:x1].sum(axis=1).astype(np.float32)
    if proj.size < 3:
        return []
    kernel = np.ones(9, dtype=np.float32) / 9.0
    smooth = np.convolve(proj, kernel, mode="same")

    thresh = max(8.0, float(np.percentile(smooth, 35)) + 6.0)
    peaks: list[int] = []
    min_dist = 28
    for y in range(1, len(smooth) - 1):
        if smooth[y] > thresh and smooth[y] >= smooth[y - 1] and smooth[y] >= smooth[y + 1]:
            if not peaks or (y - peaks[-1]) >= min_dist:
                peaks.append(y)
            elif smooth[y] > smooth[peaks[-1]]:
                peaks[-1] = y

    if not peaks:
        return []

    cuts = [max(0, peaks[0] - 28)]
    for i in range(len(peaks) - 1):
        a, b = peaks[i], peaks[i + 1]
        valley = a + int(np.argmin(smooth[a:b]))
        cuts.append(valley)
    cuts.append(min(len(smooth) - 1, peaks[-1] + 28))

    spans: list[tuple[int, int]] = []
    for i in range(len(peaks)):
        ya = y_top + max(0, cuts[i] - 3)
        yb = y_top + min(len(smooth) - 1, cuts[i + 1] + 3)
        if (yb - ya) >= 22:
            spans.append((ya, yb))
    return spans


def process_directory(
    samples_dir: Path,
    out_dir: Path,
    save_preview: bool = False,
) -> list[dict[str, object]]:
    raw_dir = out_dir / "lines_raw"
    ink_dir = out_dir / "lines_ink"
    for directory in (raw_dir, ink_dir):
        directory.mkdir(parents=True, exist_ok=True)
        for old in directory.glob("*.png"):
            old.unlink()

    photos = sorted(
        path for path in samples_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    rows: list[dict[str, object]] = []

    for p_idx, photo_path in enumerate(photos, start=1):
        with Image.open(photo_path) as opened:
            orig = ImageOps.exif_transpose(opened).convert("RGB")
        _, init_mask = extract_ink_mask(orig)
        angle = estimate_skew_angle(init_mask)

        img = orig.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(230, 230, 230))
        w, _ = img.size
        ink_u8, mask = extract_ink_mask(img)
        spans = find_lines(mask)

        if save_preview and p_idx == 1:
            dbg = img.copy()
            draw = ImageDraw.Draw(dbg)
            for ya, yb in spans:
                draw.line([(0, ya), (w, ya)], fill=(255, 0, 0), width=2)
                draw.line([(0, yb), (w, yb)], fill=(0, 180, 0), width=1)
            dbg.save(out_dir / "preview_page01_cuts.jpg", quality=90)

        page_id = f"p{p_idx:02d}"
        margin_left = int(w * 0.06)
        margin_right = int(w * 0.96)
        for l_idx, (ya, yb) in enumerate(spans, start=1):
            line_mask = mask[ya:yb, margin_left:margin_right]
            cols = np.where(line_mask.sum(axis=0) > 0)[0]
            if len(cols) < 20:
                continue
            xa = margin_left + max(0, int(cols[0]) - 10)
            xb = margin_left + min(line_mask.shape[1], int(cols[-1]) + 11)
            if xb <= xa:
                continue

            raw_crop = img.crop((xa, ya, xb, yb))
            ink_crop_arr = 255 - ink_u8[ya:yb, xa:xb]
            ink_crop = Image.fromarray(ink_crop_arr, mode="L")

            fname = f"{page_id}_l{l_idx:02d}.png"
            raw_crop.save(raw_dir / fname)
            ink_crop.save(ink_dir / fname)

            rows.append({
                "page": page_id,
                "source_photo": photo_path.name,
                "deskew_deg": round(angle, 2),
                "line_idx": l_idx,
                "raw_rel": f"lines_raw/{fname}",
                "ink_rel": f"lines_ink/{fname}",
                "width": xb - xa,
                "height": yb - ya,
                "text": "",
            })

        print(f"[{page_id}] {photo_path.name}: skew={angle:+.2f} deg, {len(spans)} lines")

    manifest_path = out_dir / "manifest.csv"
    fieldnames = (
        list(rows[0].keys())
        if rows
        else [
            "page",
            "source_photo",
            "deskew_deg",
            "line_idx",
            "raw_rel",
            "ink_rel",
            "width",
            "height",
            "text",
        ]
    )
    pending = manifest_path.with_name(manifest_path.name + ".tmp")
    try:
        with pending.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        pending.replace(manifest_path)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise

    print(f"\nDone! Total photos: {len(photos)}, total lines: {len(rows)}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path("samples"),
        help="Directory containing notebook page photos (.jpg/.jpeg/.png)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("dataset"),
        help="Output directory for line crops and manifest.csv",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Save cut-line overlay preview for the first page",
    )
    args = parser.parse_args()
    if not args.samples.is_dir():
        parser.error(f"samples directory does not exist: {args.samples}")
    process_directory(args.samples, args.out, save_preview=args.preview)


if __name__ == "__main__":
    main()

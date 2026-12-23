"""Offline unit tests for notebook line deskewing and slicing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from cyrillic_handwriting.slice_lines import (
    estimate_skew_angle,
    extract_ink_mask,
    process_directory,
)


def _synthetic_notebook_page(
    width: int = 420,
    height: int = 520,
    skew_deg: float = 0.0,
) -> Image.Image:
    page = Image.new("RGB", (width, height), (242, 239, 232))
    draw = ImageDraw.Draw(page)
    # Red vertical margin line (should be ignored by blue-ink extractor)
    draw.line([(45, 0), (45, height)], fill=(215, 70, 75), width=3)
    # Four blue ballpoint horizontal text-like bands
    for y in (90, 175, 260, 345):
        for x in range(80, 340, 18):
            draw.ellipse((x, y - 5, x + 11, y + 6), fill=(35, 52, 130))
    if skew_deg:
        page = page.rotate(-skew_deg, resample=Image.Resampling.BICUBIC, fillcolor=(242, 239, 232))
    return page


def test_extract_ink_mask_detects_blue_and_rejects_red() -> None:
    page = _synthetic_notebook_page()
    ink_u8, mask = extract_ink_mask(page)
    assert ink_u8.shape == (520, 420)
    assert mask.dtype == np.bool_
    # Red margin column should have negligible detected ink
    assert mask[:, 43:48].mean() < 0.02
    # Blue ink band at y=90 should be strongly detected
    assert mask[84:97, 80:340].sum() > 200


def test_estimate_skew_angle_recovers_rotation_and_handles_blank_mask() -> None:
    blank = np.zeros((200, 200), dtype=np.bool_)
    assert estimate_skew_angle(blank) == 0.0

    page = _synthetic_notebook_page(skew_deg=5.0)
    _, mask = extract_ink_mask(page)
    angle = estimate_skew_angle(mask)
    assert abs(angle - 5.0) <= 1.25


def test_find_lines_and_process_directory(tmp_path: Path) -> None:
    samples = tmp_path / "samples"
    out = tmp_path / "dataset"
    samples.mkdir()
    _synthetic_notebook_page().save(samples / "page_01.jpg", quality=95)

    rows = process_directory(samples, out, save_preview=True)
    assert len(rows) == 4
    assert (out / "manifest.csv").is_file()
    assert (out / "preview_page01_cuts.jpg").is_file()
    for row in rows:
        assert (out / str(row["raw_rel"])).is_file()
        assert (out / str(row["ink_rel"])).is_file()


def test_process_directory_respects_exif_orientation(tmp_path: Path) -> None:
    samples = tmp_path / "samples"
    out = tmp_path / "dataset"
    samples.mkdir()

    # Store image rotated 90 deg CCW with EXIF Orientation=6 (rotate 90 CW on display)
    page = _synthetic_notebook_page()
    rotated = page.transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[274] = 6
    rotated.save(samples / "page_exif.jpg", quality=95, exif=exif)

    rows = process_directory(samples, out, save_preview=False)
    assert len(rows) == 4

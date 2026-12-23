"""Offline unit tests for procedural ruled paper and page compositing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from cyrillic_handwriting.render_page import (
    DEFAULT_HEIGHT,
    DEFAULT_WIDTH,
    generate_ruled_paper,
    multiply_ink,
    render_document,
)


def test_generate_ruled_paper_dimensions_and_mode() -> None:
    paper = generate_ruled_paper(seed=42)
    assert paper.size == (DEFAULT_WIDTH, DEFAULT_HEIGHT)
    assert paper.mode == "RGB"
    arr = np.asarray(paper)
    # Paper background should be warm off-white, not blank black
    assert arr.mean() > 220

    with pytest.raises(ValueError, match="positive"):
        generate_ruled_paper(width=0, height=100)


def test_multiply_ink_darkens_masked_region_and_clips_bounds() -> None:
    page = Image.new("RGB", (60, 40), (240, 240, 240))
    mask = Image.new("L", (20, 10), 0)
    ImageDraw.Draw(mask).rectangle((5, 2, 15, 8), fill=220)
    multiply_ink(page, mask, 10, 10, (40, 60, 140))

    arr = np.asarray(page)
    # Outside mask stays untouched
    assert tuple(arr[0, 0]) == (240, 240, 240)
    # Inside mask becomes darker and bluer
    r, _, b = arr[15, 20]
    assert b > r and r < 150

    # Partially out-of-bounds and fully out-of-bounds placements stay safe
    multiply_ink(page, mask, -10, -4, (40, 60, 140))
    multiply_ink(page, mask, 200, 200, (40, 60, 140))


def test_render_document_with_procedural_paper_and_neural_masks(tmp_path: Path) -> None:
    words_dir = tmp_path / "words"
    words_dir.mkdir()
    # Create one synthetic neural word mask for "диффузия"
    mask = Image.new("L", (180, 64), 0)
    draw = ImageDraw.Draw(mask)
    for x in range(10, 150, 8):
        draw.line([(x, 18), (x + 4, 44)], fill=230, width=3)
    mask.save(words_dir / "word_0000.png")
    (words_dir / "index.json").write_text(
        json.dumps({"диффузия": "word_0000.png"}, ensure_ascii=False), encoding="utf-8"
    )

    out_jpg = tmp_path / "out" / "demo.jpg"
    text = (
        "Мороз и солнце; день чудесный! Ещё ты дремлешь, друг прелестный.\n\n"
        "Современная диффузия генерирует рукописный текст по словам."
    )
    outputs = render_document(
        text=text,
        out_path=out_jpg,
        words_dir=words_dir,
        natural_proportions=True,
        seed=11,
    )
    assert len(outputs) == 1
    page_path, stats = outputs[0]
    assert page_path.is_file()
    assert page_path.with_suffix(".txt").is_file()
    assert stats["neural"] == 1
    assert stats["font"] > 0

    # PNG output path should save cleanly without JPEG-only save kwargs
    out_png = tmp_path / "out" / "demo.png"
    png_outputs = render_document(text="Привет мир", out_path=out_png, seed=5)
    assert png_outputs[0][0].is_file()


def test_render_document_validation_and_path_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="font_size"):
        render_document("Привет", tmp_path / "a.jpg", font_size=5)
    with pytest.raises(ValueError, match="ink"):
        render_document("Привет", tmp_path / "a.jpg", ink_color=(0, 300, 0))
    with pytest.raises(ValueError, match="empty text"):
        render_document("   \n\n  ", tmp_path / "a.jpg")

    words_dir = tmp_path / "words"
    words_dir.mkdir()
    (words_dir / "index.json").write_text(
        json.dumps({"привет": "../outside.png"}, ensure_ascii=False), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="escapes"):
        render_document("привет", tmp_path / "escape.jpg", words_dir=words_dir)

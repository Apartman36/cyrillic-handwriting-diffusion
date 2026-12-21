"""Offline unit tests for procedural ruled paper and page compositing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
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


def test_multiply_ink_darkens_masked_region_only() -> None:
    page = Image.new("RGB", (60, 40), (240, 240, 240))
    mask = Image.new("L", (20, 10), 0)
    ImageDraw.Draw(mask).rectangle((5, 2, 15, 8), fill=220)
    multiply_ink(page, mask, 10, 10, (40, 60, 140))

    arr = np.asarray(page)
    # Outside mask stays untouched
    assert tuple(arr[0, 0]) == (240, 240, 240)
    # Inside mask becomes darker and bluer
    r, g, b = arr[15, 20]
    assert b > r and r < 150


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

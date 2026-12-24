"""CPU unit tests for personalization dataset loading and validation loss."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")

from cyrillic_handwriting.model import (  # noqa: E402
    H,
    L,
    T,
    UNet,
    W,
    build_vocab,
    load_charset,
    make_cosine_schedule,
)
from cyrillic_handwriting.personalize import load_examples, validation_loss  # noqa: E402


def _make_word_crop(path: Path) -> None:
    img = Image.new("L", (80, 32), 255)
    ImageDraw.Draw(img).line([(10, 16), (70, 16)], fill=30, width=3)
    img.save(path)


def test_load_examples_filters_oov_empty_and_normalizes_width(tmp_path: Path) -> None:
    img_dir = tmp_path / "img"
    img_dir.mkdir()
    _make_word_crop(img_dir / "w1.png")
    _make_word_crop(img_dir / "w2.png")

    pairs = [
        {"img": "w1.png", "text": "тетрадь"},
        {"img": "missing.png", "text": ""},
        {"img": "missing_oov.png", "text": "Latin123$"},
        {"img": "w2.png", "text": "слово"},
    ]
    (tmp_path / "train.json").write_text(
        json.dumps(pairs, ensure_ascii=False), encoding="utf-8"
    )

    c2i, _ = build_vocab(load_charset())
    device = torch.device("cpu")

    targets, conds, ids = load_examples(tmp_path, "train", c2i, device, normalize_width=False)
    assert targets.shape == (2, 1, H, W)
    assert conds.shape == (2, 1, H, W)
    assert ids.shape == (2, L)
    assert float(targets.min()) >= -1.0 and float(targets.max()) <= 1.0

    norm_t, norm_c, norm_ids = load_examples(tmp_path, "train", c2i, device, normalize_width=True)
    assert norm_t.shape == (2, 1, H, W)
    assert norm_c.shape == (2, 1, H, W)
    assert torch.equal(norm_ids, ids)


def test_load_examples_rejects_path_traversal(tmp_path: Path) -> None:
    (tmp_path / "img").mkdir()
    (tmp_path / "escape.png").write_bytes(b"not an image")
    (tmp_path / "train.json").write_text(
        json.dumps([{"img": "../escape.png", "text": "слово"}], ensure_ascii=False),
        encoding="utf-8",
    )
    c2i, _ = build_vocab(load_charset())
    with pytest.raises(ValueError, match="escapes"):
        load_examples(tmp_path, "train", c2i, torch.device("cpu"))


def test_load_examples_empty_and_validation_loss_cpu(tmp_path: Path) -> None:
    (tmp_path / "img").mkdir()
    (tmp_path / "empty.json").write_text("[]", encoding="utf-8")

    chars = load_charset()
    c2i, vocab_size = build_vocab(chars)
    device = torch.device("cpu")
    empty_data = load_examples(tmp_path, "empty", c2i, device)
    assert empty_data[0].shape == (0, 1, H, W)
    assert empty_data[2].shape == (0, L)

    model = UNet(vocab_size=vocab_size, td=32, ch=(8, 16, 32))
    schedule = make_cosine_schedule(T, device=device)

    with pytest.raises(ValueError, match="empty"):
        validation_loss(model, empty_data, schedule, device)

    _make_word_crop(tmp_path / "img" / "v1.png")
    (tmp_path / "validation.json").write_text(
        json.dumps([{"img": "v1.png", "text": "зима"}], ensure_ascii=False),
        encoding="utf-8",
    )
    val_data = load_examples(tmp_path, "validation", c2i, device)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        score = validation_loss(model, val_data, schedule, device)
    assert score > 0.0
    assert not [w for w in caught if "CUDA is not available" in str(w.message)]

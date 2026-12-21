"""Offline unit tests for ink cleaning and DP word segmentation."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from cyrillic_handwriting.prepare_dataset import (
    clean_ink,
    export_words,
    load_reject_set,
    word_spans,
)


def _synthetic_word_strip(path: Path) -> None:
    img = Image.new("L", (240, 44), 255)
    draw = ImageDraw.Draw(img)
    # Three separated stroke clusters simulating three Cyrillic words
    clusters = [(15, 70), (92, 150), (172, 224)]
    for x0, x1 in clusters:
        for x in range(x0, x1, 6):
            draw.line([(x, 12), (x + 3, 28)], fill=35, width=2)
    # Add a long thin horizontal rule artifact (w > 6 * h) and a 1px speckle
    draw.line([(10, 39), (220, 39)], fill=40, width=1)
    img.putpixel((5, 5), 20)
    img.save(path)


def test_clean_ink_removes_rules_and_speckles(tmp_path: Path) -> None:
    strip = tmp_path / "line.png"
    _synthetic_word_strip(strip)
    alpha = clean_ink(strip)
    assert alpha.shape == (44, 240)
    # Top/bottom 2px border zeroed and horizontal rule removed
    assert float(alpha[:2].max()) == 0.0
    assert float(alpha[39, 10:220].max()) == 0.0
    # Word strokes preserved
    assert float(alpha[12:28, 15:70].max()) > 0.7


def test_word_spans_and_export_words_respects_rejects(tmp_path: Path) -> None:
    ink_dir = tmp_path / "lines_ink"
    ink_dir.mkdir()
    strip = ink_dir / "p01_l01.png"
    _synthetic_word_strip(strip)

    alpha = clean_ink(strip)
    tokens = ["зима", "мороз", "снег"]
    spans = word_spans(alpha, tokens)
    assert len(spans) == 3
    for left, right in spans:
        assert right > left

    pairs_dir = tmp_path / "words"
    row = {
        "page": "p01",
        "line_idx": "1",
        "ink_rel": "lines_ink/p01_l01.png",
        "text": "зима мороз снег",
    }
    exported = list(export_words(row, tmp_path, pairs_dir, rejected={"p01_1_1.png"}))
    assert [item["text"] for item in exported] == ["зима", "снег"]
    for item in exported:
        assert (pairs_dir / "img" / item["img"]).is_file()


def test_load_reject_set_text_and_json(tmp_path: Path) -> None:
    txt = tmp_path / "reject.txt"
    txt.write_text("# comment\np01_1_0.png\np02_3_1.png\n", encoding="utf-8")
    assert load_reject_set(txt) == {"p01_1_0.png", "p02_3_1.png"}

    js = tmp_path / "reject.json"
    js.write_text('["p03_2_0.png"]', encoding="utf-8")
    assert load_reject_set(js) == {"p03_2_0.png"}

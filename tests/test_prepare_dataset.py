"""Offline unit tests for ink cleaning, DP word segmentation, and dataset preparation."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

from cyrillic_handwriting import prepare_dataset
from cyrillic_handwriting.prepare_dataset import (
    _page_from_cache_filename,
    clean_ink,
    export_words,
    flag_crop,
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


def test_clean_ink_rejects_empty_and_corrupt_files(tmp_path: Path) -> None:
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="Empty image"):
        clean_ink(empty)

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not a valid png")
    with pytest.raises(ValueError, match="Undecodable image"):
        clean_ink(corrupt)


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


def test_export_words_and_flag_crop_block_path_traversal(tmp_path: Path) -> None:
    bad_row = {
        "page": "p01",
        "line_idx": "1",
        "ink_rel": "../outside.png",
        "text": "зима",
    }
    with pytest.raises(ValueError, match="escapes"):
        list(export_words(bad_row, tmp_path, tmp_path / "words"))
    with pytest.raises(ValueError, match="escapes"):
        flag_crop(bad_row, tmp_path)


def test_load_reject_set_text_bom_and_json_validation(tmp_path: Path) -> None:
    txt = tmp_path / "reject.txt"
    txt.write_text("# comment\np01_1_0.png\np02_3_1.png\n", encoding="utf-8-sig")
    assert load_reject_set(txt) == {"p01_1_0.png", "p02_3_1.png"}

    js = tmp_path / "reject.json"
    js.write_text('["p03_2_0.png"]', encoding="utf-8-sig")
    assert load_reject_set(js) == {"p03_2_0.png"}

    bad_js = tmp_path / "bad.json"
    bad_js.write_text('{"not": "a list"}', encoding="utf-8")
    with pytest.raises(ValueError, match="list"):
        load_reject_set(bad_js)


def test_page_from_cache_filename_and_bom_reviewed_tsv(tmp_path: Path) -> None:
    assert _page_from_cache_filename(Path("p01_1_10.json")) == "p01"
    assert _page_from_cache_filename(Path("page_01_1_10.json")) == "page_01"

    ink_dir = tmp_path / "lines_ink"
    ink_dir.mkdir()
    _synthetic_word_strip(ink_dir / "page_01_l01.png")
    _synthetic_word_strip(ink_dir / "page_02_l01.png")

    with (tmp_path / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["page", "line_idx", "ink_rel", "text"])
        writer.writeheader()
        writer.writerow({
            "page": "page_01",
            "line_idx": "1",
            "ink_rel": "lines_ink/page_01_l01.png",
            "text": "",
        })
        writer.writerow({
            "page": "page_02",
            "line_idx": "1",
            "ink_rel": "lines_ink/page_02_l01.png",
            "text": "",
        })

    # Write reviewed_lines.tsv with UTF-8 BOM (common on Windows editors)
    (tmp_path / "reviewed_lines.tsv").write_text(
        "page\tline_idx\ttext\npage_01\t1\tзима мороз снег\n",
        encoding="utf-8-sig",
    )
    ocr_dir = tmp_path / "ocr_cache"
    ocr_dir.mkdir()
    (ocr_dir / "page_02_1_1.json").write_text(
        json.dumps({"1": "зима мороз снег"}, ensure_ascii=False), encoding="utf-8"
    )

    argv = ["chw-prepare", "--dataset-dir", str(tmp_path), "--val-pages", "page_02"]
    with patch.object(sys, "argv", argv):
        prepare_dataset.main()

    train_data = json.loads((tmp_path / "words" / "train.json").read_text(encoding="utf-8"))
    assert [item["text"] for item in train_data] == ["зима", "мороз", "снег"]

    with (tmp_path / "manifest.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["status"] == "reviewed"
    assert rows[1]["status"] == "ocr_unverified"
    assert rows[1]["text"] == "зима мороз снег"

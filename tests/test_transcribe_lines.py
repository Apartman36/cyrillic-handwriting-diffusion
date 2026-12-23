"""Offline unit tests for VLM OCR contact-sheet building and response parsing."""

from __future__ import annotations

import base64
import csv
import io
import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from cyrillic_handwriting import transcribe_lines
from cyrillic_handwriting.transcribe_lines import (
    build_contact_sheet,
    parse_ocr_response,
    recognize,
)


def test_build_contact_sheet_encodes_valid_png(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lines_raw"
    raw_dir.mkdir()
    Image.new("RGB", (120, 28), (240, 240, 240)).save(raw_dir / "p01_l01.png")
    Image.new("RGB", (150, 32), (235, 235, 235)).save(raw_dir / "p01_l02.png")

    rows = [
        {"line_idx": "1", "raw_rel": "lines_raw/p01_l01.png"},
        {"line_idx": "2", "raw_rel": "lines_raw/p01_l02.png"},
    ]
    b64 = build_contact_sheet(rows, tmp_path)
    decoded = Image.open(io.BytesIO(base64.b64decode(b64)))
    assert decoded.mode == "L"
    assert decoded.width == 150 + 60
    assert decoded.height == (28 + 8) + (32 + 8)


def test_build_contact_sheet_validation_and_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        build_contact_sheet([], tmp_path)

    with pytest.raises(ValueError, match="escapes"):
        build_contact_sheet([{"line_idx": "1", "raw_rel": "../secret.png"}], tmp_path)


def test_parse_ocr_response_handles_delimiters_markdown_and_duplicates() -> None:
    rows = [
        {"line_idx": "01"},
        {"line_idx": "2"},
        {"line_idx": "3"},
        {"line_idx": "4"},
        {"line_idx": "5"},
    ]
    output = (
        "1: Мороз и солнце\n"
        "- 2) день чудесный\n"
        "3. дубликат раз\n"
        "3: дубликат два\n"
        "4 - [?]\n"
        "**5**: зима пришла\n"
    )
    parsed = parse_ocr_response(output, rows)
    assert parsed == {
        "01": "Мороз и солнце",
        "2": "день чудесный",
        "4": "[?]",
        "5": "зима пришла",
    }


def test_recognize_calls_endpoint_and_handles_content_variants(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lines_raw"
    raw_dir.mkdir()
    Image.new("RGB", (100, 24), (245, 245, 245)).save(raw_dir / "p01_l01.png")
    rows = [{"line_idx": "1", "raw_rel": "lines_raw/p01_l01.png"}]

    with pytest.raises(ValueError, match="http"):
        recognize("file:///etc/passwd", "test-vlm", rows, tmp_path)

    with pytest.raises(ValueError, match="timeout"):
        recognize("http://127.0.0.1:9999/v1", "test-vlm", rows, tmp_path, timeout=0)

    class _FakeResponse(io.BytesIO):
        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    def _run_with_payload(obj: object) -> dict[str, str]:
        data = json.dumps(obj).encode("utf-8")

        class _FakeOpener:
            def open(self, request: object, timeout: int = 180) -> _FakeResponse:
                return _FakeResponse(data)

        with patch("urllib.request.build_opener", return_value=_FakeOpener()):
            return recognize("http://127.0.0.1:9999/v1", "test-vlm", rows, tmp_path)

    assert _run_with_payload(
        {"choices": [{"message": {"content": "1: Привет мир"}}]}
    ) == {"1": "Привет мир"}

    assert _run_with_payload(
        {"choices": [{"message": {"content": [{"type": "text", "text": "1: Снег идёт"}]}}]}
    ) == {"1": "Снег идёт"}

    with pytest.raises(ValueError, match="no choices"):
        _run_with_payload({"choices": []})


def test_main_groups_non_contiguous_page_rows(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lines_raw"
    raw_dir.mkdir()
    for name in ("p01_l01.png", "p02_l01.png", "p01_l02.png"):
        Image.new("RGB", (80, 20), (240, 240, 240)).save(raw_dir / name)

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["page", "line_idx", "raw_rel"])
        writer.writeheader()
        writer.writerow({"page": "p01", "line_idx": "1", "raw_rel": "lines_raw/p01_l01.png"})
        writer.writerow({"page": "p02", "line_idx": "1", "raw_rel": "lines_raw/p02_l01.png"})
        writer.writerow({"page": "p01", "line_idx": "2", "raw_rel": "lines_raw/p01_l02.png"})

    calls: list[list[str]] = []

    def _fake_recognize(
        endpoint: str,
        model: str,
        batch: list[dict[str, str]],
        dataset_dir: Path,
        timeout: int = 180,
    ) -> dict[str, str]:
        calls.append([r["line_idx"] for r in batch])
        return {r["line_idx"]: f"текст {r['line_idx']}" for r in batch}

    argv = ["chw-transcribe", "--manifest", str(manifest), "--batch", "10"]
    with (
        patch.object(sys, "argv", argv),
        patch("cyrillic_handwriting.transcribe_lines.recognize", side_effect=_fake_recognize),
    ):
        transcribe_lines.main()

    # Non-contiguous p01 rows must be grouped into one batch, not split into two
    assert calls == [["1", "2"], ["1"]]
    assert (tmp_path / "ocr_cache" / "p01_1_2.json").is_file()
    assert (tmp_path / "ocr_cache" / "p02_1_1.json").is_file()

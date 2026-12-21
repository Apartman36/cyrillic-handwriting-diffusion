"""Offline unit tests for VLM OCR contact-sheet building and response parsing."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image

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


def test_parse_ocr_response_handles_delimiters_and_duplicates() -> None:
    rows = [{"line_idx": "1"}, {"line_idx": "2"}, {"line_idx": "3"}, {"line_idx": "4"}]
    output = (
        "1: Мороз и солнце\n"
        "2) день чудесный\n"
        "3. дубликат раз\n"
        "3: дубликат два\n"
        "4 - [?]\n"
    )
    parsed = parse_ocr_response(output, rows)
    assert parsed == {"1": "Мороз и солнце", "2": "день чудесный", "4": "[?]"}


def test_recognize_calls_endpoint_and_parses_json(tmp_path: Path) -> None:
    raw_dir = tmp_path / "lines_raw"
    raw_dir.mkdir()
    Image.new("RGB", (100, 24), (245, 245, 245)).save(raw_dir / "p01_l01.png")
    rows = [{"line_idx": "1", "raw_rel": "lines_raw/p01_l01.png"}]

    payload = json.dumps({"choices": [{"message": {"content": "1: Привет мир"}}]}).encode("utf-8")

    class _FakeResponse(io.BytesIO):
        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            self.close()

    class _FakeOpener:
        def open(self, request: object, timeout: int = 180) -> _FakeResponse:
            return _FakeResponse(payload)

    with patch("urllib.request.build_opener", return_value=_FakeOpener()):
        result = recognize("http://127.0.0.1:9999/v1", "test-vlm", rows, tmp_path)

    assert result == {"1": "Привет мир"}

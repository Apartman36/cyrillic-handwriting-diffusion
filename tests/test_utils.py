"""Offline unit tests for shared path containment, URL validation, and atomic I/O helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from cyrillic_handwriting._utils import (
    atomic_write_text,
    safe_resolve_under,
    validate_http_url,
)


def test_safe_resolve_under_allows_nested_and_blocks_escapes(tmp_path: Path) -> None:
    nested = safe_resolve_under(tmp_path, "sub/word_0001.png")
    assert nested == (tmp_path / "sub" / "word_0001.png").resolve()

    for bad in ("../outside.png", "sub/../../outside.png", "/etc/passwd", "", "a\x00b.png"):
        with pytest.raises(ValueError):
            safe_resolve_under(tmp_path, bad)


def test_validate_http_url_allows_http_and_rejects_other_schemes() -> None:
    assert validate_http_url("http://127.0.0.1:1234/v1") == "http://127.0.0.1:1234/v1"
    assert validate_http_url("  https://api.example.com/v1  ") == "https://api.example.com/v1"

    for bad in ("file:///etc/passwd", "ftp://example.com/v1", "http://", "not-a-url", ""):
        with pytest.raises(ValueError):
            validate_http_url(bad)


def test_atomic_write_text_replaces_without_leftover_tmp(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "index.json"
    atomic_write_text(target, '{"слово": "word_0000.png"}')
    assert target.read_text(encoding="utf-8") == '{"слово": "word_0000.png"}'
    assert not target.with_name(target.name + ".tmp").exists()

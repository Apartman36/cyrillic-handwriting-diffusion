"""Offline mock unit tests for scripts/download_base_weights.py."""

from __future__ import annotations

import hashlib
import importlib.util
import io
from pathlib import Path
from unittest.mock import patch

import pytest

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "download_base_weights.py"
SPEC = importlib.util.spec_from_file_location("download_base_weights", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
dl = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dl)


class _FakeStream(io.BytesIO):
    def __enter__(self) -> _FakeStream:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def test_download_weights_verifies_and_skips_cached(tmp_path: Path) -> None:
    payload = b"fake-weights-payload"
    digest = hashlib.sha256(payload).hexdigest()
    target = tmp_path / "models" / "v9pre_fp16.pt"

    with (
        patch.object(dl, "EXPECTED_SHA256", digest),
        patch("urllib.request.urlopen", return_value=_FakeStream(payload)) as mocked_open,
    ):
        out = dl.download_weights(target)
        assert out == target
        assert target.read_bytes() == payload
        assert mocked_open.call_count == 1

        # Second call verifies hash and skips network
        dl.download_weights(target)
        assert mocked_open.call_count == 1

        # Force re-downloads
        mocked_open.return_value = _FakeStream(payload)
        dl.download_weights(target, force=True)
        assert mocked_open.call_count == 2


def test_download_weights_cleans_tmp_on_mismatch_and_size_limit(tmp_path: Path) -> None:
    target = tmp_path / "v9pre_fp16.pt"
    tmp_file = target.with_name(target.name + ".tmp")

    with (
        patch.object(dl, "EXPECTED_SHA256", "0" * 64),
        patch("urllib.request.urlopen", return_value=_FakeStream(b"corrupted")),
    ):
        with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
            dl.download_weights(target)
    assert not target.exists()
    assert not tmp_file.exists()

    with patch("urllib.request.urlopen", return_value=_FakeStream(b"x" * 100)):
        with pytest.raises(RuntimeError, match="size limit"):
            dl.download_weights(target, max_bytes=16)
    assert not target.exists()
    assert not tmp_file.exists()


def test_download_weights_rejects_directory_target(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        dl.download_weights(tmp_path)

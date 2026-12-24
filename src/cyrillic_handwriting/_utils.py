"""Shared torch-free filesystem, URL, and font utilities."""

from __future__ import annotations

import glob
import os
import urllib.parse
from pathlib import Path
from typing import Sequence

from PIL import ImageFont

from . import DEFAULT_SCRIPT_FONT_PATH


def safe_resolve_under(base_dir: Path, rel_path: str | Path) -> Path:
    """Resolve `rel_path` strictly inside `base_dir`, rejecting traversal escapes."""
    raw = str(rel_path)
    if not raw or "\x00" in raw:
        raise ValueError(f"Invalid relative path: {rel_path!r}")
    candidate = Path(raw)
    if candidate.is_absolute() or candidate.drive or candidate.root:
        raise ValueError(f"Absolute path is not allowed: {rel_path!r}")
    base_resolved = base_dir.resolve()
    target_resolved = (base_resolved / candidate).resolve()
    if not target_resolved.is_relative_to(base_resolved):
        raise ValueError(f"Path escapes base directory {base_resolved}: {rel_path!r}")
    return target_resolved


def validate_http_url(url: str) -> str:
    """Validate that `url` uses http:// or https:// and includes a network host."""
    cleaned = url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Endpoint must be a valid http(s) URL, got: {url!r}")
    return cleaned


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    """Atomically write UTF-8 text via a sibling temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(path.name + ".tmp")
    try:
        pending.write_text(text, encoding=encoding)
        pending.replace(path)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise


def find_system_font(
    size: int = 40,
    preferred_paths: Sequence[str | Path | None] = (),
) -> ImageFont.ImageFont:
    """Load a Cyrillic-capable TrueType font across Linux, macOS, and Windows."""
    candidates: list[str] = []
    for item in preferred_paths:
        if item:
            candidates.append(str(item))
    env_font = os.environ.get("HW_FONT")
    if env_font:
        candidates.append(env_font)
    windir = os.environ.get("WINDIR")
    if windir:
        candidates.append(str(Path(windir) / "Fonts" / "arial.ttf"))
        candidates.append(str(Path(windir) / "Fonts" / "segoeui.ttf"))
    candidates.extend([
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        str(DEFAULT_SCRIPT_FONT_PATH),
    ])
    candidates.extend(glob.glob("/usr/share/fonts/**/DejaVuSans.ttf", recursive=True))
    candidates.extend(glob.glob("/usr/share/fonts/**/LiberationSans-Regular.ttf", recursive=True))

    seen: set[str] = set()
    for candidate in candidates:
        if not candidate or candidate in seen or not os.path.isfile(candidate):
            continue
        seen.add(candidate)
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()

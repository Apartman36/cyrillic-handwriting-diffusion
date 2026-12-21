"""Cyrillic cursive handwriting diffusion and notebook-compositing toolkit."""

from __future__ import annotations

from pathlib import Path

__version__ = "0.1.0"

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parent.parent
DEFAULT_CHARSET_PATH = PACKAGE_DIR / "charset.json"
DEFAULT_SCRIPT_FONT_PATH = REPO_ROOT / "assets" / "fonts" / "MarckScript-Regular.ttf"

# Changelog

All notable changes to this project are documented in this file.

## Unreleased

### Security & Hardening
- Added strict path-containment checks (`safe_resolve_under`) for manifest image paths, dataset splits, OCR cache filenames, and rendered `index.json` entries to block path-traversal escapes.
- Enforced `http://` / `https://` endpoint URL validation in `chw-transcribe` to reject non-HTTP schemes such as `file://`.
- Added checkpoint structure validation alongside `torch.load(..., weights_only=True)` in `load_checkpoint`.
- Hardened `scripts/download_base_weights.py` with directory target checks, bounded download size (`64 MiB`), HTTPS verification, and guaranteed `.tmp` cleanup on failure.
- Upgraded CI and added CodeQL (Python), OpenSSF Scorecard, Dependabot (`pip` and `github-actions`), and `.github/SECURITY.md`, with all GitHub Actions pinned to full 40-character commit SHAs and minimal permissions.

### Bug Fixes
- Fixed `autocast_context` across `generate_words.py` and `personalize.py` to avoid noisy CUDA autocast warnings on CPU and prevent `bfloat16` runtime errors on pre-Ampere CUDA GPUs.
- Fixed `estimate_skew_angle` returning `-18.0` degrees instead of `0.0` on blank masks, and added EXIF orientation normalization (`ImageOps.exif_transpose`) in `slice_lines.py`.
- Fixed `generate_masks` crashing on empty input lists and added argument validation across `generate_words.py`, `compare_checkpoints.py`, `personalize.py`, and `render_page.py`.
- Fixed `prepare_dataset.py` failing on Windows UTF-8 BOM `reviewed_lines.tsv` / reject files, crashing on 0-byte images in `clean_ink`, and misparsing OCR cache filenames for page IDs containing underscores.
- Fixed `transcribe_lines.py` splitting non-contiguous page rows under `itertools.groupby`, added zero-padded line index and Markdown-formatted VLM response parsing, and supported list-based OpenAI content responses.
- Fixed `render_page.py` clipping/padding artifacts on out-of-bounds `multiply_ink`, JPEG-only save kwargs on PNG outputs, bitmap fallback font crashes without `MarckScript-Regular.ttf`, and long-word hyphenation at the start of a line.
- Fixed `place_on_canvas` height clamping, `render_content` dynamic canvas sizing for wide uppercase words, `personalize.py` empty-string/OOV pre-filtering and empty-validation guard, atomic file writes, and closed PIL `Image.open` handles across all modules.

### Tests
- Expanded offline CPU unit test suite covering checkpoint roundtrips, personalization loading and validation loss, weight downloader safety, path-traversal blocking, EXIF deskewing, OCR response variants, and page compositing edge cases.

## 0.1.0 (2026-12-21)

- Initial public release of the local Cyrillic handwriting diffusion pipeline (`chw-slice-lines`, `chw-transcribe`, `chw-prepare`, `chw-personalize`, `chw-generate`, `chw-render`, `chw-compare`).
- Adapted v9 monotonic cross-attention UNet architecture (`model.py`) and 91-character Cyrillic charset (`charset.json`) with SHA-256 verified base weight downloader (`scripts/download_base_weights.py`).
- Added procedural ruled notebook paper generator, multiply-blend compositor, and offline unit tests.

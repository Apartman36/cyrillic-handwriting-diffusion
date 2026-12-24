#!/usr/bin/env python3
"""Merge OCR and visual review, and segment conservative word crops via dynamic programming."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Iterator, Sequence

import cv2
import numpy as np
from PIL import Image, ImageFont

from . import DEFAULT_SCRIPT_FONT_PATH
from ._utils import atomic_write_text, find_system_font, safe_resolve_under

WORD_RE = re.compile(r"[А-Яа-яЁё]+[,.!?]?")


def load_measure_font(font_path: Path | None = None, size: int = 32) -> ImageFont.ImageFont:
    return find_system_font(size=size, preferred_paths=(font_path, DEFAULT_SCRIPT_FONT_PATH))


def load_reject_set(reject_file: Path | None) -> set[str]:
    if not reject_file:
        return set()
    raw = reject_file.read_text(encoding="utf-8-sig").strip()
    if not raw:
        return set()
    if reject_file.suffix.lower() == ".json":
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"JSON reject file must contain a list: {reject_file}")
        return {str(item) for item in data}
    return {
        line.strip()
        for line in raw.splitlines()
        if line.strip() and not line.strip().startswith("#")
    }


def clean_ink(path: Path) -> np.ndarray:
    """Decode grayscale ink strip and remove speckles, horizontal rules, and giant blobs."""
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        raise ValueError(f"Empty image file: {path}")
    gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Undecodable image: {path}")
    alpha = np.clip((205.0 - gray.astype(np.float32)) / 167.0, 0.0, 1.0)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(alpha > 0.23))
    for label in range(1, count):
        _, _, w, h, area = stats[label]
        if area < 4 or w > 6 * h or (w * h > 7000 and area > 0.35 * w * h):
            alpha[labels == label] = 0.0
    alpha[:2] = 0.0
    alpha[-2:] = 0.0
    return alpha


def word_spans(
    alpha: np.ndarray,
    tokens: Sequence[str],
    font: ImageFont.ImageFont | None = None,
) -> list[tuple[int, int]]:
    """Find optimal (left, right) pixel spans for each token using dynamic programming."""
    if not tokens:
        return []
    measure_font = font or load_measure_font()
    trace = (alpha > 0.29).sum(axis=0)
    support = np.flatnonzero(trace >= 2)
    if not len(support):
        return []
    start, stop = int(support[0]), int(support[-1] + 1)
    gaps: list[tuple[int, int]] = []
    for pos in np.flatnonzero(np.diff(support) >= 5):
        a, b = int(support[pos] + 1), int(support[pos + 1])
        gaps.append(((a + b) // 2, b - a))
    if len(gaps) < len(tokens) - 1:
        return []

    points = [(start, 0), *gaps, (stop, 0)]
    widths = [max(5.0, float(measure_font.getlength(token))) for token in tokens]
    ratio = (stop - start) / (sum(widths) + 10.0 * (len(tokens) - 1))
    states: dict[int, tuple[float, list[tuple[int, int]]]] = {0: (0.0, [])}

    for index, width in enumerate(widths):
        next_states: dict[int, tuple[float, list[tuple[int, int]]]] = {}
        ends = [len(points) - 1] if index == len(widths) - 1 else range(1, len(points) - 1)
        for end in ends:
            x, gap = points[end]
            for prev, (cost, spans) in states.items():
                if prev >= end:
                    continue
                left, previous_gap = points[prev]
                measured = x - left - (gap + previous_gap) / 2.0
                relative = measured / (width * ratio)
                if not 0.40 <= relative <= 2.15:
                    continue
                item = (
                    cost + abs(float(np.log(relative))) - min(gap / 38.0, 0.55),
                    spans + [(left + previous_gap // 2, x - gap // 2)],
                )
                if end not in next_states or item[0] < next_states[end][0]:
                    next_states[end] = item
        states = next_states

    return states.get(len(points) - 1, (0.0, []))[1]


def export_words(
    row: dict[str, str],
    dataset_dir: Path,
    pairs_dir: Path,
    rejected: set[str] | None = None,
    font: ImageFont.ImageFont | None = None,
) -> Iterator[dict[str, str]]:
    rejected_set = rejected or set()
    ink_path = safe_resolve_under(dataset_dir, row["ink_rel"])
    alpha = clean_ink(ink_path)
    tokens = row["text"].split()
    spans = word_spans(alpha, tokens, font=font)
    img_dir = pairs_dir / "img"
    img_dir.mkdir(parents=True, exist_ok=True)

    for idx, (token, (left, right)) in enumerate(zip(tokens, spans)):
        if not WORD_RE.fullmatch(token) or not 1 <= len(token) <= 14:
            continue
        piece = alpha[:, left:right]
        ink = np.argwhere(piece > 0.29)
        if not len(ink):
            continue
        y0, x0 = ink.min(axis=0)
        y1, x1 = ink.max(axis=0) + 1
        width, height = int(x1 - x0), int(y1 - y0)
        if height < 9 or width < 7 or height > 60 or len(ink) / (width * height) > 0.48:
            continue
        if height > alpha.shape[0] - 5 and width > 30:
            continue
        filename = f"{row['page']}_{row['line_idx']}_{idx}.png"
        if filename in rejected_set:
            continue
        out_img = safe_resolve_under(img_dir, filename)
        Image.fromarray(np.uint8(255 * (1.0 - piece[y0:y1, x0:x1]))).save(out_img)
        yield {"img": filename, "text": token, "page": row["page"]}


def flag_crop(
    row: dict[str, str],
    dataset_dir: Path,
    perspective_pages: set[str] | None = None,
) -> str:
    if perspective_pages and row["page"] in perspective_pages:
        return "perspective"
    ink_path = safe_resolve_under(dataset_dir, row["ink_rel"])
    alpha = clean_ink(ink_path)
    if (alpha > 0.32).sum() < 65:
        return "little_ink"
    return ""


def _page_from_cache_filename(path: Path) -> str:
    parts = path.stem.rsplit("_", 2)
    return parts[0] if len(parts) == 3 else path.stem.split("_")[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("dataset"),
        help="Directory containing manifest.csv, lines_ink/, ocr_cache/, and reviewed_lines.tsv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output directory for segmented word pairs (default: <dataset-dir>/words)",
    )
    parser.add_argument(
        "--val-pages",
        nargs="+",
        default=["p03"],
        help="Page ID(s) held out for validation split (default: p03)",
    )
    parser.add_argument(
        "--reject-file",
        type=Path,
        default=None,
        help="Optional newline-delimited or JSON list of word crop filenames to exclude",
    )
    parser.add_argument(
        "--perspective-pages",
        nargs="*",
        default=[],
        help="Optional page ID(s) to flag as perspective-distorted",
    )
    parser.add_argument(
        "--font",
        type=Path,
        default=None,
        help="Font path used to estimate relative token widths for DP segmentation",
    )
    args = parser.parse_args()

    dataset_dir = args.dataset_dir
    pairs_dir = args.out or (dataset_dir / "words")
    val_pages = set(args.val_pages)
    perspective_pages = set(args.perspective_pages)
    rejected = load_reject_set(args.reject_file)
    measure_font = load_measure_font(args.font)

    original = dataset_dir / "manifest_source.csv"
    manifest_csv = dataset_dir / "manifest.csv"
    if not original.exists():
        if not manifest_csv.is_file():
            parser.error(f"manifest not found: {manifest_csv}")
        original.write_bytes(manifest_csv.read_bytes())

    with original.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    reviewed: dict[tuple[str, str], str] = {}
    reviewed_path = dataset_dir / "reviewed_lines.tsv"
    if reviewed_path.is_file():
        with reviewed_path.open(encoding="utf-8-sig", newline="") as stream:
            for record in csv.DictReader(stream, delimiter="\t"):
                page = (record.get("page") or "").strip()
                line_idx = (record.get("line_idx") or "").strip()
                text = (record.get("text") or "").strip()
                if page and line_idx:
                    reviewed[(page, line_idx)] = text

    recognized: dict[tuple[str, str], str] = {}
    ocr_cache = dataset_dir / "ocr_cache"
    if ocr_cache.is_dir():
        for path in sorted(ocr_cache.glob("*.json")):
            page = _page_from_cache_filename(path)
            cached = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(cached, dict):
                recognized.update({(page, str(k)): str(v) for k, v in cached.items()})

    (pairs_dir / "img").mkdir(parents=True, exist_ok=True)
    splits: dict[str, list[dict[str, str]]] = {"train": [], "validation": []}

    for row in rows:
        key = (row["page"], row["line_idx"])
        manual = reviewed.get(key)
        label = recognized.get(key, "")
        defect = flag_crop(row, dataset_dir, perspective_pages=perspective_pages)
        row["text"] = manual or (label if "[?" not in label and not defect else "")
        if manual:
            row["status"] = "reviewed"
            split = "validation" if row["page"] in val_pages else "train"
            splits[split].extend(
                export_words(row, dataset_dir, pairs_dir, rejected=rejected, font=measure_font)
            )
        elif defect:
            row["status"] = defect
        else:
            row["status"] = "ocr_unverified" if row["text"] else "needs_review"

    pending = dataset_dir / "manifest.pending"
    if rows:
        fieldnames = list(rows[0].keys())
        try:
            with pending.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            pending.replace(manifest_csv)
        except BaseException:
            pending.unlink(missing_ok=True)
            raise

    for split, examples in splits.items():
        atomic_write_text(
            pairs_dir / f"{split}.json",
            json.dumps(examples, ensure_ascii=False, indent=2),
        )
        print(f"{split}: {len(examples)}")


if __name__ == "__main__":
    main()

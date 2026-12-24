#!/usr/bin/env python3
"""Batch OCR of numbered handwriting line crops via an OpenAI-compatible VLM endpoint."""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Sequence

from PIL import Image, ImageDraw, ImageOps

from ._utils import atomic_write_text, safe_resolve_under, validate_http_url

OCR_PROMPT = (
    "Точная транскрипция рукописи. На изображении отдельные горизонтальные вырезки "
    "из одной страницы, с номерами слева. Для каждого номера выведи 'номер: видимый текст'. "
    "Сохраняй кириллицу, латиницу, пунктуацию, ошибки, части слов и переносы. "
    "Не дополняй обрезанные слова. Если вырезка оборвана, содержит только куски соседних "
    "строк, неразборчива или пустая, выведи 'номер: [?]'. "
    "Не исправляй и не пересказывай. Один ответ на каждый номер, без комментариев."
)

_LINE_RE = re.compile(
    r"^\s*(?:[-*]\s+)?(?:\*\*)?(\d{1,3})(?:\*\*)?\s*[:：.)-]\s*(.+?)\s*$",
    re.MULTILINE,
)


def _normalize_line_idx(value: str) -> str:
    stripped = str(value).strip()
    return str(int(stripped)) if stripped.isdigit() else stripped


def build_contact_sheet(rows: Sequence[dict[str, str]], dataset_dir: Path) -> str:
    """Stack numbered line crops into a single PNG contact sheet encoded as base64."""
    if not rows:
        raise ValueError("rows must not be empty")
    crops: list[tuple[str, Image.Image]] = []
    for row in rows:
        raw_path = safe_resolve_under(dataset_dir, row["raw_rel"])
        with Image.open(raw_path) as opened:
            image = ImageOps.autocontrast(opened.convert("L"), cutoff=1)
        crops.append((str(row["line_idx"]), image))

    width = max(im.width for _, im in crops) + 60
    height = sum(im.height + 8 for _, im in crops)
    sheet = Image.new("L", (width, height), 255)
    draw = ImageDraw.Draw(sheet)
    y = 0
    for label, image in crops:
        draw.text((8, y + 5), label, fill=0)
        sheet.paste(image, (56, y))
        y += image.height + 8

    output = io.BytesIO()
    sheet.save(output, "PNG")
    return base64.b64encode(output.getvalue()).decode("ascii")


def parse_ocr_response(output: str, rows: Sequence[dict[str, str]]) -> dict[str, str]:
    """Extract unambiguous 'line_idx: text' mappings from VLM output."""
    labels: dict[str, list[str]] = {}
    for match in _LINE_RE.finditer(output):
        labels.setdefault(str(int(match[1])), []).append(match[2])
    parsed: dict[str, str] = {}
    for row in rows:
        raw_key = str(row["line_idx"])
        norm_key = _normalize_line_idx(raw_key)
        matches = labels.get(norm_key, ())
        if len(matches) == 1:
            parsed[raw_key] = matches[0]
    return parsed


def _extract_message_text(payload: object) -> str:
    if not isinstance(payload, dict):
        raise ValueError("VLM response must be a JSON object")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("VLM response contains no choices")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise ValueError("VLM choice is missing 'message'")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ]
        if parts:
            return "\n".join(parts)
    raise ValueError("VLM response message content is empty or unsupported")


def recognize(
    endpoint: str,
    model: str,
    rows: Sequence[dict[str, str]],
    dataset_dir: Path,
    api_key: str | None = None,
    timeout: int = 180,
) -> dict[str, str]:
    base_url = validate_http_url(endpoint)
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout}")
    body = {
        "model": model,
        "temperature": 0,
        "max_tokens": 1300,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": OCR_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "data:image/png;base64,"
                            + build_contact_sheet(rows, dataset_dir)
                        },
                    },
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    token = api_key or os.environ.get("LM_API_TOKEN") or os.environ.get("OPENAI_API_KEY")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=timeout) as response:
        payload = json.load(response)
    output = _extract_message_text(payload)
    return parse_ocr_response(output, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:1234/v1",
        help="OpenAI-compatible API base URL (e.g. http://127.0.0.1:1234/v1)",
    )
    parser.add_argument("--model", default="handwriting-ocr", help="Vision model identifier")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/manifest.csv"),
        help="Path to manifest.csv produced by slice_lines",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Directory for cached batch JSON responses (default: <manifest_dir>/ocr_cache)",
    )
    parser.add_argument("--page", action="append", help="Restrict OCR to specific page ID(s)")
    parser.add_argument("--batch", type=int, default=10, help="Lines per contact sheet request")
    parser.add_argument("--timeout", type=int, default=180, help="HTTP request timeout in seconds")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    try:
        endpoint = validate_http_url(args.endpoint)
    except ValueError as exc:
        parser.error(str(exc))
    if not args.manifest.is_file():
        parser.error(f"manifest not found: {args.manifest}")

    dataset_dir = args.manifest.parent
    cache_dir = args.cache_dir or (dataset_dir / "ocr_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)

    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))

    pages: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        pages.setdefault(row["page"], []).append(row)

    for page, page_rows in pages.items():
        if args.page and page not in args.page:
            continue
        for offset in range(0, len(page_rows), args.batch):
            batch = page_rows[offset : offset + args.batch]
            cache_name = f"{page}_{batch[0]['line_idx']}_{batch[-1]['line_idx']}.json"
            result_path = safe_resolve_under(cache_dir, cache_name)
            if not result_path.exists():
                labels = recognize(
                    endpoint,
                    args.model,
                    batch,
                    dataset_dir,
                    timeout=args.timeout,
                )
                atomic_write_text(
                    result_path,
                    json.dumps(labels, ensure_ascii=False, indent=2),
                )
                print(page, offset, len(labels), "/", len(batch), flush=True)


if __name__ == "__main__":
    main()

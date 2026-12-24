# MIT License
#
# Copyright (c) 2026 Lev Ossadtchi
#
# Adapted from Levos06/handwriting-diffusion
# (commit 3f65c0fee358b5de313aa45f8b78e82db853d7d4, train.py).
# Modifications Copyright (c) 2026 Antonii Sarychev.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""v9 word-level Cyrillic handwriting diffusion model with monotonic cross-attention."""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from . import DEFAULT_CHARSET_PATH
from ._utils import find_system_font

H = 64
W = 288
T = 1000
L = 16
D = 192
PPC = 19


def load_charset(path: Path | None = None) -> list[str]:
    charset_path = path or DEFAULT_CHARSET_PATH
    chars = json.loads(Path(charset_path).read_text(encoding="utf-8"))
    if not isinstance(chars, list) or not all(isinstance(c, str) for c in chars):
        raise ValueError(f"Charset file must contain a JSON list of strings: {charset_path}")
    return chars


def build_vocab(chars: Iterable[str]) -> tuple[dict[str, int], int]:
    char_list = list(chars)
    c2i = {char: idx + 1 for idx, char in enumerate(char_list)}
    return c2i, len(char_list) + 1


def encode_text(text: str, c2i: dict[str, int], max_len: int = L) -> list[int]:
    ids = [c2i.get(char, 0) for char in text[:max_len]]
    return ids + [0] * (max_len - len(ids))


def get_device(preferred: str = "auto") -> torch.device:
    if preferred == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but CUDA is not available")
        return torch.device("cuda")
    if preferred == "cpu":
        return torch.device("cpu")
    if preferred == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested via --device mps, but MPS is not available")
        return torch.device("mps")
    if preferred != "auto":
        raise ValueError(f"Unsupported device: {preferred}")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def autocast_context(
    device: torch.device,
    allow_fp16: bool = True,
) -> contextlib.AbstractContextManager[object]:
    """Return a CUDA autocast context when supported, or a silent nullcontext otherwise."""
    if device.type != "cuda":
        return contextlib.nullcontext()
    if torch.cuda.is_bf16_supported():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if allow_fp16:
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def load_system_font(size: int = 40, font_path: str | Path | None = None) -> ImageFont.ImageFont:
    """Load a Cyrillic-capable font across Linux, macOS, and Windows without failing on import."""
    return find_system_font(size=size, preferred_paths=(font_path,) if font_path else ())


def trim_ink(image: Image.Image, threshold: int = 200, pad: int = 1) -> Image.Image:
    arr = np.asarray(image.convert("L"))
    ink = arr < threshold
    if not ink.any():
        return image
    cols = np.where(ink.any(axis=0))[0]
    rows = np.where(ink.any(axis=1))[0]
    return image.crop((
        max(0, int(cols[0]) - pad),
        max(0, int(rows[0]) - pad),
        min(image.width, int(cols[-1]) + pad + 1),
        min(image.height, int(rows[-1]) + pad + 1),
    ))


def render_content(
    text: str,
    width: int,
    font: ImageFont.ImageFont | None = None,
) -> Image.Image:
    width = max(12, min(W, int(width)))
    active_font = font or load_system_font(size=40)
    try:
        measured_w = int(math.ceil(active_font.getlength(text))) + 32
    except (AttributeError, TypeError):
        measured_w = W * 2
    scratch_w = max(W * 2, measured_w)
    tmp = Image.new("L", (scratch_w, H * 2), 255)
    ImageDraw.Draw(tmp).text((6, 6), text, fill=0, font=active_font)
    trimmed = trim_ink(tmp).resize((width, H - 8))
    canvas_img = Image.new("L", (W, H), 255)
    canvas_img.paste(trimmed, (0, 4))
    return canvas_img


def place_on_canvas(image: Image.Image) -> tuple[Image.Image, int]:
    trimmed = trim_ink(image)
    if trimmed.width > W or trimmed.height > H:
        new_w = min(W, trimmed.width)
        new_h = min(H, trimmed.height)
        trimmed = trimmed.resize((new_w, new_h), Image.Resampling.BICUBIC)
    canvas_img = Image.new("L", (W, H), 255)
    top = max(0, (H - trimmed.height) // 2)
    canvas_img.paste(trimmed, (0, top))
    return canvas_img, trimmed.width


def sincos_1d(pos: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=pos.device) / half)
    angles = pos[:, None] * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def temb(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=timesteps.device) / half)
    angles = timesteps[:, None].float() * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class Blk(nn.Module):
    def __init__(self, ci: int, co: int, td: int) -> None:
        super().__init__()
        self.c1 = nn.Conv2d(ci, co, 3, 1, 1)
        self.c2 = nn.Conv2d(co, co, 3, 1, 1)
        self.n1 = nn.GroupNorm(8, co)
        self.n2 = nn.GroupNorm(8, co)
        self.t = nn.Linear(td, co)
        self.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x: torch.Tensor, te: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.n1(self.c1(x)))
        h = h + self.t(te)[..., None, None]
        h = F.silu(self.n2(self.c2(h)))
        return h + self.sk(x)


class XA(nn.Module):
    """Cross-attention with horizontal positional encoding and monotonic column->char bias."""

    def __init__(self, channels: int, dim: int, ds: int, heads: int = 6) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.n = nn.GroupNorm(8, channels)
        self.q = nn.Linear(channels, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.p = nn.Linear(dim, channels)
        nn.init.zeros_(self.p.weight)
        nn.init.zeros_(self.p.bias)
        self.heads = heads
        self.dh = dim // heads
        self.ds = ds
        self.D = dim
        self.bias_scale = nn.Parameter(torch.tensor(0.3))

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, lens: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        device = x.device
        xf = self.n(x).reshape(b, c, h * w).permute(0, 2, 1)
        cols = (torch.arange(h * w, device=device) % w).float()
        q = self.q(xf) + sincos_1d(cols, self.D)[None]
        k = self.k(ctx)
        v = self.v(ctx)

        def split_heads(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.reshape(
                tensor.size(0), tensor.size(1), self.heads, self.dh
            ).permute(0, 2, 1, 3)

        qh, kh, vh = split_heads(q), split_heads(k), split_heads(v)
        scores = (qh @ kh.transpose(-1, -2)) / math.sqrt(self.dh)
        expected = cols * self.ds / PPC
        kidx = torch.arange(ctx.size(1), device=device).float()
        monotonic = -F.softplus(self.bias_scale) * (expected[:, None] - kidx[None]) ** 2
        scores = scores + monotonic[None, None]
        lens_clamped = lens.clamp(min=1)
        pad = torch.arange(ctx.size(1), device=device)[None, :] >= lens_clamped[:, None]
        scores = scores.masked_fill(pad[:, None, None, :], float("-inf"))
        out = (scores.softmax(-1) @ vh).permute(0, 2, 1, 3).reshape(b, h * w, self.D)
        return x + self.p(out).permute(0, 2, 1).reshape(b, c, h, w)


class UNet(nn.Module):
    def __init__(
        self,
        vocab_size: int | None = None,
        td: int = 192,
        ch: tuple[int, int, int] = (96, 192, 384),
    ) -> None:
        super().__init__()
        if vocab_size is None:
            vocab_size = len(load_charset()) + 1
        self.td = td
        self.tm = nn.Sequential(nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td))
        self.emb = nn.Embedding(vocab_size, D)
        self.pos = nn.Parameter(torch.randn(L, D) * 0.02)
        self.enc = nn.TransformerEncoderLayer(D, 6, D * 4, batch_first=True, norm_first=True)
        self.inp = nn.Conv2d(2, ch[0], 3, 1, 1)
        self.d1 = Blk(ch[0], ch[0], td)
        self.d2 = Blk(ch[0], ch[1], td)
        self.d3 = Blk(ch[1], ch[2], td)
        self.mid = Blk(ch[2], ch[2], td)
        self.xam = XA(ch[2], D, ds=8)
        self.u3 = Blk(ch[2] + ch[2], ch[1], td)
        self.xa3 = XA(ch[1], D, ds=4)
        self.u2 = Blk(ch[1] + ch[1], ch[0], td)
        self.u1 = Blk(ch[0] + ch[0], ch[0], td)
        self.out = nn.Conv2d(ch[0], 1, 3, 1, 1)
        self.pool = nn.AvgPool2d(2)

    def forward(
        self,
        x: torch.Tensor,
        co: torch.Tensor,
        ids: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        seq_len = ids.size(1)
        if seq_len > L:
            raise ValueError(f"Sequence length {seq_len} exceeds maximum {L}")
        te = self.tm(temb(t, self.td))
        ctx = self.enc(self.emb(ids) + self.pos[:seq_len][None])
        lens = (ids != 0).sum(dim=1)
        x_in = torch.cat([x, co], dim=1)
        e0 = self.inp(x_in)
        e1 = self.d1(e0, te)
        e2 = self.d2(self.pool(e1), te)
        e3 = self.d3(self.pool(e2), te)
        m = self.xam(self.mid(self.pool(e3), te), ctx, lens)
        u = F.interpolate(m, scale_factor=2, mode="nearest")
        u = self.xa3(self.u3(torch.cat([u, e3], dim=1), te), ctx, lens)
        u = F.interpolate(u, scale_factor=2, mode="nearest")
        u = self.u2(torch.cat([u, e2], dim=1), te)
        u = F.interpolate(u, scale_factor=2, mode="nearest")
        u = self.u1(torch.cat([u, e1], dim=1), te)
        return self.out(u)


@dataclass(frozen=True)
class DiffusionSchedule:
    betas: torch.Tensor
    alpha: torch.Tensor
    abar: torch.Tensor


def make_cosine_schedule(
    timesteps: int = T,
    device: torch.device | str = "cpu",
) -> DiffusionSchedule:
    if timesteps < 1:
        raise ValueError(f"timesteps must be >= 1, got {timesteps}")
    bt = torch.linspace(0, timesteps, timesteps + 1) / timesteps
    ac = torch.cos((bt + 0.008) / 1.008 * math.pi / 2) ** 2
    ac = ac / ac[0]
    betas = torch.clip(1 - ac[1:] / ac[:-1], 1e-4, 0.999).to(device)
    alpha = (1 - betas).to(device)
    abar = torch.cumprod(alpha, dim=0).to(device)
    return DiffusionSchedule(betas=betas, alpha=alpha, abar=abar)


def qsample(
    x0: torch.Tensor,
    t: torch.Tensor,
    noise: torch.Tensor,
    abar: torch.Tensor,
) -> torch.Tensor:
    return (abar[t] ** 0.5)[:, None, None, None] * x0 + (
        (1 - abar[t]) ** 0.5
    )[:, None, None, None] * noise


def load_checkpoint(
    path: Path | str,
    device: torch.device | str = "auto",
    td: int = 192,
    ch: tuple[int, int, int] = (96, 192, 384),
) -> tuple[UNet, list[str], dict[str, int]]:
    target_device = device if isinstance(device, torch.device) else get_device(device)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Expected checkpoint dict in {path}, got {type(checkpoint).__name__}")
    chars = checkpoint.get("chars") or load_charset()
    if not isinstance(chars, list) or not all(isinstance(c, str) for c in chars):
        raise ValueError(f"Invalid 'chars' entry in checkpoint {path}")
    state = checkpoint["e"] if "e" in checkpoint else checkpoint
    if not isinstance(state, dict):
        raise ValueError(f"Invalid model state_dict in checkpoint {path}")
    c2i, vocab_size = build_vocab(chars)
    model = UNet(vocab_size=vocab_size, td=td, ch=ch).to(target_device)
    model.load_state_dict(state)
    return model, chars, c2i

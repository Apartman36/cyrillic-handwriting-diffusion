"""CPU smoke tests for the v9 Cyrillic diffusion UNet and deterministic DDIM sampler."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from cyrillic_handwriting.generate_words import generate_masks  # noqa: E402
from cyrillic_handwriting.model import (  # noqa: E402
    H,
    L,
    T,
    UNet,
    W,
    build_vocab,
    encode_text,
    load_charset,
    make_cosine_schedule,
    qsample,
    render_content,
)


def test_charset_encoding_and_content_rendering() -> None:
    chars = load_charset()
    c2i, vocab_size = build_vocab(chars)
    assert vocab_size == len(chars) + 1
    encoded = encode_text("тетрадь", c2i)
    assert len(encoded) == L
    assert all(idx > 0 for idx in encoded[:7])
    assert all(idx == 0 for idx in encoded[7:])

    img = render_content("тетрадь", 130)
    assert img.size == (W, H)
    assert img.mode == "L"


def test_unet_forward_and_ddim_smoke_cpu() -> None:
    chars = load_charset()
    c2i, vocab_size = build_vocab(chars)
    model = UNet(vocab_size=vocab_size, td=64, ch=(16, 32, 64)).eval()

    schedule = make_cosine_schedule(T, device="cpu")
    x0 = torch.zeros(1, 1, H, W)
    co = torch.zeros(1, 1, H, W)
    ids = torch.tensor([encode_text("слово", c2i)], dtype=torch.long)
    t = torch.tensor([10], dtype=torch.long)
    noisy = qsample(x0, t, torch.randn_like(x0), schedule.abar)

    with torch.no_grad():
        pred = model(noisy, co, ids, t)
    assert pred.shape == (1, 1, H, W)

    masks = generate_masks(
        model,
        ["слово"],
        c2i=c2i,
        steps=2,
        guidance=1.5,
        seed=7,
        device="cpu",
        ancestral=False,
    )
    assert len(masks) == 1
    assert masks[0].size == (W, H)
    assert masks[0].mode == "L"

"""CPU smoke and unit tests for the v9 UNet, DDIM sampler, and comparison sheet."""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

torch = pytest.importorskip("torch")

from cyrillic_handwriting.compare_checkpoints import compose_comparison_sheet  # noqa: E402
from cyrillic_handwriting.generate_words import generate_masks  # noqa: E402
from cyrillic_handwriting.model import (  # noqa: E402
    H,
    L,
    T,
    UNet,
    W,
    build_vocab,
    encode_text,
    get_device,
    load_charset,
    load_checkpoint,
    make_cosine_schedule,
    place_on_canvas,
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

    wide = render_content("ЩЩЩЩЩЩЩЩЩЩЩЩЩЩЩЩ", W)
    assert wide.size == (W, H)
    assert wide.mode == "L"


def test_place_on_canvas_clamps_oversized_dimensions() -> None:
    oversized = Image.new("L", (400, 120), 255)
    ImageDraw.Draw(oversized).rectangle((10, 10, 390, 110), fill=20)
    canvas, natural_w = place_on_canvas(oversized)
    assert canvas.size == (W, H)
    assert natural_w == W


def test_schedule_and_device_validation() -> None:
    with pytest.raises(ValueError, match="timesteps"):
        make_cosine_schedule(0)
    with pytest.raises(ValueError, match="Unsupported device"):
        get_device("tpu")
    assert get_device("cpu") == torch.device("cpu")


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

    # Empty input returns empty list without crashing
    assert generate_masks(model, [], c2i=c2i, steps=2, device="cpu") == []

    # Invalid parameters raise ValueError
    with pytest.raises(ValueError, match="steps"):
        generate_masks(model, ["слово"], c2i=c2i, steps=0, device="cpu")
    with pytest.raises(ValueError, match="guidance"):
        generate_masks(model, ["слово"], c2i=c2i, steps=2, guidance=-1.0, device="cpu")

    # CPU generation should not emit CUDA autocast warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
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
    cuda_warnings = [w for w in caught if "CUDA is not available" in str(w.message)]
    assert not cuda_warnings
    assert len(masks) == 1
    assert masks[0].size == (W, H)
    assert masks[0].mode == "L"


def test_load_checkpoint_roundtrip_and_validation(tmp_path: Path) -> None:
    chars = ["а", "б", "в"]
    _, vocab_size = build_vocab(chars)
    tiny = UNet(vocab_size=vocab_size, td=32, ch=(8, 16, 32)).eval()

    ckpt_path = tmp_path / "tiny.pt"
    torch.save(
        {"e": {k: v.half() for k, v in tiny.state_dict().items()}, "chars": chars},
        ckpt_path,
    )
    loaded, loaded_chars, loaded_c2i = load_checkpoint(
        ckpt_path, device="cpu", td=32, ch=(8, 16, 32)
    )
    assert loaded_chars == chars
    assert loaded_c2i == {"а": 1, "б": 2, "в": 3}
    assert isinstance(loaded, UNet)

    bad_path = tmp_path / "bad.pt"
    torch.save([1, 2, 3], bad_path)
    with pytest.raises(ValueError, match="Expected checkpoint dict"):
        load_checkpoint(bad_path, device="cpu", td=32, ch=(8, 16, 32))


def test_compose_comparison_sheet_layout_and_validation() -> None:
    mask_a = Image.new("L", (W, H), 0)
    mask_b = Image.new("L", (W, H), 255)
    sheet = compose_comparison_sheet(
        ["зима", "снег"],
        label_a="Base",
        label_b="Tuned",
        masks_a=[mask_a, mask_a],
        masks_b=[mask_b, mask_b],
    )
    assert sheet.mode == "RGB"
    assert sheet.size == (810, 52 + 84 * 2)

    with pytest.raises(ValueError, match="empty"):
        compose_comparison_sheet([], "A", "B", [], [])
    with pytest.raises(ValueError, match="length"):
        compose_comparison_sheet(["зима"], "A", "B", [mask_a], [])

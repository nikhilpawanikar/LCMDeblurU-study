"""Padding for full-frame inference at every real DVD frame size."""

import pytest

from utils.padding import crop_back, pad_to_multiple, required_multiple

torch = pytest.importorskip("torch")

DVD_SIZES = [(720, 1280), (1080, 1920), (1280, 720)]  # (H, W): landscape, full HD, portrait


@pytest.mark.parametrize("hw", DVD_SIZES)
@pytest.mark.parametrize("levels", [1, 2, 3, 4, 5])
def test_pad_then_crop_back_is_exact_and_divisible(hw, levels):
    m = required_multiple(levels)
    x = torch.rand(1, 3, *hw)
    p, size = pad_to_multiple(x, m)
    assert size == hw
    assert p.shape[-2] % m == 0 and p.shape[-1] % m == 0
    assert p.shape[-2] - hw[0] < m and p.shape[-1] - hw[1] < m
    assert torch.equal(p[..., :hw[0], :hw[1]], x)  # original pixels untouched
    assert torch.equal(crop_back(p, size), x)


def test_1080_needs_padding_only_from_16():
    x = torch.rand(1, 3, 1080, 1920)
    assert pad_to_multiple(x, 8)[0].shape[-2:] == (1080, 1920)
    assert pad_to_multiple(x, 16)[0].shape[-2:] == (1088, 1920)
    assert pad_to_multiple(x, 32)[0].shape[-2:] == (1088, 1920)
    portrait = torch.rand(1, 3, 1280, 720)
    assert pad_to_multiple(portrait, 32)[0].shape[-2:] == (1280, 736)


def test_padding_is_reflection():
    x = torch.arange(1 * 1 * 5 * 6, dtype=torch.float32).reshape(1, 1, 5, 6)
    p, _ = pad_to_multiple(x, 4)
    assert p.shape[-2:] == (8, 8)
    # reflection mirrors around the last row/column without repeating it:
    # padded row 5 = row 3, row 6 = row 2; padded column 6 = column 4, column 7 = column 3
    assert torch.equal(p[0, 0, 5, :6], x[0, 0, 3]) and torch.equal(p[0, 0, 6, :6], x[0, 0, 2])
    assert torch.equal(p[0, 0, :5, 6], x[0, 0, :, 4]) and torch.equal(p[0, 0, :5, 7], x[0, 0, :, 3])


def test_bad_inputs():
    with pytest.raises(ValueError):
        required_multiple(-1)
    with pytest.raises(ValueError):
        crop_back(torch.rand(1, 3, 10, 10), (11, 10))

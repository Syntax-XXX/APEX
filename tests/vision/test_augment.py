"""Spezifikation Bild-Verfremdung (fuer Uebertragbarkeit auf andere Spiele). Nie spiegeln (Lenkung!)."""
import pytest
import torch
from vision import augment


def batch(B=4, K=3, H=64, W=128):
    return torch.rand(B, 3 * K, H, W, generator=torch.Generator().manual_seed(0))


def test_shape_range_dtype():
    x = batch()
    y = augment.augment(x, torch.Generator().manual_seed(1))
    assert y.shape == x.shape and y.dtype == torch.float32
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0


def test_input_not_modified():
    x = batch(); x0 = x.clone()
    augment.augment(x, torch.Generator().manual_seed(1))
    assert torch.equal(x, x0)


def test_deterministic():
    x = batch()
    a = augment.augment(x, torch.Generator().manual_seed(5))
    b = augment.augment(x, torch.Generator().manual_seed(5))
    assert torch.equal(a, b)


def test_changes_image():
    x = batch()
    y = augment.augment(x, torch.Generator().manual_seed(2))
    assert float((y - x).abs().mean()) > 0.01


def test_same_transform_for_all_frames_of_a_sample():
    one = torch.rand(2, 3, 64, 128, generator=torch.Generator().manual_seed(7))
    x = one.repeat(1, 3, 1, 1)
    y = augment.augment(x, torch.Generator().manual_seed(3), noise=0.0)
    assert torch.allclose(y[:, 0:3], y[:, 3:6]) and torch.allclose(y[:, 0:3], y[:, 6:9])


def test_samples_get_different_transforms():
    one = torch.rand(1, 9, 64, 128, generator=torch.Generator().manual_seed(8))
    x = one.repeat(2, 1, 1, 1)
    y = augment.augment(x, torch.Generator().manual_seed(4))
    assert not torch.allclose(y[0], y[1])


def test_no_horizontal_flip():
    x = torch.zeros(8, 3, 64, 128)
    x[:, :, :, 64:] = 1.0
    y = augment.augment(x, torch.Generator().manual_seed(9), noise=0.0)
    assert bool((y[:, :, :, 100:].mean(dim=(1, 2, 3)) > y[:, :, :, :28].mean(dim=(1, 2, 3))).all())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="keine GPU")
def test_cuda_input():
    x = batch().to("cuda")
    y = augment.augment(x, torch.Generator().manual_seed(1))
    assert y.device.type == "cuda" and y.shape == x.shape

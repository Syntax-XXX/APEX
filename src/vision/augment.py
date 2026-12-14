"""Image augmentation utilities for APEX Vision.

The :func:`augment` function implements the augmentation pipeline described
in the specification.  All random parameters are generated on the CPU so
that the same :class:`torch.Generator` produces deterministic results on
any device.  The input tensor is **not** modified – a new tensor is
returned.

The implementation follows the order given in the tests:

1.  Brightness scaling
2.  Contrast scaling around per‑sample mean
3.  Per‑channel colour gain (same for all frames in a sample)
4.  Integer translation with replicate padding
5.  Optional 3×3 box blur
6.  Gaussian noise
7.  Clamp to ``[0, 1]`` and cast to :class:`torch.float32`
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["augment"]


def augment(
    x: torch.Tensor,
    gen: torch.Generator | None = None,
    noise: float = 0.015,
    max_shift: int = 4,
) -> torch.Tensor:
    """Apply data‑augmentation to a batch of stacked RGB frames.

    Parameters
    ----------
    x:
        Tensor of shape ``(B, 3*K, H, W)`` with values in ``[0, 1]``.  The
        channel order is ``[R0, G0, B0, R1, G1, B1, ...]``.
    gen:
        Optional :class:`torch.Generator`.  If ``None`` the default
        generator is used.  All random numbers are generated on the CPU
        (via ``torch.rand``/``torch.randint``) and then moved to
        ``x.device`` to keep deterministic behaviour across devices.
    noise:
        Standard deviation of per‑pixel Gaussian noise.  Set to ``0`` to
        skip the step.
    max_shift:
        Maximum absolute shift in pixels for translation.

    Returns
    -------
    torch.Tensor
        New tensor of the same shape and device as ``x`` containing the
        augmented images.
    """

    if x.dtype not in (torch.float32, torch.float64):
        x = x.to(torch.float32)

    B, C, H, W = x.shape
    assert C % 3 == 0, "Channel dimension must be a multiple of 3 (RGB frames)"
    K = C // 3

    # Work on a copy – the input must not be modified.
    y = x.clone()

    # ------------------------------
    # 1. Brightness factor
    # ------------------------------
    brightness = 0.75 + 0.5 * torch.rand(B, dtype=y.dtype, generator=gen)
    brightness = brightness.to(y.device).view(B, 1, 1, 1)
    y = y * brightness

    # ------------------------------
    # 2. Contrast factor
    # ------------------------------
    mean = y.mean(dim=(1, 2, 3), keepdim=True)
    contrast = 0.75 + 0.5 * torch.rand(B, dtype=y.dtype, generator=gen)
    contrast = contrast.to(y.device).view(B, 1, 1, 1)
    y = (y - mean) * contrast + mean

    # ------------------------------
    # 3. Colour gain per RGB channel
    # ------------------------------
    y = y.view(B, K, 3, H, W)
    colour_gains = 0.92 + 0.16 * torch.rand(B, 3, dtype=y.dtype, generator=gen)
    colour_gains = colour_gains.to(y.device).view(B, 1, 3, 1, 1)
    y = y * colour_gains
    y = y.view(B, C, H, W)

    # ------------------------------
    # 4. Integer translation
    # ------------------------------
    if max_shift > 0:
        shifts = torch.randint(-max_shift, max_shift + 1, (B, 2), generator=gen)
        shifts = shifts.to(y.device)
        padded = F.pad(y, pad=(max_shift, max_shift, max_shift, max_shift), mode="replicate")
        cropped = torch.empty_like(y)
        for i in range(B):
            dx, dy = shifts[i]
            start_y = max_shift + dy
            start_x = max_shift + dx
            cropped[i] = padded[i, :, start_y : start_y + H, start_x : start_x + W]
        y = cropped

    # ------------------------------
    # 5. Optional 3×3 box blur
    # ------------------------------
    prob = torch.rand(B, generator=gen)
    mask = prob < 0.2
    if mask.any():
        blurred = F.avg_pool2d(y, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        y[mask] = blurred[mask]

    # ------------------------------
    # 6. Gaussian noise
    # ------------------------------
    if noise != 0.0:
        # Generate noise on CPU with the generator, then move to device.
        noise_tensor = torch.randn(B, C, H, W, dtype=y.dtype, generator=gen) * float(noise)
        noise_tensor = noise_tensor.to(y.device)
        y = y + noise_tensor

    # ------------------------------
    # 7. Clamp and cast to float32
    # ------------------------------
    y = y.clamp(0.0, 1.0).to(torch.float32)

    return y

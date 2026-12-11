"""Batched augmentation on the GPU, realistic for OCT (plan section 4.3).

Input: uint8 tensor (B, 1, 192, 192) already on the training device.
Output: normalised float tensor (B, 1, out_size, out_size).

Geometry (one grid_sample per batch): random resized crop (scale 0.7-1.0, mild
aspect change), horizontal flip (left/right eyes mirror each other), small
rotation (+-8 deg). No vertical flips and no large rotations: retinal layers
have a fixed orientation.
Intensity: gamma, contrast, brightness, speckle (multiplicative) noise,
Gaussian noise, light blur.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F


@dataclass
class AugConfig:
    out_size: int = 160
    scale: tuple[float, float] = (0.7, 1.0)
    ratio: tuple[float, float] = (0.85, 1.18)   # width/height of the crop
    hflip_p: float = 0.5
    max_rotate_deg: float = 8.0
    gamma: tuple[float, float] = (0.75, 1.35)
    contrast: tuple[float, float] = (0.8, 1.2)
    brightness: float = 0.08                    # additive, on [0, 1] intensities
    speckle_p: float = 0.5
    speckle_sigma: tuple[float, float] = (0.03, 0.15)
    noise_p: float = 0.3
    noise_sigma: tuple[float, float] = (0.005, 0.03)
    blur_p: float = 0.2
    blur_sigma: tuple[float, float] = (0.4, 1.0)

    def to_dict(self) -> dict:
        return asdict(self)


def _uniform(b: int, lo: float, hi: float, device) -> torch.Tensor:
    return torch.empty(b, device=device).uniform_(lo, hi)


def _affine_params(b: int, cfg: AugConfig, device) -> torch.Tensor:
    """Per-sample 2x3 matrices mapping output coords [-1,1] to input coords."""
    area = _uniform(b, *cfg.scale, device)
    log_r = _uniform(b, math.log(cfg.ratio[0]), math.log(cfg.ratio[1]), device)
    r = torch.exp(log_r)
    w = torch.sqrt(area * r).clamp(max=1.0)      # crop width as a fraction of the image
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(b, device=device) * 2 - 1) * (1 - w)
    cy = (torch.rand(b, device=device) * 2 - 1) * (1 - h)
    flip = torch.where(torch.rand(b, device=device) < cfg.hflip_p, -1.0, 1.0)
    ang = _uniform(b, -cfg.max_rotate_deg, cfg.max_rotate_deg, device) * math.pi / 180
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.zeros(b, 2, 3, device=device)
    # input = c + R(ang) @ diag(w * flip, h) @ output
    theta[:, 0, 0] = cos * w * flip
    theta[:, 0, 1] = -sin * h
    theta[:, 1, 0] = sin * w * flip
    theta[:, 1, 1] = cos * h
    theta[:, 0, 2] = cx
    theta[:, 1, 2] = cy
    return theta


def _gaussian_blur(x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """Per-sample Gaussian blur (5x5 separable kernel), x: (B, 1, H, W)."""
    b = x.shape[0]
    k = torch.arange(-2, 3, device=x.device, dtype=x.dtype)
    kern = torch.exp(-(k[None] ** 2) / (2 * sigma[:, None] ** 2))
    kern = kern / kern.sum(dim=1, keepdim=True)                    # (B, 5)
    y = x.reshape(1, b, *x.shape[2:])
    y = F.conv2d(F.pad(y, (2, 2, 0, 0), mode="replicate"), kern[:, None, None, :], groups=b)
    y = F.conv2d(F.pad(y, (0, 0, 2, 2), mode="replicate"), kern[:, None, :, None], groups=b)
    return y.reshape_as(x)


def _where_p(b: int, p: float, device) -> torch.Tensor:
    return (torch.rand(b, device=device) < p).float().view(b, 1, 1, 1)


def augment_batch(x_u8: torch.Tensor, cfg: AugConfig, mean: float, std: float) -> torch.Tensor:
    """uint8 (B,1,H,W) -> augmented, normalised float32 (B,1,out,out)."""
    b, dev = x_u8.shape[0], x_u8.device
    x = x_u8.float().div_(255.0)

    theta = _affine_params(b, cfg, dev)
    grid = F.affine_grid(theta, (b, 1, cfg.out_size, cfg.out_size), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    v = lambda lo_hi: _uniform(b, *lo_hi, dev).view(b, 1, 1, 1)  # noqa: E731
    x = x.clamp(1e-6, 1.0).pow(v(cfg.gamma))
    m = x.mean(dim=(2, 3), keepdim=True)
    x = (x - m) * v(cfg.contrast) + m
    x = x + v((-cfg.brightness, cfg.brightness))

    sp = _where_p(b, cfg.speckle_p, dev) * v(cfg.speckle_sigma)
    x = x * (1 + sp * torch.randn_like(x))
    gn = _where_p(b, cfg.noise_p, dev) * v(cfg.noise_sigma)
    x = x + gn * torch.randn_like(x)

    if cfg.blur_p > 0:
        do_blur = torch.rand(b, device=dev) < cfg.blur_p
        if do_blur.any():
            idx = do_blur.nonzero(as_tuple=True)[0]
            x[idx] = _gaussian_blur(x[idx], _uniform(len(idx), *cfg.blur_sigma, dev))

    x = x.clamp_(0.0, 1.0)
    return (x - mean) / std


def eval_transform(x_u8: torch.Tensor, size: int, mean: float, std: float) -> torch.Tensor:
    """uint8 (B,1,192,192) -> normalised float (B,1,size,size), whole scan, no augmentation.

    Used for validation, test and the web app.
    """
    x = x_u8.float().div_(255.0)
    if x.shape[-1] != size or x.shape[-2] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)
    return (x - mean) / std

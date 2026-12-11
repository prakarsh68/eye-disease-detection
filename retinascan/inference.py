"""Batched prediction, shared by training (validation), evaluation and the web app."""
from __future__ import annotations

import numpy as np
import torch

from .augment import eval_transform


def autocast(device: torch.device | str, enabled: bool = True):
    dev = torch.device(device)
    return torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=enabled and dev.type == "cuda")


@torch.no_grad()
def predict_logits(
    model: torch.nn.Module,
    images_u8: np.ndarray | torch.Tensor,
    size: int,
    mean: float,
    std: float,
    tta_flip: bool = False,
    batch_size: int = 256,
    device: torch.device | str | None = None,
    amp: bool = True,
) -> np.ndarray:
    """Logits (N, num_classes) for uint8 scans of shape (N, H, W) or (N, 1, H, W).

    With tta_flip, logits of the scan and its horizontal mirror are averaged.
    """
    device = torch.device(device) if device is not None else next(model.parameters()).device
    was_training = model.training
    model.eval()
    if isinstance(images_u8, np.ndarray):
        images_u8 = torch.from_numpy(np.ascontiguousarray(images_u8))
    if images_u8.ndim == 3:
        images_u8 = images_u8.unsqueeze(1)
    out = []
    for i in range(0, len(images_u8), batch_size):
        xb = images_u8[i : i + batch_size].to(device, non_blocking=True)
        x = eval_transform(xb, size, mean, std).contiguous(memory_format=torch.channels_last)
        with autocast(device, amp):
            logits = model(x).float()
            if tta_flip:
                logits = (logits + model(torch.flip(x, dims=[3])).float()) / 2
        out.append(logits.cpu())
    model.train(was_training)
    return torch.cat(out).numpy() if out else np.zeros((0, 0), dtype=np.float32)


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

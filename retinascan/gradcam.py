"""Grad-CAM for any model with forward_features()/head() (shared with the web app)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def gradcam(model: torch.nn.Module, x: torch.Tensor, class_idx: int | list[int] | torch.Tensor | None = None,
            out_size: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAM heatmaps for a batch.

    x: normalised input (B, C, H, W). class_idx: one class for all, one per sample,
    or None for each sample's predicted class. Returns (cams (B, S, S) in [0, 1],
    logits (B, K)) where S = out_size or the input size. Runs in float32 with the
    model in eval mode; samples don't interact (BatchNorm uses running stats).
    """
    was_training = model.training
    model.eval()
    x = x.float()
    with torch.no_grad():  # gradients are only needed from the feature map onwards
        feats = model.forward_features(x)
    with torch.enable_grad():
        feats = feats.float().requires_grad_(True)
        logits = model.head(feats)
        b = x.shape[0]
        if class_idx is None:
            cls = logits.argmax(1)
        elif isinstance(class_idx, int):
            cls = torch.full((b,), class_idx, device=x.device, dtype=torch.long)
        else:
            cls = torch.as_tensor(class_idx, device=x.device, dtype=torch.long)
        score = logits.gather(1, cls[:, None]).sum()
        (grad,) = torch.autograd.grad(score, feats)
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats.detach()).sum(1, keepdim=True))
    size = out_size or x.shape[-1]
    cam = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)[:, 0]
    flat = cam.flatten(1)
    lo, hi = flat.min(1, keepdim=True)[0], flat.max(1, keepdim=True)[0]
    cam = ((flat - lo) / (hi - lo).clamp(min=1e-8)).view_as(cam)
    model.train(was_training)
    return cam.cpu().numpy(), logits.detach().float().cpu().numpy()


def overlay(gray_u8: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """RGB uint8 image: grayscale scan with a jet-coloured heatmap on top."""
    import matplotlib

    if cam.shape != gray_u8.shape:
        cam = np.asarray(
            torch.nn.functional.interpolate(torch.from_numpy(cam)[None, None], size=gray_u8.shape,
                                            mode="bilinear", align_corners=False)[0, 0]
        )
    heat = matplotlib.colormaps["jet"](cam)[..., :3]
    base = np.repeat(gray_u8[..., None] / 255.0, 3, axis=2)
    out = (1 - alpha * cam[..., None]) * base + alpha * cam[..., None] * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def border_mass(cam: np.ndarray, gray_u8: np.ndarray, frame: float = 0.08,
                white: int = 247, black: int = 8) -> dict:
    """Shortcut-learning check: share of the heatmap on the outer frame and on padding pixels."""
    if cam.shape != gray_u8.shape:
        raise ValueError("cam and image must have the same shape")
    h, w = cam.shape
    fh, fw = max(1, int(frame * h)), max(1, int(frame * w))
    mask = np.zeros_like(cam, dtype=bool)
    mask[:fh], mask[-fh:], mask[:, :fw], mask[:, -fw:] = True, True, True, True
    total = cam.sum() + 1e-8
    return {
        "frame": float(cam[mask].sum() / total),
        "frame_area": float(mask.mean()),
        "white_padding": float(cam[gray_u8 >= white].sum() / total),
        "white_area": float((gray_u8 >= white).mean()),
        "black": float(cam[gray_u8 <= black].sum() / total),
        "black_area": float((gray_u8 <= black).mean()),
    }


def cams_for_images(model: torch.nn.Module, images_u8: np.ndarray, size: int, mean: float, std: float,
                    class_idx=None, batch_size: int = 32, out_size: int = 192, device=None) -> tuple[np.ndarray, np.ndarray]:
    """Grad-CAMs (N, out_size, out_size) and logits for uint8 scans (N, H, W)."""
    from .augment import eval_transform

    device = device or next(model.parameters()).device
    cams, logits = [], []
    for i in range(0, len(images_u8), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(images_u8[i:i + batch_size]))[:, None].to(device)
        x = eval_transform(xb, size, mean, std)
        ci = class_idx if (class_idx is None or isinstance(class_idx, int)) else class_idx[i:i + batch_size]
        c, lg = gradcam(model, x, ci, out_size=out_size)
        cams.append(c), logits.append(lg)
    return np.concatenate(cams), np.concatenate(logits)


def audit(cams: np.ndarray, images_u8: np.ndarray, labels: np.ndarray, classes: list[str]) -> "pd.DataFrame":
    """Mean share of Grad-CAM mass on the frame / white padding / black pixels, per true class.

    Compare each share with the share of the image area it covers: a share far
    above its area means the model looks at borders or padding (shortcut learning).
    """
    import pandas as pd

    rows = []
    for cam, img, y in zip(cams, images_u8, labels):
        rows.append({"class": classes[y], **border_mass(cam, img)})
    df = pd.DataFrame(rows)
    return df.groupby("class").mean().reindex(classes).round(3)


def grid_figure(images_u8: np.ndarray, cams: np.ndarray, titles: list[str], ncols: int = 4, alpha: float = 0.45):
    import matplotlib.pyplot as plt

    n = len(images_u8)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols * 2, figsize=(ncols * 4.4, nrows * 2.3), squeeze=False)
    for i in range(nrows * ncols):
        r, c = divmod(i, ncols)
        a0, a1 = axes[r, 2 * c], axes[r, 2 * c + 1]
        a0.axis("off"); a1.axis("off")
        if i < n:
            a0.imshow(images_u8[i], cmap="gray", vmin=0, vmax=255)
            a1.imshow(overlay(images_u8[i], cams[i], alpha))
            a0.set_title(titles[i], fontsize=8, loc="left")
    fig.tight_layout()
    return fig

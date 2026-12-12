"""Model registry and prediction logic for the RetinaScan app.

Every folder in models/ that contains a model.pt export is loaded (Phase B adds
more folders; nothing here changes). Preprocessing is retinascan.preprocess,
the same code that built the training cache.
"""
from __future__ import annotations

import base64
import io
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from retinascan import config as C
from retinascan.augment import eval_transform
from retinascan.export import load_export
from retinascan.gradcam import gradcam
from retinascan.preprocess import crop_uniform_borders, open_scan, scan_to_array

# "Uncertain" rule (plan 7.2): top probability below 70% or top two within 15 points.
UNCERTAIN_CONFIDENCE = 0.70
UNCERTAIN_MARGIN = 0.15
# "Doesn't look like an OCT scan": a basic check, not a guarantee.
MAX_COLOURFULNESS = 12.0       # mean |R-G|,|G-B|,|R-B| on 0-255; OCT B-scans are grayscale
ASPECT_RANGE = (0.6, 4.5)      # width / height
MEAN_RANGE = (0.03, 0.55)      # mean intensity of the 192x192 scan, 0-1
MIN_DARK_FRACTION = 0.20       # OCT scans have large dark areas (vitreous, choroid)
VERY_LOW_CONFIDENCE = 0.40
DISPLAY_WIDTH = 512


@dataclass
class LoadedModel:
    key: str
    folder: Path
    model: torch.nn.Module
    record: dict
    lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def public(self) -> dict:
        r = self.record
        return {"key": self.key, "model_name": r["model_name"], "arch": r["arch"], "pretrained": r["pretrained"],
                "eval_size": r["eval_size"], "tta": r["tta"], "num_params": r["num_params"]}


class Registry:
    def __init__(self, models_dir: Path, device: str = "cpu"):
        self.models_dir = Path(models_dir)
        self.device = device
        self.models: dict[str, LoadedModel] = {}
        self.reload()

    def reload(self) -> None:
        found = {}
        if self.models_dir.exists():
            for d in sorted(self.models_dir.iterdir()):
                if (d / "model.pt").exists():
                    model, record = load_export(d, device=self.device)
                    found[d.name] = LoadedModel(d.name, d, model, record)
        # our own model first
        self.models = dict(sorted(found.items(), key=lambda kv: (kv[1].record.get("pretrained", False), kv[0])))

    def get(self, key: str | None) -> LoadedModel:
        if not self.models:
            raise LookupError(f"no exported model found in {self.models_dir}")
        if key is None or key == "":
            return next(iter(self.models.values()))
        if key not in self.models:
            raise KeyError(key)
        return self.models[key]


def condition_info() -> dict:
    """Educational texts: the package copy is the one people review and edit."""
    return json.loads((Path(C.__file__).parent / "condition_info.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------
# Image helpers
# ----------------------------------------------------------------------------

def _png_data_url(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _heat_rgba(cam: np.ndarray) -> np.ndarray:
    """Jet-coloured heatmap whose transparency follows the heat (cold = transparent)."""
    import matplotlib

    rgba = matplotlib.colormaps["jet"](cam)
    rgba[..., 3] = np.clip((cam - 0.2) / 0.6, 0, 1) ** 0.8  # weakest 20% fully transparent
    return (rgba * 255).astype(np.uint8)


def _resize(arr: np.ndarray, w: int, h: int) -> np.ndarray:
    t = torch.from_numpy(arr.astype(np.float32))[None, None]
    return torch.nn.functional.interpolate(t, size=(h, w), mode="bilinear", align_corners=False)[0, 0].numpy()


def image_checks(raw: Image.Image, scan192: np.ndarray) -> list[str]:
    """Reasons why an image may not be a retinal OCT B-scan (empty list = passes)."""
    reasons = []
    rgb = raw.convert("RGB")
    rgb.thumbnail((96, 96))
    a = np.asarray(rgb).astype(np.float32)
    colourful = (np.abs(a[..., 0] - a[..., 1]) + np.abs(a[..., 1] - a[..., 2]) + np.abs(a[..., 0] - a[..., 2])).mean() / 3
    if colourful > MAX_COLOURFULNESS:
        reasons.append("it is a colour image (OCT B-scans are grayscale)")
    w, h = raw.size
    if not ASPECT_RANGE[0] <= w / h <= ASPECT_RANGE[1]:
        reasons.append(f"its shape ({w}×{h}) is unusual for an OCT B-scan")
    x = scan192.astype(np.float32) / 255
    if not MEAN_RANGE[0] <= x.mean() <= MEAN_RANGE[1]:
        reasons.append("its overall brightness is unusual for an OCT B-scan")
    if (x < 0.25).mean() < MIN_DARK_FRACTION:
        reasons.append("it lacks the large dark areas typical of OCT B-scans")
    return reasons


# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------

def _probs(lm: LoadedModel, scans_u8: np.ndarray) -> np.ndarray:
    r = lm.record
    device = next(lm.model.parameters()).device
    x = torch.from_numpy(np.array(scans_u8, dtype=np.uint8, copy=True))[:, None].to(device)
    x = eval_transform(x, r["eval_size"], r["mean"], r["std"])
    with torch.no_grad():
        logits = lm.model(x)
        if r["tta"]:
            logits = (logits + lm.model(torch.flip(x, dims=[3]))) / 2
    z = logits.float().cpu().numpy() / r["temperature"]
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def triage(probs: np.ndarray, record: dict) -> dict:
    """Class, urgency and uncertainty for one probability vector."""
    classes = record["classes"]
    order = np.argsort(-probs)
    top, second = int(order[0]), int(order[1])
    urgent_idx = [classes.index(c) for c, u in record["urgency_of_class"].items() if u == "urgent"]
    p_urgent = float(probs[urgent_idx].sum())
    if p_urgent >= record["urgent_threshold"] or record["urgency_of_class"][classes[top]] == "urgent":
        urgency = "urgent"
    else:
        urgency = record["urgency_of_class"][classes[top]]
    confidence = float(probs[top])
    margin = float(probs[top] - probs[second])
    return {
        "predicted_class": classes[top],
        "confidence": confidence,
        "probabilities": {c: float(p) for c, p in zip(classes, probs)},
        "p_urgent": p_urgent,
        "urgent_threshold": record["urgent_threshold"],
        "urgency": urgency,
        "urgent_by_threshold_only": urgency == "urgent" and record["urgency_of_class"][classes[top]] != "urgent",
        "uncertain": confidence < UNCERTAIN_CONFIDENCE or margin < UNCERTAIN_MARGIN,
        "margin": margin,
    }


def predict_image(lm: LoadedModel, data: bytes, with_cam: bool = True) -> dict:
    t0 = time.perf_counter()
    raw = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    raw.load()
    gray = open_scan(raw)
    crop = bool(lm.record.get("crop_borders", False))
    scan192 = scan_to_array(gray, size=C.STORE_SIZE, crop_borders=crop)
    t_pre = time.perf_counter()
    with lm.lock:
        probs = _probs(lm, scan192[None])[0]
    t_model = time.perf_counter()
    out = triage(probs, lm.record)
    reasons = image_checks(raw, scan192)
    if out["confidence"] < VERY_LOW_CONFIDENCE:
        reasons.append("the model's confidence is very low")
    out["looks_like_oct"] = not reasons
    out["not_oct_reasons"] = reasons

    if with_cam:
        r = lm.record
        device = next(lm.model.parameters()).device
        x = eval_transform(torch.from_numpy(np.array(scan192, copy=True))[None, None].to(device), r["eval_size"], r["mean"], r["std"])
        with lm.lock:
            cams, _ = gradcam(lm.model, x.repeat(len(r["classes"]), 1, 1, 1), list(range(len(r["classes"]))),
                              out_size=C.STORE_SIZE)
        disp = np.asarray(gray)
        if crop:
            disp = crop_uniform_borders(disp)
        h, w = disp.shape
        dw = min(DISPLAY_WIDTH, w)
        dh = max(1, round(h * dw / w))
        disp_small = np.asarray(Image.fromarray(disp).resize((dw, dh), Image.BICUBIC))
        out["scan_png"] = _png_data_url(disp_small)
        out["heatmaps"] = {c: _png_data_url(_heat_rgba(np.clip(_resize(cams[i], dw, dh), 0, 1)))
                           for i, c in enumerate(r["classes"])}
    t_end = time.perf_counter()
    out["latency_ms"] = {"preprocess": (t_pre - t0) * 1000, "model": (t_model - t_pre) * 1000,
                         "total": (t_end - t0) * 1000}
    out["model"] = lm.key
    out["image_size"] = list(raw.size)
    return out


def predict_samples(lm: LoadedModel) -> dict:
    """Run the model on the export's unseen test scans (no Grad-CAM, batched)."""
    samples = json.loads((lm.folder / "samples" / "samples.json").read_text())
    crop = bool(lm.record.get("crop_borders", False))
    scans, raws = [], []
    for s in samples:
        data = (lm.folder / "samples" / s["file"]).read_bytes()
        raw = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
        raws.append(raw)
        scans.append(scan_to_array(open_scan(raw), size=C.STORE_SIZE, crop_borders=crop))
    t0 = time.perf_counter()
    with lm.lock:
        probs = _probs(lm, np.stack(scans))
    ms = (time.perf_counter() - t0) * 1000
    results = []
    for s, p, raw, sc in zip(samples, probs, raws, scans):
        t = triage(p, lm.record)
        reasons = image_checks(raw, sc)
        results.append({**s, **t, "correct": t["predicted_class"] == s["label"],
                        "urgency_correct": (t["urgency"] == "urgent") == (lm.record["urgency_of_class"][s["label"]] == "urgent"),
                        "looks_like_oct": not reasons, "not_oct_reasons": reasons,
                        "url": f"/files/{lm.key}/samples/{s['file']}"})
    n = len(results)
    return {"model": lm.key, "n": n, "accuracy": sum(r["correct"] for r in results) / max(1, n),
            "n_correct": sum(r["correct"] for r in results), "batch_ms": ms, "results": results}


def json_safe(o):
    """Recursively convert numpy types and NaN/inf to JSON-safe values."""
    if isinstance(o, dict):
        return {str(k): json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return f if np.isfinite(f) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o

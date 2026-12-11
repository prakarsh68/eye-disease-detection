"""Tiny synthetic OCT-like dataset with the Kermany folder layout.

Only for testing the pipeline and the app without the real 5 GB download.
The images are crude drawings (layered bands + speckle), not real scans.
It deliberately includes the awkward cases of the real data: multi-class
patients, duplicate files, a duplicate with conflicting labels, padding, mixed
widths and test patients that also appear in train.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .config import CLASSES


def _draw_scan(rng: np.random.Generator, cls: str, width: int, height: int = 496, pad_top: int = 0) -> np.ndarray:
    x = np.arange(width)
    yy = np.arange(height)[:, None]
    img = np.full((height, width), 20.0)
    base = height * 0.45 + 25 * np.sin(x / width * np.pi * rng.uniform(0.8, 1.2) + rng.uniform(-0.3, 0.3))
    # foveal dip in the middle
    base = base + 18 * np.exp(-((x - width / 2) ** 2) / (2 * (width / 14) ** 2))
    for k, (off, val, thick) in enumerate([(0, 170, 6), (22, 110, 14), (55, 140, 8), (80, 230, 7), (92, 120, 20)]):
        top = base + off
        if cls == "DRUSEN" and k >= 3:
            for c in rng.uniform(0.2, 0.8, size=3) * width:
                top = top - 14 * np.exp(-((x - c) ** 2) / (2 * (width / 60) ** 2))
        if cls == "CNV" and k >= 2:
            c = width * rng.uniform(0.4, 0.6)
            top = top - 35 * np.exp(-((x - c) ** 2) / (2 * (width / 18) ** 2)) + rng.normal(0, 3, width)
        img = np.where((yy >= top) & (yy < top + thick), val, img)
    if cls == "DME":
        for _ in range(rng.integers(2, 5)):
            cx, cy = rng.uniform(0.3, 0.7) * width, base[int(width / 2)] + rng.uniform(25, 60)
            r = rng.uniform(8, 18)
            img = np.where(((x[None, :] - cx) / (r * 1.6)) ** 2 + ((yy - cy) / r) ** 2 < 1, 15, img)
    img = img * rng.gamma(4.0, 0.25, size=img.shape)  # speckle
    img = np.clip(img, 0, 255)
    if pad_top:
        img[:pad_top] = 255
    return img.astype(np.uint8)


def make_synthetic_oct(
    out_dir: str | Path,
    patients_per_class: int = 12,
    images_per_patient: int = 3,
    seed: int = 0,
) -> Path:
    """Write <out_dir>/OCT2017/{train,val,test}/<CLASS>/<CLASS>-<pid>-<n>.jpeg and return that folder."""
    rng = np.random.default_rng(seed)
    # The Kaggle download names the folder "OCT2017 " (trailing space). Windows
    # cannot create such a folder, so the space is only added on other systems.
    root = Path(out_dir) / ("OCT2017" if os.name == "nt" else "OCT2017 ")
    if root.exists():
        shutil.rmtree(root)
    pid = 1000000
    written: list[Path] = []
    patients_by_class: dict[str, list[int]] = {c: [] for c in CLASSES}
    for cls in CLASSES:
        for _ in range(patients_per_class):
            pid += 1
            patients_by_class[cls].append(pid)
            split = rng.choice(["train", "test", "val"], p=[0.85, 0.12, 0.03])
            for n in range(1, images_per_patient + 1):
                w = int(rng.choice([512, 768, 1024]))
                pad = int(rng.choice([0, 0, 40]))
                arr = _draw_scan(rng, cls, w, pad_top=pad)
                p = root / split / cls / f"{cls}-{pid}-{n}.jpeg"
                p.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(p, quality=90)
                written.append(p)

    def put(src: Path, split: str, cls: str, patient: int, n: int) -> None:
        dst = root / split / cls / f"{cls}-{patient}-{n}.jpeg"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)

    # multi-class patient: a NORMAL scan for a CNV patient (other eye)
    cnv_pid = patients_by_class["CNV"][0]
    arr = _draw_scan(rng, "NORMAL", 512)
    p = root / "train" / "NORMAL" / f"NORMAL-{cnv_pid}-9.jpeg"
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(p, quality=90)
    # duplicate of the same scan under another patient ID (same label)
    put(written[0], "test", "CNV", patients_by_class["CNV"][-1], 20)
    # duplicate with a conflicting label
    put(written[1], "train", "DRUSEN", patients_by_class["DRUSEN"][0], 21)
    # original test/ patient that also appears in train/
    dme_pid = patients_by_class["DME"][1]
    for split, n in (("train", 30), ("test", 31)):
        p = root / split / "DME" / f"DME-{dme_pid}-{n}.jpeg"
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(_draw_scan(rng, "DME", 768)).save(p, quality=90)
    # a file whose name doesn't parse
    (root / "train" / "CNV" / "notes.jpeg").write_bytes(b"not an image")
    return root

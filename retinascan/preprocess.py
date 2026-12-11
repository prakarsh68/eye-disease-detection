"""Scan preprocessing shared by the training pipeline and the web app.

Never reimplement these steps elsewhere: the app must produce exactly the same
192x192 array that the model was trained on.

Pipeline: open -> EXIF transpose -> grayscale ("L") -> optional border crop
-> resize the whole scan to STORE_SIZE x STORE_SIZE (bicubic, no crop).
"""
from __future__ import annotations

import io
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
from PIL import Image, ImageOps

from .config import STORE_SIZE

Source = Union[str, Path, bytes, BinaryIO, Image.Image]

# Border-crop rule (decided on validation; recorded in every export as crop_borders)
BORDER_LOW = 8        # pixel <= this counts as "black padding"
BORDER_HIGH = 247     # pixel >= this counts as "white padding"
BORDER_FRAC = 0.98    # a row/column is padding if this fraction of pixels is padding
BORDER_MIN_KEEP = 0.5 # never crop away more than half of either dimension


def open_scan(source: Source) -> Image.Image:
    """Open an image from a path, bytes, file object or PIL image as grayscale."""
    if isinstance(source, Image.Image):
        img = source
    else:
        if isinstance(source, (bytes, bytearray)):
            source = io.BytesIO(source)
        img = Image.open(source)
        img.load()
    img = ImageOps.exif_transpose(img)
    if img.mode != "L":
        img = img.convert("L")
    return img


def _is_padding(arr: np.ndarray) -> np.ndarray:
    """Pixel-wise: True where the pixel is black or white padding."""
    return (arr <= BORDER_LOW) | (arr >= BORDER_HIGH)


def _trim_range(mask: np.ndarray) -> tuple[int, int]:
    """First and one-past-last index after removing padding at both ends only."""
    n = len(mask)
    start = 0
    while start < n and mask[start]:
        start += 1
    end = n
    while end > start and mask[end - 1]:
        end -= 1
    return start, end


def crop_uniform_borders(arr: np.ndarray) -> np.ndarray:
    """Remove black/white padding rows and columns from the edges of a scan.

    A row or column is padding when >= BORDER_FRAC of its pixels are black or
    white (a mix of both counts, e.g. a white top strip that meets a black side
    strip). Rows and columns are trimmed alternately, so each pass ignores the
    padding the other already removed. Only edges are trimmed: dark rows inside
    the scan (e.g. the vitreous) stay. If the rule would remove more than half of
    a dimension, nothing is cropped in that dimension.
    """
    if arr.ndim != 2:
        raise ValueError("expected a 2-D grayscale array")
    h, w = arr.shape
    pad = _is_padding(arr)
    r0, r1, c0, c1 = 0, h, 0, w
    for _ in range(2):
        a, b = _trim_range(pad[r0:r1, c0:c1].mean(axis=1) >= BORDER_FRAC)
        r0, r1 = r0 + a, r0 + b
        a, b = _trim_range(pad[r0:r1, c0:c1].mean(axis=0) >= BORDER_FRAC)
        c0, c1 = c0 + a, c0 + b
    if (r1 - r0) < BORDER_MIN_KEEP * h:
        r0, r1 = 0, h
    if (c1 - c0) < BORDER_MIN_KEEP * w:
        c0, c1 = 0, w
    return arr[r0:r1, c0:c1]


def scan_to_array(img: Image.Image, size: int = STORE_SIZE, crop_borders: bool = False) -> np.ndarray:
    """Grayscale PIL image -> (size, size) uint8 array, whole scan resized (no crop)."""
    if img.mode != "L":
        img = img.convert("L")
    if crop_borders:
        img = Image.fromarray(crop_uniform_borders(np.asarray(img)))
    img = img.resize((size, size), Image.BICUBIC)
    return np.asarray(img, dtype=np.uint8)


def load_and_preprocess(source: Source, size: int = STORE_SIZE, crop_borders: bool = False) -> np.ndarray:
    """One call used by both the data cache builder and the web app."""
    return scan_to_array(open_scan(source), size=size, crop_borders=crop_borders)

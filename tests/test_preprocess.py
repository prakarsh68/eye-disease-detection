import io

import numpy as np
from PIL import Image

from retinascan.preprocess import crop_uniform_borders, load_and_preprocess


def _jpeg_bytes(arr, mode="L"):
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode if arr.ndim == 2 else None).save(buf, format="JPEG")
    return buf.getvalue()


def test_output_shape_and_dtype():
    arr = np.random.default_rng(0).integers(30, 200, (496, 768), dtype=np.uint8)
    out = load_and_preprocess(_jpeg_bytes(arr))
    assert out.shape == (192, 192) and out.dtype == np.uint8


def test_rgb_input_becomes_grayscale():
    rgb = np.random.default_rng(1).integers(0, 255, (100, 150, 3), dtype=np.uint8)
    out = load_and_preprocess(Image.fromarray(rgb), size=64)
    assert out.shape == (64, 64)


def test_crop_removes_white_and_black_edges_only():
    arr = np.full((100, 200), 120, dtype=np.uint8)
    arr[:20] = 255          # white padding on top
    arr[:, -30:] = 0        # black padding on the right
    arr[50:55] = 0          # dark band inside the scan must stay
    out = crop_uniform_borders(arr)
    assert out.shape == (80, 170)


def test_crop_never_destroys_mostly_dark_scan():
    arr = np.zeros((100, 100), dtype=np.uint8)
    arr[45:50] = 150
    assert crop_uniform_borders(arr).shape == (100, 100)


def test_bytes_path_and_pil_agree(tmp_path):
    arr = np.random.default_rng(2).integers(0, 255, (496, 512), dtype=np.uint8)
    data = _jpeg_bytes(arr)
    p = tmp_path / "x.jpeg"
    p.write_bytes(data)
    a = load_and_preprocess(data)
    b = load_and_preprocess(p)
    c = load_and_preprocess(Image.open(io.BytesIO(data)))
    assert np.array_equal(a, b) and np.array_equal(a, c)

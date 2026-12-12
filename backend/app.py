"""RetinaScan web app (FastAPI). Research and education only, not a medical device.

Run from the project folder:
    uvicorn backend.app:app --port 8000
then open http://127.0.0.1:8000

Environment variables:
    RETINASCAN_MODELS_DIR   folder with exported models (default: models/)
    RETINASCAN_DEVICE       cpu (default) or cuda
    RETINASCAN_DATA_REPORT  data report JSON (default: data/data_report.json)
    RETINASCAN_DATA_ROOT    the OCT2017 folder (default: the one named in the data report);
                            only needed to show test scans in the results drill-down
"""
from __future__ import annotations

import io
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402

from retinascan import config as C  # noqa: E402

from . import service as S  # noqa: E402

MAX_UPLOAD_BYTES = 15 * 2**20
ALLOWED_FILES = {".png", ".jpg", ".jpeg"}
MODELS_DIR = Path(os.environ.get("RETINASCAN_MODELS_DIR", C.MODELS_DIR))
DEVICE = os.environ.get("RETINASCAN_DEVICE", "cpu")
DATA_REPORT = Path(os.environ.get("RETINASCAN_DATA_REPORT", C.DATA_REPORT_JSON))
FRONTEND = ROOT / "frontend"

app = FastAPI(title="RetinaScan", description=C.DISCLAIMER)
registry = S.Registry(MODELS_DIR, device=DEVICE)


def _model(key: str | None) -> S.LoadedModel:
    try:
        return registry.get(key)
    except KeyError:  # KeyError is a LookupError: catch it first
        raise HTTPException(404, f"unknown model {key!r}; available: {list(registry.models)}")
    except LookupError as e:
        raise HTTPException(503, str(e))


@app.get("/api/models")
def models():
    return {"models": [m.public for m in registry.models.values()], "default": next(iter(registry.models), None)}


@app.get("/api/info")
def info(model: str | None = None):
    lm = _model(model)
    r = lm.record
    keep = ["arch", "model_name", "pretrained", "classes", "display_names", "urgency_of_class", "in_channels",
            "eval_size", "tta", "weights", "temperature", "urgent_threshold", "urgent_threshold_case", "crop_borders",
            "train_time_min", "inference_ms_cpu", "model_size_mb", "metrics", "confusion", "roc_points", "history",
            "num_params", "epochs", "selection", "exported_at", "disclaimer", "model_kwargs", "training_config",
            "input_size", "store_size"]
    out = {k: r.get(k) for k in keep}
    out["key"] = lm.key
    out["figures"] = {name: f"/files/{lm.key}/{name}.png"
                      for name in ["curves", "confusion", "roc", "calibration", "gradcam_grid", "confident_mistakes"]
                      if (lm.folder / f"{name}.png").exists()}
    out["condition_info"] = S.condition_info()
    out["data_report"] = _data_report()
    out["dataset_available"] = _data_root() is not None
    out["uncertain_rule"] = {"confidence_below": S.UNCERTAIN_CONFIDENCE, "margin_below": S.UNCERTAIN_MARGIN}
    return JSONResponse(S.json_safe(out))


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model: str | None = Form(None), cam_class: str | None = Form(None)):
    lm = _model(model)
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file is larger than 15 MB")
    if not data:
        raise HTTPException(400, "empty file")
    try:
        out = S.predict_image(lm, data)
    except (UnidentifiedImageError, OSError, ValueError):
        raise HTTPException(400, "could not read this file as an image (use PNG or JPEG)")
    if cam_class:
        if cam_class not in lm.record["classes"]:
            raise HTTPException(400, f"cam_class must be one of {lm.record['classes']}")
        out["cam_class"] = cam_class
    else:
        out["cam_class"] = out["predicted_class"]
    return JSONResponse(S.json_safe(out))


@app.get("/api/samples")
def samples(model: str | None = None):
    lm = _model(model)
    path = lm.folder / "samples" / "samples.json"
    items = json.loads(path.read_text()) if path.exists() else []
    return {"model": lm.key, "samples": [{**s, "url": f"/files/{lm.key}/samples/{s['file']}"} for s in items]}


@app.post("/api/predict_samples")
def predict_samples(model: str | None = Form(None)):
    return JSONResponse(S.json_safe(S.predict_samples(_model(model))))


@app.get("/files/{model}/{path:path}")
def files(model: str, path: str):
    """Report figures and gallery scans of an export (images only)."""
    lm = _model(model)
    target = (lm.folder / path).resolve()
    if lm.folder.resolve() not in target.parents or target.suffix.lower() not in ALLOWED_FILES or not target.is_file():
        raise HTTPException(404, "not found")
    return FileResponse(target)


def _data_report() -> dict | None:
    return json.loads(DATA_REPORT.read_text()) if DATA_REPORT.exists() else None


def _data_root() -> Path | None:
    """The OCT2017 folder on this computer, if it is there (used for scan thumbnails)."""
    root = os.environ.get("RETINASCAN_DATA_ROOT") or (_data_report() or {}).get("oct_root")
    if root and Path(root).is_dir():
        return Path(root).resolve()
    return None


@lru_cache(maxsize=8)
def _test_predictions(folder: str, mtime: float) -> dict:
    import pandas as pd

    df = pd.read_csv(Path(folder) / "test_predictions.csv")
    classes = C.CLASSES
    return {
        "classes": classes,
        "file": df["file"].astype(str).str.replace("\\", "/", regex=False).tolist(),
        "patient": df["patient_id"].astype(str).tolist(),
        "true": [classes.index(c) for c in df["true_class"]],
        "probs": df[[f"p_{c}" for c in classes]].round(4).values.tolist(),
    }


@app.get("/api/test_predictions")
def test_predictions(model: str | None = None):
    """Calibrated test-set probabilities of the export (for the threshold explorer and drill-down)."""
    lm = _model(model)
    path = lm.folder / "test_predictions.csv"
    if not path.exists():
        raise HTTPException(404, "this export has no test_predictions.csv")
    return {"model": lm.key, **_test_predictions(str(lm.folder), path.stat().st_mtime)}


@app.get("/api/scan")
def scan(file: str, w: int = 0):
    """An original scan from the local dataset folder; w > 0 returns a JPEG thumbnail that wide."""
    root = _data_root()
    if root is None:
        raise HTTPException(404, "dataset folder not available on this computer")
    target = (root / file).resolve()
    if root not in target.parents or target.suffix.lower() not in ALLOWED_FILES or not target.is_file():
        raise HTTPException(404, "not found")
    headers = {"Cache-Control": "max-age=86400"}
    if w <= 0:
        return FileResponse(target, headers=headers)
    im = ImageOps.exif_transpose(Image.open(target)).convert("L")
    w = min(int(w), 640)
    im.thumbnail((w, w * 4))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return Response(buf.getvalue(), media_type="image/jpeg", headers=headers)


@app.get("/api/health")
def health():
    return {"ok": True, "models": list(registry.models), "device": DEVICE}


if FRONTEND.exists():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")

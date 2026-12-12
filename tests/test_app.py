import importlib
import io
import os

import matplotlib
import numpy as np
import pytest
from PIL import Image

matplotlib.use("Agg")

from retinascan import data as D
from retinascan import evaluate as E
from retinascan.export import write_export
from retinascan.inference import predict_logits
from retinascan.synthetic import make_synthetic_oct
from retinascan.train import TrainConfig, load_split_images, load_trained, train


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("app")
    make_synthetic_oct(tmp, patients_per_class=20, images_per_patient=4, seed=11)
    split, _ = D.prepare_dataset(tmp, tmp / "cache", tmp / "splits.csv", workers=4)
    images = D.load_cache(tmp / "cache")
    cfg = TrainConfig(run_dir=str(tmp / "run"), width=8, epochs=1, batch_size=16, lr=0.05, amp=False)
    train(cfg, split, images, log=lambda *_: None)
    model, ck = load_trained(f"{cfg.run_dir}/final.pt", device="cpu")
    x_te, y_te, rows_te = load_split_images(split, images, "test")
    lg = predict_logits(model, x_te, 160, ck["mean"], ck["std"])
    probs = E.softmax(lg)
    sel = {"weights": "ema", "eval_size": 160, "tta": True, "temperature": 1.0,
           "urgent_threshold_image": 0.5, "urgent_threshold_case": 0.5}
    m = E.evaluate_all(probs, y_te, rows_te["patient_id"].values, 0.5, 0.5, n_boot=20)
    write_export(tmp / "models" / "scratch", model=model, checkpoint=ck, selection=sel, metrics=m,
                 test_rows=rows_te, test_probs=probs, splits_csv=tmp / "splits.csv",
                 oct_root=D.find_oct_root(tmp), figures={"roc": E.plot_roc(m["image"])},
                 samples_per_class=2, make_zip=False)
    os.environ["RETINASCAN_MODELS_DIR"] = str(tmp / "models")
    os.environ["RETINASCAN_DATA_ROOT"] = str(D.find_oct_root(tmp))
    os.environ["RETINASCAN_DATA_REPORT"] = str(tmp / "no_report.json")
    import backend.app as appmod
    appmod = importlib.reload(appmod)
    from fastapi.testclient import TestClient
    return TestClient(appmod.app), tmp


def _png(arr, mode=None):
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def test_models_info_and_frontend(client):
    c, _ = client
    r = c.get("/api/models").json()
    assert r["default"] == "scratch" and r["models"][0]["arch"] == "scratch_resnet"
    info = c.get("/api/info").json()
    assert info["classes"] == ["CNV", "DME", "DRUSEN", "NORMAL"]
    assert "CNV" in info["condition_info"]["classes"] and "roc" in info["figures"]
    assert c.get(info["figures"]["roc"]).status_code == 200
    page = c.get("/")
    assert page.status_code == 200 and "research and education" in page.text.lower()
    assert c.get("/app.js").status_code == 200


def test_predict_real_sample(client):
    c, _ = client
    s = c.get("/api/samples").json()["samples"][0]
    data = c.get(s["url"]).content
    r = c.post("/api/predict", files={"file": ("scan.jpeg", data, "image/jpeg")}).json()
    assert abs(sum(r["probabilities"].values()) - 1) < 1e-4
    assert r["urgency"] in {"urgent", "routine", "none"}
    assert set(r["heatmaps"]) == {"CNV", "DME", "DRUSEN", "NORMAL"}
    assert r["scan_png"].startswith("data:image/png;base64,")
    assert r["cam_class"] == r["predicted_class"]
    assert not [x for x in r["not_oct_reasons"] if "confidence" not in x]  # a real scan passes the image checks


def test_colour_photo_is_flagged(client):
    c, _ = client
    rng = np.random.default_rng(0)
    photo = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    r = c.post("/api/predict", files={"file": ("photo.png", _png(photo), "image/png")}).json()
    assert r["looks_like_oct"] is False and any("colour" in x for x in r["not_oct_reasons"])
    white = np.full((300, 400), 230, dtype=np.uint8)
    r = c.post("/api/predict", files={"file": ("white.png", _png(white), "image/png")}).json()
    assert r["looks_like_oct"] is False


def test_bad_inputs(client):
    c, _ = client
    assert c.post("/api/predict", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400
    assert c.post("/api/predict", files={"file": ("x.png", b"", "image/png")}).status_code == 400
    s = c.get("/api/samples").json()["samples"][0]
    data = c.get(s["url"]).content
    assert c.post("/api/predict", files={"file": ("a.jpeg", data, "image/jpeg")}, data={"model": "nope"}).status_code == 404
    assert c.post("/api/predict", files={"file": ("a.jpeg", data, "image/jpeg")}, data={"cam_class": "XYZ"}).status_code == 400


def test_files_route_is_restricted(client):
    c, _ = client
    assert c.get("/files/scratch/model.pt").status_code == 404
    assert c.get("/files/scratch/../../splits.csv").status_code == 404
    assert c.get("/files/scratch/%2e%2e/%2e%2e/splits.csv").status_code == 404


def test_predict_samples_matches_single(client):
    c, _ = client
    g = c.post("/api/predict_samples").json()
    assert g["n"] == len(g["results"]) >= 4 and 0 <= g["accuracy"] <= 1
    first = g["results"][0]
    data = c.get(first["url"]).content
    single = c.post("/api/predict", files={"file": ("s.jpeg", data, "image/jpeg")}).json()
    for k in single["probabilities"]:
        assert abs(single["probabilities"][k] - first["probabilities"][k]) < 1e-4


def test_test_predictions_and_scan(client):
    c, _ = client
    tp = c.get("/api/test_predictions").json()
    n = len(tp["file"])
    assert n > 0 and len(tp["probs"]) == n == len(tp["true"]) == len(tp["patient"])
    assert abs(sum(tp["probs"][0]) - 1) < 1e-3
    f = tp["file"][0]
    full = c.get("/api/scan", params={"file": f})
    assert full.status_code == 200
    thumb = c.get("/api/scan", params={"file": f, "w": 64})
    assert thumb.status_code == 200 and thumb.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(thumb.content)).size[0] <= 64
    assert c.get("/api/scan", params={"file": "../../etc/passwd"}).status_code == 404
    assert c.get("/api/scan", params={"file": "nope.jpeg"}).status_code == 404
    info = c.get("/api/info").json()
    assert info["dataset_available"] is True and info["model_kwargs"]["width"] == 8

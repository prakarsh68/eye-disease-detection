import json

import matplotlib
import numpy as np
import pytest
import torch

matplotlib.use("Agg")

from retinascan import config as C
from retinascan import data as D
from retinascan import evaluate as E
from retinascan import gradcam as G
from retinascan.export import load_export, write_export
from retinascan.selection import calibrate, candidate_logits, load_selection, save_selection, selection_table
from retinascan.synthetic import make_synthetic_oct
from retinascan.train import TrainConfig, load_split_images, load_trained, train


def test_threshold_reaches_target():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 2000)
    logits = rng.normal(size=(2000, 4)) + 2.0 * np.eye(4)[y]
    p = E.softmax(logits)
    thr = E.urgent_threshold(p, y, 0.97)
    sens = (E.urgent_score(p)[E.is_urgent(y)] >= thr).mean()
    assert sens >= 0.97
    assert (E.urgent_score(p)[E.is_urgent(y)] >= thr + 1e-3).mean() < 0.97 + 1e-3


def test_temperature_fixes_overconfidence():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 4, 3000)
    logits = (rng.normal(size=(3000, 4)) + 1.5 * np.eye(4)[y]) * 4  # 4x overconfident
    t = E.fit_temperature(logits, y)
    assert 2.5 < t < 6
    assert E.ece(E.softmax(logits, t), y)[0] < E.ece(E.softmax(logits), y)[0]


def test_case_level_and_bootstrap():
    probs = np.array([[0.9, 0.05, 0.03, 0.02]] * 3 + [[0.1, 0.1, 0.1, 0.7]] * 2)
    y = np.array([0, 0, 0, 3, 3])
    pats = np.array(["a", "a", "a", "b", "b"])
    cp, cy, cpat = E.case_level(probs, y, pats)
    assert len(cy) == 2 and set(cpat) == {"a", "b"}
    ci = E.bootstrap_ci(probs, y, pats, 0.5, n_boot=50)
    assert ci["acc"] == [1.0, 1.0]
    m = E.compute_metrics(probs, y, pats, 0.5)
    assert m["acc"] == 1.0 and m["urgent"]["missed_urgent"] == 0


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("eval")
    make_synthetic_oct(tmp, patients_per_class=20, images_per_patient=4, seed=5)
    split, _ = D.prepare_dataset(tmp, tmp / "cache", tmp / "splits.csv", workers=4)
    images = D.load_cache(tmp / "cache")
    cfg = TrainConfig(run_dir=str(tmp / "run"), width=16, epochs=2, batch_size=16, lr=0.05, amp=False)
    train(cfg, split, images, log=lambda *_: None)
    return tmp, split, images, cfg


def test_full_evaluation_and_export(trained):
    tmp, split, images, cfg = trained
    ckpt = f"{cfg.run_dir}/final.pt"
    x_va, y_va, rows_va = load_split_images(split, images, "val")
    cands = candidate_logits(ckpt, x_va, device="cpu")
    table = selection_table(cands, y_va)
    best = table.iloc[0]
    key = (best.weights, int(best.eval_size), bool(best.tta))
    sel = {"weights": key[0], "eval_size": key[1], "tta": key[2],
           **calibrate(cands[key], y_va, rows_va["patient_id"].values)}
    save_selection(tmp / "selection.json", sel)
    sel = load_selection(tmp / "selection.json")
    assert sel["decided_on"] == "validation only"

    model, ck = load_trained(ckpt, which=sel["weights"], device="cpu")
    x_te, y_te, rows_te = load_split_images(split, images, "test")
    from retinascan.inference import predict_logits
    lg = predict_logits(model, x_te, sel["eval_size"], ck["mean"], ck["std"], tta_flip=sel["tta"])
    probs = E.softmax(lg, sel["temperature"])
    m = E.evaluate_all(probs, y_te, rows_te["patient_id"].values, sel["urgent_threshold_image"],
                       sel["urgent_threshold_case"], n_boot=30)
    assert 0 <= m["image"]["acc"] <= 1 and m["case"]["n_cases"] <= len(y_te)
    assert E.summary_table(m["image"]).shape[0] == 7
    E.per_class_table(m["image"]); E.check_targets(m["image"])

    cams, _ = G.cams_for_images(model, x_te[:8], sel["eval_size"], ck["mean"], ck["std"])
    assert cams.shape == (8, 192, 192) and cams.min() >= 0 and cams.max() <= 1
    G.audit(cams, x_te[:8], y_te[:8], C.CLASSES)
    figs = {
        "curves": E.plot_curves(ck["history"]),
        "confusion": E.plot_confusion(m["image"]["confusion"]),
        "roc": E.plot_roc(m["image"]),
        "calibration": E.plot_calibration(E.softmax(lg), probs, y_te, sel["temperature"]),
        "gradcam_grid": G.grid_figure(x_te[:8], cams, [str(c) for c in y_te[:8]]),
    }
    out = write_export(tmp / "models" / "scratch", model=model, checkpoint=ck, selection=sel, metrics=m,
                       test_rows=rows_te, test_probs=probs, splits_csv=tmp / "splits.csv",
                       oct_root=D.find_oct_root(tmp), figures=figs, samples_per_class=3)
    for f in ["model.pt", "model.py", "test_predictions.csv", "splits.csv", "condition_info.json",
              "metrics.json", "curves.png", "confusion.png", "roc.png", "calibration.png", "gradcam_grid.png"]:
        assert (out / f).exists(), f
    assert (tmp / "models" / "scratch_export.zip").exists()
    samples = json.loads((out / "samples" / "samples.json").read_text())
    assert len(samples) >= 4 and all((out / "samples" / s["file"]).exists() for s in samples)
    test_files = set(rows_te["file"].str.split("/").str[-1])
    assert all(s["file"] in test_files for s in samples)  # gallery uses unseen TEST scans only

    m2, rec = load_export(out)
    lg2 = predict_logits(m2, x_te, rec["eval_size"], rec["mean"], rec["std"], tta_flip=rec["tta"])
    assert np.allclose(lg, lg2, atol=1e-4)
    assert rec["arch"] == "scratch_resnet" and rec["in_channels"] == 1 and "metrics" in rec

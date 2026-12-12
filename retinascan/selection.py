"""Model selection on VALIDATION only, frozen to selection.json before the test set is used.

Decisions (plan section 4.4 and 5):
  * raw vs EMA weights, eval size, flip-TTA: highest validation balanced accuracy
    (ties: higher accuracy),
  * temperature: minimises validation NLL,
  * urgent-referral thresholds on P(CNV)+P(DME): largest threshold reaching the
    target sensitivity on validation, separately for images and for cases.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate as E
from .inference import predict_logits
from .train import load_trained


def candidate_logits(checkpoint: str | Path, x: np.ndarray, sizes=(160, 192), device=None) -> dict:
    """Logits for every (weights, size, tta) combination."""
    out = {}
    for which in ("raw", "ema"):
        model, ck = load_trained(checkpoint, which=which, device=device)
        for size in sizes:
            for tta in (False, True):
                out[(which, int(size), tta)] = predict_logits(model, x, size, ck["mean"], ck["std"], tta_flip=tta)
        del model
    return out


def selection_table(cands: dict, y: np.ndarray) -> pd.DataFrame:
    rows = []
    for (which, size, tta), lg in cands.items():
        p = lg.argmax(1)
        rec = [(p[y == k] == k).mean() for k in range(E.K)]
        rows.append({"weights": which, "eval_size": size, "tta": tta, "acc": (p == y).mean(),
                     "bal_acc": float(np.mean(rec)), "nll": E.nll(lg, y)})
    return pd.DataFrame(rows).sort_values(["bal_acc", "acc"], ascending=False).reset_index(drop=True)


def calibrate(logits_val: np.ndarray, y_val: np.ndarray, patients_val: np.ndarray, target_sensitivity: float = 0.97) -> dict:
    t = E.fit_temperature(logits_val, y_val)
    probs = E.softmax(logits_val, t)
    img_thr = E.urgent_threshold(probs, y_val, target_sensitivity)
    cp, cy, _ = E.case_level(probs, y_val, patients_val)
    case_thr = E.urgent_threshold(cp, cy, target_sensitivity)
    return {"temperature": t, "urgent_threshold_image": img_thr, "urgent_threshold_case": case_thr,
            "target_sensitivity": target_sensitivity,
            "val_nll_before": E.nll(logits_val, y_val), "val_nll_after": E.nll(logits_val, y_val, t)}


def save_selection(path: str | Path, sel: dict) -> None:
    sel = {**sel, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "decided_on": "validation only"}
    Path(path).write_text(json.dumps(E._to_builtin(sel), indent=2))


def load_selection(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the validation model selection first")
    return json.loads(path.read_text())

"""Write the shared export format (plan section 6), used by every model.

models/<name>/
  model.pt               weights + everything the app needs (see build_model_record)
  model.py               network definition, imported unchanged by the app
  test_predictions.csv   one row per test scan: calibrated probabilities, prediction, urgency
  splits.csv             the patient-level split
  condition_info.json    educational text per class
  metrics.json           all metrics (same as in model.pt, readable without torch)
  curves.png, confusion.png, roc.png, calibration.png, gradcam_grid.png
  samples/ + samples.json  unseen test scans for the app gallery
"""
from __future__ import annotations

import io
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import config as C
from .evaluate import _to_builtin, urgent_score

PACKAGE_DIR = Path(__file__).resolve().parent


def cpu_inference_ms(model: torch.nn.Module, size: int, tta: bool, in_channels: int = 1, runs: int = 20) -> float:
    """Median CPU latency for one scan (float32, batch 1), including flip-TTA if used."""
    import copy

    m = copy.deepcopy(model).float().cpu().eval()
    x = torch.randn(1, in_channels, size, size)
    times = []
    with torch.no_grad():
        for i in range(runs + 3):
            t0 = time.perf_counter()
            m(x)
            if tta:
                m(torch.flip(x, dims=[3]))
            if i >= 3:
                times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def state_dict_mb(model: torch.nn.Module) -> float:
    buf = io.BytesIO()
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, buf)
    return buf.tell() / 2**20


def pick_samples(test_rows: pd.DataFrame, per_class: int = 10, seed: int = C.SEED) -> pd.DataFrame:
    """Unseen test scans for the app gallery: one scan per patient where possible."""
    rng = np.random.default_rng(seed)
    out = []
    for cls in C.CLASSES:
        rows = test_rows[test_rows["class"] == cls]
        one_per_patient = rows.groupby("patient_id").sample(1, random_state=seed)
        pool = one_per_patient if len(one_per_patient) >= per_class else rows
        out.append(pool.iloc[rng.choice(len(pool), size=min(per_class, len(pool)), replace=False)])
    return pd.concat(out).reset_index(drop=True)


def write_export(
    out_dir: str | Path,
    *,
    model: torch.nn.Module,
    checkpoint: dict,
    selection: dict,
    metrics: dict,
    test_rows: pd.DataFrame,
    test_probs: np.ndarray,
    splits_csv: str | Path,
    oct_root: str | Path,
    figures: dict,
    model_name: str = "RetinaScan CNN (from scratch)",
    pretrained: bool = False,
    in_channels: int = 1,
    samples_per_class: int = 10,
    make_zip: bool = True,
) -> Path:
    """Write the export folder (and a zip next to it). Returns the folder."""
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "samples").mkdir(parents=True)

    # --- test predictions (calibrated)
    pred = test_probs.argmax(1)
    pu = urgent_score(test_probs)
    tp = pd.DataFrame({
        "file": test_rows["file"].values, "patient_id": test_rows["patient_id"].values,
        "true_class": test_rows["class"].values,
        **{f"p_{c}": test_probs[:, i] for i, c in enumerate(C.CLASSES)},
        "pred_class": [C.CLASSES[i] for i in pred],
        "p_urgent": pu, "urgent_pred": pu >= selection["urgent_threshold_image"],
    })
    tp.to_csv(out / "test_predictions.csv", index=False, float_format="%.6f")

    # --- samples for the gallery: original files, so the app runs its own preprocessing
    samples = pick_samples(test_rows, samples_per_class)
    sample_list = []
    for _, r in samples.iterrows():
        src = Path(oct_root) / r["file"]
        name = Path(r["file"]).name
        shutil.copy(src, out / "samples" / name)
        sample_list.append({"file": name, "label": r["class"], "patient_id": r["patient_id"]})
    (out / "samples" / "samples.json").write_text(json.dumps(sample_list, indent=1))

    # --- figures, split, texts, code
    for name, fig in figures.items():
        fig.savefig(out / f"{name}.png", dpi=130, bbox_inches="tight")
    shutil.copy(splits_csv, out / "splits.csv")
    shutil.copy(PACKAGE_DIR / "condition_info.json", out / "condition_info.json")
    shutil.copy(PACKAGE_DIR / "model.py", out / "model.py")

    # --- model record
    cfg = checkpoint["config"]
    image_m = metrics["image"]
    record = {
        "arch": checkpoint["arch"],
        "model_name": model_name,
        "pretrained": pretrained,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_kwargs": checkpoint["model_kwargs"],
        "classes": C.CLASSES,
        "display_names": C.DISPLAY_NAMES,
        "urgency_of_class": C.URGENCY_OF_CLASS,
        "in_channels": in_channels,
        "input_size": int(selection["eval_size"]),
        "mean": checkpoint["mean"], "std": checkpoint["std"],
        "width": cfg.get("width"),
        "store_size": C.STORE_SIZE,
        "eval_size": int(selection["eval_size"]),
        "tta": bool(selection["tta"]),
        "weights": selection["weights"],
        "temperature": selection["temperature"],
        "urgent_threshold": selection["urgent_threshold_image"],
        "urgent_threshold_case": selection["urgent_threshold_case"],
        "crop_borders": bool(cfg.get("crop_borders", False)),
        "train_time_min": checkpoint.get("train_time_min"),
        "inference_ms_cpu": cpu_inference_ms(model, int(selection["eval_size"]), bool(selection["tta"]), in_channels),
        "model_size_mb": state_dict_mb(model),
        "metrics": {
            "test_acc": image_m["acc"], "balanced_acc": image_m["balanced_acc"], "macro_f1": image_m["macro_f1"],
            "per_class": image_m["per_class"], "urgent": image_m["urgent"], "ci95": image_m["ci95"],
            "ece": image_m["ece"], "n_test_images": image_m["n_images"], "n_test_patients": image_m["n_patients"],
            "case_level": metrics["case"],
        },
        "confusion": image_m["confusion"],
        "roc_points": image_m["roc_points"],
        "history": checkpoint["history"],
        "num_params": checkpoint["num_params"],
        "epochs": checkpoint["epochs"],
        "selection": selection,
        "training_config": cfg,
        "disclaimer": C.DISCLAIMER,
        "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    torch.save(record, out / "model.pt")
    meta = {k: v for k, v in record.items() if k != "state_dict"}
    (out / "metrics.json").write_text(json.dumps(_to_builtin(meta), indent=1, default=str))

    if make_zip:
        shutil.make_archive(str(out.parent / f"{out.name}_export"), "zip", root_dir=out)
    return out


def load_export(folder: str | Path, device: str = "cpu"):
    """Load an export folder -> (model, record). Used by the app."""
    from .model import build_model

    record = torch.load(Path(folder) / "model.pt", map_location=device, weights_only=False)
    kwargs = dict(record.get("model_kwargs") or {})
    kwargs.setdefault("in_channels", record.get("in_channels", 1))
    if record.get("pretrained"):
        kwargs["pretrained"] = False  # weights come from the export, not from the internet
    model = build_model(record["arch"], num_classes=len(record["classes"]), **kwargs)
    model.load_state_dict(record["state_dict"])
    return model.to(device).eval(), record

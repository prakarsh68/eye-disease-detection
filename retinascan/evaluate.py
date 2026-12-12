"""Shared evaluation code (plan section 5). Used unchanged by Phase A and Phase B.

Units of analysis
  * image level: every scan counts once,
  * case level: all scans of one patient with the same label form one "case"
    (an approximation of one eye at one visit; the dataset has no eye IDs).
    A case's probabilities are the mean of its scans' probabilities, so a
    patient with 300 scans counts as much as a patient with 3.
Confidence intervals always resample whole patients.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score, roc_curve

from .config import CLASSES, URGENT_CLASSES

URGENT_IDX = [CLASSES.index(c) for c in URGENT_CLASSES]
K = len(CLASSES)


# ----------------------------------------------------------------------------
# Probabilities, calibration, thresholds
# ----------------------------------------------------------------------------

def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = logits / temperature
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def nll(logits: np.ndarray, y: np.ndarray, temperature: float = 1.0) -> float:
    p = softmax(logits, temperature)
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Temperature T minimising validation NLL (search over log T in [-3, 3])."""
    res = minimize_scalar(lambda lt: nll(logits, y, float(np.exp(lt))), bounds=(-3, 3), method="bounded")
    return float(np.exp(res.x))


def urgent_score(probs: np.ndarray) -> np.ndarray:
    """P(urgent) = P(CNV) + P(DME)."""
    return probs[:, URGENT_IDX].sum(1)


def is_urgent(y: np.ndarray) -> np.ndarray:
    return np.isin(y, URGENT_IDX)


def urgent_threshold(probs: np.ndarray, y: np.ndarray, target_sensitivity: float = 0.97) -> float:
    """Largest threshold on P(urgent) whose sensitivity is >= target (maximises specificity)."""
    pos = np.sort(urgent_score(probs)[is_urgent(y)])
    if len(pos) == 0:
        return 0.5
    k = int(np.floor((1 - target_sensitivity) * len(pos)))
    return float(pos[min(k, len(pos) - 1)])


def ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> tuple[float, pd.DataFrame]:
    """Expected calibration error on the top-class confidence + the reliability table."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    rows, e = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            acc, c = correct[m].mean(), conf[m].mean()
            e += m.mean() * abs(acc - c)
            rows.append({"bin_lo": lo, "bin_hi": hi, "n": int(m.sum()), "confidence": c, "accuracy": acc})
    return float(e), pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Cases (patient + label)
# ----------------------------------------------------------------------------

def case_level(probs: np.ndarray, y: np.ndarray, patients: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean probabilities per (patient, true label) case -> (probs, y, patient of each case)."""
    df = pd.DataFrame(probs, columns=CLASSES)
    df["y"], df["patient"] = y, np.asarray(patients).astype(str)
    g = df.groupby(["patient", "y"], sort=True)[CLASSES].mean().reset_index()
    return g[CLASSES].to_numpy(), g["y"].to_numpy(), g["patient"].to_numpy()


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.bincount(y * K + pred, minlength=K * K).reshape(K, K)


def _fast_stats(probs: np.ndarray, y: np.ndarray, thr: float, with_auc: bool = True) -> dict:
    pred = probs.argmax(1)
    cm = confusion(y, pred)
    support, predicted, tp = cm.sum(1), cm.sum(0), np.diag(cm)
    n = cm.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        sens = tp / support
        spec = (n - support - predicted + tp) / (n - support)
        prec = tp / predicted
        f1 = 2 * tp / (support + predicted)
    yu, pu = is_urgent(y), urgent_score(probs) >= thr
    out = {
        "acc": tp.sum() / n,
        "bal_acc": np.nanmean(sens),
        "macro_f1": np.nanmean(f1),
        "urgent_sensitivity": pu[yu].mean() if yu.any() else np.nan,
        "urgent_specificity": (~pu[~yu]).mean() if (~yu).any() else np.nan,
        "missed_urgent": int((yu & ~pu).sum()),
    }
    for i, c in enumerate(CLASSES):
        out[f"sensitivity_{c}"], out[f"specificity_{c}"] = sens[i], spec[i]
        out[f"precision_{c}"], out[f"f1_{c}"] = prec[i], f1[i]
    if with_auc:
        out["urgent_auc"] = roc_auc_score(yu, urgent_score(probs)) if 0 < yu.sum() < len(yu) else np.nan
    return out


def compute_metrics(probs: np.ndarray, y: np.ndarray, patients: np.ndarray, urgent_thr: float) -> dict:
    """Full metric set for one unit of analysis (export format)."""
    s = _fast_stats(probs, y, urgent_thr)
    pred = probs.argmax(1)
    per_class, roc_points = {}, {}
    for i, c in enumerate(CLASSES):
        yi = (y == i).astype(int)
        auc = roc_auc_score(yi, probs[:, i]) if 0 < yi.sum() < len(yi) else float("nan")
        per_class[c] = {
            "sensitivity": s[f"sensitivity_{c}"], "specificity": s[f"specificity_{c}"],
            "precision": s[f"precision_{c}"], "f1": s[f"f1_{c}"], "auc": auc, "support": int(yi.sum()),
        }
        if 0 < yi.sum() < len(yi):
            fpr, tpr, _ = roc_curve(yi, probs[:, i])
            roc_points[c] = _thin_roc(fpr, tpr)
    yu = is_urgent(y)
    fpr, tpr, _ = roc_curve(yu, urgent_score(probs)) if 0 < yu.sum() < len(yu) else (np.array([0, 1]),) * 2 + (None,)
    roc_points["URGENT"] = _thin_roc(fpr, tpr)
    e, _ = ece(probs, y)
    out = {
        "acc": s["acc"], "balanced_acc": s["bal_acc"], "macro_f1": s["macro_f1"],
        "per_class": per_class,
        "urgent": {
            "sensitivity": s["urgent_sensitivity"], "specificity": s["urgent_specificity"],
            "auc": s["urgent_auc"], "missed_urgent": s["missed_urgent"], "n_urgent": int(yu.sum()),
            "threshold": urgent_thr,
        },
        "ece": e,
        "confusion": confusion(y, pred).tolist(),
        "roc_points": roc_points,
        "n_images": int(len(y)),
        "n_patients": int(len(np.unique(patients))),
    }
    return _to_builtin(out)


def _thin_roc(fpr: np.ndarray, tpr: np.ndarray, max_points: int = 200) -> dict:
    if len(fpr) > max_points:
        idx = np.unique(np.linspace(0, len(fpr) - 1, max_points).round().astype(int))
        fpr, tpr = fpr[idx], tpr[idx]
    return {"fpr": [round(float(v), 5) for v in fpr], "tpr": [round(float(v), 5) for v in tpr]}


def _to_builtin(o):
    if isinstance(o, dict):
        return {k: _to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_builtin(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


CI_KEYS = ["acc", "bal_acc", "macro_f1", "urgent_sensitivity", "urgent_specificity", "urgent_auc"] + \
          [f"sensitivity_{c}" for c in CLASSES] + [f"specificity_{c}" for c in CLASSES]


def bootstrap_ci(probs: np.ndarray, y: np.ndarray, patients: np.ndarray, urgent_thr: float,
                 n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """95% CIs by resampling patients with replacement (all their scans/cases together)."""
    patients = np.asarray(patients).astype(str)
    uniq, inv = np.unique(patients, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
    members = [order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        ix = np.concatenate([members[p] for p in pick])
        rows.append(_fast_stats(probs[ix], y[ix], urgent_thr))
    df = pd.DataFrame(rows)
    return {k: [float(np.nanpercentile(df[k], 100 * alpha / 2)), float(np.nanpercentile(df[k], 100 * (1 - alpha / 2)))]
            for k in CI_KEYS if k in df}


def evaluate_all(probs: np.ndarray, y: np.ndarray, patients: np.ndarray, image_thr: float, case_thr: float,
                 n_boot: int = 1000, seed: int = 0) -> dict:
    """Image-level and case-level metrics, each with patient-bootstrap CIs."""
    img = compute_metrics(probs, y, patients, image_thr)
    img["ci95"] = bootstrap_ci(probs, y, patients, image_thr, n_boot, seed)
    cp, cy, cpat = case_level(probs, y, patients)
    case = compute_metrics(cp, cy, cpat, case_thr)
    case["ci95"] = bootstrap_ci(cp, cy, cpat, case_thr, n_boot, seed)
    case["n_cases"] = int(len(cy))
    return {"image": img, "case": case}


def summary_table(m: dict) -> pd.DataFrame:
    """Headline metrics with CIs for one unit of analysis."""
    ci = m.get("ci95", {})
    rows = [
        ("accuracy", m["acc"], ci.get("acc")),
        ("balanced accuracy", m["balanced_acc"], ci.get("bal_acc")),
        ("macro F1", m["macro_f1"], ci.get("macro_f1")),
        ("urgent sensitivity", m["urgent"]["sensitivity"], ci.get("urgent_sensitivity")),
        ("urgent specificity", m["urgent"]["specificity"], ci.get("urgent_specificity")),
        ("urgent ROC-AUC", m["urgent"]["auc"], ci.get("urgent_auc")),
        ("ECE", m["ece"], None),
    ]
    return pd.DataFrame(
        [{"metric": n, "value": round(v, 4) if v is not None else None,
          "95% CI": f"{c[0]:.4f} – {c[1]:.4f}" if c else ""} for n, v, c in rows]
    ).set_index("metric")


def per_class_table(m: dict) -> pd.DataFrame:
    ci = m.get("ci95", {})
    rows = []
    for c, v in m["per_class"].items():
        r = {"class": c, **{k: round(x, 4) if isinstance(x, float) else x for k, x in v.items()}}
        if f"sensitivity_{c}" in ci:
            lo, hi = ci[f"sensitivity_{c}"]
            r["sensitivity 95% CI"] = f"{lo:.3f} – {hi:.3f}"
        rows.append(r)
    return pd.DataFrame(rows).set_index("class")


def check_targets(m_image: dict, acc: float = 0.95, bal: float = 0.93, urgent_sens: float = 0.97) -> pd.DataFrame:
    rows = [("accuracy", m_image["acc"], acc), ("balanced accuracy", m_image["balanced_acc"], bal),
            ("urgent sensitivity", m_image["urgent"]["sensitivity"], urgent_sens)]
    return pd.DataFrame([{"metric": n, "result": round(v, 4), "target": f">= {t}", "met": v >= t} for n, v, t in rows])


# ----------------------------------------------------------------------------
# Plots (each returns a matplotlib figure; the export writes them as PNGs)
# ----------------------------------------------------------------------------

def plot_curves(history: list[dict]):
    import matplotlib.pyplot as plt

    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(h.epoch, h.train_loss, label="train (augmented, smoothed)")
    ax[0].plot(h.epoch, h.val_loss, label="val raw")
    ax[0].plot(h.epoch, h.ema_val_loss, label="val EMA")
    ax[0].set_title("loss")
    ax[1].plot(h.epoch, h.train_acc, label="train (augmented)")
    ax[1].plot(h.epoch, h.val_acc, label="val raw")
    ax[1].plot(h.epoch, h.ema_val_acc, label="val EMA")
    ax[1].plot(h.epoch, h.ema_val_bal_acc, "--", label="val balanced EMA")
    ax[1].set_title("accuracy")
    for a in ax:
        a.set_xlabel("epoch"); a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_confusion(cm, title: str = "", normalise: bool = True):
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    show = cm / cm.sum(1, keepdims=True).clip(min=1) if normalise else cm
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.imshow(show, cmap="Blues", vmin=0, vmax=1 if normalise else None)
    for i in range(K):
        for j in range(K):
            txt = f"{cm[i, j]}\n{show[i, j]:.1%}" if normalise else f"{cm[i, j]}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if show[i, j] > 0.6 * show.max() else "black")
    ax.set_xticks(range(K), CLASSES); ax.set_yticks(range(K), CLASSES)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_roc(metrics: dict, title: str = ""):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for c in CLASSES:
        rp = metrics["roc_points"].get(c)
        if rp:
            ax[0].plot(rp["fpr"], rp["tpr"], label=f"{c} (AUC {metrics['per_class'][c]['auc']:.3f})")
    rp = metrics["roc_points"]["URGENT"]
    ax[1].plot(rp["fpr"], rp["tpr"], color="crimson", label=f"urgent (AUC {metrics['urgent']['auc']:.3f})")
    u = metrics["urgent"]
    ax[1].scatter([1 - u["specificity"]], [u["sensitivity"]], color="black", zorder=3,
                  label=f"threshold {u['threshold']:.3f}")
    for a, t in zip(ax, ["one-vs-rest per class", "urgent referral (CNV or DME)"]):
        a.plot([0, 1], [0, 1], ":", color="grey")
        a.set_xlabel("1 - specificity"); a.set_ylabel("sensitivity"); a.set_title(f"{title} {t}".strip())
        a.legend(fontsize=8, loc="lower right"); a.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_calibration(probs_before: np.ndarray, probs_after: np.ndarray, y: np.ndarray, temperature: float):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for p, label in [(probs_before, "T = 1"), (probs_after, f"T = {temperature:.2f}")]:
        e, tab = ece(p, y)
        ax.plot(tab.confidence, tab.accuracy, "o-", label=f"{label} (ECE {e:.3f})")
    ax.plot([0, 1], [0, 1], ":", color="grey")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.set_title("reliability diagram")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig

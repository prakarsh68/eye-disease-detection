"""Check that the app predicts exactly what the evaluation notebook predicted.

Runs the app's prediction code (backend/service.py) on the gallery scans in an
export and compares every probability with the notebook's test_predictions.csv.

    python scripts/check_app_parity.py            (uses models/scratch)
    python scripts/check_app_parity.py models/other_model
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from backend import service as S  # noqa: E402
from retinascan import config as C  # noqa: E402

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else C.MODELS_DIR / "scratch"
reg = S.Registry(folder.parent)
lm = reg.get(folder.name)
app = S.predict_samples(lm)
nb = pd.read_csv(folder / "test_predictions.csv")
nb["name"] = nb["file"].str.split("/").str[-1]
nb = nb.set_index("name")

worst, same_class, rows = 0.0, 0, []
for r in app["results"]:
    ref = nb.loc[r["file"]]
    diff = max(abs(r["probabilities"][c] - ref[f"p_{c}"]) for c in lm.record["classes"])
    worst = max(worst, diff)
    same_class += r["predicted_class"] == ref["pred_class"]
    rows.append((r["file"], r["label"], r["predicted_class"], ref["pred_class"], diff))

print(f"model: {lm.record['model_name']} ({folder})")
print(f"gallery scans: {app['n']} | app accuracy {app['accuracy']:.1%} ({app['n_correct']}/{app['n']})")
nb_acc = (nb.loc[[r[0] for r in rows], "pred_class"] == nb.loc[[r[0] for r in rows], "true_class"]).mean()
print(f"notebook accuracy on the same scans: {nb_acc:.1%}")
print(f"same predicted class: {same_class}/{app['n']} | largest probability difference: {worst:.2e}")
ok = same_class == app["n"] and worst < 1e-3
print("PARITY OK: the app reproduces the notebook" if ok else "PARITY FAILED: the app and the notebook disagree")
if not ok:
    for f, lab, pa, pn, d in rows:
        if pa != pn or d >= 1e-3:
            print(f"  {f}: true {lab}, app {pa}, notebook {pn}, max diff {d:.4f}")
sys.exit(0 if ok else 1)

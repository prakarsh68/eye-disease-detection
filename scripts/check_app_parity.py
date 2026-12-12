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
# file paths may use / or \ ; the same file name can occur in both original
# folders (train/ and test/), so a name can match more than one row
nb["name"] = nb["file"].astype(str).str.replace("\\", "/", regex=False).str.split("/").str[-1]
classes = lm.record["classes"]

worst, same_class, rows, ambiguous, ref_rows = 0.0, 0, [], 0, []
for r in app["results"]:
    cands = nb[nb["name"] == r["file"]]
    if "patient_id" in r and len(cands) > 1:
        same_pid = cands[cands["patient_id"].astype(str) == str(r["patient_id"])]
        cands = same_pid if len(same_pid) else cands
    if len(cands) == 0:
        print(f"  {r['file']}: not found in test_predictions.csv")
        rows.append((r["file"], r["label"], r["predicted_class"], "MISSING", 1.0))
        worst = 1.0
        continue
    ambiguous += len(cands) > 1
    diffs = [max(abs(r["probabilities"][c] - row[f"p_{c}"]) for c in classes)
             for _, row in cands.iterrows()]
    i = min(range(len(diffs)), key=diffs.__getitem__)  # closest of the same-named rows
    ref, diff = cands.iloc[i], diffs[i]
    ref_rows.append(ref)
    worst = max(worst, diff)
    same_class += r["predicted_class"] == ref["pred_class"]
    rows.append((r["file"], r["label"], r["predicted_class"], ref["pred_class"], diff))

print(f"model: {lm.record['model_name']} ({folder})")
print(f"gallery scans: {app['n']} | app accuracy {app['accuracy']:.1%} ({app['n_correct']}/{app['n']})")
if ref_rows:
    nb_acc = sum(x["pred_class"] == x["true_class"] for x in ref_rows) / len(ref_rows)
    print(f"notebook accuracy on the same scans: {nb_acc:.1%}")
if ambiguous:
    print(f"note: {ambiguous} gallery file name(s) occur more than once in the test set; "
          "compared with the closest same-named row")
print(f"same predicted class: {same_class}/{app['n']} | largest probability difference: {worst:.2e}")
# The notebook ran on the GPU in bfloat16 (about 3 significant digits); the app runs
# in float32. Differences of a few thousandths are rounding, not a different model.
TOL = 0.01
ok = same_class == app["n"] and worst < TOL
print(f"(tolerance {TOL}: the notebook used bfloat16 on the GPU, the app uses float32)")
print("PARITY OK: the app reproduces the notebook" if ok else "PARITY FAILED: the app and the notebook disagree")
if not ok:
    for f, lab, pa, pn, d in rows:
        if pa != pn or d >= TOL:
            print(f"  {f}: true {lab}, app {pa}, notebook {pn}, max diff {d:.4f}")
sys.exit(0 if ok else 1)

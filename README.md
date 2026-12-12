# RetinaScan

Retinal disease triage from OCT B-scans with a CNN trained **from scratch** (CNV, DME, Drusen, Normal), plus a web app with Grad-CAM explanations. Linked to **SDG 3** (Good Health and Well-being).

> ⚠️ **Research and education project, not a medical device.** It must not be used to diagnose or treat anyone.

## Status

| Phase | Milestone | State |
|---|---|---|
| A1 | 1. Data: parsing, dedupe, patient-level split, 192 px cache | ✅ |
| A1 | 2. ScratchResNet + GPU augmentation + training loop | ✅ (30 epochs, 52 min) |
| A1 | 3. Evaluation (`evaluate.py`), calibration, Grad-CAM audit, export | ✅ test per scan: acc 96.0%, bal. acc 95.1%, urgent sens. 97.0% [94.9–98.6]; per case: urgent sens. 91.9% (below the 97% target) |
| A2 | 4. Web app (FastAPI + HTML/JS) | ✅ checked on the real model; matches the notebook (`scripts/check_app_parity.py`); condition texts reviewed |
| B  | Pretrained ResNet-18 on the same split + comparison | next |

## Local setup (VS Code + NVIDIA GPU)

Training runs locally, not in Colab. The RTX 5050 (Blackwell) needs a PyTorch build for **CUDA 12.8+**.

Windows (PowerShell), Python 3.11–3.13:

```
python -m venv retina-env
retina-env\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python scripts/check_gpu.py
```

On Linux, activate with `source retina-env/bin/activate`.

`check_gpu.py` should print capability `(12, 0)` and `bf16 supported: True`.

In VS Code, open `retinascan_train.ipynb` and pick the `retina-env` interpreter as the kernel.

**Kaggle credentials:** put `kaggle.json` in `C:\Users\<you>\.kaggle\` (Linux: `~/.kaggle/`), or set `KAGGLE_USERNAME` / `KAGGLE_KEY`. The download is several GB (it also contains chest X-rays, which are ignored), so keep about 10 GB of disk free.

## Data preparation

Either run section 1 of the notebook, or:

```
python scripts/prepare_data.py --download
```

or, with an existing download:

```
python scripts/prepare_data.py --data-dir "D:\datasets\kermany2018"
```

What it does:
1. pools `train/`, `val/` and `test/` and parses class and patient ID from names like `CNV-1016042-1.jpeg`;
2. decodes every scan once into `data/cache/images_192.npy` (192×192 uint8, ~3.1 GB, written through a memory map) and computes a perceptual hash;
3. drops duplicates whose copies have **different labels**, keeps one copy of same-label duplicates, and ties together the patients of a duplicate so both copies land in the same split;
4. splits 80/10/10 **by patient** with `StratifiedGroupKFold` (fold 0 = test, fold 1 = val) and asserts that no patient or identical image is in two splits;
5. writes `data/splits.csv` and `data/data_report.json`.

Phase B loads `data/splits.csv` and never re-splits.

## Web app

Needs the export in `models/scratch/` (made by `retinascan_evaluate.ipynb`, section 4).

```
uvicorn backend.app:app --port 8000
```

Then open http://127.0.0.1:8000. It runs on the CPU by default; set `RETINASCAN_DEVICE=cuda` to use the GPU.
Every folder in `models/` that holds a `model.pt` export is loaded, so the Phase B model appears without code changes.

| Route | Purpose |
|---|---|
| `GET /api/models` | exported models |
| `GET /api/info?model=` | metrics with CIs, confusion, ROC points, history, model card, condition texts |
| `POST /api/predict` (file, optional `model`, `cam_class`) | probabilities, class, urgency, uncertain / not-OCT flags, Grad-CAM for every class, latency |
| `GET /api/samples` | unseen test scans for the gallery |
| `POST /api/predict_samples` | gallery results and accuracy |
| `GET /api/test_predictions?model=` | calibrated test-set probabilities (threshold explorer, confusion drill-down) |
| `GET /api/scan?file=&w=` | an original scan from the local dataset folder (`w` > 0: thumbnail) |

Pages: **Home** (clinic scene with a live OCT monitor, stats band, the four categories, a condition explorer with a real scan and a diagram per condition), **Analyse** (tabs: single scan with progress steps, heatmap overlay, compare slider, all four classes, print / save PDF, clear selection (or Esc); test gallery), **Results** (per scan / per case; tabs: overview with an animated outcome donut of every test scan or case, threshold explorer, errors with clickable confusion matrix, training, model card). Wide layout for desktop screens with a large transparent header that turns solid on scroll. Light theme in baby pink and butter yellow (with a dark switch), the Nunito font (bundled in frontend/fonts, SIL Open Font License), a mascot eye, drawn diagrams of each condition and an urgency gauge on each result.

Scan thumbnails in the Results drill-down and How it works need the dataset folder named in `data/data_report.json` (or `RETINASCAN_DATA_ROOT`); without it the app still runs and shows file names instead.

## Tests

```
pytest -q
```

The tests run the whole data pipeline on a small synthetic dataset (`retinascan/synthetic.py`). It contains drawn, OCT-like images, not real scans, and includes the awkward cases: multi-class patients, duplicates, label conflicts, padding and train/test patient overlap.

## Layout

```
retinascan/config.py      classes, urgency, sizes, paths
retinascan/preprocess.py  scan preprocessing, shared by training and the app
retinascan/data.py        listing, cache, duplicates, patient-level split
retinascan/synthetic.py   synthetic test dataset
retinascan/model.py       ScratchResNet (+ build_model for Phase B)
retinascan/augment.py     GPU batch augmentation and eval transform
retinascan/train.py       training loop: balanced sampling, SGD+EMA, bf16, checkpoints/resume
retinascan/inference.py   batched prediction (shared with the app)
retinascan/evaluate.py    metrics, patient-bootstrap CIs, calibration, thresholds, plots
retinascan/selection.py   validation-only model selection, frozen to selection.json
retinascan/gradcam.py     Grad-CAM, overlay, shortcut audit
retinascan/export.py      export writer/loader (shared format for every model)
retinascan/condition_info.json  educational text per class (DRAFT: needs human review)
scripts/                  prepare_data.py, check_gpu.py
backend/                  FastAPI app (service.py: model registry, prediction, checks)
frontend/                 single page: index.html, app.js, style.css
retinascan_train.ipynb    Phase A: data + training
retinascan_evaluate.ipynb Phase A: validation selection, test (once), export
data/raw/                 manual dataset download goes here (git-ignored)
```

## Dataset and citation

Kermany D., Zhang K., Goldbaum M. (2018). *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification*. Mendeley Data, v2. CC BY 4.0. https://doi.org/10.17632/rscbjbr9sj.2

Kermany D. S. et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell* 172(5), 1122–1131.

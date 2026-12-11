"""Data pipeline for the Kermany OCT2017 dataset.

Steps (plan section 2.2):
  1. pool train/ val/ test/ and parse (class, patient_id) from every file name,
  2. decode every scan once into a 192x192 uint8 cache and compute its perceptual hash,
  3. find duplicate images; drop duplicates whose copies carry different labels,
     keep one copy of the rest, and tie the patients of duplicates into one group,
  4. patient-level 80/10/10 split with StratifiedGroupKFold, assert no leakage,
  5. save splits.csv, which Phase B loads instead of re-splitting.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import CLASS_TO_IDX, CLASSES, KAGGLE_DATASET, SEED, STORE_SIZE
from .preprocess import open_scan, scan_to_array

FILENAME_RE = re.compile(r"^(CNV|DME|DRUSEN|NORMAL)-(\d+)-(\d+)\.jpe?g$", re.IGNORECASE)
ORIG_SPLITS = ("train", "val", "test")
SPLITS = ("train", "val", "test")
SPLIT_COLUMNS = [
    "file", "class", "patient_id", "group_id", "split",
    "phash", "orig_split", "cache_index",
]


# ----------------------------------------------------------------------------
# 1. Locate, download and list the dataset
# ----------------------------------------------------------------------------

def parse_filename(name: str) -> tuple[str, str, int] | None:
    """'CNV-1016042-1.jpeg' -> ('CNV', '1016042', 1); None if the name doesn't match."""
    m = FILENAME_RE.match(name)
    if not m:
        return None
    return m.group(1).upper(), m.group(2), int(m.group(3))


def _child_dir(parent: Path, name: str) -> Path | None:
    """Case-insensitive, whitespace-tolerant lookup of a sub-folder."""
    for p in parent.iterdir():
        if p.is_dir() and p.name.strip().lower() == name.lower():
            return p
    return None


def _looks_like_oct_root(d: Path) -> bool:
    """A folder with train/ and test/, where train/ has at least one class folder."""
    train, test = _child_dir(d, "train"), _child_dir(d, "test")
    if train is None or test is None:
        return False
    return any(_child_dir(train, c) is not None for c in CLASSES)


def find_oct_root(base: str | Path) -> Path:
    """Find the OCT dataset folder (the one holding train/ and test/ with class folders).

    Works with the Kaggle download ('OCT2017 ' with a trailing space, nested
    copies), the Mendeley download ('CellData/OCT' or 'OCT'), a manual unzip,
    or `base` being that folder itself. Chest X-ray folders are ignored because
    they have no CNV/DME/DRUSEN/NORMAL sub-folders. The shallowest match wins.
    """
    base = Path(base)
    if not base.exists():
        raise FileNotFoundError(base)
    if _looks_like_oct_root(base):
        return base
    candidates = sorted(
        (p for p in base.rglob("*") if p.is_dir() and p.name.strip().lower() == "train"),
        key=lambda p: (len(p.parts), str(p)),
    )
    for train_dir in candidates:
        if _looks_like_oct_root(train_dir.parent):
            return train_dir.parent
    raise FileNotFoundError(
        f"No folder with train/ and test/ containing CNV/DME/DRUSEN/NORMAL found under {base}"
    )


def download_kermany() -> Path:
    """Download the Kaggle dataset with kagglehub (needs Kaggle credentials) and return OCT2017/."""
    import kagglehub  # imported lazily: only needed for the download

    path = kagglehub.dataset_download(KAGGLE_DATASET)
    return find_oct_root(path)


def scan_dataset(oct_root: str | Path) -> tuple[pd.DataFrame, dict]:
    """List every scan in train/ val/ test/ with its class and patient ID.

    Returns the table (one row per image, sorted by path) and a report with
    files that were skipped and why.
    """
    oct_root = Path(oct_root)
    rows, unparsed, mismatched = [], [], []
    for orig_split in ORIG_SPLITS:
        split_dir = _child_dir(oct_root, orig_split)
        if split_dir is None:
            continue
        for cls in CLASSES:
            cls_dir = _child_dir(split_dir, cls)
            if cls_dir is None:
                continue
            for f in sorted(cls_dir.iterdir()):
                if not f.is_file() or f.suffix.lower() not in (".jpeg", ".jpg"):
                    continue
                rel = f.relative_to(oct_root).as_posix()
                parsed = parse_filename(f.name)
                if parsed is None:
                    unparsed.append(rel)
                    continue
                name_cls, patient, idx = parsed
                if name_cls != cls:
                    mismatched.append(rel)
                    continue
                rows.append({
                    "file": rel, "class": cls, "patient_id": patient,
                    "image_idx": idx, "orig_split": orig_split,
                })
    if not rows:
        raise RuntimeError(f"No OCT scans found under {oct_root}")
    df = pd.DataFrame(rows).sort_values("file", ignore_index=True)
    report = {
        "n_files": len(df),
        "n_unparsed_names": len(unparsed),
        "n_folder_name_class_mismatch": len(mismatched),
        "examples_unparsed": unparsed[:10],
        "examples_mismatch": mismatched[:10],
    }
    return df, report


# ----------------------------------------------------------------------------
# 2. Decode once into a cache (+ perceptual hash)
# ----------------------------------------------------------------------------

def cache_paths(cache_dir: str | Path, size: int = STORE_SIZE, crop_borders: bool = False) -> tuple[Path, Path]:
    cache_dir = Path(cache_dir)
    tag = f"{size}{'_crop' if crop_borders else ''}"
    return cache_dir / f"images_{tag}.npy", cache_dir / f"images_{tag}_meta.csv"


def _decode_one(args):
    path, size, crop_borders = args
    try:
        img = open_scan(path)
        w, h = img.size
        arr = scan_to_array(img, size=size, crop_borders=crop_borders)
        ph = str(imagehash.phash(img))
        return arr, ph, w, h, ""
    except Exception as e:  # corrupt file: keep going, report it
        return None, "", 0, 0, f"{type(e).__name__}: {e}"


def build_cache(
    df: pd.DataFrame,
    oct_root: str | Path,
    cache_dir: str | Path,
    size: int = STORE_SIZE,
    crop_borders: bool = False,
    workers: int = 8,
    force: bool = False,
) -> pd.DataFrame:
    """Decode every scan into one (N, size, size) uint8 .npy and compute phashes.

    Row i of the cache is row i of `df`. The .npy is written through a memory map,
    so the full ~3.1 GB array is never held in RAM. If a cache for exactly the same
    file list exists it is reused. Returns `df` with cache_index, phash, orig_w,
    orig_h and decode_error columns.
    """
    oct_root = Path(oct_root)
    npy_path, meta_path = cache_paths(cache_dir, size, crop_borders)
    npy_path.parent.mkdir(parents=True, exist_ok=True)

    if not force and npy_path.exists() and meta_path.exists():
        meta = pd.read_csv(meta_path, dtype={"file": str, "phash": str}, keep_default_na=False)
        if meta["file"].tolist() == df["file"].tolist():
            print(f"Reusing cache {npy_path} ({len(meta)} images)")
            out = df.copy()
            for col in ("phash", "orig_w", "orig_h", "decode_error"):
                out[col] = meta[col].values
            out["cache_index"] = np.arange(len(out))
            return out
        print("Cache exists but its file list differs: rebuilding")

    n = len(df)
    images = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.uint8, shape=(n, size, size))
    phashes, ws, hs, errors = [""] * n, [0] * n, [0] * n, [""] * n
    jobs = ((oct_root / f, size, crop_borders) for f in df["file"])
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (arr, ph, w, h, err) in enumerate(pool.map(_decode_one, jobs, chunksize=64)):
            if arr is not None:
                images[i] = arr
            phashes[i], ws[i], hs[i], errors[i] = ph, w, h, err
            if (i + 1) % 5000 == 0 or i + 1 == n:
                el = time.time() - t0
                print(f"  decoded {i + 1:>6}/{n}  {el:6.0f}s elapsed, ~{el / (i + 1) * (n - i - 1):5.0f}s left")
    images.flush()
    del images

    out = df.copy()
    out["phash"], out["orig_w"], out["orig_h"], out["decode_error"] = phashes, ws, hs, errors
    out["cache_index"] = np.arange(n)
    out[["file", "phash", "orig_w", "orig_h", "decode_error"]].to_csv(meta_path, index=False)
    n_bad = int((out["decode_error"] != "").sum())
    print(f"Cache written: {npy_path} ({n} images, {n_bad} failed to decode)")
    return out


def load_cache(cache_dir: str | Path, size: int = STORE_SIZE, crop_borders: bool = False, mmap: bool = True) -> np.ndarray:
    npy_path, _ = cache_paths(cache_dir, size, crop_borders)
    return np.load(npy_path, mmap_mode="r" if mmap else None)


# ----------------------------------------------------------------------------
# 3. Duplicates and patient groups
# ----------------------------------------------------------------------------

class _UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n)

    def find(self, x: int) -> int:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:  # path compression
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def labels(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.parent))])


def _popcount64(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.astype(np.uint64).view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)


def find_duplicate_groups(phashes: list[str], max_distance: int = 0, max_bucket: int = 5000) -> np.ndarray:
    """Connected components of images whose 64-bit phashes differ in <= max_distance bits.

    max_distance=0 groups identical hashes (exact and re-compressed copies).
    For max_distance=d > 0, the hash is cut into d+1 chunks: two hashes within d
    bits must share at least one chunk exactly (pigeonhole), so only images in the
    same chunk bucket are compared. Buckets larger than `max_bucket` (typically
    blank images) are skipped with a warning.
    Returns one component label per image.
    """
    n = len(phashes)
    valid = np.array([bool(h) for h in phashes])
    uf = _UnionFind(n)
    if max_distance <= 0:
        first: dict[str, int] = {}
        for i, h in enumerate(phashes):
            if not h:
                continue
            if h in first:
                uf.union(first[h], i)
            else:
                first[h] = i
        return uf.labels()

    ints = np.array([int(h, 16) if h else 0 for h in phashes], dtype=np.uint64)
    k = max_distance + 1
    bits = [64 // k + (1 if j < 64 % k else 0) for j in range(k)]
    shift = 0
    for b in bits:
        mask = np.uint64((1 << b) - 1)
        chunk = (ints >> np.uint64(shift)) & mask
        shift += b
        order = np.argsort(chunk, kind="stable")
        sorted_chunk = chunk[order]
        boundaries = np.flatnonzero(np.diff(sorted_chunk)) + 1
        for bucket in np.split(order, boundaries):
            bucket = bucket[valid[bucket]]
            if len(bucket) < 2:
                continue
            if len(bucket) > max_bucket:
                print(f"  warning: skipping a hash bucket of {len(bucket)} images")
                continue
            hb = ints[bucket]
            for a in range(len(bucket) - 1):
                d = _popcount64(hb[a] ^ hb[a + 1:])
                for j in np.flatnonzero(d <= max_distance):
                    uf.union(int(bucket[a]), int(bucket[a + 1 + j]))
    return uf.labels()


def resolve_duplicates(df: pd.DataFrame, max_distance: int = 0, keep_one_copy: bool = True) -> tuple[pd.DataFrame, dict]:
    """Find duplicates, drop label conflicts, keep one copy, and build patient groups.

    * duplicates whose copies have different labels: all copies dropped (the true
      label is unknown),
    * duplicates with the same label: one copy kept if keep_one_copy (so a test
      image is never counted twice),
    * images that failed to decode: dropped,
    * group_id: patients connected through a duplicate share one group, so the
      split can never put two copies of the same scan on different sides.
    Returns the cleaned table and a report.
    """
    df = df.copy()
    df["dup_group"] = find_duplicate_groups(df["phash"].tolist(), max_distance=max_distance)
    sizes = df.groupby("dup_group")["file"].transform("size")
    n_classes = df.groupby("dup_group")["class"].transform("nunique")
    n_patients = df.groupby("dup_group")["patient_id"].transform("nunique")
    df["dup_size"] = sizes
    is_dup = sizes > 1
    conflict = n_classes > 1
    bad = df["decode_error"] != "" if "decode_error" in df else pd.Series(False, index=df.index)

    report = {
        "phash_max_distance": max_distance,
        "n_images_in": int(len(df)),
        "n_decode_errors": int(bad.sum()),
        "n_duplicate_groups": int(df.loc[is_dup, "dup_group"].nunique()),
        "n_images_in_duplicate_groups": int(is_dup.sum()),
        "n_duplicate_groups_spanning_patients": int(df.loc[is_dup & (n_patients > 1), "dup_group"].nunique()),
        "n_label_conflict_groups": int(df.loc[conflict, "dup_group"].nunique()),
        "n_images_dropped_label_conflict": int(conflict.sum()),
        "largest_duplicate_group": int(sizes.max()),
        "examples_label_conflict": (
            df.loc[conflict].groupby("dup_group")["file"].apply(list).head(5).tolist()
        ),
    }

    keep = ~conflict & ~bad
    if keep_one_copy:
        first_copy = ~df.duplicated("dup_group", keep="first")
        report["n_images_dropped_extra_copies"] = int((keep & ~first_copy).sum())
        keep &= first_copy
    else:
        report["n_images_dropped_extra_copies"] = 0

    # Patient groups: union patients that share a duplicate group. Computed on all
    # rows (before dropping) so the patients of dropped copies stay tied together.
    patients = df["patient_id"].unique()
    pid_idx = {p: i for i, p in enumerate(patients)}
    uf = _UnionFind(len(patients))
    for _, g in df.loc[is_dup].groupby("dup_group")["patient_id"]:
        ids = [pid_idx[p] for p in g.unique()]
        for other in ids[1:]:
            uf.union(ids[0], other)
    group_of_patient = {p: f"g{uf.find(i)}" for p, i in pid_idx.items()}
    df["group_id"] = df["patient_id"].map(group_of_patient)

    out = df.loc[keep].reset_index(drop=True)
    group_sizes = out.groupby("group_id")["patient_id"].nunique()
    report.update({
        "n_images_out": int(len(out)),
        "n_patients_out": int(out["patient_id"].nunique()),
        "n_groups_out": int(out["group_id"].nunique()),
        "largest_group_patients": int(group_sizes.max()),
        "largest_group_images": int(out.groupby("group_id").size().max()),
    })
    return out, report


# ----------------------------------------------------------------------------
# 4. Patient-level split
# ----------------------------------------------------------------------------

def make_patient_split(df: pd.DataFrame, seed: int = SEED, n_folds: int = 10) -> pd.DataFrame:
    """80/10/10 split by patient group, stratified by class.

    StratifiedGroupKFold with 10 folds: fold 0 -> test, fold 1 -> val, rest -> train.
    """
    df = df.copy()
    y = df["class"].map(CLASS_TO_IDX).values
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = [test_idx for _, test_idx in sgkf.split(np.zeros(len(df)), y, groups=df["group_id"].values)]
    split = np.full(len(df), "train", dtype=object)
    split[folds[0]] = "test"
    split[folds[1]] = "val"
    df["split"] = split
    check_no_leakage(df)
    return df


def check_no_leakage(df: pd.DataFrame) -> None:
    """Assert that no patient (and no duplicate-linked group) appears in more than one split."""
    for key in ("patient_id", "group_id"):
        per = df.groupby(key)["split"].nunique()
        leaked = per[per > 1]
        assert leaked.empty, f"{len(leaked)} {key}s appear in more than one split, e.g. {leaked.index[:5].tolist()}"
    if "phash" in df:
        per = df[df["phash"] != ""].groupby("phash")["split"].nunique()
        assert (per <= 1).all(), "identical images appear in more than one split"
    sets = {s: set(df.loc[df["split"] == s, "patient_id"]) for s in SPLITS}
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                assert not (sets[a] & sets[b]), f"patients shared between {a} and {b}"


# ----------------------------------------------------------------------------
# Summaries and I/O
# ----------------------------------------------------------------------------

def class_patient_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Images and patients per class, plus the total."""
    s = df.groupby("class").agg(images=("file", "size"), patients=("patient_id", "nunique"))
    s = s.reindex(CLASSES)
    s.loc["TOTAL"] = [len(df), df["patient_id"].nunique()]
    s["images_per_patient"] = (s["images"] / s["patients"]).round(2)
    return s


def split_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Images per class per split, patients per split, and class shares."""
    t = pd.crosstab(df["split"], df["class"]).reindex(index=list(SPLITS), columns=CLASSES, fill_value=0)
    t["images"] = t[CLASSES].sum(axis=1)
    t["patients"] = df.groupby("split")["patient_id"].nunique().reindex(list(SPLITS)).fillna(0).astype(int)
    t["share_of_images_%"] = (100 * t["images"] / t["images"].sum()).round(1)
    for c in CLASSES:
        t[f"{c}_%"] = (100 * t[c] / t["images"]).round(1)
    return t


def multi_class_patients(df: pd.DataFrame) -> int:
    """Number of patients with scans of more than one class (e.g. one eye diseased)."""
    return int((df.groupby("patient_id")["class"].nunique() > 1).sum())


def original_split_overlap(df: pd.DataFrame) -> dict:
    """How many patients of the original test/ folder also appear in the original train/."""
    tr = set(df.loc[df["orig_split"] == "train", "patient_id"])
    te = set(df.loc[df["orig_split"] == "test", "patient_id"])
    shared = te & tr
    return {
        "orig_test_patients": len(te),
        "orig_test_patients_also_in_orig_train": len(shared),
        "orig_test_images_from_those_patients": int(
            ((df["orig_split"] == "test") & df["patient_id"].isin(shared)).sum()
        ),
    }


def save_splits(df: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[SPLIT_COLUMNS].to_csv(path, index=False)


def load_splits(path: str | Path) -> pd.DataFrame:
    """Load splits.csv. Phase B must use this instead of re-splitting."""
    df = pd.read_csv(path, dtype={"patient_id": str, "group_id": str, "phash": str}, keep_default_na=False)
    check_no_leakage(df)
    return df


def save_report(report: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2, default=str))


def prepare_dataset(
    oct_root: str | Path,
    cache_dir: str | Path,
    splits_csv: str | Path,
    report_json: str | Path | None = None,
    crop_borders: bool = False,
    phash_max_distance: int = 0,
    keep_one_copy: bool = True,
    seed: int = SEED,
    workers: int = 8,
) -> tuple[pd.DataFrame, dict]:
    """Run steps 1-5 end to end. Returns the split table and the data report."""
    oct_root = find_oct_root(oct_root)
    print(f"OCT2017 folder: {oct_root}")
    df, scan_report = scan_dataset(oct_root)
    print(f"Found {len(df)} scans of {df['patient_id'].nunique()} patients")
    df = build_cache(df, oct_root, cache_dir, crop_borders=crop_borders, workers=workers)
    overlap = original_split_overlap(df)
    clean, dup_report = resolve_duplicates(df, max_distance=phash_max_distance, keep_one_copy=keep_one_copy)
    split = make_patient_split(clean, seed=seed)
    save_splits(split, splits_csv)
    report = {
        "oct_root": str(oct_root),
        "store_size": STORE_SIZE,
        "crop_borders": crop_borders,
        "seed": seed,
        "scan": scan_report,
        "orig_width_counts": df["orig_w"].value_counts().head(10).to_dict(),
        "orig_height_counts": df["orig_h"].value_counts().head(10).to_dict(),
        "original_split_overlap": overlap,
        "duplicates": dup_report,
        "multi_class_patients": multi_class_patients(clean),
        "per_class": class_patient_summary(clean).reset_index().to_dict(orient="records"),
        "per_split": split_summary(split).reset_index().to_dict(orient="records"),
    }
    if report_json:
        save_report(report, report_json)
    print(f"Split saved to {splits_csv}")
    return split, report

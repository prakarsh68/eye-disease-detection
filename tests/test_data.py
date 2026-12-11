import os

import numpy as np
import pytest

from retinascan import data as D
from retinascan.synthetic import make_synthetic_oct


def test_parse_filename():
    assert D.parse_filename("CNV-1016042-1.jpeg") == ("CNV", "1016042", 1)
    assert D.parse_filename("drusen-9-12.JPG") == ("DRUSEN", "9", 12)
    assert D.parse_filename("notes.jpeg") is None


def test_duplicate_groups_with_distance():
    hashes = ["ffffffffffffffff", "fffffffffffffffe", "0000000000000000", "ffffffffffffffff", ""]
    exact = D.find_duplicate_groups(hashes, 0)
    assert exact[0] == exact[3] and exact[0] != exact[1]
    near = D.find_duplicate_groups(hashes, 2)
    assert near[0] == near[1] == near[3] and near[2] != near[0] and near[4] != near[0]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("synth")
    make_synthetic_oct(tmp, patients_per_class=15, images_per_patient=3, seed=1)
    split, report = D.prepare_dataset(
        tmp, tmp / "cache", tmp / "splits.csv", tmp / "report.json", workers=4
    )
    return tmp, split, report


def test_pipeline_runs_and_finds_everything(prepared):
    tmp, split, report = prepared
    assert report["scan"]["n_unparsed_names"] == 1
    assert report["duplicates"]["n_label_conflict_groups"] == 1
    assert report["duplicates"]["n_images_dropped_label_conflict"] == 2
    assert report["duplicates"]["n_images_dropped_extra_copies"] == 1
    assert report["duplicates"]["n_duplicate_groups_spanning_patients"] == 2
    assert report["original_split_overlap"]["orig_test_patients_also_in_orig_train"] >= 1
    assert report["multi_class_patients"] >= 1
    assert set(split["split"]) == {"train", "val", "test"}


def test_no_leakage_and_reload(prepared):
    tmp, split, _ = prepared
    D.check_no_leakage(split)
    again = D.load_splits(tmp / "splits.csv")
    assert again["file"].tolist() == split["file"].tolist()
    assert again["split"].tolist() == split["split"].tolist()


def test_leakage_is_detected(prepared):
    _, split, _ = prepared
    bad = split.copy()
    pid = bad.loc[bad["split"] == "train", "patient_id"].iloc[0]
    bad.loc[bad.index[(bad["patient_id"] == pid)][0], "split"] = "test"
    if (bad["patient_id"] == pid).sum() > 1:
        with pytest.raises(AssertionError):
            D.check_no_leakage(bad)


def test_cache_matches_preprocess(prepared):
    from retinascan.preprocess import load_and_preprocess

    tmp, split, _ = prepared
    images = D.load_cache(tmp / "cache")
    root = D.find_oct_root(tmp)
    for _, row in split.sample(5, random_state=0).iterrows():
        assert np.array_equal(images[row["cache_index"]], load_and_preprocess(root / row["file"]))


def test_cache_is_reused(prepared, capsys):
    tmp, _, _ = prepared
    root = D.find_oct_root(tmp)
    df, _ = D.scan_dataset(root)
    D.build_cache(df, root, tmp / "cache")
    assert "Reusing cache" in capsys.readouterr().out


def test_split_is_deterministic(prepared):
    _, split, _ = prepared
    again = D.make_patient_split(split.drop(columns="split"), seed=42)
    assert again["split"].tolist() == split["split"].tolist()


def test_find_oct_root_layouts(tmp_path):
    kaggle = "kaggle/OCT2017" if os.name == "nt" else "kaggle/OCT2017 "  # Windows: no trailing spaces
    for layout in (kaggle, "kaggle2/oct2017/OCT2017", "mendeley/CellData/OCT", "plain/OCT"):
        root = tmp_path / layout
        for split in ("train", "test"):
            (root / split / "CNV").mkdir(parents=True)
        # a chest X-ray folder with train/test must be ignored
        (tmp_path / layout.split("/")[0] / "chest_xray" / "train" / "PNEUMONIA").mkdir(parents=True, exist_ok=True)
        (tmp_path / layout.split("/")[0] / "chest_xray" / "test").mkdir(parents=True, exist_ok=True)
        assert D.find_oct_root(tmp_path / layout.split("/")[0]) == root

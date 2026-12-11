import numpy as np
import pytest
import torch

from retinascan import config as C
from retinascan import data as D
from retinascan.augment import AugConfig, augment_batch, eval_transform
from retinascan.model import ScratchResNet, build_model, count_params
from retinascan.synthetic import make_synthetic_oct
from retinascan.train import (TrainConfig, load_trained, lr_at, overfit_one_batch,
                              sampling_weights, select_train_patients, train)


def test_model_size_and_shapes():
    m = ScratchResNet()
    assert 11.0e6 < count_params(m) < 11.5e6
    x = torch.randn(2, 1, 160, 160)
    f = m.forward_features(x)
    assert f.shape == (2, 512, 10, 10)
    assert m.head(f).shape == (2, 4)
    assert build_model("scratch_resnet", width=16)(x).shape == (2, 4)


def test_blocks_start_as_identity():
    m = ScratchResNet()
    zero = [mod for mod in m.modules() if getattr(mod, "is_last_bn", False)]
    assert len(zero) == 8 and all(float(b.weight.detach().abs().sum()) == 0 for b in zero)


def test_augment_shapes_and_range():
    x = torch.randint(0, 256, (8, 1, 192, 192), dtype=torch.uint8)
    out = augment_batch(x, AugConfig(), mean=0.2, std=0.2)
    assert out.shape == (8, 1, 160, 160) and torch.isfinite(out).all()
    raw = out * 0.2 + 0.2
    assert raw.min() >= -1e-5 and raw.max() <= 1 + 1e-5


def test_augment_geometry_flip_is_horizontal_only():
    """With all randomness off except a forced flip, output = horizontally mirrored resize."""
    x = torch.zeros(1, 1, 192, 192, dtype=torch.uint8)
    x[..., :, :40] = 255  # bright stripe on the left
    x[..., :30, :] = 128  # grey band on top
    cfg = AugConfig(scale=(1, 1), ratio=(1, 1), hflip_p=1.0, max_rotate_deg=0, gamma=(1, 1), contrast=(1, 1),
                    brightness=0, speckle_p=0, noise_p=0, blur_p=0, out_size=192)
    out = augment_batch(x, cfg, 0.0, 1.0)[0, 0]
    assert out[100, -10] > 0.9 and out[100, 10] < 0.1   # stripe moved to the right
    assert out[5, 100] > 0.4                              # top band stayed on top (no vertical flip)


def test_eval_transform_size():
    x = torch.randint(0, 256, (3, 1, 192, 192), dtype=torch.uint8)
    assert eval_transform(x, 160, 0.2, 0.2).shape == (3, 1, 160, 160)
    assert eval_transform(x, 192, 0.2, 0.2).shape == (3, 1, 192, 192)


def test_lr_schedule():
    assert lr_at(0, 100, 10, 0.1) == pytest.approx(0.01)
    assert lr_at(9, 100, 10, 0.1) == pytest.approx(0.1)
    assert lr_at(99, 100, 10, 0.1) < 0.001


def test_sampling_weights_follow_sqrt():
    y = np.array([0] * 400 + [1] * 100)
    w = sampling_weights(y, 0.5).numpy()
    share0 = w[:400].sum()
    assert share0 == pytest.approx(np.sqrt(400) / (np.sqrt(400) + np.sqrt(100)))


@pytest.fixture(scope="module")
def synth(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("synth_train")
    make_synthetic_oct(tmp, patients_per_class=20, images_per_patient=4, seed=3)
    split, _ = D.prepare_dataset(tmp, tmp / "cache", tmp / "splits.csv", workers=4)
    return tmp, split, D.load_cache(tmp / "cache")


def test_nested_patient_subsets(synth):
    _, split, _ = synth
    tr = split[split["split"] == "train"]
    a = set(select_train_patients(tr, 0.25)["group_id"])
    b = set(select_train_patients(tr, 0.5)["group_id"])
    assert a and a < b and set(select_train_patients(tr, 1.0)["group_id"]) == set(tr["group_id"])


def test_overfit_one_batch(synth):
    _, split, images = synth
    from retinascan.train import load_split_images
    x, y, _ = load_split_images(split, images, "train")
    losses = overfit_one_batch(TrainConfig(width=16, amp=False), x, y, steps=150, batch=16)
    assert losses[-1] < 0.1 * losses[0]


def test_train_resume_and_load(synth, tmp_path):
    _, split, images = synth
    cfg = TrainConfig(run_dir=str(tmp_path / "run"), width=16, epochs=1, batch_size=16, lr=0.05, amp=False)
    out = train(cfg, split, images)
    assert len(out["history"]) == 1
    cfg.epochs = 2  # resume and continue
    logs = []
    out = train(cfg, split, images, log=logs.append)
    assert any("Resumed" in l for l in logs) and len(out["history"]) == 2
    model, ck = load_trained(out["checkpoint"], device="cpu")
    assert model(torch.zeros(1, 1, 160, 160)).shape == (1, 4)
    bad = TrainConfig(run_dir=str(tmp_path / "run"), width=32, epochs=3, batch_size=16, amp=False)
    with pytest.raises(RuntimeError):
        train(bad, split, images)


def test_ema_tracks_model():
    from retinascan.train import EMA
    m = ScratchResNet(width=8)
    ema = EMA(m, decay=0.5)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    for _ in range(30):
        ema.update(m)
    for e, p in zip(ema.model.parameters(), m.parameters()):
        assert torch.allclose(e, p, atol=1e-4)

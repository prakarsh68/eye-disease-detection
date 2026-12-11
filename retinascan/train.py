"""Training loop for RetinaScan (plan section 4).

* training images held on the GPU (or pinned CPU RAM if they don't fit),
* GPU-side augmentation (augment.py),
* class-balanced sampling (weights proportional to 1/sqrt(class count)),
* SGD + Nesterov, linear warm-up then cosine decay, weight EMA,
* bf16 mixed precision (no GradScaler), channels_last,
* checkpoint every epoch to <run_dir>/last.pt with automatic resume.

The same `train()` is used by Phase B (other `arch`) and for the
data-efficiency experiment (`train_fraction`).
"""
from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from . import config as C
from .augment import AugConfig, augment_batch
from .inference import autocast, predict_logits
from .model import build_model, count_params

# Settings that must match to resume a run (everything else, e.g. epochs, may change).
RESUME_KEYS = (
    "arch", "width", "dropout", "batch_size", "lr", "weight_decay", "label_smoothing",
    "balance_power", "train_fraction", "seed", "crop_borders", "quick_test",
)


@dataclass
class TrainConfig:
    run_dir: str = str(C.RUNS_DIR / "retinascan")
    arch: str = "scratch_resnet"
    width: int = 64
    dropout: float = 0.2
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.1
    momentum: float = 0.9
    nesterov: bool = True
    weight_decay: float = 5e-4
    warmup_epochs: float = 2.0
    label_smoothing: float = 0.1
    ema_decay: float = 0.999
    balance_power: float = 0.5        # sampling weight per image = class_count ** -balance_power
    train_fraction: float = 1.0       # fraction of training patient groups (data-efficiency experiment)
    eval_size: int = 160              # validation size used during training
    data_on_gpu: str = "auto"         # "auto" | "yes" | "no"
    amp: bool = True                  # bf16 autocast on CUDA
    crop_borders: bool = False
    seed: int = C.SEED
    quick_test: bool = False          # small subset, 2 epochs: checks everything runs
    quick_train_images: int = 3000
    quick_val_images: int = 1000
    aug: AugConfig = field(default_factory=AugConfig)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        d = dict(d)
        aug = AugConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.pop("aug", {}).items()})
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known, aug=aug)


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def select_train_patients(train_df: pd.DataFrame, fraction: float, seed: int = C.SEED) -> pd.DataFrame:
    """Nested subset of training patient groups (5% subset is inside the 10% subset, ...).

    Groups are shuffled once per class of their first scan (fixed seed), and the
    first `fraction` of each class's groups is taken, so the class mix stays
    roughly the same. The same subsets are used for every model.
    """
    if fraction >= 1.0:
        return train_df
    first_class = train_df.groupby("group_id")["class"].agg(lambda s: s.mode().iloc[0])
    rng = np.random.default_rng(seed)
    keep = []
    for cls in C.CLASSES:
        groups = np.array(sorted(first_class[first_class == cls].index))
        rng.shuffle(groups)
        keep.extend(groups[: max(1, int(round(fraction * len(groups))))])
    return train_df[train_df["group_id"].isin(set(keep))]


def load_split_images(splits: pd.DataFrame, images: np.ndarray, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """(N, 192, 192) uint8 images, int labels and the table rows of one split."""
    rows = splits[splits["split"] == split].reset_index(drop=True)
    idx = rows["cache_index"].to_numpy()
    order = np.argsort(idx)  # read the memory-mapped cache in file order (much faster)
    x = np.empty((len(idx), *images.shape[1:]), dtype=np.uint8)
    for s in range(0, len(order), 4096):  # chunks: never two full copies in RAM
        o = order[s : s + 4096]
        x[o] = images[idx[o]]
    y = rows["class"].map(C.CLASS_TO_IDX).to_numpy().astype(np.int64)
    return x, y, rows


def compute_mean_std(x: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    sample = x[rng.choice(len(x), size=min(n, len(x)), replace=False)].astype(np.float32) / 255.0
    return float(sample.mean()), float(sample.std())


def sampling_weights(y: np.ndarray, power: float) -> torch.Tensor:
    counts = np.bincount(y, minlength=len(C.CLASSES)).astype(np.float64)
    w = counts[y] ** -power
    return torch.from_numpy(w / w.sum())


def _place_data(x: np.ndarray, device: torch.device, mode: str) -> torch.Tensor:
    t = torch.from_numpy(x).unsqueeze(1)
    if device.type != "cuda" or mode == "no":
        return t.pin_memory() if device.type == "cuda" else t
    if mode == "auto":
        free, _ = torch.cuda.mem_get_info(device)
        need = t.numel() + 3.5 * 2**30  # data + room for training at batch 128
        if free < need:
            print(f"Training data stays in CPU RAM ({t.numel() / 2**30:.1f} GB data, {free / 2**30:.1f} GB GPU free)")
            return t.pin_memory()
    return t.to(device)


# ----------------------------------------------------------------------------
# Optimisation helpers
# ----------------------------------------------------------------------------

class EMA:
    """Exponential moving average of weights and BatchNorm buffers."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1 + self.updates) / (10 + self.updates))  # faster start
        if getattr(self, "_pairs", None) is None or self._src is not model:
            e_sd, m_sd = self.model.state_dict(), model.state_dict()
            self._src = model
            self._float = ([e_sd[k] for k in e_sd if e_sd[k].dtype.is_floating_point],
                           [m_sd[k] for k in e_sd if e_sd[k].dtype.is_floating_point])
            self._other = ([e_sd[k] for k in e_sd if not e_sd[k].dtype.is_floating_point],
                           [m_sd[k] for k in e_sd if not e_sd[k].dtype.is_floating_point])
            self._pairs = True
        torch._foreach_lerp_(self._float[0], self._float[1], 1 - d)  # one fused call, not ~120
        for e, m in zip(*self._other):
            e.copy_(m)


def param_groups(model: torch.nn.Module, weight_decay: float) -> list[dict]:
    """No weight decay on BatchNorm parameters and biases."""
    decay, no_decay = [], []
    for p in model.parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def basic_metrics(logits: np.ndarray, y: np.ndarray) -> dict:
    pred = logits.argmax(1)
    t = torch.from_numpy(logits)
    loss = float(F.cross_entropy(t, torch.from_numpy(y)))
    recalls = [float((pred[y == k] == k).mean()) if (y == k).any() else float("nan") for k in range(len(C.CLASSES))]
    return {
        "loss": loss,
        "acc": float((pred == y).mean()),
        "bal_acc": float(np.nanmean(recalls)),
        "recall": dict(zip(C.CLASSES, recalls)),
    }


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_model(cfg: TrainConfig) -> torch.nn.Module:
    return build_model(cfg.arch, num_classes=len(C.CLASSES), width=cfg.width, dropout=cfg.dropout)


# ----------------------------------------------------------------------------
# Sanity check: memorise one batch
# ----------------------------------------------------------------------------

def overfit_one_batch(cfg: TrainConfig, x: np.ndarray, y: np.ndarray, steps: int = 150, batch: int = 32) -> list[float]:
    """Train a fresh model on one fixed, un-augmented batch. Loss should go to ~0.

    If it doesn't, something is wrong with the model, labels or optimiser.
    """
    device = get_device()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    idx = np.concatenate([rng.choice(np.flatnonzero(y == k), batch // len(C.CLASSES), replace=False)
                          for k in range(len(C.CLASSES)) if (y == k).sum() >= batch // len(C.CLASSES)])
    mean, std = compute_mean_std(x[idx])
    xb = torch.from_numpy(x[idx]).unsqueeze(1).to(device).float().div(255).sub(mean).div(std)
    xb = F.interpolate(xb, size=(cfg.aug.out_size,) * 2, mode="bilinear", antialias=True)
    xb = xb.contiguous(memory_format=torch.channels_last)
    yb = torch.from_numpy(y[idx]).to(device)
    model = make_model(cfg).to(device).to(memory_format=torch.channels_last)
    model.dropout.p = 0.0
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    losses = []
    for _ in range(steps):
        with autocast(device, cfg.amp):
            loss = F.cross_entropy(model(xb).float(), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

def _resume_check(saved: dict, cfg: TrainConfig) -> None:
    diff = {k: (saved.get(k), getattr(cfg, k)) for k in RESUME_KEYS if saved.get(k) != getattr(cfg, k)}
    if diff:
        raise RuntimeError(
            f"{cfg.run_dir} holds a run with different settings {diff}. "
            "Use a new run_dir, or delete the old one to start again."
        )


def train(cfg: TrainConfig, splits: pd.DataFrame, images: np.ndarray, log=print) -> dict:
    """Train (or resume) a model. Returns {'run_dir', 'history', 'checkpoint'}."""
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = get_device()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # ---- data
    train_df_all = splits[splits["split"] == "train"]
    keep_groups = set(select_train_patients(train_df_all, cfg.train_fraction, cfg.seed)["group_id"])
    sub = splits[(splits["split"] != "train") | splits["group_id"].isin(keep_groups)]
    x_tr, y_tr, _ = load_split_images(sub, images, "train")
    x_va, y_va, _ = load_split_images(sub, images, "val")
    if cfg.quick_test:
        rng = np.random.default_rng(cfg.seed)
        ti = rng.choice(len(x_tr), size=min(cfg.quick_train_images, len(x_tr)), replace=False)
        vi = rng.choice(len(x_va), size=min(cfg.quick_val_images, len(x_va)), replace=False)
        x_tr, y_tr, x_va, y_va = x_tr[ti], y_tr[ti], x_va[vi], y_va[vi]
    mean, std = compute_mean_std(x_tr, seed=cfg.seed)
    log(f"train {len(x_tr)} images ({len(keep_groups)} patient groups) | val {len(x_va)} | "
        f"mean {mean:.4f} std {std:.4f} | device {device}")
    data_tr = _place_data(x_tr, device, cfg.data_on_gpu)
    y_tr_t = torch.from_numpy(y_tr).to(data_tr.device)
    weights = sampling_weights(y_tr, cfg.balance_power)

    # ---- model, optimiser, EMA
    model = make_model(cfg).to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(param_groups(model, cfg.weight_decay), lr=cfg.lr,
                          momentum=cfg.momentum, nesterov=cfg.nesterov)
    ema = EMA(model, cfg.ema_decay)
    steps_per_epoch = max(1, len(x_tr) // cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = int(cfg.warmup_epochs * steps_per_epoch)
    gen = torch.Generator().manual_seed(cfg.seed)
    history: list[dict] = []
    start_epoch, step = 0, 0

    ckpt_path = run_dir / "last.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        _resume_check(ck["config"], cfg)
        model.load_state_dict(ck["model"])
        ema.model.load_state_dict(ck["ema"])
        ema.updates = ck["ema_updates"]
        opt.load_state_dict(ck["optimizer"])
        gen.set_state(ck["generator"].cpu())  # map_location may have put it on the GPU
        history, start_epoch, step = ck["history"], ck["epoch"], ck["step"]
        log(f"Resumed from {ckpt_path} after epoch {start_epoch}")
    log(f"{cfg.arch}: {count_params(model) / 1e6:.2f} M parameters | {steps_per_epoch} steps/epoch | "
        f"{cfg.epochs} epochs")

    t_run = time.time()
    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        t0 = time.time()
        order = torch.multinomial(weights, steps_per_epoch * cfg.batch_size, replacement=True, generator=gen)
        order = order.to(data_tr.device)
        tot_loss = torch.zeros((), device=device)     # kept on the GPU: no sync every step
        tot_correct = torch.zeros((), device=device, dtype=torch.long)
        seen = 0
        for i in range(steps_per_epoch):
            idx = order[i * cfg.batch_size : (i + 1) * cfg.batch_size]
            xb = data_tr[idx].to(device, non_blocking=True)
            yb = y_tr_t[idx].to(device, non_blocking=True)
            lr = lr_at(step, total_steps, warmup_steps, cfg.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            x = augment_batch(xb, cfg.aug, mean, std).contiguous(memory_format=torch.channels_last)
            with autocast(device, cfg.amp):
                logits = model(x).float()
            loss = F.cross_entropy(logits, yb, label_smoothing=cfg.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ema.update(model)
            step += 1
            tot_loss += loss.detach() * len(yb)
            tot_correct += (logits.argmax(1) == yb).sum()
            seen += len(yb)
            if i % 100 == 99 and not torch.isfinite(loss):
                raise FloatingPointError(f"loss is {loss.item()} at step {step}; lower the learning rate")
        if not torch.isfinite(tot_loss):
            raise FloatingPointError(f"loss became {float(tot_loss)} in epoch {epoch + 1}; lower the learning rate")
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_train = time.time() - t0

        raw = basic_metrics(predict_logits(model, x_va, cfg.eval_size, mean, std, device=device, amp=cfg.amp), y_va)
        emm = basic_metrics(predict_logits(ema.model, x_va, cfg.eval_size, mean, std, device=device, amp=cfg.amp), y_va)
        t_epoch = time.time() - t0
        rec = {
            "epoch": epoch + 1, "lr": lr, "train_loss": float(tot_loss) / seen, "train_acc": int(tot_correct) / seen,
            "val_loss": raw["loss"], "val_acc": raw["acc"], "val_bal_acc": raw["bal_acc"],
            "ema_val_loss": emm["loss"], "ema_val_acc": emm["acc"], "ema_val_bal_acc": emm["bal_acc"],
            "val_recall": raw["recall"], "ema_val_recall": emm["recall"],
            "epoch_s": t_epoch, "train_s": t_train,
            "gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
        }
        history.append(rec)
        left = (cfg.epochs - epoch - 1) * t_epoch
        log(f"ep {epoch + 1:2d}/{cfg.epochs} | lr {lr:.4f} | train loss {rec['train_loss']:.3f} acc {rec['train_acc']:.3f} | "
            f"val acc {raw['acc']:.3f} bal {raw['bal_acc']:.3f} | EMA acc {emm['acc']:.3f} bal {emm['bal_acc']:.3f} | "
            f"{t_epoch:.0f}s/epoch, ~{left / 60:.0f} min left")

        torch.save({
            "config": cfg.to_dict(), "model": model.state_dict(), "ema": ema.model.state_dict(),
            "ema_updates": ema.updates, "optimizer": opt.state_dict(), "generator": gen.get_state(),
            "history": history, "epoch": epoch + 1, "step": step, "mean": mean, "std": std,
        }, run_dir / "last.pt.tmp")
        (run_dir / "last.pt.tmp").replace(ckpt_path)  # atomic: a crash never leaves a broken checkpoint
        (run_dir / "history.json").write_text(json.dumps(history, indent=1))

    final = {
        "arch": cfg.arch, "model_kwargs": {"width": cfg.width, "dropout": cfg.dropout, "in_channels": 1},
        "config": cfg.to_dict(), "classes": C.CLASSES, "mean": mean, "std": std,
        "model": model.state_dict(), "ema": ema.model.state_dict(), "history": history,
        "num_params": count_params(model), "epochs": cfg.epochs,
        "train_time_min": sum(h["epoch_s"] for h in history) / 60,
    }
    torch.save(final, run_dir / "final.pt")
    log(f"Done: {run_dir / 'final.pt'} ({(time.time() - t_run) / 60:.1f} min this session, "
        f"{final['train_time_min']:.1f} min total)")
    return {"run_dir": str(run_dir), "history": history, "checkpoint": str(run_dir / "final.pt")}


def load_trained(checkpoint: str | Path, which: str = "ema", device: torch.device | str | None = None):
    """Load final.pt -> (model, info). which = 'ema' or 'raw'."""
    device = torch.device(device) if device else get_device()
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_model(ck["arch"], num_classes=len(ck["classes"]), **ck["model_kwargs"])
    model.load_state_dict(ck["ema" if which == "ema" else "model"])
    model.to(device).to(memory_format=torch.channels_last).eval()
    return model, ck

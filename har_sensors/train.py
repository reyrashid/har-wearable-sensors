"""Train and evaluate one model.

Examples:
    python -m har_sensors.train --model cnn
    python -m har_sensors.train --model lstm --epochs 40
    python -m har_sensors.train --model rf_time_freq
    python -m har_sensors.train --model cnn --synthetic        # offline smoke test, not a result
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import (
    ACTIVITIES,
    HARData,
    channel_stats,
    load_uci_har,
    make_synthetic_har,
    standardise,
    subject_split,
)
from .features import build_features
from .models import build_model, count_parameters

TORCH_MODELS = ("cnn", "lstm")
BASELINE_MODELS = ("rf_time", "rf_time_freq")
ALL_MODELS = BASELINE_MODELS + TORCH_MODELS
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class TrainConfig:
    model: str = "cnn"
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    patience: int = 5
    seed: int = 42
    val_fraction: float = 0.2
    data_dir: str = str(PROJECT_ROOT / "data")
    synthetic: bool = False
    out_dir: str | None = None  # default: results/ (results_synthetic/ for synthetic data)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(cfg: TrainConfig) -> HARData:
    return make_synthetic_har(seed=cfg.seed) if cfg.synthetic else load_uci_har(Path(cfg.data_dir))


def resolve_out_dir(cfg: TrainConfig) -> Path:
    if cfg.out_dir:
        out = Path(cfg.out_dir)
    else:
        out = PROJECT_ROOT / ("results_synthetic" if cfg.synthetic else "results")
    out.mkdir(parents=True, exist_ok=True)
    return out


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    labels = list(range(len(ACTIVITIES)))
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "per_class": classification_report(
            y_true, y_pred, labels=labels, target_names=ACTIVITIES, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def plot_confusion(cm: list[list[int]], title: str, path: Path) -> None:
    cm_arr = np.array(cm)
    row_norm = cm_arr / np.maximum(cm_arr.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(row_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ACTIVITIES)), ACTIVITIES, rotation=45, ha="right")
    ax.set_yticks(range(len(ACTIVITIES)), ACTIVITIES)
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(j, i, cm_arr[i, j], ha="center", va="center",
                    color="white" if row_norm[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="Share of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Classical baseline
# --------------------------------------------------------------------------- #
def run_baseline(cfg: TrainConfig, data: HARData) -> dict:
    include_freq = cfg.model == "rf_time_freq"
    train_mask, _ = subject_split(data.subj_train, cfg.val_fraction, cfg.seed)
    # same training subjects as the neural networks, so the comparison is fair
    F_train = build_features(data.X_train[train_mask], include_freq)
    F_test = build_features(data.X_test, include_freq)

    start = time.time()
    clf = RandomForestClassifier(n_estimators=200, random_state=cfg.seed, n_jobs=-1)
    clf.fit(F_train, data.y_train[train_mask])
    train_seconds = time.time() - start

    metrics = compute_metrics(data.y_test, clf.predict(F_test))
    metrics.update(n_features=int(F_train.shape[1]), train_seconds=train_seconds)
    return metrics


# --------------------------------------------------------------------------- #
# Neural networks
# --------------------------------------------------------------------------- #
def _loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen)


@torch.no_grad()
def predict(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []
    for i in range(0, len(X), batch_size):
        logits = model(torch.from_numpy(X[i : i + batch_size]))
        preds.append(logits.argmax(dim=1).numpy())
    return np.concatenate(preds)


def run_torch(cfg: TrainConfig, data: HARData) -> dict:
    train_mask, val_mask = subject_split(data.subj_train, cfg.val_fraction, cfg.seed)
    X_tr, y_tr = data.X_train[train_mask], data.y_train[train_mask]
    X_val, y_val = data.X_train[val_mask], data.y_train[val_mask]

    # standardise with statistics from the training windows only
    mean, std = channel_stats(X_tr)
    X_tr, X_val, X_te = (standardise(a, mean, std) for a in (X_tr, X_val, data.X_test))

    model = build_model(cfg.model, n_channels=X_tr.shape[1], n_classes=len(ACTIVITIES))
    optimiser = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()
    loader = _loader(X_tr, y_tr, cfg.batch_size, shuffle=True, seed=cfg.seed)

    history = {"train_loss": [], "val_accuracy": []}
    best_val, best_state, epochs_without_gain = -1.0, None, 0
    start = time.time()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in loader:
            optimiser.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimiser.step()
            running += loss.item() * len(xb)
        val_acc = float(accuracy_score(y_val, predict(model, X_val)))
        history["train_loss"].append(running / len(X_tr))
        history["val_accuracy"].append(val_acc)
        print(f"[{cfg.model}] epoch {epoch:>2}  loss {history['train_loss'][-1]:.4f}  val acc {val_acc:.4f}")

        if val_acc > best_val:  # keep the best weights; stop when validation stops improving
            best_val, best_state, epochs_without_gain = val_acc, copy.deepcopy(model.state_dict()), 0
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= cfg.patience:
                print(f"[{cfg.model}] early stopping at epoch {epoch}")
                break
    train_seconds = time.time() - start

    model.load_state_dict(best_state)
    metrics = compute_metrics(data.y_test, predict(model, X_te))
    metrics.update(
        n_parameters=count_parameters(model),
        best_val_accuracy=best_val,
        epochs_run=len(history["train_loss"]),
        train_seconds=train_seconds,
        history=history,
    )
    return metrics


# --------------------------------------------------------------------------- #
# Entry points
# --------------------------------------------------------------------------- #
def run(cfg: TrainConfig, data: HARData | None = None) -> dict:
    """Train/evaluate cfg.model, save metrics and a confusion matrix, and return the metrics."""
    if cfg.model not in ALL_MODELS:
        raise ValueError(f"Unknown model '{cfg.model}'. Choose from {ALL_MODELS}.")
    set_seed(cfg.seed)
    data = data if data is not None else load_data(cfg)

    metrics = run_torch(cfg, data) if cfg.model in TORCH_MODELS else run_baseline(cfg, data)
    metrics.update(model=cfg.model, data_source=data.source, config=asdict(cfg))

    out = resolve_out_dir(cfg)
    (out / f"metrics_{cfg.model}.json").write_text(json.dumps(metrics, indent=2))
    plot_confusion(
        metrics["confusion_matrix"],
        f"{cfg.model}: test accuracy {metrics['accuracy']:.3f}",
        out / f"confusion_{cfg.model}.png",
    )
    print(f"[{cfg.model}] test accuracy {metrics['accuracy']:.4f}, macro-F1 {metrics['macro_f1']:.4f}")
    return metrics


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", choices=ALL_MODELS, default="cnn")
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--patience", type=int, default=TrainConfig.patience)
    parser.add_argument("--seed", type=int, default=TrainConfig.seed)
    parser.add_argument("--data-dir", default=TrainConfig.data_dir)
    parser.add_argument("--synthetic", action="store_true", help="use fake data (smoke test only)")
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()
    return TrainConfig(
        model=args.model, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        patience=args.patience, seed=args.seed, data_dir=args.data_dir,
        synthetic=args.synthetic, out_dir=args.out_dir,
    )


if __name__ == "__main__":
    run(parse_args())

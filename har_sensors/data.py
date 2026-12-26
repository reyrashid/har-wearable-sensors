"""Loading the UCI HAR dataset (smartphone accelerometer + gyroscope) and a synthetic stand-in.

UCI HAR in short: 30 volunteers wore a smartphone on the waist and performed six activities.
Accelerometer and gyroscope were sampled at 50 Hz and cut into windows of 128 samples (2.56 s).
The authors already split the volunteers into a training group (21) and a test group (9),
so no volunteer appears in both. We keep that split to avoid leakage between train and test.

Reference: Anguita et al., "A Public Domain Dataset for Human Activity Recognition Using
Smartphones", ESANN 2013.
"""

from __future__ import annotations

import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]
ACTIVITIES = [
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS", "SITTING", "STANDING", "LAYING",
]
SAMPLING_RATE_HZ = 50
WINDOW_LENGTH = 128
UCI_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)

MANUAL_DOWNLOAD_HELP = (
    "Could not download the dataset automatically. Download it manually from "
    "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones, "
    "unzip it (if the zip contains another zip, unzip that too) and pass the folder that "
    "contains 'train' and 'test' with --data-dir."
)


@dataclass
class HARData:
    X_train: np.ndarray   # (n_windows, 9 channels, 128 samples), float32
    y_train: np.ndarray   # (n_windows,), int64, values 0..5
    subj_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    subj_test: np.ndarray
    source: str           # "uci" or "synthetic"


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #
def find_dataset_root(base: Path) -> Path | None:
    """Return the folder that contains train/Inertial Signals and test/Inertial Signals."""
    if not base.exists():
        return None
    for inertial in base.rglob("Inertial Signals"):
        root = inertial.parent.parent
        if (root / "train" / "Inertial Signals").exists() and (
            root / "test" / "Inertial Signals"
        ).exists():
            return root
    return None


def download_uci_har(dest: Path) -> Path:
    """Download and unzip the dataset into dest (skipped if it is already there)."""
    dest.mkdir(parents=True, exist_ok=True)
    root = find_dataset_root(dest)
    if root is not None:
        return root

    zip_path = dest / "uci_har.zip"
    try:
        urllib.request.urlretrieve(UCI_URL, zip_path)
    except (urllib.error.URLError, OSError) as err:
        raise RuntimeError(f"{MANUAL_DOWNLOAD_HELP} (download error: {err})") from err

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest)
    root = find_dataset_root(dest)
    if root is None:  # the UCI zip may contain a second, nested zip
        for inner in list(dest.rglob("*.zip")):
            if inner != zip_path:
                with zipfile.ZipFile(inner) as zf:
                    zf.extractall(dest)
        root = find_dataset_root(dest)
    if root is None:
        raise RuntimeError(MANUAL_DOWNLOAD_HELP)
    return root


def _load_split(root: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    signals = [
        np.loadtxt(root / split / "Inertial Signals" / f"{name}_{split}.txt", dtype=np.float32)
        for name in SIGNALS
    ]
    X = np.stack(signals, axis=1)  # (n_windows, 9, 128)
    y = np.loadtxt(root / split / f"y_{split}.txt", dtype=np.int64) - 1  # labels 1..6 -> 0..5
    subjects = np.loadtxt(root / split / f"subject_{split}.txt", dtype=np.int64)
    return X, y, subjects


def load_uci_har(data_dir: Path) -> HARData:
    """Load the real dataset, downloading it first if needed."""
    data_dir = Path(data_dir)
    root = find_dataset_root(data_dir) or download_uci_har(data_dir)
    X_train, y_train, subj_train = _load_split(root, "train")
    X_test, y_test, subj_test = _load_split(root, "test")
    return HARData(X_train, y_train, subj_train, X_test, y_test, subj_test, source="uci")


# --------------------------------------------------------------------------- #
# Synthetic stand-in (for smoke tests and offline development ONLY)
# --------------------------------------------------------------------------- #
def make_synthetic_har(
    n_subjects: int = 30,
    windows_per_class_per_subject: int = 8,
    seed: int = 0,
    test_fraction: float = 0.3,
) -> HARData:
    """Generate fake sensor windows with the same shape as UCI HAR.

    Walking-type classes are sinusoids at different frequencies, static classes differ only in
    the direction of gravity. Each subject gets a small random offset. This lets the whole
    pipeline run without downloading anything. NEVER report results from this data.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(WINDOW_LENGTH) / SAMPLING_RATE_HZ
    walk_freq = {0: 1.8, 1: 2.2, 2: 1.4}
    gravity = {3: (0.0, 0.7, 0.7), 4: (0.0, 1.0, 0.1), 5: (1.0, 0.1, 0.0)}

    X, y, subj = [], [], []
    for s in range(1, n_subjects + 1):
        offset = rng.normal(0, 0.05, size=9)
        for label in range(6):
            for _ in range(windows_per_class_per_subject):
                w = np.zeros((9, WINDOW_LENGTH), dtype=np.float32)
                if label in walk_freq:
                    phase = rng.uniform(0, 2 * np.pi)
                    for c in range(3):
                        w[c] = 0.5 * np.sin(2 * np.pi * walk_freq[label] * t + phase + c)
                        w[3 + c] = 0.8 * np.sin(2 * np.pi * walk_freq[label] * t + phase - c)
                    w[6:9] = np.array([0.0, 1.0, 0.0])[:, None] + w[0:3]
                else:
                    w[6:9] = np.array(gravity[label])[:, None]
                w += offset[:, None] + rng.normal(0, 0.1, size=w.shape)
                X.append(w)
                y.append(label)
                subj.append(s)
    X = np.stack(X).astype(np.float32)
    y = np.array(y, dtype=np.int64)
    subj = np.array(subj, dtype=np.int64)

    n_test_subjects = max(1, int(round(n_subjects * test_fraction)))
    test_mask = subj > (n_subjects - n_test_subjects)
    return HARData(
        X[~test_mask], y[~test_mask], subj[~test_mask],
        X[test_mask], y[test_mask], subj[test_mask],
        source="synthetic",
    )


# --------------------------------------------------------------------------- #
# Preprocessing helpers
# --------------------------------------------------------------------------- #
def channel_stats(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and std, computed on training data only."""
    mean = X.mean(axis=(0, 2), keepdims=True)
    std = X.std(axis=(0, 2), keepdims=True) + 1e-8
    return mean, std


def standardise(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def subject_split(
    subjects: np.ndarray, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean masks (train, val) that split by SUBJECT, so no person is in both parts."""
    rng = np.random.default_rng(seed)
    unique = np.unique(subjects)
    n_val = max(1, int(round(len(unique) * val_fraction)))
    val_subjects = rng.choice(unique, size=n_val, replace=False)
    val_mask = np.isin(subjects, val_subjects)
    return ~val_mask, val_mask

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from har_sensors import features  # noqa: E402
from har_sensors.data import (  # noqa: E402
    ACTIVITIES,
    SAMPLING_RATE_HZ,
    WINDOW_LENGTH,
    channel_stats,
    find_dataset_root,
    make_synthetic_har,
    standardise,
    subject_split,
)
from har_sensors.models import CNN1D, LSTMClassifier, build_model  # noqa: E402
from har_sensors.train import TrainConfig, run, set_seed  # noqa: E402


@pytest.fixture(scope="module")
def small_data():
    return make_synthetic_har(n_subjects=12, windows_per_class_per_subject=4, seed=0)


def test_synthetic_data_has_uci_shape(small_data):
    assert small_data.X_train.shape[1:] == (9, WINDOW_LENGTH)
    assert small_data.X_train.dtype == np.float32
    assert set(np.unique(small_data.y_train)) == set(range(len(ACTIVITIES)))


def test_train_and_test_subjects_do_not_overlap(small_data):
    assert not set(small_data.subj_train.tolist()) & set(small_data.subj_test.tolist())


def test_subject_split_never_shares_a_subject(small_data):
    train_mask, val_mask = subject_split(small_data.subj_train, 0.25, seed=1)
    assert not set(small_data.subj_train[train_mask].tolist()) & set(
        small_data.subj_train[val_mask].tolist()
    )
    assert (train_mask | val_mask).all()


def test_standardise_uses_given_statistics():
    X = np.random.default_rng(0).normal(5, 2, size=(50, 9, WINDOW_LENGTH)).astype(np.float32)
    mean, std = channel_stats(X)
    Z = standardise(X, mean, std)
    assert Z.mean() == pytest.approx(0, abs=1e-3)
    assert Z.std() == pytest.approx(1, abs=1e-3)


def test_time_features_known_values():
    X = np.tile(np.arange(4, dtype=np.float32), (1, 1, 1))  # one window, one channel: 0,1,2,3
    f = features.time_features(X)[0]
    mean, std, mn, mx, median, energy = f
    assert (mean, mn, mx, median) == (1.5, 0, 3, 1.5)
    assert std == pytest.approx(np.std([0, 1, 2, 3]))
    assert energy == pytest.approx((0 + 1 + 4 + 9) / 4)


def test_dominant_frequency_of_a_pure_sine():
    t = np.arange(WINDOW_LENGTH) / SAMPLING_RATE_HZ
    freq = 2.0  # Hz; 2.0 Hz fits the 2.56 s window almost exactly
    X = np.sin(2 * np.pi * freq * t)[None, None, :].astype(np.float32)
    dominant = features.frequency_features(X)[0, 0]
    resolution = SAMPLING_RATE_HZ / WINDOW_LENGTH  # frequency spacing of the FFT, about 0.39 Hz
    assert abs(dominant - freq) <= resolution


def test_feature_shapes():
    X = np.zeros((5, 9, WINDOW_LENGTH), dtype=np.float32)
    assert features.build_features(X, include_frequency=False).shape == (5, 54)
    assert features.build_features(X, include_frequency=True).shape == (5, 72)


@pytest.mark.parametrize("model_cls", [CNN1D, LSTMClassifier])
def test_models_output_one_score_per_class(model_cls):
    out = model_cls()(torch.zeros(4, 9, WINDOW_LENGTH))
    assert out.shape == (4, len(ACTIVITIES))


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError):
        build_model("transformer")


def test_set_seed_makes_torch_reproducible():
    set_seed(3)
    a = torch.rand(3)
    set_seed(3)
    b = torch.rand(3)
    assert torch.equal(a, b)


def test_find_dataset_root_returns_none_for_empty_folder(tmp_path):
    assert find_dataset_root(tmp_path) is None


def test_baseline_beats_chance_and_is_reproducible(small_data, tmp_path):
    cfg = TrainConfig(model="rf_time_freq", synthetic=True, out_dir=str(tmp_path), seed=0)
    first = run(cfg, small_data)
    second = run(cfg, small_data)
    assert first["accuracy"] > 1 / len(ACTIVITIES) + 0.3
    assert first["accuracy"] == second["accuracy"]
    assert (tmp_path / "metrics_rf_time_freq.json").exists()


def test_cnn_trains_and_beats_chance(small_data, tmp_path):
    cfg = TrainConfig(model="cnn", epochs=3, synthetic=True, out_dir=str(tmp_path), seed=0)
    metrics = run(cfg, small_data)
    assert metrics["accuracy"] > 1 / len(ACTIVITIES) + 0.2
    assert metrics["epochs_run"] <= 3
    assert (tmp_path / "confusion_cnn.png").exists()

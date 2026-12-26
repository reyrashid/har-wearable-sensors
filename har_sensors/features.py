"""Hand-crafted features for the classical baseline.

Time-domain features describe the shape of each window. Frequency-domain features use a
Fourier transform and describe HOW FAST the signal oscillates, which is what separates
walking from walking upstairs.
"""

from __future__ import annotations

import numpy as np

from .data import SAMPLING_RATE_HZ


def time_features(X: np.ndarray) -> np.ndarray:
    """Mean, std, min, max, median and energy for every channel -> (n_windows, 6 * channels)."""
    feats = [
        X.mean(axis=2),
        X.std(axis=2),
        X.min(axis=2),
        X.max(axis=2),
        np.median(X, axis=2),
        (X**2).mean(axis=2),
    ]
    return np.concatenate(feats, axis=1)


def frequency_features(X: np.ndarray, fs: float = SAMPLING_RATE_HZ) -> np.ndarray:
    """Dominant frequency (Hz) and spectral energy for every channel -> (n_windows, 2 * channels).

    The mean is removed first so the constant (0 Hz) component, e.g. gravity, does not dominate.
    """
    n = X.shape[2]
    centred = X - X.mean(axis=2, keepdims=True)
    spectrum = np.abs(np.fft.rfft(centred, axis=2)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    dominant = freqs[spectrum.argmax(axis=2)]
    energy = spectrum.sum(axis=2) / n
    return np.concatenate([dominant, energy], axis=1)


def build_features(X: np.ndarray, include_frequency: bool) -> np.ndarray:
    feats = [time_features(X)]
    if include_frequency:
        feats.append(frequency_features(X))
    return np.concatenate(feats, axis=1).astype(np.float32)

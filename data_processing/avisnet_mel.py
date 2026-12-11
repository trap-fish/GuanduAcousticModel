"""Local implementation of the AVISNet 3-second spectrogram recipe.

Adapted from the AVISNet reference's birdnet_util/audio0.py (BirdNET-derived).
Only the 48 kHz, 128-band preprocessing path used by this project is included.
"""
from functools import lru_cache

import numpy as np
from scipy import signal

RATE = 48000
FFT = 1024
WINDOW = 512
BANDS = 128
FRAMES = 224
FMIN, FMAX = 150, 15000


@lru_cache(maxsize=1)
def _filters():
    sos = signal.butter(4, np.array([FMIN, FMAX]) / (RATE / 2),
                        btype="bandpass", output="sos")
    hz = np.fft.rfftfreq(FFT, 1 / RATE)
    bounds = 4581 * np.log10(1 + np.array([FMIN, FMAX]) / 1750)
    edges = 1750 * (10 ** (np.linspace(*bounds, BANDS + 2) / 4581) - 1)
    rising = (hz[:, None] - edges[:-2]) / np.diff(edges)[:-1]
    falling = (edges[2:] - hz[:, None]) / np.diff(edges)[1:]
    weights = np.maximum(0, np.minimum(rising, falling))
    weights /= weights.sum(axis=0)
    band = slice(hz.searchsorted(FMIN), hz.searchsorted(FMAX, side="right"))
    return sos, band, weights[band]


def spectrogram(clip):
    """Return a unit-scaled 128 x 224 image, with low frequencies at the bottom."""
    if clip.shape != (3 * RATE,):
        raise ValueError("Expected a three-second mono clip at 48 kHz")
    sos, band, weights = _filters()
    filtered = signal.sosfiltfilt(sos, clip)
    # The reference uses a 512-sample Hann window zero-padded to a 1024 FFT.
    hop = len(clip) // (FRAMES - 1) - 2
    _, _, magnitude = signal.spectrogram(
        filtered, fs=RATE, window=signal.windows.hann(WINDOW), nperseg=WINDOW,
        noverlap=WINDOW - hop, nfft=FFT, detrend=False, mode="magnitude")
    mel = (magnitude[band].T @ weights).T
    mel = (mel ** (1 / (1 + np.exp(1.2))))[::-1, :FRAMES]
    mel -= mel.min()
    peak = mel.max()
    if peak:
        mel /= peak
    return np.pad(mel, ((0, 0), (0, FRAMES - mel.shape[1])))

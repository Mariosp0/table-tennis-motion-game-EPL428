"""The game's stroke model: the 1D CNN from training/train_early.py, run in numpy.

It names the stroke from the start of a swing (trained on windows cut 40-300 ms
after the onset), because the game hits the ball the moment it reaches the
paddle. The weights live in models/early_cnn.npz (7,413 numbers); no TensorFlow
is needed at play time. A forward pass takes well under a millisecond.

Classes (5, strokes only): forehand drive, backhand drive, forehand topspin,
backhand slice, smash -> the game's stroke classes 1..5.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import windowing as W

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "models" / "early_cnn.npz"
SCALE = np.array([W.ACC_SCALE] * 3 + [W.GYRO_SCALE] * 3)


def _conv_same(x: np.ndarray, k: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1D convolution, 'same' padding, stride 1. x: (T, Cin), k: (K, Cin, Cout)."""
    K = k.shape[0]
    left = (K - 1) // 2
    xp = np.pad(x, ((left, K - 1 - left), (0, 0)))
    out = np.zeros((x.shape[0], k.shape[2]))
    for j in range(K):
        out += xp[j:j + x.shape[0]] @ k[j]
    return out + b


def _pool2(x: np.ndarray) -> np.ndarray:
    n = x.shape[0] // 2
    return x[:2 * n].reshape(n, 2, -1).max(axis=1)


class StrokeCNN:
    def __init__(self, path: Path = WEIGHTS) -> None:
        self.ok = path.exists()
        if not self.ok:
            return
        d = np.load(path)
        w = [d[f"arr_{i}"] for i in range(10)]
        self.c1, self.c2, self.c3, self.d1, self.d2 = (w[0], w[1]), (w[2], w[3]), (w[4], w[5]), (w[6], w[7]), (w[8], w[9])

    def probs(self, window: np.ndarray) -> np.ndarray:
        """window: (50, 6) model input -> probabilities of the 5 strokes."""
        x = np.maximum(_conv_same(window, *self.c1), 0)
        x = _pool2(x)
        x = np.maximum(_conv_same(x, *self.c2), 0)
        x = _pool2(x)
        x = np.maximum(_conv_same(x, *self.c3), 0)
        x = x.mean(axis=0)
        x = np.maximum(x @ self.d1[0] + self.d1[1], 0)
        z = x @ self.d2[0] + self.d2[1]
        e = np.exp(z - z.max())
        return e / e.sum()


def window_from_raw(raw: list, onset_pos: int) -> np.ndarray:
    """Build the model input from raw 200 Hz samples (g, dps) with the onset at `onset_pos`:
    0.2 s before the onset, everything seen since, the rest held at the last value
    (as in training), averaged to 100 Hz and scaled."""
    seg = list(raw[max(0, onset_pos - W.PRE_SAMPLES):])
    if onset_pos < W.PRE_SAMPLES:
        seg = [seg[0]] * (W.PRE_SAMPLES - onset_pos) + seg
    seg = seg[:W.WINDOW_RAW]
    seg += [seg[-1]] * (W.WINDOW_RAW - len(seg))
    a = np.asarray(seg, dtype=float).reshape(W.WINDOW_LEN, 2, 6).mean(axis=1)
    return a / SCALE

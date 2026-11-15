"""Swing detection and window building, identical to firmware/src/swing_detector.h.

Training windows must be cut exactly the way the board cuts them in Play mode,
so any change here must be made in the firmware too.
"""
from __future__ import annotations

import numpy as np

RATE_HZ = 200
ONSET_DPS = 400.0         # tuned on the first recording: movement between strokes reaches ~450 dps
ONSET_COUNT = 3
PRE_SAMPLES = 40          # 0.2 s before onset
POST_SAMPLES = 60         # 0.3 s from onset
WINDOW_RAW = PRE_SAMPLES + POST_SAMPLES
REFRACTORY_SAMPLES = 60   # 300 ms
WINDOW_LEN = WINDOW_RAW // 2
ACC_SCALE = 16.0
GYRO_SCALE = 1024.0
CHANNELS = ["ax", "ay", "az", "gx", "gy", "gz"]

ACC_CLIP_G = 15.9         # readings at or above this are treated as clipped
GYRO_CLIP_DPS = 1020.0


def gyro_magnitude(raw: np.ndarray) -> np.ndarray:
    """raw: (T, 6) in g and dps."""
    return np.sqrt((raw[:, 3:6] ** 2).sum(axis=1))


def detect_onsets(raw: np.ndarray, threshold: float = ONSET_DPS) -> list[int]:
    """Return onset sample indices whose full window fits inside `raw`.

    Same state machine as SwingDetector::push(): 3 samples in a row above the
    threshold, onset = first of them, capture until onset + 59, then ignore 60
    samples.
    """
    mag = gyro_magnitude(raw)
    onsets: list[int] = []
    above = remaining = refractory = 0
    capturing = False
    for i, m in enumerate(mag):
        if capturing:
            remaining -= 1
            if remaining == 0:
                capturing = False
                refractory = REFRACTORY_SAMPLES
            continue
        if refractory > 0:
            refractory -= 1
            above = 0
            continue
        above = above + 1 if m > threshold else 0
        if above == ONSET_COUNT and i + 1 >= PRE_SAMPLES + ONSET_COUNT:
            onsets.append(i - (ONSET_COUNT - 1))
            capturing = True
            remaining = POST_SAMPLES - ONSET_COUNT
            above = 0
    return [o for o in onsets if o + POST_SAMPLES <= len(raw)]


def cut_window(raw: np.ndarray, onset: int) -> np.ndarray:
    """(50, 6) float32 model input: pairs averaged to 100 Hz, scaled to about -1..1."""
    seg = raw[onset - PRE_SAMPLES: onset + POST_SAMPLES]
    assert seg.shape == (WINDOW_RAW, 6), seg.shape
    w = seg.reshape(WINDOW_LEN, 2, 6).mean(axis=1)
    w = w / np.array([ACC_SCALE] * 3 + [GYRO_SCALE] * 3)
    return w.astype(np.float32)


def window_power(raw: np.ndarray, onset: int) -> float:
    seg = raw[onset - PRE_SAMPLES: onset + POST_SAMPLES]
    return float(min(1.0, gyro_magnitude(seg).max() / GYRO_SCALE))


def filler_onsets(n_samples: int, taken: list[int], want: int) -> list[int]:
    """Evenly spaced extra windows for the 'none' class, not overlapping `taken`."""
    if want <= 0:
        return []
    lo, hi = PRE_SAMPLES, n_samples - POST_SAMPLES
    if hi <= lo:
        return []
    candidates = np.linspace(lo, hi, num=want * 3).astype(int)
    out: list[int] = []
    for c in candidates:
        if all(abs(c - t) >= WINDOW_RAW for t in taken + out):
            out.append(int(c))
        if len(out) == want:
            break
    return out


CUE_BEFORE_S = 0.2        # a stroke may start slightly before the beep (anticipation)
CUE_AFTER_S = 1.2         # ...or up to 1.2 s after it (reaction time)


def match_cues(onsets: list[int], cues: list[int], rate: int = RATE_HZ):
    """Split detections in a prompted stroke file into strokes and the rest.

    For each beep (cue sample index), the first detection whose onset lies in
    [cue - 0.2 s, cue + 1.2 s] is the stroke. Every other detection is a
    recovery or stray movement and is labelled class 0 ("none").
    Returns (stroke_onsets, other_onsets, missed_cue_count).
    """
    lo, hi = int(CUE_BEFORE_S * rate), int(CUE_AFTER_S * rate)
    used: set[int] = set()
    strokes: list[int] = []
    missed = 0
    for c in cues:
        hit = next((o for o in onsets if o not in used and c - lo <= o <= c + hi), None)
        if hit is None:
            missed += 1
        else:
            used.add(hit)
            strokes.append(hit)
    others = [o for o in onsets if o not in used]
    return strokes, others, missed


def clipped(raw: np.ndarray) -> tuple[int, int]:
    """Number of samples with clipped acceleration and clipped rotation."""
    acc = int((np.abs(raw[:, 0:3]) >= ACC_CLIP_G).any(axis=1).sum())
    gyr = int((np.abs(raw[:, 3:6]) >= GYRO_CLIP_DPS).any(axis=1).sum())
    return acc, gyr

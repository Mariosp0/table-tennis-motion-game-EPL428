"""Shared pieces of Step 2: dataset, evaluation folds, augmentation, the CNN and the baselines.

The model is the plan's 3-layer 1D CNN (about 7,400 parameters) on 50 x 6 windows
(0.5 s at 100 Hz, acceleration / 16 and rotation / 1024, see common/windowing.py).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from common import protocol as P

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = ROOT / "data" / "windows.npz"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CLASS_NAMES = P.CLASS_LABELS
N_CLASSES = len(P.CLASSES)
SEED = 428


# ---- Data -------------------------------------------------------------------------
def load(path: Path = WINDOWS) -> dict:
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out["set"] = set_numbers(out)
    return out


def set_numbers(d: dict) -> np.ndarray:
    """Which recording set each window comes from (1..5), for leave-one-set-out folds.
    Stroke and recovery windows take the set in their file name (forehand_drive_s3.csv);
    the single non-stroke file is split into 5 equal parts by position."""
    sets = np.zeros(len(d["y"]), dtype=np.int64)
    files = d["files"]
    for sess in np.unique(d["session"]):
        in_sess = d["session"] == sess
        for i in np.flatnonzero(in_sess):
            m = re.search(r"_s(\d+)\.csv$", str(files[i]))
            sets[i] = int(m.group(1)) if m else 1
        none_file = in_sess & np.array([str(f).startswith("none_") for f in files])
        if none_file.any():
            idx = np.flatnonzero(none_file)
            order = idx[np.argsort(d["onset"][idx])]
            for k, part in enumerate(np.array_split(order, 5)):
                sets[part] = k + 1
    return sets


def folds(d: dict) -> tuple[str, list[tuple[str, np.ndarray, np.ndarray]]]:
    """Leave-one-session-out when there are 2+ sessions (the plan), otherwise
    leave-one-set-out inside the single session. Returns (kind, [(name, train_idx, test_idx)])."""
    sessions = np.unique(d["session"])
    if len(sessions) >= 2:
        return "session", [(f"S{s}", np.flatnonzero(d["session"] != s), np.flatnonzero(d["session"] == s))
                           for s in sessions]
    sets = d["set"]
    return "set", [(f"set {s}", np.flatnonzero(sets != s), np.flatnonzero(sets == s)) for s in np.unique(sets)]


# ---- Augmentation (training only) -------------------------------------------------
def _rot_x(w: np.ndarray, deg: float) -> np.ndarray:
    """Rotate acceleration and rotation vectors about the sensor x axis (the handle axis
    in this mounting): models the board sitting at a slightly different angle."""
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    out = w.copy()
    for base in (0, 3):
        y, z = w[:, base + 1], w[:, base + 2]
        out[:, base + 1] = c * y - s * z
        out[:, base + 2] = s * y + c * z
    return out


def augment(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Plan: time shift up to 5 samples, amplitude 0.8-1.2, small noise, up to 15 deg
    rotation about the handle axis. Values stay clipped to the sensor's range."""
    out = np.empty_like(X)
    for i, w in enumerate(X):
        k = int(rng.integers(-5, 6))
        w = np.roll(w, k, axis=0)
        if k > 0:
            w[:k] = w[k]
        elif k < 0:
            w[k:] = w[k - 1]
        w = _rot_x(w, rng.uniform(-15, 15))
        w = w * rng.uniform(0.8, 1.2)
        w = w + rng.normal(0, 0.01, w.shape)
        out[i] = np.clip(w, -1.0, 1.0)
    return out.astype(np.float32)


# ---- Model ------------------------------------------------------------------------
def build_cnn():
    """The plan's CNN: 3 x Conv1D + pooling, global average pool, dense 32, softmax 6."""
    import tensorflow as tf
    from tensorflow.keras import layers
    m = tf.keras.Sequential([
        layers.Input((50, 6)),
        layers.Conv1D(16, 5, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(32, 5, padding="same", activation="relu"),
        layers.MaxPooling1D(2),
        layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(),
        layers.Dense(32, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(N_CLASSES, activation="softmax"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m


def fit_cnn(X_tr, y_tr, X_val=None, y_val=None, epochs: int = 60, seed: int = SEED, verbose: int = 0):
    """Adam 1e-3, batch 32, up to 60 epochs, early stopping after 10 without improvement.
    Fresh augmentation every epoch. Without a validation set, 15% of the training data
    (stratified) is held back for early stopping."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    if X_val is None:
        idx = np.arange(len(y_tr))
        val = np.concatenate([rng.choice(idx[y_tr == c], max(1, int(0.15 * (y_tr == c).sum())), replace=False)
                              for c in np.unique(y_tr)])
        keep = np.setdiff1d(idx, val)
        X_val, y_val, X_tr, y_tr = X_tr[val], y_tr[val], X_tr[keep], y_tr[keep]
    model = build_cnn()
    best = {"loss": np.inf, "weights": None, "wait": 0}
    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    for ep in range(epochs):
        h = model.fit(augment(X_tr, rng), y_tr, batch_size=32, epochs=1, verbose=0, shuffle=True)
        vl, va = model.evaluate(X_val, y_val, verbose=0)
        hist["loss"].append(h.history["loss"][0])
        hist["accuracy"].append(h.history["accuracy"][0])
        hist["val_loss"].append(vl)
        hist["val_accuracy"].append(va)
        if verbose:
            print(f"  epoch {ep + 1:2d}: loss {hist['loss'][-1]:.3f} acc {hist['accuracy'][-1]:.3f} "
                  f"val_loss {vl:.3f} val_acc {va:.3f}")
        if vl < best["loss"] - 1e-4:
            best = {"loss": vl, "weights": model.get_weights(), "wait": 0}
        else:
            best["wait"] += 1
            if best["wait"] >= 10:
                break
    model.set_weights(best["weights"])
    return model, hist


# ---- Baselines --------------------------------------------------------------------
def features(X: np.ndarray) -> np.ndarray:
    """48 hand-made features: 8 statistics per channel (mean, std, min, max, range,
    energy, position of the peak, mean absolute first difference)."""
    f = [X.mean(1), X.std(1), X.min(1), X.max(1), X.max(1) - X.min(1), (X ** 2).mean(1),
         np.abs(X).argmax(1) / X.shape[1], np.abs(np.diff(X, axis=1)).mean(1)]
    return np.concatenate(f, axis=1)


def fit_forest(X_tr, y_tr, seed: int = SEED):
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)
    rf.fit(features(X_tr), y_tr)
    return rf


def fit_mlp(X_tr, y_tr, seed: int = SEED):
    """MLP on the same 48 hand-made features (as in the lecture's motion example):
    standardised features, one hidden layer of 64 ReLU units, Adam, early stopping."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    mlp = make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64,), max_iter=2000,
                                                        early_stopping=True, n_iter_no_change=30,
                                                        random_state=seed))
    mlp.fit(features(X_tr), y_tr)
    return mlp


def fit_dtw_knn(X_tr, y_tr, k: int = 1):
    """k-nearest neighbours with dynamic time warping (Lecture 15): compares whole
    swings, letting one stretch in time against the other. Strong, but it stores
    every training window and compares a new swing with all of them."""
    from tslearn.neighbors import KNeighborsTimeSeriesClassifier
    knn = KNeighborsTimeSeriesClassifier(n_neighbors=k, metric="dtw",
                                         metric_params={"sakoe_chiba_radius": 5}, n_jobs=-1)
    knn.fit(X_tr, y_tr)
    return knn


def stroke_features(X: np.ndarray) -> np.ndarray:
    """The game's own features (game/stroke_id.py: rotation axis, grip, rotation size,
    peak force), computed on the model windows brought back to sensor units and 200 Hz."""
    from game.stroke_id import features as sid_features
    from common import windowing as W
    scale = np.array([W.ACC_SCALE] * 3 + [W.GYRO_SCALE] * 3)
    out = []
    for w in X:
        raw = np.repeat(w * scale, 2, axis=0)              # 100 samples, onset at 40
        f = sid_features([tuple(r) for r in raw], (0.0, 0.0, 0.0), W.PRE_SAMPLES)
        out.append(f if f is not None else [0.0] * 8)
    return np.array(out)


def fit_stroke_knn(X_tr, y_tr):
    """The game's current stroke recogniser (game/stroke_id.py): k-NN, k = 3, distance
    weighted, on its 8 swing features. The 'before' in the before/after comparison."""
    from sklearn.neighbors import KNeighborsClassifier
    knn = KNeighborsClassifier(n_neighbors=3, weights="distance")
    knn.fit(stroke_features(X_tr), y_tr)
    return knn


def macro_f1(y_true, y_pred) -> float:
    """Mean F1 over the classes present: every class counts equally, so the larger
    'None' class cannot hide weak strokes."""
    from sklearn.metrics import f1_score
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def majority(y_tr) -> int:
    return int(np.bincount(y_tr, minlength=N_CLASSES).argmax())


def confusion(y_true, y_pred) -> np.ndarray:
    cm = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm

"""Stroke model for the game: recognises a stroke from the START of a swing.

    python -m training.train_early            # evaluate per cut-off, train, export models/early_cnn.npz

The game hits the ball the moment it reaches the paddle, so it has to name the
stroke from the samples that have arrived by then, often only 50-120 ms after the
swing started (the full window is 300 ms). The board's CNN, trained on whole
windows, answers only ~0.35 s after the swing starts.

This trains the same 1D CNN (training/ml.py) on windows CUT at a random time
after the onset, with the rest held at the last value, exactly as the game builds
them (game/motion.py), and only on the 5 strokes: in the game a swing has already
been detected, so the question is which stroke, not whether. It reports
accuracy per cut-off with leave-one-set-out (leave-one-session-out once there are
2+ sessions) and exports the weights for a numpy forward pass in the game
(game/stroke_cnn.py), so the game does not need TensorFlow.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from common import windowing as W
from . import ml

ONSET_STEP = W.PRE_SAMPLES // 2          # onset index in the 100 Hz window (20)
CUTS_MS = (40, 60, 80, 100, 120, 160, 200, 300)
OUT = ml.MODELS / "early_cnn.npz"


def cut(X: np.ndarray, ms: np.ndarray) -> np.ndarray:
    """Hold each window's last known value after `ms` after the onset (100 Hz steps)."""
    out = X.copy()
    for i, m in enumerate(ms):
        keep = min(W.WINDOW_LEN, ONSET_STEP + max(1, int(m // 10)))
        out[i, keep:] = out[i, keep - 1]
    return out


def fit_early(X, y, rng, epochs=60, seed=ml.SEED):
    """Train on random cut-offs between 40 and 300 ms (a fresh draw every epoch)."""
    import tensorflow as tf
    from tensorflow.keras import layers
    tf.keras.utils.set_random_seed(seed)
    idx = np.arange(len(y))
    val = np.concatenate([rng.choice(idx[y == c], max(1, int(0.15 * (y == c).sum())), replace=False) for c in np.unique(y)])
    tr = np.setdiff1d(idx, val)
    m = tf.keras.Sequential([
        layers.Input((50, 6)),
        layers.Conv1D(16, 5, padding="same", activation="relu"), layers.MaxPooling1D(2),
        layers.Conv1D(32, 5, padding="same", activation="relu"), layers.MaxPooling1D(2),
        layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.GlobalAveragePooling1D(), layers.Dense(32, activation="relu"), layers.Dropout(0.3),
        layers.Dense(5, activation="softmax"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    Xv = cut(X[val], rng.uniform(40, 300, len(val)))
    best, wait, best_w = np.inf, 0, None
    for ep in range(epochs):
        Xa = cut(ml.augment(X[tr], rng), rng.uniform(40, 300, len(tr)))
        m.fit(Xa, y[tr], batch_size=32, epochs=1, verbose=0, shuffle=True)
        vl = m.evaluate(Xv, y[val], verbose=0)[0]
        if vl < best - 1e-4:
            best, wait, best_w = vl, 0, m.get_weights()
        else:
            wait += 1
            if wait >= 10:
                break
    m.set_weights(best_w)
    return m


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-eval", action="store_true", help="skip the cross-validation, just train and export")
    args = ap.parse_args()
    d = ml.load()
    strokes = d["y"] > 0
    X, y = d["X"][strokes], d["y"][strokes] - 1        # 5 strokes, labels 0..4
    rng = np.random.default_rng(ml.SEED)
    names = ml.CLASS_NAMES[1:]
    print(f"{len(y)} stroke windows")
    results = {}
    if not args.no_eval:
        sub = {k: v[strokes] for k, v in d.items() if isinstance(v, np.ndarray) and len(v) == len(d["y"])}
        kind, folds = ml.folds(sub)
        acc = {c: [] for c in CUTS_MS}
        cm = {c: np.zeros((5, 5), int) for c in CUTS_MS}
        for name, tr, te in folds:
            m = fit_early(X[tr], y[tr], rng)
            for c in CUTS_MS:
                p = m.predict(cut(X[te], np.full(len(te), c)), verbose=0).argmax(1)
                acc[c].append(float((p == y[te]).mean()))
                for t, q in zip(y[te], p):
                    cm[c][t, q] += 1
            print(f"  held out {name}: " + "  ".join(f"{c}ms {acc[c][-1] * 100:.0f}%" for c in CUTS_MS))
        print(f"\nleave-one-{kind}-out accuracy by how much of the swing has been seen:")
        for c in CUTS_MS:
            print(f"  {c:3d} ms after onset: {np.mean(acc[c]) * 100:5.1f}%")
        for c in (80, 120):
            print(f"\nconfusion at {c} ms (rows = true):")
            print("  " + " ".join(f"{n[:10]:>11s}" for n in names))
            for n, r in zip(names, cm[c]):
                print(f"  {n[:16]:16s} " + " ".join(f"{v:10d}" for v in r))
        results = {"kind": f"leave-one-{kind}-out", "accuracy_by_cut_ms": {str(c): float(np.mean(acc[c])) for c in CUTS_MS}}

    final = fit_early(X, y, rng)
    w = final.get_weights()
    np.savez(OUT, *w, classes=np.array(names))
    print(f"\nsaved {OUT.relative_to(ml.ROOT)} ({sum(a.size for a in w)} weights)")
    if results:
        path = ml.RESULTS / "metrics.json"
        metrics = json.loads(path.read_text()) if path.exists() else {}
        metrics["early_model"] = results
        path.write_text(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

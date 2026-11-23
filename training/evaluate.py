"""Step 3 evaluation: cross-validated accuracy of the CNN against the baselines.

    python -m training.evaluate              # all folds, plots 1, 2, 4, 5 and results/metrics.json

Folds: leave-one-session-out once there are 2+ sessions (the plan); with a single
session, leave-one-set-out (each of the 5 recording sets is held out once), which
tests on minutes of recording the model never saw, but not on a new day.

Baselines: always the most common class, and a random forest (100 trees) on 48
hand-made features (training/ml.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from common import windowing as W
from . import ml


def plot_examples(d: dict, path) -> None:
    """Plot 1: one example window per class, all 6 channels."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(ml.SEED)
    t = np.arange(W.WINDOW_LEN) * 10 - W.PRE_SAMPLES * 5
    fig, axes = plt.subplots(2, ml.N_CLASSES, figsize=(17, 5.2), sharex=True)
    for c in range(ml.N_CLASSES):
        idx = np.flatnonzero((d["y"] == c) & (d["source"] != "filler")) if c == 0 else np.flatnonzero(d["y"] == c)
        if not len(idx):
            idx = np.flatnonzero(d["y"] == c)
        w = d["X"][rng.choice(idx)]
        for k, lab in enumerate(("ax", "ay", "az")):
            axes[0, c].plot(t, w[:, k] * W.ACC_SCALE, label=lab)
        for k, lab in enumerate(("gx", "gy", "gz")):
            axes[1, c].plot(t, w[:, 3 + k] * W.GYRO_SCALE, label=lab)
        axes[0, c].set_title(ml.CLASS_NAMES[c], fontsize=10)
        for a in axes[:, c]:
            a.axvline(0, color="k", lw=0.6)
        axes[0, c].set_ylim(-16.5, 16.5)
        axes[1, c].set_ylim(-1080, 1080)
        axes[1, c].set_xlabel("ms from onset")
    axes[0, 0].set_ylabel("acceleration (g)")
    axes[1, 0].set_ylabel("rotation (deg/s)")
    axes[0, -1].legend(fontsize=8, loc="upper right")
    axes[1, -1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Plot 1 - one example window per class (0.5 s around the swing onset)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_balance(d: dict, path) -> None:
    """Plot 2: windows per class and per session."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sessions = np.unique(d["session"])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / len(sessions)
    for k, s in enumerate(sessions):
        counts = np.bincount(d["y"][d["session"] == s], minlength=ml.N_CLASSES)
        xs = np.arange(ml.N_CLASSES) + (k - (len(sessions) - 1) / 2) * width
        bars = ax.bar(xs, counts, width, label=f"S{s}")
        for b, n in zip(bars, counts):
            ax.text(b.get_x() + b.get_width() / 2, n + 2, str(n), ha="center", fontsize=8)
    ax.set_xticks(range(ml.N_CLASSES), ml.CLASS_NAMES, rotation=15)
    ax.set_ylabel("windows")
    ax.set_title(f"Plot 2 - windows per class and session ({len(d['y'])} in total)")
    ax.legend(title="session")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, title: str, path) -> None:
    """Plot 4 (and 8): confusion matrix with counts and row percentages."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pct = cm / np.maximum(1, cm.sum(1, keepdims=True))
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(ml.N_CLASSES):
        for j in range(ml.N_CLASSES):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i, j]}\n{pct[i, j] * 100:.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if pct[i, j] > 0.55 else "black")
    ax.set_xticks(range(ml.N_CLASSES), ml.CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(ml.N_CLASSES), ml.CLASS_NAMES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_per_fold(names, accs: dict, kind: str, path) -> None:
    """Plot 5: accuracy per held-out fold for the CNN and the baselines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.27
    for k, (label, vals) in enumerate(accs.items()):
        xs = np.arange(len(names)) + (k - 1) * width
        bars = ax.bar(xs, np.array(vals) * 100, width, label=f"{label} (mean {np.mean(vals) * 100:.1f}%)")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v * 100 + 1, f"{v * 100:.0f}", ha="center", fontsize=7)
    ax.axhline(85, color="r", ls="--", lw=0.8, label="target 85%")
    ax.set_xticks(range(len(names)), names)
    ax.set_ylim(0, 108)
    ax.set_ylabel("accuracy (%)")
    ax.set_title(f"Plot 5 - accuracy per held-out {kind}")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    d = ml.load()
    ml.RESULTS.mkdir(exist_ok=True)
    X, y = d["X"], d["y"]
    print(f"{len(y)} windows, {len(np.unique(d['session']))} session(s), per class {np.bincount(y).tolist()}")
    plot_examples(d, ml.RESULTS / "1_examples.png")
    plot_balance(d, ml.RESULTS / "2_balance.png")

    kind, fold_list = ml.folds(d)
    print(f"evaluation: leave-one-{kind}-out, {len(fold_list)} folds")
    accs = {"CNN": [], "Random forest": [], "Majority class": []}
    cm_cnn = np.zeros((ml.N_CLASSES, ml.N_CLASSES), dtype=np.int64)
    cm_rf = cm_cnn.copy()
    names = []
    t0 = time.time()
    for name, tr, te in fold_list:
        names.append(name)
        model, _ = ml.fit_cnn(X[tr], y[tr], epochs=args.epochs)
        p_cnn = model.predict(X[te], verbose=0).argmax(1)
        rf = ml.fit_forest(X[tr], y[tr])
        p_rf = rf.predict(ml.features(X[te]))
        maj = ml.majority(y[tr])
        a_cnn = float((p_cnn == y[te]).mean())
        a_rf = float((p_rf == y[te]).mean())
        a_maj = float((y[te] == maj).mean())
        accs["CNN"].append(a_cnn)
        accs["Random forest"].append(a_rf)
        accs["Majority class"].append(a_maj)
        cm_cnn += ml.confusion(y[te], p_cnn)
        cm_rf += ml.confusion(y[te], p_rf)
        print(f"  held out {name:7s} ({len(te):3d} windows): CNN {a_cnn * 100:5.1f}%  "
              f"forest {a_rf * 100:5.1f}%  majority {a_maj * 100:5.1f}%")
    print(f"done in {time.time() - t0:.0f} s")
    overall = {k: float(np.trace(c) / c.sum()) for k, c in (("CNN", cm_cnn), ("Random forest", cm_rf))}
    plot_confusion(cm_cnn, f"Plot 4 - CNN confusion matrix, leave-one-{kind}-out, all folds "
                           f"({overall['CNN'] * 100:.1f}% correct)", ml.RESULTS / "4_confusion_cv.png")
    plot_per_fold(names, accs, kind, ml.RESULTS / "5_per_fold.png")

    per_class = {ml.CLASS_NAMES[c]: float(cm_cnn[c, c] / max(1, cm_cnn[c].sum())) for c in range(ml.N_CLASSES)}
    metrics_path = ml.RESULTS / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["cross_validation"] = {
        "kind": f"leave-one-{kind}-out", "folds": names, "windows": int(len(y)),
        "sessions": [int(s) for s in np.unique(d["session"])],
        "accuracy_per_fold": accs,
        "accuracy_mean": {k: float(np.mean(v)) for k, v in accs.items()},
        "accuracy_pooled": overall,
        "cnn_recall_per_class": per_class,
        "cnn_confusion": cm_cnn.tolist(),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print("\nmean accuracy: " + ", ".join(f"{k} {np.mean(v) * 100:.1f}%" for k, v in accs.items()))
    print("CNN recall per class: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in per_class.items()))
    print(f"plots 1, 2, 4, 5 and metrics.json in {ml.RESULTS.relative_to(ml.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

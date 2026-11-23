"""Step 3 evaluation: cross-validated accuracy of the CNN against the baselines.

    python -m training.evaluate              # all folds, plots 1, 2, 4, 5 and results/metrics.json

Folds: leave-one-session-out once there are 2+ sessions (the plan); with a single
session, leave-one-set-out (each of the 5 recording sets is held out once), which
tests on minutes of recording the model never saw, but not on a new day.

Models compared (training/ml.py), each with accuracy and macro-F1 (every class
counts equally, so the larger "None" class cannot hide weak strokes):
- the CNN that runs on the board,
- k-NN with dynamic time warping (Lecture 15): a strong accuracy reference, but it
  stores every training window and compares each new swing with all of them,
- an MLP and a random forest on 48 hand-made features (8 statistics per channel),
- k-NN on the game's own swing features (game/stroke_id.py): the method the game
  used before the CNN, the "before" of the comparison,
- always the most common class.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

import numpy as np

# tslearn still uses a scikit-learn argument name that is being renamed; harmless.
warnings.filterwarnings("ignore", message=".*force_all_finite.*")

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


def plot_models(results: dict, kind: str, path) -> None:
    """Plot 5: mean accuracy and macro-F1 per model over the held-out folds (bars),
    with each fold as a dot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(results)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    xs = np.arange(len(names))
    for off, key, col, lab in ((-0.2, "acc", "#5b8def", "accuracy"), (0.2, "f1", "#f2a541", "macro-F1")):
        means = [np.mean(results[n][key]) * 100 for n in names]
        bars = ax.bar(xs + off, means, 0.38, color=col, label=lab)
        for b, m in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, m + 1.2, f"{m:.1f}", ha="center", fontsize=8)
        for i, n in enumerate(names):
            ax.scatter(np.full(len(results[n][key]), xs[i] + off), np.array(results[n][key]) * 100,
                       s=9, color="k", zorder=3)
    ax.axhline(85, color="r", ls="--", lw=0.8, label="target 85% accuracy")
    ax.set_xticks(xs, [n.replace(" (", "\n(") for n in names], fontsize=8)
    ax.set_ylim(0, 109)
    ax.set_ylabel("%")
    ax.set_title(f"Plot 5 - CNN against the baselines, leave-one-{kind}-out (dots = folds)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# name -> (fit(X_tr, y_tr) -> predict function, stored values in the model)
def _models():
    def cnn(X, y):
        m, _ = ml.fit_cnn(X, y)
        return (lambda Xt: m.predict(Xt, verbose=0).argmax(1)), int(m.count_params())

    def forest(X, y):
        rf = ml.fit_forest(X, y)
        nodes = sum(t.tree_.node_count for t in rf.estimators_)
        return (lambda Xt: rf.predict(ml.features(Xt))), int(nodes * 3)

    def mlp(X, y):
        m = ml.fit_mlp(X, y)
        net = m[-1]
        n = sum(w.size for w in net.coefs_) + sum(b.size for b in net.intercepts_)
        return (lambda Xt: m.predict(ml.features(Xt))), int(n)

    def dtw(X, y):
        m = ml.fit_dtw_knn(X, y)
        return (lambda Xt: m.predict(Xt)), int(X.size)

    def stroke_knn(X, y):
        m = ml.fit_stroke_knn(X, y)
        return (lambda Xt: m.predict(ml.stroke_features(Xt))), int(len(y) * 8)

    def majority(X, y):
        c = ml.majority(y)
        return (lambda Xt: np.full(len(Xt), c)), 1

    return {
        "CNN (on the board)": cnn,
        "k-NN + DTW": dtw,
        "MLP (48 features)": mlp,
        "Random forest (48 features)": forest,
        "k-NN on swing features (game, before)": stroke_knn,
        "Majority class": majority,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    d = ml.load()
    ml.RESULTS.mkdir(exist_ok=True)
    X, y = d["X"], d["y"]
    print(f"{len(y)} windows, {len(np.unique(d['session']))} session(s), per class {np.bincount(y).tolist()}")
    plot_examples(d, ml.RESULTS / "1_examples.png")
    plot_balance(d, ml.RESULTS / "2_balance.png")

    kind, fold_list = ml.folds(d)
    print(f"evaluation: leave-one-{kind}-out, {len(fold_list)} folds")
    models = _models()
    res = {n: {"acc": [], "f1": [], "ms": [], "stored": 0} for n in models}
    cms = {n: np.zeros((ml.N_CLASSES, ml.N_CLASSES), dtype=np.int64) for n in models}
    names = []
    t0 = time.time()
    for fname, tr, te in fold_list:
        names.append(fname)
        line = [f"  held out {fname:7s} ({len(te):3d}):"]
        for n, fit in models.items():
            predict, stored = fit(X[tr], y[tr])
            ts = time.perf_counter()
            p = np.asarray(predict(X[te]))
            ms = (time.perf_counter() - ts) * 1000 / len(te)
            res[n]["acc"].append(float((p == y[te]).mean()))
            res[n]["f1"].append(ml.macro_f1(y[te], p))
            res[n]["ms"].append(ms)
            res[n]["stored"] = stored
            cms[n] += ml.confusion(y[te], p)
            line.append(f"{n.split(' ')[0]} {res[n]['acc'][-1] * 100:.0f}%")
        print("  ".join(line))
    print(f"done in {time.time() - t0:.0f} s\n")

    cnn = "CNN (on the board)"
    pooled = {n: float(np.trace(c) / c.sum()) for n, c in cms.items()}
    plot_confusion(cms[cnn], f"Plot 4 - CNN confusion matrix, leave-one-{kind}-out, all folds "
                             f"({pooled[cnn] * 100:.1f}% correct)", ml.RESULTS / "4_confusion_cv.png")
    plot_models(res, kind, ml.RESULTS / "5_models.png")
    old5 = ml.RESULTS / "5_per_fold.png"
    if old5.exists():
        old5.unlink()

    print(f"{'model':40s} {'accuracy':>9s} {'macro-F1':>9s} {'ms/window (PC)':>15s} {'values stored':>14s}")
    for n, r in res.items():
        print(f"{n:40s} {np.mean(r['acc']) * 100:8.1f}% {np.mean(r['f1']) * 100:8.1f}% "
              f"{np.mean(r['ms']):15.3f} {r['stored']:14,d}")
    per_class = {ml.CLASS_NAMES[c]: float(cms[cnn][c, c] / max(1, cms[cnn][c].sum())) for c in range(ml.N_CLASSES)}
    print("\nCNN recall per class: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in per_class.items()))

    metrics_path = ml.RESULTS / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["cross_validation"] = {
        "kind": f"leave-one-{kind}-out", "folds": names, "windows": int(len(y)),
        "sessions": [int(s) for s in np.unique(d["session"])],
        "models": {n: {"accuracy_per_fold": r["acc"], "macro_f1_per_fold": r["f1"],
                       "accuracy_mean": float(np.mean(r["acc"])), "macro_f1_mean": float(np.mean(r["f1"])),
                       "accuracy_pooled": pooled[n], "ms_per_window_pc": float(np.mean(r["ms"])),
                       "values_stored": r["stored"], "confusion": cms[n].tolist()}
                   for n, r in res.items()},
        "cnn_recall_per_class": per_class,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"plots 1, 2, 4, 5 and metrics.json in {ml.RESULTS.relative_to(ml.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

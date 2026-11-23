"""Train the final stroke model on all recorded windows (Step 2).

    python -m training.make_windows          # data/raw -> data/windows.npz
    python -m training.train                 # -> models/stroke_cnn.keras, results/3_training.png
    python -m training.evaluate              # cross-validated accuracy and baselines
    python -m training.export_tflite         # 8-bit model for the board

15% of the windows (stratified) are held back for early stopping; plot 3 shows the
training and validation curves.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from . import ml


def plot_history(hist: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = np.arange(1, len(hist["loss"]) + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    a.plot(ep, hist["loss"], label="training")
    a.plot(ep, hist["val_loss"], label="validation")
    a.set_xlabel("epoch")
    a.set_ylabel("loss")
    a.legend()
    b.plot(ep, np.array(hist["accuracy"]) * 100, label="training (augmented)")
    b.plot(ep, np.array(hist["val_accuracy"]) * 100, label="validation")
    b.set_xlabel("epoch")
    b.set_ylabel("accuracy (%)")
    b.set_ylim(0, 102)
    b.legend()
    best = int(np.argmin(hist["val_loss"])) + 1
    for ax in (a, b):
        ax.axvline(best, color="k", ls=":", lw=0.8)
    fig.suptitle(f"Plot 3 - training curves (best epoch {best}, kept by early stopping)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    d = ml.load()
    X, y = d["X"], d["y"]
    print(f"training on {len(y)} windows from {len(np.unique(d['session']))} session(s)")
    model, hist = ml.fit_cnn(X, y, epochs=args.epochs, verbose=1)
    model.summary(print_fn=lambda s: print("  " + s))
    ml.MODELS.mkdir(exist_ok=True)
    ml.RESULTS.mkdir(exist_ok=True)
    out = ml.MODELS / "stroke_cnn.keras"
    model.save(out)
    plot_history(hist, ml.RESULTS / "3_training.png")
    best = int(np.argmin(hist["val_loss"]))
    metrics_path = ml.RESULTS / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics["final_model"] = {
        "windows": int(len(y)), "parameters": int(model.count_params()),
        "epochs_run": len(hist["loss"]), "best_epoch": best + 1,
        "val_accuracy": float(hist["val_accuracy"][best]), "val_loss": float(hist["val_loss"][best]),
    }
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"\n{model.count_params()} parameters; best epoch {best + 1}, validation accuracy "
          f"{hist['val_accuracy'][best] * 100:.1f}%")
    print(f"saved {out.relative_to(ml.ROOT)} and {(ml.RESULTS / '3_training.png').relative_to(ml.ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

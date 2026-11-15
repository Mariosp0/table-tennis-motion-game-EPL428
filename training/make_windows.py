"""Cut labelled 50 x 6 windows from the raw recordings.

    python -m training.make_windows               # all people -> data/windows.npz
    python -m training.make_windows --check S1    # quality check after a session

Stroke files: windows are found with the board's own detector, then matched to
the beeps saved in the `cue` column. The first detection after each beep is
the stroke; every other detection (the recovery back to ready, stray moves) is
class 0 "none", so the model learns to ignore recoveries.
Non-stroke file: every detector trip, topped up with evenly spaced windows so
each session contributes --none-per-session windows of class 0.

Each window also gets a `source`: stroke, recovery, nonstroke or filler.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from common import protocol as P
from common import windowing as W

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT = ROOT / "data" / "windows.npz"
CHECK_DIR = ROOT / "data" / "checks"


def load_csv(path: Path) -> tuple[np.ndarray, list[int] | None]:
    """Returns (raw (T, 6) in g and dps, cue row positions or None if no cue column)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # empty file
        data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if not data.size:
        return np.zeros((0, 6)), None
    cues = np.flatnonzero(data[:, 7] > 0).tolist() if data.shape[1] > 7 else None
    return data[:, 1:7], cues


def class_of(path: Path) -> int:
    name = path.stem.rsplit("_s", 1)[0]
    return P.CLASSES.index(name)


def windows_for_session(pdir: Path, none_per_session: int) -> dict:
    X, y, power, files, onsets_out, sources = [], [], [], [], [], []
    clip, missed = {}, {}
    none_files = sorted(pdir.glob("none_s*.csv"))

    def add(raw, o, cls, src, name):
        X.append(W.cut_window(raw, o))
        y.append(cls)
        power.append(W.window_power(raw, o))
        files.append(name)
        onsets_out.append(o)
        sources.append(src)

    for path in sorted(pdir.glob("*_s*.csv")):
        try:
            cls = class_of(path)
        except ValueError:
            print(f"  ignoring {path.name}: unknown class")
            continue
        raw, cues = load_csv(path)
        onsets = W.detect_onsets(raw)
        clip[path.name] = W.clipped(raw)
        if cls == 0:
            want = max(0, none_per_session // max(1, len(none_files)) - len(onsets))
            filler = W.filler_onsets(len(raw), onsets, want)
            for o in onsets:
                add(raw, o, 0, "nonstroke", path.name)
            for o in filler:
                add(raw, o, 0, "filler", path.name)
        elif cues is not None:
            strokes, others, missed[path.name] = W.match_cues(onsets, cues)
            for o in strokes:
                add(raw, o, cls, "stroke", path.name)
            for o in others:
                add(raw, o, 0, "recovery", path.name)
        else:  # old file without beeps: every detection is the stroke
            for o in onsets:
                add(raw, o, cls, "stroke", path.name)
    return {"X": X, "y": y, "power": power, "file": files, "onset": onsets_out,
            "source": sources, "clip": clip, "missed": missed}


def session_meta(pdir: Path) -> dict:
    m = pdir / "meta.json"
    return json.loads(m.read_text()) if m.exists() else {"hand": "R"}


def check(session: str, none_per_session: int, low: int, high: int) -> int:
    pdir = RAW_DIR / session
    if not pdir.exists():
        print(f"no recordings in {pdir}")
        return 1
    res = windows_for_session(pdir, none_per_session)
    y = np.array(res["y"], dtype=int)
    src = np.array(res["source"])
    ok = True
    print(f"{session}: {len(y)} windows")
    for ci, name in enumerate(P.CLASSES):
        n = int((y == ci).sum())
        flag = ""
        if ci > 0 and not (low <= n <= high):
            flag = f"  <-- outside {low}-{high}, re-record"
            ok = False
        extra = ""
        if ci == 0 and n:
            extra = "  (" + ", ".join(f"{s} {int((src[y == 0] == s).sum())}"
                                      for s in ("recovery", "nonstroke", "filler")) + ")"
        print(f"  {name:18s} {n:4d}{flag}{extra}")
    for f, m in res["missed"].items():
        if m:
            print(f"  {f}: {m} beeps without a stroke")
    for f, (a, g) in res["clip"].items():
        if a or g:
            print(f"  clipping in {f}: acc {a} samples, gyro {g} samples")
    if len(y):
        _plot_examples(session, np.array(res["X"]), y)
    return 0 if ok else 1


def _plot_examples(session: str, X: np.ndarray, y: np.ndarray, per_class: int = 10) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(len(P.CLASSES), 2, figsize=(11, 2.2 * len(P.CLASSES)), sharex=True)
    t = np.arange(W.WINDOW_LEN) * 10 - W.PRE_SAMPLES * 5  # ms relative to onset
    for ci, name in enumerate(P.CLASSES):
        idx = np.flatnonzero(y == ci)
        pick = rng.choice(idx, size=min(per_class, len(idx)), replace=False) if len(idx) else []
        for k in pick:
            axes[ci, 0].plot(t, X[k, :, 0:3] * W.ACC_SCALE, lw=0.6, alpha=0.6)
            axes[ci, 1].plot(t, X[k, :, 3:6] * W.GYRO_SCALE, lw=0.6, alpha=0.6)
        axes[ci, 0].set_ylabel(f"{name}\n(g)", fontsize=8)
        axes[ci, 1].set_ylabel("dps", fontsize=8)
        for a, lim in ((axes[ci, 0], W.ACC_CLIP_G), (axes[ci, 1], W.GYRO_CLIP_DPS)):
            a.axhline(lim, color="r", lw=0.5, ls="--")
            a.axhline(-lim, color="r", lw=0.5, ls="--")
            a.axvline(0, color="k", lw=0.5)
    axes[0, 0].set_title("Acceleration ax ay az")
    axes[0, 1].set_title("Rotation gx gy gz")
    axes[-1, 0].set_xlabel("ms from onset")
    axes[-1, 1].set_xlabel("ms from onset")
    fig.tight_layout()
    out = CHECK_DIR / f"{session}.png"
    fig.savefig(out, dpi=110)
    print(f"  plot of {per_class} random windows per class: {out.relative_to(ROOT)} (red = clipping level)")


def build_all(none_per_session: int) -> int:
    X, y, session, hand, power, files, onsets, sources = [], [], [], [], [], [], [], []
    pdirs = sorted((p for p in RAW_DIR.glob("S*") if p.is_dir() and p.name[1:].isdigit()),
                   key=lambda p: int(p.name[1:]))
    if not pdirs:
        print(f"no recordings under {RAW_DIR}")
        return 1
    for pdir in pdirs:
        res = windows_for_session(pdir, none_per_session)
        pid = int(pdir.name[1:])
        h = session_meta(pdir).get("hand", "R").upper()
        n = len(res["y"])
        X += res["X"]; y += res["y"]; power += res["power"]; files += res["file"]; onsets += res["onset"]
        sources += res["source"]
        session += [pid] * n
        hand += [h] * n
        print(f"{pdir.name} ({h}): {n} windows, per class {np.bincount(res['y'], minlength=6).tolist()}")
    np.savez_compressed(OUT, X=np.array(X, dtype=np.float32), y=np.array(y, dtype=np.int64),
                        session=np.array(session, dtype=np.int64), hand=np.array(hand),
                        power=np.array(power, dtype=np.float32), files=np.array(files),
                        onset=np.array(onsets, dtype=np.int64), source=np.array(sources),
                        classes=np.array(P.CLASSES))
    print(f"saved {len(y)} windows to {OUT.relative_to(ROOT)}, shape {np.array(X).shape}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", metavar="SESSION", help="quality check for one session, e.g. S1")
    ap.add_argument("--none-per-session", type=int, default=100)
    ap.add_argument("--low", type=int, default=95)
    ap.add_argument("--high", type=int, default=105)
    args = ap.parse_args()
    if args.check:
        return check(args.check.upper(), args.none_per_session, args.low, args.high)
    return build_all(args.none_per_session)


if __name__ == "__main__":
    sys.exit(main())

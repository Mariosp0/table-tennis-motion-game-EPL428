"""Build data/stroke_templates.json from labelled example swings.

    python -m tools.make_templates                 # from data/checks/motion_test
    python -m tools.make_templates --sessions      # also from data/raw/S*/ recordings

Prints a leave-one-out check: how often each example is recognised from the others.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from common import protocol as P
from common import windowing as W
from game.stroke_id import K, TEMPLATES, StrokeId, features

ROOT = Path(__file__).resolve().parents[1]
MOTION = ROOT / "data" / "checks" / "motion_test"
TEST_CLASS = {"forehand_drive": 1, "backhand_drive": 2, "forehand_topspin": 3, "backhand_slice": 4, "smash": 5,
              "aim_forehands": 1}


def swings_in(path: Path, cls: int, bias) -> list:
    d = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    raw = d[:, 1:7]
    cues = np.flatnonzero(d[:, 7] > 0) if d.shape[1] > 7 else None
    onsets = W.detect_onsets(raw)
    if cues is not None and len(cues):
        onsets, _, _ = W.match_cues(onsets, cues.tolist())
    out = []
    for o in onsets:
        f = features([tuple(r) for r in raw[o - 40:o + 60]], bias)
        if f is not None:
            out.append({"f": [round(v, 4) for v in f], "cls": cls, "src": path.name})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", action="store_true", help="also use data/raw/S*/ stroke recordings")
    args = ap.parse_args()
    bias = (0.0, 0.0, 0.0)
    still = MOTION / "01_ready_still.csv"
    if still.exists():
        bias = tuple(np.loadtxt(still, delimiter=",", skiprows=1)[:, 4:7].mean(0))
    examples = []
    for path in sorted(MOTION.glob("*.csv")):
        name = path.stem.split("_", 1)[1]
        if name in TEST_CLASS:
            examples += swings_in(path, TEST_CLASS[name], bias)
    if args.sessions:
        for path in sorted((ROOT / "data" / "raw").glob("S*/*_s*.csv")):
            name = path.stem.rsplit("_s", 1)[0]
            if name in P.CLASSES[1:]:
                examples += swings_in(path, P.CLASSES.index(name), bias)
    if not examples:
        print("no example swings found")
        return 1
    TEMPLATES.write_text(json.dumps({"bias": bias, "examples": examples}, indent=1))
    print(f"{len(examples)} example swings -> {TEMPLATES.relative_to(ROOT)}  per class {dict(Counter(e['cls'] for e in examples))}")

    # Leave-one-out check
    sid = StrokeId()
    right, confusion = 0, Counter()
    for i, e in enumerate(examples):
        sid.examples = [(x["f"], x["cls"]) for j, x in enumerate(examples) if j != i]
        got = sid.classify(e["f"])[0]
        right += got == e["cls"]
        confusion[(e["cls"], got)] += 1
    print(f"leave-one-out (k={K}): {right}/{len(examples)} recognised")
    names = ["", "FH drive", "BH drive", "FH topspin", "BH slice", "Smash"]
    for (true, got), n in sorted(confusion.items()):
        if true != got:
            print(f"  {names[true]} taken for {names[got]}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

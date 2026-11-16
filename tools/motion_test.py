"""Guided motion test: records labelled movements so the game's paddle mapping
can be built from real data.

    python -m tools.motion_test

Hold the paddle as you would to play. For each step the script explains the
movement, counts down, and beeps when to do each repetition. Each step is saved
to data/checks/motion_test/<nn>_<step>.csv (t_ms, ax, ay, az, gx, gy, gz, cue).
Press Enter to start each step; type r and Enter afterwards to redo it.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from common import protocol as P
from common.board_link import BoardLink, open_board
from training.record import beep, say, write_csv

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "checks" / "motion_test"

# (name, instruction, seconds, beeps: list of (time, what to do))
STEPS = [
    ("ready_still", "Stand in your ready position facing the table and hold the paddle STILL.", 5, []),
    ("push_forward", "From ready, make a short firm PUSH towards the net on each beep, then back to ready.",
     9, [(1.5, "push"), (4.5, "push"), (7.5, "push")]),
    ("turn_left_right", "Keep your hand in place and TURN the paddle face: left, back to centre, right, centre.",
     11, [(1.5, "turn LEFT"), (4, "centre"), (6.5, "turn RIGHT"), (9, "centre")]),
    ("reach_left_right", "Move your whole hand/arm sideways to REACH: left, centre, right, centre (like going for a wide ball).",
     11, [(1.5, "reach LEFT"), (4, "centre"), (6.5, "reach RIGHT"), (9, "centre")]),
    ("raise_lower", "Raise the paddle HIGH (like for a high ball), back to ready, then LOW (like a short ball), back.",
     11, [(1.5, "HIGH"), (4, "ready"), (6.5, "LOW"), (9, "ready")]),
    ("forehand_drive", "Forehand drive on each beep, back to ready after each.", 11,
     [(1.5, "swing"), (5, "swing"), (8.5, "swing")]),
    ("backhand_drive", "Backhand drive on each beep, back to ready after each.", 11,
     [(1.5, "swing"), (5, "swing"), (8.5, "swing")]),
    ("forehand_topspin", "Forehand topspin (low to high brush) on each beep.", 11,
     [(1.5, "swing"), (5, "swing"), (8.5, "swing")]),
    ("backhand_slice", "Backhand slice / push (high to low, open face) on each beep.", 11,
     [(1.5, "swing"), (5, "swing"), (8.5, "swing")]),
    ("smash", "Smash (overhead, downwards) on each beep.", 11,
     [(1.5, "swing"), (5, "swing"), (8.5, "swing")]),
    ("aim_forehands", "Forehand drives: 1st aimed to the LEFT side of the table, 2nd to the MIDDLE, 3rd to the RIGHT.",
     11, [(1.5, "aim LEFT"), (5, "aim MIDDLE"), (8.5, "aim RIGHT")]),
]


def record_step(link: BoardLink, seconds: float, cues_at: list) -> tuple[list, set]:
    link.drain_samples()
    out: list = []
    cues: set[int] = set()
    t0 = time.monotonic()
    pending = list(cues_at)
    while (now := time.monotonic()) - t0 < seconds:
        out.extend(link.drain_samples())
        if pending and now - t0 >= pending[0][0]:
            _, what = pending.pop(0)
            if out:
                cues.add(out[-1][0] + 5)
            beep(1000, 90)
            say(f"  >>> {what.upper()}")
        elif not pending or now - t0 < pending[0][0] - 0.8:
            say(f"  {seconds - (now - t0):4.1f} s")
        time.sleep(0.005)
    out.extend(link.drain_samples())
    return out, cues


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default="auto", help="board IP, auto, or ble")
    ap.add_argument("--only", help="record just this step")
    args = ap.parse_args()
    link = open_board(args.board, mode=P.MODE_RECORD).start()
    try:
        print("Looking for the board...")
        if not link.wait_connected(30):
            print("Board not found. Is it powered and on the same network?")
            return 2
        print(f"Board at {link.board_address()}. {len(STEPS)} short steps, about 3 minutes in total.\n")
        OUT.mkdir(parents=True, exist_ok=True)
        steps = [s for s in STEPS if not args.only or s[0] == args.only]
        for n, (name, text, secs, cues_at) in enumerate(steps, 1):
            while True:
                input(f"\n[{n}/{len(steps)}] {text}\n    Press Enter, then get ready (3 s)...")
                for k in (3, 2, 1):
                    say(f"  starting in {k}")
                    beep(600, 80)
                    time.sleep(1)
                samples, cues = record_step(link, secs, cues_at)
                print()
                if len(samples) < secs * 150:
                    print(f"  only {len(samples)} samples arrived; redoing")
                    continue
                path = OUT / f"{STEPS.index((name, text, secs, cues_at)) + 1:02d}_{name}.csv"
                write_csv(path, samples, cues)
                ans = input(f"  saved {path.relative_to(ROOT)} ({len(samples)} samples). Enter = next, r = redo: ")
                if ans.strip().lower() != "r":
                    break
        print("\nAll done. Tell Claude 'motion test done'.")
        return 0
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    finally:
        link.close()


if __name__ == "__main__":
    sys.exit(main())

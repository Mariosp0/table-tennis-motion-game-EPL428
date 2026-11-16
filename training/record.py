"""Guided recording session (Step 1), and the 60 s link check from week 1.

Either put the board on the PC's network (firmware/src/secrets.h) or join the
board's own Wi-Fi TTPaddle-XXXX. The board is found automatically. Record mode
is the default after power-on. Then:

    python -m training.record --check 60                 # week-1 checkpoint
    python -m training.record --session 1                # full session, ~25 min
    python -m training.record --session 1 --only smash --sets 2

One person records 5 sessions on different days; re-tape the board and vary
stance and grip between sessions. Evaluation leaves one session out.
Each set is saved as data/raw/S1/<class>_s<set>.csv with columns
t_ms, ax, ay, az, gx, gy, gz (g and degrees/second, 200 Hz). Existing files
are skipped, so an interrupted session can be resumed with the same command.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from common import protocol as P
from common import windowing as W
from common.board_link import BoardLink, open_board

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
STROKES = P.CLASSES[1:]
NONE_PROMPTS = ["walk around", "bounce on your feet", "wipe your forehead",
                "pick up a ball from the floor", "wave to someone", "adjust your grip", "stretch your arm"]


def beep(freq: int = 880, ms: int = 120) -> None:
    try:
        import winsound
        winsound.Beep(freq, ms)
    except Exception:
        sys.stdout.write("\a")
        sys.stdout.flush()


def say(line: str) -> None:
    sys.stdout.write("\r" + line.ljust(70))
    sys.stdout.flush()


def write_csv(path: Path, samples: list, cues: set[int] | None = None) -> None:
    """cues: board sample indices at which a swing beep sounded (stroke sets only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cues = cues or set()
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_ms", *W.CHANNELS, "cue"])
        for s in samples:
            w.writerow([s[1], *(f"{v:.4f}" for v in s[2:8]), 1 if s[0] in cues else 0])


def cue_positions(samples: list, cues: set[int]) -> list[int]:
    """Row positions of the cue samples within `samples`."""
    return [i for i, s in enumerate(samples) if s[0] in cues]


def as_array(samples: list) -> np.ndarray:
    return np.array([s[2:8] for s in samples], dtype=np.float64).reshape(-1, 6)


def set_report(samples: list, expect: int | None, cues: set[int] | None = None) -> str:
    raw = as_array(samples)
    if len(raw) == 0:
        return "NO DATA"
    onsets = W.detect_onsets(raw)
    acc_clip, gyr_clip = W.clipped(raw)
    if cues:
        strokes, others, missed = W.match_cues(onsets, cue_positions(samples, cues))
        msg = f"{len(raw)} samples, {len(strokes)}/{expect} strokes found, {len(others)} recoveries -> 'none'"
        if missed:
            msg += f", {missed} beeps without a stroke"
    else:
        msg = f"{len(raw)} samples, {len(onsets)} detections"
    if acc_clip or gyr_clip:
        msg += f", clipped samples acc={acc_clip} gyro={gyr_clip}"
    return msg


def record_span(link: BoardLink, seconds: float, on_tick=None) -> list:
    link.drain_samples()
    end = time.monotonic() + seconds
    out: list = []
    while time.monotonic() < end:
        if on_tick:
            on_tick(end - time.monotonic())
        out.extend(link.drain_samples())
        time.sleep(0.05)
    out.extend(link.drain_samples())
    return out


def run_check(link: BoardLink, seconds: int) -> int:
    print(f"Recording {seconds} s. Swing normally, walk around, swing again.")
    link.reset_counters()
    samples = record_span(link, seconds, lambda left: say(f"  {left:5.1f} s left"))
    print()
    check_csv = ROOT / "data" / "checks" / "link_check.csv"
    write_csv(check_csv, samples)
    print(f"Saved to {check_csv.relative_to(ROOT)}")
    raw = as_array(samples)
    lost = link.lost_samples
    total = len(samples) + lost
    rate = 0.0
    if len(samples) > 1:
        rate = (len(samples) - 1) / ((samples[-1][1] - samples[0][1]) / 1000.0)
    acc_clip, gyr_clip = W.clipped(raw) if len(raw) else (0, 0)
    loss_pct = 100.0 * lost / total if total else 100.0
    st = link.status
    print(f"Samples received : {len(samples)}  (lost on the link: {lost}, {loss_pct:.2f}%)")
    print(f"Board sample rate: {rate:.1f} Hz (target 200)")
    if st:
        print(f"Board counters   : read failures {st.read_failures}, queue drops {st.queue_drops}, battery {st.battery}%")
    if len(raw):
        mag = W.gyro_magnitude(raw)
        print(f"Peak |acc| {np.abs(raw[:, :3]).max():.2f} g, peak rotation {mag.max():.0f} dps")
        print(f"Swings detected  : {len(W.detect_onsets(raw))}")
    print(f"Clipped samples  : acc {acc_clip}, gyro {gyr_clip}")
    expected = seconds * W.RATE_HZ
    print(f"Coverage         : {len(samples)} of about {expected} expected")
    ok = total > 0 and loss_pct < 1.0 and abs(rate - 200) < 5 and len(samples) >= 0.97 * expected
    print("CHECKPOINT", "PASSED" if ok else "FAILED", "(under 1% lost, 200 Hz, full coverage; check clipping above)")
    return 0 if ok else 1


def run_session(link: BoardLink, args) -> int:
    session = f"S{args.session}"
    out_dir = RAW_DIR / session
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update({"session": session, "hand": args.hand.upper(), "notes": args.notes or meta.get("notes", ""), "date": meta.get("date", str(date.today())),
                 "swings_per_set": args.swings, "sets": args.sets, "rate_hz": W.RATE_HZ})
    meta_path.write_text(json.dumps(meta, indent=2))

    classes = [args.only] if args.only else STROKES + ["none"]
    for cls in classes:
        ci = P.CLASSES.index(cls)
        sets = 1 if cls == "none" else args.sets
        for s in range(1, sets + 1):
            path = out_dir / f"{cls}_s{s}.csv"
            if path.exists() and not args.overwrite:
                print(f"skip {path.name} (exists)")
                continue
            while True:
                link.send(P.label(args.session, ci, s))
                title = P.CLASS_LABELS[ci].upper()
                if cls == "none":
                    input(f"\n[{session}] NON-STROKE MOTION, {args.none_seconds} s. Keep moving, never swing. Enter to start")
                else:
                    input(f"\n[{session}] {title}  set {s}/{sets}: {args.swings} swings, one per beep, "
                          f"back to ready after each. Enter to start")
                for k in (3, 2, 1):
                    say(f"  starting in {k}")
                    beep(660, 100)
                    time.sleep(1)
                cues: set[int] = set()
                if cls == "none":
                    samples = _record_none(link, args.none_seconds)
                else:
                    samples = _record_strokes(link, args.swings, args.interval, cues)
                print()
                expect = None if cls == "none" else args.swings
                print("  ", set_report(samples, expect, cues))
                if len(samples) < W.RATE_HZ:
                    input("  Almost no data arrived (link lost?). Enter to redo")
                    continue
                ans = input("  Keep this set? [Y/n/r=redo] ").strip().lower()
                if ans in ("", "y"):
                    write_csv(path, samples, cues)
                    print(f"  saved {path.relative_to(ROOT)}")
                    break
                if ans == "n":
                    break
    print("\nSession finished. Next: python -m training.make_windows --check", session)
    return 0


def _record_strokes(link: BoardLink, swings: int, interval: float, cues: set[int]) -> list:
    """Beep once per swing; add the board sample index at each beep to `cues`."""
    link.drain_samples()
    out: list = []
    t0 = time.monotonic() + 1.0
    for k in range(swings):
        cue = t0 + k * interval
        while time.monotonic() < cue:
            out.extend(link.drain_samples())
            time.sleep(0.005)
        out.extend(link.drain_samples())
        # Newest sample on the PC lags the board by one packet plus Wi-Fi (~50 ms).
        cues.add(out[-1][0] + 10 if out else 0)
        beep(1000, 80)
        say(f"  SWING {k + 1}/{swings}")
    end = time.monotonic() + interval
    while time.monotonic() < end:
        out.extend(link.drain_samples())
        time.sleep(0.02)
    out.extend(link.drain_samples())
    return out


def _record_none(link: BoardLink, seconds: int) -> list:
    shown = [-1]

    def tick(left: float) -> None:
        i = int((seconds - left) // 20) % len(NONE_PROMPTS)
        if i != shown[0]:
            shown[0] = i
            beep(500, 60)
        say(f"  {NONE_PROMPTS[i]:32s} {left:5.0f} s left")

    return record_span(link, seconds, tick)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--board", default="auto", help="board IP, auto (127.0.0.1 for tools/fake_board.py), or ble for Bluetooth")
    ap.add_argument("--port", type=int, default=P.UDP_PORT)
    ap.add_argument("--check", type=int, metavar="SECONDS", help="link check instead of a session")
    ap.add_argument("--session", type=int, help="session number 1..5, one per day")
    ap.add_argument("--notes", help="what varied this session, e.g. 're-taped, tired'")
    ap.add_argument("--hand", choices=["L", "R", "l", "r"], default="R")
    ap.add_argument("--only", choices=P.CLASSES, help="record just one class")
    ap.add_argument("--sets", type=int, default=5)
    ap.add_argument("--swings", type=int, default=20)
    ap.add_argument("--interval", type=float, default=3.0,
                    help="seconds between swing beeps; keep the stroke's recovery clear of the next beep")
    ap.add_argument("--none-seconds", type=int, default=180)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.check is None and not (args.session and 1 <= args.session <= 99):
        ap.error("give --check SECONDS or --session N")

    link = open_board(args.board, args.port, mode=P.MODE_RECORD).start()
    try:
        print("Looking for the board..." if args.board == "auto" else f"Waiting for the board at {args.board}...")
        if not link.wait_connected(30):
            print("No packets from the board. Is it powered, and on the same network as this PC?")
            print("(Its OLED shows the network and IP it is using after power-on.)")
            return 2
        print(f"Board connected at {link.board_address()}.")
        return run_check(link, args.check) if args.check is not None else run_session(link, args)
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
    finally:
        link.close()


if __name__ == "__main__":
    sys.exit(main())

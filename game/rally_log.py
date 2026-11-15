"""Per-return log for the learned bot (stretch goal).

Every time the player meets the ball, one row records the situation (incoming
speed, spin, depth, side, score) and the player's answer (stroke, power,
timing error, outcome). After about 500 returns a nearest-neighbour bot can
copy the player's style.
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "data" / "rallies"
FIELDS = ["time", "input", "level", "incoming_speed", "incoming_spin", "bounce_depth", "contact_x",
          "contact_z", "score_you", "score_opp", "stroke", "power", "timing_err_ms", "outcome"]


class RallyLog:
    def __init__(self, input_name: str, level: str, enabled: bool = True) -> None:
        self.enabled = enabled
        self.input_name = input_name
        self.level = level
        self.path = LOG_DIR / f"rallies_{time.strftime('%Y%m%d')}.csv"

    def write(self, **row) -> None:
        if not self.enabled:
            return
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        new = not self.path.exists()
        row = {"time": time.strftime("%H:%M:%S"), "input": self.input_name, "level": self.level, **row}
        with self.path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in FIELDS})

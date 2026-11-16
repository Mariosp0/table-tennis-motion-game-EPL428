"""Rival bots and your skill rating.

You climb a ladder of eight rival bots, each with its own look and style. Beat a
rival to unlock the next one. Every match moves your skill rating, Elo style:
beating a stronger rival gains more than beating a weaker one, and a big
margin counts a little extra. Progress is saved in data/profile.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .bots import Level

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "data" / "profile.json"
START_RATING = 100
K = 64


@dataclass(frozen=True)
class Look:
    shirt: tuple[int, int, int]
    shorts: tuple[int, int, int]
    hair: tuple[int, int, int]
    skin: tuple[int, int, int]
    rubber: tuple[int, int, int]
    band: tuple[int, int, int] | None = None     # headband / accent, or None


@dataclass(frozen=True)
class Rival:
    key: str
    name: str
    style: str           # one line for the menu
    rating: int
    level: Level
    look: Look


def _lv(name, spread, unforced, strokes, speed, aim, move, smash=0.7):
    return Level(name, spread, unforced, strokes, speed, aim, move, smash)


RIVALS: list[Rival] = [
    Rival("pip", "Pip", "Just started. Keeps it gentle.", 0,
          _lv("Pip", 0.140, 0.26, "drives", 0.62, False, 1.6),
          Look((250, 196, 60), (60, 70, 90), (90, 60, 40), (238, 196, 160), (220, 60, 60))),
    Rival("rosa", "Rosa", "Steady drives, few mistakes.", 250,
          _lv("Rosa", 0.110, 0.17, "drives", 0.72, False, 1.9),
          Look((236, 92, 140), (40, 40, 60), (40, 26, 20), (210, 160, 120), (40, 40, 44), (255, 255, 255))),
    Rival("theo", "Theo", "Mixes in a sneaky backhand slice.", 500,
          _lv("Theo", 0.090, 0.13, "drives+slice", 0.80, False, 2.2),
          Look((70, 170, 110), (230, 230, 230), (230, 190, 90), (240, 205, 170), (210, 50, 50))),
    Rival("juno", "Juno", "Fast feet, gets everything back.", 800,
          _lv("Juno", 0.070, 0.10, "drives+slice", 0.86, False, 2.8),
          Look((120, 90, 220), (30, 30, 50), (20, 20, 28), (150, 105, 75), (30, 30, 34), (250, 210, 70))),
    Rival("kai", "Kai", "Loves topspin and the big smash.", 1100,
          _lv("Kai", 0.055, 0.08, "all", 0.92, False, 2.6, smash=0.85),
          Look((240, 120, 50), (40, 50, 70), (60, 40, 30), (225, 180, 140), (200, 40, 50))),
    Rival("vera", "Vera", "Finds your weak side.", 1450,
          _lv("Vera", 0.045, 0.06, "all", 0.96, True, 2.8),
          Look((50, 150, 220), (250, 250, 250), (150, 60, 40), (235, 195, 165), (30, 30, 34), (240, 60, 80))),
    Rival("dax", "Dax", "Relentless pace, rarely misses.", 1800,
          _lv("Dax", 0.035, 0.04, "all", 1.02, True, 3.1),
          Look((40, 44, 56), (200, 40, 50), (240, 240, 245), (120, 85, 60), (200, 30, 40), (90, 220, 240))),
    Rival("nova", "Nova", "The champion. Good luck.", 2200,
          _lv("Nova", 0.025, 0.025, "all", 1.08, True, 3.4, smash=0.9),
          Look((245, 245, 250), (230, 180, 40), (250, 220, 120), (230, 190, 150), (220, 30, 50), (230, 180, 40))),
]
RIVAL_BY_KEY = {r.key: r for r in RIVALS}

PLAYER_LOOK = Look((40, 120, 200), (30, 34, 48), (50, 34, 26), (205, 160, 125), (214, 48, 58))


@dataclass
class Result:
    old: int
    new: int
    unlocked: Rival | None


@dataclass
class Profile:
    rating: int = START_RATING
    beaten: list[str] = field(default_factory=list)
    wins: int = 0
    losses: int = 0
    path: Path = PROFILE

    @classmethod
    def load(cls, path: Path = PROFILE) -> "Profile":
        try:
            d = json.loads(path.read_text())
            return cls(int(d.get("rating", START_RATING)), list(d.get("beaten", [])),
                       int(d.get("wins", 0)), int(d.get("losses", 0)), path)
        except (OSError, ValueError):
            return cls(path=path)

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"rating": self.rating, "beaten": self.beaten,
                                             "wins": self.wins, "losses": self.losses}, indent=1))
        except OSError:
            pass                      # progress is a nicety; never stop the game for it

    def unlocked(self, i: int) -> bool:
        return i == 0 or RIVALS[i - 1].key in self.beaten

    def next_index(self) -> int:
        """The first rival not yet beaten (the one to play next)."""
        for i, r in enumerate(RIVALS):
            if r.key not in self.beaten:
                return i
        return len(RIVALS) - 1

    def record(self, rival: Rival, won: bool, you: int, opp: int) -> Result:
        expected = 1.0 / (1.0 + 10 ** ((rival.rating - self.rating) / 400.0))
        margin = 1.0 + min(0.5, abs(you - opp) / 22.0)         # 11-0 counts 1.5x, 11-9 about 1.1x
        old = self.rating
        self.rating = max(0, round(self.rating + K * margin * ((1.0 if won else 0.0) - expected)))
        unlocked = None
        if won:
            self.wins += 1
            if rival.key not in self.beaten:
                self.beaten.append(rival.key)
                i = RIVALS.index(rival)
                if i + 1 < len(RIVALS):
                    unlocked = RIVALS[i + 1]
        else:
            self.losses += 1
        self.save()
        return Result(old, self.rating, unlocked)

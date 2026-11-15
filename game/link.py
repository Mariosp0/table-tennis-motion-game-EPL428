"""Swing inputs for the game: keyboard, the board over UDP, or an automatic player.

Every input produces SwingEvent objects whose `onset` is on the PC's monotonic
clock, so the game judges timing from when the swing started, not from when
the message arrived.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass

import pygame

from common import protocol as P
from common.board_link import BoardLink

AUTO_CLASS = -1          # "pick forehand or backhand from the ball's side"


@dataclass
class SwingEvent:
    onset: float         # PC monotonic time of the swing onset
    cls: int             # 0..5, or AUTO_CLASS
    confidence: float
    power: float
    source: str


# ---- Keyboard ---------------------------------------------------------------
KEYMAP = {
    pygame.K_j: 1,       # forehand drive
    pygame.K_f: 2,       # backhand drive
    pygame.K_u: 3,       # forehand topspin
    pygame.K_v: 4,       # backhand slice
    pygame.K_SPACE: 5,   # smash
}
KEY_HELP = [("J", "FH drive"), ("F", "BH drive"), ("U", "FH topspin"), ("V", "BH slice"), ("Space", "Smash")]
FULL_POWER_HOLD_S = 0.35


class KeyboardInput:
    """Key press = swing onset, hold time = power (0.35 s for full power)."""
    name = "Keyboard"

    def __init__(self) -> None:
        self.down: dict[int, float] = {}
        self.events: list[SwingEvent] = []

    def handle(self, event: pygame.event.Event, now: float) -> None:
        if event.type == pygame.KEYDOWN and event.key in KEYMAP and event.key not in self.down:
            self.down[event.key] = now
        elif event.type == pygame.KEYUP and event.key in self.down:
            t0 = self.down.pop(event.key)
            power = min(1.0, (now - t0) / FULL_POWER_HOLD_S)
            self.events.append(SwingEvent(t0, KEYMAP[event.key], 1.0, power, "keyboard"))

    def held_power(self, now: float) -> float:
        return max((min(1.0, (now - t) / FULL_POWER_HOLD_S) for t in self.down.values()), default=0.0)

    def poll(self, now: float) -> list[SwingEvent]:
        out, self.events = self.events, []
        return out

    def status(self) -> str:
        return "Keyboard"

    def send_score(self, you: int, opp: int, over: bool) -> None:
        pass

    def close(self) -> None:
        pass


# ---- Board ------------------------------------------------------------------
class BoardInput:
    """Swing messages from the board in Play mode. Class 255 (no model on the
    board yet) becomes AUTO_CLASS so the game can be played with timing and
    power before the classifier exists."""
    name = "Board"

    def __init__(self, board_ip: str = "auto") -> None:
        self.link = BoardLink(board_ip, mode=P.MODE_PLAY).start()
        self._last_score: tuple | None = None

    def handle(self, event, now: float) -> None:
        pass

    def held_power(self, now: float) -> float:
        return 0.0

    def poll(self, now: float) -> list[SwingEvent]:
        out = []
        while self.link.swings:
            onset, pkt = self.link.swings.popleft()
            cls = AUTO_CLASS if pkt.cls == P.NO_MODEL else pkt.cls
            conf = 1.0 if pkt.cls == P.NO_MODEL else pkt.confidence
            out.append(SwingEvent(onset, cls, conf, pkt.power, "board"))
        return out

    def status(self) -> str:
        if self.link.connected():
            st = self.link.status
            batt = f", batt {st.battery}%" if st and st.battery >= 0 else ""
            return f"Board {self.link.board_address()}{batt}"
        return "Board: searching..."

    def send_score(self, you: int, opp: int, over: bool) -> None:
        if self._last_score != (you, opp, over):
            self._last_score = (you, opp, over)
            self.link.send(P.score(you, opp, over))

    def close(self) -> None:
        self.link.close()


# ---- Automatic player (demo mode, tests) --------------------------------------
class AutoInput:
    """Plays for you: swings near the ideal moment, with board-like message delay."""
    name = "Demo"

    def __init__(self, rng: random.Random, spread: float = 0.06, delay: float = 0.3) -> None:
        self.rng = rng
        self.spread = spread
        self.delay = delay
        self.scheduled: list[tuple[float, SwingEvent]] = []
        self.planned_for: float | None = None

    def plan(self, ideal_onset: float | None, contact_x: float, serving: bool, now: float) -> None:
        if serving and not self.scheduled and self.planned_for != -1.0:
            self.planned_for = -1.0
            ev = SwingEvent(now + 0.8, 1, 1.0, 0.7, "demo")
            self.scheduled.append((ev.onset + self.delay, ev))
        if ideal_onset is not None and self.planned_for != ideal_onset:
            self.planned_for = ideal_onset
            onset = ideal_onset + self.rng.gauss(0, self.spread)
            fh = contact_x >= 0
            cls = (3 if self.rng.random() < 0.4 else 1) if fh else (4 if self.rng.random() < 0.3 else 2)
            ev = SwingEvent(onset, cls, 0.9, self.rng.uniform(0.5, 0.9), "demo")
            self.scheduled.append((onset + self.delay, ev))

    def handle(self, event, now: float) -> None:
        pass

    def held_power(self, now: float) -> float:
        return 0.0

    def poll(self, now: float) -> list[SwingEvent]:
        due = [e for t, e in self.scheduled if t <= now]
        self.scheduled = [(t, e) for t, e in self.scheduled if t > now]
        if due and self.planned_for == -1.0:
            self.planned_for = None
        return due

    def status(self) -> str:
        return "Demo (auto player)"

    def send_score(self, you: int, opp: int, over: bool) -> None:
        pass

    def close(self) -> None:
        pass


class Clock:
    """Real monotonic time, or a virtual clock stepped per frame for headless tests."""

    def __init__(self, virtual: bool = False) -> None:
        self.virtual = virtual
        self.t = time.monotonic()

    def now(self) -> float:
        return self.t if self.virtual else time.monotonic()

    def advance(self, dt: float) -> None:
        if self.virtual:
            self.t += dt

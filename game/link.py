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
from common.board_link import BoardLink, open_board

AUTO_CLASS = -1          # "pick forehand or backhand from the ball's side"


@dataclass
class SwingEvent:
    onset: float         # PC monotonic time of the swing onset
    cls: int             # 0..5, or AUTO_CLASS
    confidence: float
    power: float
    source: str
    turn_deg: float | None = None     # paddle turn during the swing (board raw stream only)
    soft: bool = False                # too soft to get the ball over
    effort: str = ""                  # e.g. "4.1 g, 810 dps" for the HUD
    probs: tuple | None = None        # stroke CNN: probabilities of strokes 1..5 (the match adds context)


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
    """The board in Play mode. The board streams raw samples as well as swing
    messages: the PC tracks where the paddle points and how hard and which way
    each swing goes (game/motion.py); the board's message adds the stroke class
    from its model. Class 255 (no model yet) becomes AUTO_CLASS."""
    name = "Board"
    MATCH_S = 0.08       # board swing message and PC-detected swing are the same swing

    def __init__(self, board_ip: str = "auto") -> None:
        from .motion import MotionTracker
        self.link = open_board(board_ip, mode=P.MODE_PLAY).start()
        self.motion = MotionTracker()
        self._last_score: tuple | None = None
        self._pc_swings: list = []        # (features, time detected)
        self._board_swings: list = []     # (onset, packet, time received)
        self.raw_seen = False
        self.board_has_model: bool | None = None

    def handle(self, event, now: float) -> None:
        pass

    def held_power(self, now: float) -> float:
        return 0.0

    def onsets(self) -> int:
        """Swings that have just started (for an immediate swing animation)."""
        n, self.motion.new_onsets = self.motion.new_onsets, 0
        return n

    def poll(self, now: float) -> list[SwingEvent]:
        samples = self.link.drain_samples()
        if samples:
            self.raw_seen = True
            for f in self.motion.feed(samples, self.link.board_to_pc):
                self._pc_swings.append((f, now))
        while self.link.swings:
            onset, pkt = self.link.swings.popleft()
            self.board_has_model = pkt.cls != P.NO_MODEL
            self._board_swings.append((onset, pkt, now))
        out = []
        # The PC's stroke CNN names the stroke at once; only without it is the board's
        # (later) message worth waiting for.
        pc_cnn = self.motion.cnn.ok
        wait = 0.15 if (self.board_has_model and not pc_cnn) else 0.0
        # Pair PC-detected swings (power, direction) with board messages (class).
        for f, t_det in list(self._pc_swings):
            match = next((b for b in self._board_swings if abs(b[0] - f.pc_onset) < self.MATCH_S), None)
            if match is None and now - t_det < wait:
                continue                      # give the board's message a moment to arrive
            cls, conf = (f.cls, f.confidence) if f.cls is not None else (AUTO_CLASS, 1.0)
            if match is not None:
                self._board_swings.remove(match)
                pkt = match[1]
                if pkt.cls != P.NO_MODEL and not pc_cnn:
                    cls, conf = pkt.cls, pkt.confidence
            self._pc_swings.remove((f, t_det))
            out.append(self._event(f, cls, conf))
        # Without the raw stream (old firmware), fall back to the board's own messages.
        for onset, pkt, t_rx in list(self._board_swings):
            if not self.raw_seen or now - t_rx > 0.5:
                self._board_swings.remove((onset, pkt, t_rx))
                if not self.raw_seen:
                    cls = AUTO_CLASS if pkt.cls == P.NO_MODEL else pkt.cls
                    conf = 1.0 if pkt.cls == P.NO_MODEL else pkt.confidence
                    out.append(SwingEvent(onset, cls, conf, pkt.power, "board"))
        return out

    @staticmethod
    def _event(f, cls: int, conf: float) -> SwingEvent:
        return SwingEvent(f.pc_onset, cls, conf, f.power, "board", turn_deg=f.turn_deg,
                          soft=f.soft, effort=f"{f.peak_lin_g:.1f} g, {f.peak_dps:.0f} dps",
                          probs=getattr(f, "probs", None))

    def paddle_dirs(self):
        """Live paddle (face normal, handle axis) in the world frame, or None until calibrated."""
        return self.motion.paddle_dirs()

    def paddle_state(self, at: float | None = None):
        """The real paddle's full state (velocity, face, path) at game time `at`, predicted a
        little ahead when the newest samples are older; None until calibrated."""
        state = getattr(self.motion, "state", None)
        return state(self.link.board_to_pc, at) if state else None

    def calibrated(self) -> bool:
        return self.motion.calibrated()

    def early_swing(self, now: float) -> SwingEvent | None:
        """The swing in progress, from the samples so far (see MotionTracker.early).
        A stroke not yet recognised with confidence is played as a drive on the
        ball's side, so the hit never waits for the full report."""
        f = self.motion.early(self.link.board_to_pc)
        if f is None:
            return None
        if f.probs is not None:                 # stroke CNN: the match weighs it with the ball's context
            return self._event(f, f.cls, f.confidence)
        if f.cls is not None and f.confidence >= 0.60:
            return self._event(f, f.cls, f.confidence)
        return self._event(f, AUTO_CLASS, 1.0)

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

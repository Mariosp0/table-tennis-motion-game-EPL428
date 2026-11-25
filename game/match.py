"""Match state: movement, serves, rallies, rules, scoring. No drawing here.

Timing model: the board's swing message arrives about 0.3 s after the swing
started. When the ball reaches the player's hitting point it is held there
(at most MAX_WAIT_S) until a swing whose *onset* fits the timing window has
arrived. The swing is judged against the ideal onset, LEAD_S before contact,
so message delay never makes a hit late.

Movement: both players stand behind their end line and move sideways at a
limited speed. A ball further than REACH_M from the body is out of reach; past
STRETCH_M it is a stretched shot with a higher error chance. Forehand and
backhand are decided by the ball's side relative to the body.

Motion mode (calibrated board, paddle_state_fn set by the game): there is no
timing window or stroke template. When the ball reaches you, the real paddle's
state at that instant (velocity, face angle) goes through the contact physics
(strike.paddle_strike): the ball leaves the way the paddle sent it, with the
spin the paddle's path gave it. Swing early and the paddle is already slowing
and turning away; swing late and it is still coming back; hold it still and
you block. Your feet still move for you, to the forehand or backhand side
depending on which face of the paddle you show.

For the animation the match also keeps simple stroke plans (game/skeleton.py
StrokePlan): the bot's stroke is chosen as soon as the ball is coming, so its
backswing can start in time.
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field, replace

from common import protocol as P
from . import physics as ph
from . import shots
from .bots import LEVELS, ScriptedBot
from .link import AUTO_CLASS, SwingEvent
from .rally_log import RallyLog
from .skeleton import CLASS_TO_KIND, StrokePlan

LEAD_S = 0.12            # swing onset comes this long before ball contact
MAX_WAIT_S = 0.60        # longest hold at the paddle while a swing message arrives
EASE_M = 0.06            # while held, the ball eases this far on, onto the racket face
EASE_TAU_S = 0.05        # ... with this time constant, instead of stopping dead
MIN_CONFIDENCE = 0.60
# Stroke context (with the stroke CNN): the model sees only the start of a swing, where a
# forehand drive and a smash look alike, but the game knows the ball. A smash needs a
# high ball, and the ball's side favours that wing. A clear swing still wins.
SMASH_LOW_Z, SMASH_HIGH_Z = 0.25, 0.40   # ball height at contact (m above the table): smash unlikely .. plausible
SMASH_LOW_WEIGHT = 0.08
OTHER_WING_WEIGHT = 0.35                 # a backhand on the forehand side (or the reverse)
WIN_POINTS = 11
POINT_PAUSE_S = 1.6
BOT_SERVE_DELAY_S = 1.2
REACH_M = 0.62           # body centre to ball, arm plus paddle
STRETCH_M = 0.45
STRETCH_ERROR = 0.15
PLAYER_SPEED = 3.0       # m/s sideways
PLAYER_ACCEL = 16.0      # m/s^2
BODY_LIMIT = 1.5         # how far the players can move from the centre line
SWING_ANIM_S = 0.28
REPLAY_S = 3.2           # length of the slow-motion replay window
REPLAY_RALLY = 5         # rallies this long, or a smash winner, earn a replay
TOSS_S = 0.62            # the server's toss: from the hand up ~55 cm and down to the contact height
TOSS_VZ = 3.28
SERVE_HAND_Z = 0.05

@dataclass
class Pending:
    """Ball held at the player's paddle, waiting for a swing."""
    contact_time: float
    ideal_onset: float
    ball: ph.Ball
    reach: float          # signed distance from the body centre to the ball


@dataclass
class Snap:
    """One frame of the match, for replays."""
    t: float
    ball: ph.Ball
    body: dict
    body_v: dict
    paddle: dict
    swing_anim: dict
    pdir: tuple | None = None   # live paddle (face, handle) directions, when calibrated
    skel: dict | None = None    # both players' skeletons (set by the choreographer)


def swing_offset(swing_anim: dict, hand_sign: float, side: str, now: float) -> tuple[float, float, float]:
    """Paddle offset (dx, dy, dz) for the swing animation; forward is towards the net."""
    if side not in swing_anim:
        return 0.0, 0.0, 0.0
    cls, t0 = swing_anim[side]
    p = max(0.0, min(1.0, (now - t0) / SWING_ANIM_S))
    arc = math.sin(math.pi * p)            # out and back
    fwd = (p - 0.35) * 0.55                # through the ball and forward
    dz = {1: 0.0, 2: 0.0, 3: (p - 0.4) * 0.45, 4: (0.4 - p) * 0.35, 5: (0.5 - p) * 0.7}.get(cls, 0.0)
    hand = hand_sign if side == "player" else -1.0
    across = -hand * (p - 0.4) * 0.35       # follow-through across the body
    sign = 1.0 if side == "player" else -1.0
    return across, sign * fwd, dz + 0.05 * arc


@dataclass
class Feedback:
    text: str
    sub: str
    color: tuple[int, int, int]
    time: float


@dataclass
class Stats:
    hits: int = 0
    clean: int = 0
    weak: int = 0
    misses: int = 0
    timing_abs_ms: list = field(default_factory=list)
    longest_rally: int = 0


class Match:
    def __init__(self, level="easy", rng: random.Random | None = None, hand: str = "R",
                 time_scale: float = 1.0, log: RallyLog | None = None, auto_move: bool = False) -> None:
        self.rng = rng or random.Random()
        self.level = LEVELS[level] if isinstance(level, str) else level   # a key or a rival's Level
        self.bot = ScriptedBot(self.level, self.rng)
        self.hand_sign = 1.0 if hand.upper() == "R" else -1.0
        self.time_scale = time_scale
        self.log = log
        self.auto_move = auto_move
        self.score = {"player": 0, "bot": 0}
        self.state = "serve"          # serve | rally | point | over
        self.server = "player"
        self.winner: str | None = None
        self.timer = 0.0
        self.body = {"player": 0.0, "bot": 0.0}      # sideways position of each body
        self.body_v = {"player": 0.0, "bot": 0.0}
        self.move_axis = 0.0
        self.turn_hist = {"fh": deque(maxlen=12), "bh": deque(maxlen=12)}
        self.ball = self._serve_ball()
        self.hitter = "player"
        self.receiver = "bot"
        self.bounces_recv = 0
        self.net_touched = False
        self.apex = 0.0
        self.pending: Pending | None = None
        self.predicted: tuple[float, ph.Ball] | None = None   # (ideal onset, ball at contact) for the cue
        self.bot_target_x = 0.0
        self.landing: tuple[float, float, str] | None = None  # predicted first bounce (x, y, hitter)
        self.bounce_marks: deque = deque(maxlen=8)            # (x, y, time)
        self.swing_anim: dict[str, tuple[int, float]] = {}    # side -> (stroke, start time)
        self.swings: list[SwingEvent] = []
        self.events: list[tuple] = []          # for sounds and effects: (kind, x, y, z)
        self.trail: deque = deque(maxlen=18)
        self.feedback: Feedback | None = None
        self.banner: Feedback | None = None
        self.last_stroke: tuple[str, float, float] | None = None   # name, confidence, power
        self.last_effort = ""                                          # "4.1 g, 810 dps" from the board
        self.paddle = {"player": [0.3 * self.hand_sign, 0.15], "bot": [-0.3, 0.15]}
        self.rally = 0
        self.side_stats = {"fh": [0, 0], "bh": [0, 0]}   # [returned, attempts]
        self.stats = Stats()
        self.hint_time = -10.0
        self.now = 0.0
        # Set by the game for the board: the swing in progress, read early, so the ball is
        # hit the moment it reaches the racket; and a shorter hold, since only the swing's
        # start has to arrive, not its full report.
        self.early_swing = None              # callable(now) -> SwingEvent | None
        self.max_wait = MAX_WAIT_S
        self._used_onset = -10.0             # swing already played; its later report is dropped
        self.rival = None                    # career.Rival when playing the ladder (looks and name)
        self.history: deque = deque(maxlen=int(REPLAY_S * 60) + 60)
        self.replay_ready = False            # the last point earned a replay; the game clears it
        self.last_cls: int | None = None     # stroke of the last shot
        self.paddle_dir = None               # live paddle (face normal, handle axis) from the board
        # Motion mode: callable(t) -> PaddleState | None for the calibrated board (game/link.py).
        self.paddle_state_fn = None
        self.assist = 0.6                    # how much the contact physics pulls near-misses onto the table
        self.live_side = "fh"                # which face the real paddle shows: forehand or backhand
        self.last_strike = None              # strike.StrikeResult of your last real swing
        self.plans: dict = {"player": None, "bot": None}   # keyframed strokes for the animation
        self._bot_plan = None                # the bot's swing chosen for the coming ball
        self.last_point_winner: str | None = None
        self.skel: dict = {}                 # both players' skeletons this frame (the choreographer sets it)

    @property
    def motion_mode(self) -> bool:
        return self.paddle_state_fn is not None

    # ---- Helpers -------------------------------------------------------------
    def _serve_ball(self) -> ph.Ball:
        if self.server == "player":
            return ph.Ball(self.body["player"] + 0.3 * self.hand_sign, -0.12, 0.24)
        return ph.Ball(self.body["bot"] - 0.12, ph.TABLE_L + 0.12, SERVE_HAND_Z)

    def set_move(self, axis: float) -> None:
        """Keys (-1..1); they override the assisted movement while pressed."""
        self.move_axis = max(-1.0, min(1.0, axis))

    def swing_started(self, now: float) -> None:
        """A swing has just begun (board onset, ~15 ms after it starts): animate at once."""
        if "player" not in self.swing_anim:
            side = self.player_side(self.predicted[1].x) if self.predicted else "fh"
            self.swing_anim["player"] = (1 if side == "fh" else 2, now)

    def _swing_aim(self, side: str, turn: float | None) -> float | None:
        """-1..1 from the paddle's turn during the swing compared with your usual swing on that side.
        +1 = more across the body (cross-court)."""
        if turn is None:
            return None
        hist = self.turn_hist[side]
        usual = sum(hist) / len(hist) if len(hist) >= 3 else turn
        hist.append(turn)
        across = 1.0 if usual >= 0 else -1.0
        return max(-1.0, min(1.0, across * (turn - usual) / 25.0))

    def player_side(self, x: float) -> str:
        return "fh" if (x - self.body["player"]) * self.hand_sign >= 0 else "bh"

    def player_weak_x(self) -> float:
        def rate(s):
            ok, n = self.side_stats[s]
            return (ok + 1) / (n + 2)
        weak = "fh" if rate("fh") < rate("bh") else "bh"
        return (0.45 if weak == "fh" else -0.45) * self.hand_sign

    def _set_feedback(self, text: str, sub: str, color, now: float) -> None:
        self.feedback = Feedback(text, sub, color, now)

    def _launch(self, shot: shots.Shot, hitter: str, now: float) -> None:
        self._launch_vel(shot.vel, shot.spin, getattr(shot, "side", 0.0), hitter, now)

    def _launch_vel(self, vel, spin: float, side: float, hitter: str, now: float) -> None:
        b = self.ball
        b.vx, b.vy, b.vz = vel
        b.spin = spin
        b.side = side
        self.hitter, self.receiver = hitter, ph.other(hitter)
        self.bounces_recv = 0
        self.net_touched = False
        self.apex = 0.0
        self.rally += 1
        self.events.append(("hit", b.x, b.y, b.z))
        self.predicted = None
        land = ph.predict_bounce(b)
        self.landing = (land[0], land[1], hitter) if land else None
        pred = ph.predict_contact(b, self.receiver)
        self.plans[self.receiver] = None
        self._bot_plan = None
        if pred is not None:
            t, cb = pred
            t_contact = now + t / self.time_scale
            if self.receiver == "player":
                self.predicted = (t_contact - LEAD_S, cb)
                side = self.player_side(cb.x)
                self.plans["player"] = StrokePlan("fh_drive" if side == "fh" else "bh_drive", t_contact,
                                                  (cb.x, cb.y, cb.z))
            else:
                self.bot_target_x = cb.x
                # Choose the bot's stroke now, so its animation can prepare for it.
                off = 0.3 if cb.x < self.body["bot"] else -0.3
                sw = self.bot.swing(cb, cb.spin, self.player_weak_x(), -off * 0.5, incoming_side=cb.side)
                self._bot_plan = sw
                kind = getattr(sw, "kind", "") or CLASS_TO_KIND.get(sw.cls, "fh_drive")
                self.plans["bot"] = StrokePlan(kind, t_contact, (cb.x, cb.y, cb.z), power=sw.power)
        elif self.receiver == "bot":
            self.bot_target_x = self.body["bot"]

    # ---- Scoring -------------------------------------------------------------
    def _point(self, winner: str, reason: str, now: float) -> None:
        if self.state not in ("rally", "serve"):
            return
        self.score[winner] += 1
        self.stats.longest_rally = max(self.stats.longest_rally, self.rally)
        self.state = "point"
        self.timer = 0.0
        self.last_point_winner = winner
        self.replay_ready = self.rally >= REPLAY_RALLY or (self.last_cls == 5 and winner == self.hitter)
        self.pending = None
        self.predicted = None
        self.landing = None
        who = "YOU" if winner == "player" else "BOT"
        self.banner = Feedback(f"POINT {who}", reason, (90, 220, 130) if winner == "player" else (240, 110, 100), now)
        self.events.append(("point", winner, 0, 0))
        a, b = self.score["player"], self.score["bot"]
        if max(a, b) >= WIN_POINTS and abs(a - b) >= 2:
            self.state = "over"
            self.winner = "player" if a > b else "bot"
            self.events.append(("over", self.winner, 0, 0))

    def _next_server(self) -> str:
        a, b = self.score["player"], self.score["bot"]
        total = a + b
        if a >= WIN_POINTS - 1 and b >= WIN_POINTS - 1:
            turns = (WIN_POINTS - 1) + (total - 2 * (WIN_POINTS - 1))   # every point at deuce
        else:
            turns = total // 2
        return "player" if turns % 2 == 0 else "bot"

    # ---- Update --------------------------------------------------------------
    def update(self, now: float, dt: float, new_swings: list[SwingEvent]) -> None:
        self.now = now
        self.events = []
        new_swings = [s for s in new_swings if abs(s.onset - self._used_onset) > 0.05]
        self.swings += new_swings
        self.swings = [s for s in self.swings if s.onset > now - 3.0]
        self.timer += dt
        if new_swings:
            s = new_swings[-1]
            name = "Auto" if s.cls == AUTO_CLASS else P.CLASS_LABELS[s.cls] if 0 <= s.cls < 6 else "?"
            self.last_stroke = (name, s.confidence, s.power)

        if self.motion_mode:
            st = self.paddle_state_fn(None)
            if st is not None:
                face_to_net = st.normal[1]
                if face_to_net > 0.25:
                    self.live_side = "fh"
                elif face_to_net < -0.25:
                    self.live_side = "bh"
        self._move_bodies(dt)
        if self.state == "serve":
            self._update_serve(now)
        elif self.state == "rally":
            self._update_rally(now, dt)
        elif self.state in ("point", "over"):
            self._fly(dt, rules=False, now=now)
            if self.state == "point" and self.timer > POINT_PAUSE_S:
                self.server = self._next_server()
                self.state = "serve"
                self.timer = 0.0
                self.rally = 0
                self.ball = self._serve_ball()
                self.trail.clear()
                self.swings = []
                self.plans = {"player": None, "bot": None}
                self._bot_plan = None
        self._move_paddles(dt, now)
        self.history.append(Snap(now, self.ball.copy(), dict(self.body), dict(self.body_v),
                                 {k: list(v) for k, v in self.paddle.items()}, dict(self.swing_anim),
                                 self.paddle_dir))

    def _usable(self, s: SwingEvent) -> bool:
        if s.probs is not None:                  # the stroke CNN: the context decides doubtful cases
            return True
        return s.cls == AUTO_CLASS or (1 <= s.cls <= 5 and s.confidence >= MIN_CONFIDENCE)

    def stroke_in_context(self, probs, ball_z: float, side: str) -> tuple[int, float]:
        """The stroke CNN's probabilities (strokes 1..5) weighed with what the game knows:
        how high the ball is and which side of the body it is on. Returns (class, confidence)."""
        lo, hi = SMASH_LOW_Z, SMASH_HIGH_Z
        smash_w = SMASH_LOW_WEIGHT + (1 - SMASH_LOW_WEIGHT) * max(0.0, min(1.0, (ball_z - lo) / (hi - lo)))
        w = []
        for k, pr in enumerate(probs, start=1):
            f = smash_w if k == 5 else 1.0
            if (k in shots.FOREHAND_STROKES) != (side == "fh"):
                f *= OTHER_WING_WEIGHT
            w.append(pr * f)
        total = sum(w) or 1.0
        best = max(range(5), key=lambda i: w[i])
        return best + 1, w[best] / total

    def _update_serve(self, now: float) -> None:
        b = self.ball
        if self.server == "player":
            # You hold the ball beside your body, bouncing it in the hand, until you swing.
            b.x = self.body["player"] + 0.3 * self.hand_sign
            b.z = 0.24 + 0.07 * abs(math.sin(self.timer * 3.0))
        else:
            # The bot holds the ball in its free hand, then tosses it and serves as it drops.
            b.x = self.body["bot"] - 0.12
            left = BOT_SERVE_DELAY_S - self.timer
            if left > TOSS_S:
                b.z = SERVE_HAND_Z
            else:
                tt = TOSS_S - left
                b.z = SERVE_HAND_Z + TOSS_VZ * tt - 0.5 * ph.G * tt * tt
            if self.plans["bot"] is None:
                contact_z = SERVE_HAND_Z + TOSS_VZ * TOSS_S - 0.5 * ph.G * TOSS_S * TOSS_S
                self.plans["bot"] = StrokePlan("serve", now - self.timer + BOT_SERVE_DELAY_S,
                                               (b.x, b.y, contact_z), power=0.5)
        if self.server == "player" and self.motion_mode:
            if self._motion_serve(now):
                return
        elif self.server == "player":
            for s in self.swings:
                if not self._usable(s):
                    continue
                if s.probs is not None:          # serve: the more likely of the two forehand drives
                    cls = 3 if s.probs[2] > s.probs[0] and s.probs[2] > 0.5 else 1
                else:
                    cls = 1 if s.cls == AUTO_CLASS else s.cls
                if cls not in shots.FOREHAND_STROKES:
                    if now - self.hint_time > 2:
                        self.hint_time = now
                        self._set_feedback("Serve with a forehand", "", (240, 200, 90), now)
                    continue
                shot = shots.hit(b, "player", cls, s.power, None, "fh", 0.0, 1.0, self.rng, serve=True)
                self.swings = []
                self.swing_anim["player"] = (cls, now)
                self.plans["player"] = StrokePlan("serve", now, (b.x, b.y, b.z), power=s.power, start_time=s.onset)
                self.last_cls = cls
                self._launch(shot, "player", now)
                self.state = "rally"
                return
            self.swings = []
        elif self.timer > BOT_SERVE_DELAY_S:
            shot = shots.hit(b, "bot", 1, self.rng.uniform(0.4, 0.8), None, "fh", 0.0, 1.0, self.rng,
                             speed_mult=self.level.speed, force_error=self.bot.serve_fault(), serve=True)
            if shot.spin == 0.0 and getattr(shot, "side", 0.0) == 0.0:
                shot.spin = self.rng.choice([-0.5, -0.3, 0.2])    # serves carry spin
            self.swing_anim["bot"] = (1, now)
            self.last_cls = 1
            self._launch(shot, "bot", now)
            self.state = "rally"

    def _update_rally(self, now: float, dt: float) -> None:
        if self.pending is not None:
            self._resolve_pending(now)
            return
        self._fly(dt, rules=True, now=now)

    def _fly(self, dt: float, rules: bool, now: float) -> None:
        b = self.ball
        if not b.alive:
            return
        steps = max(1, round(dt * self.time_scale / ph.SUBSTEP))
        for k in range(steps):
            for kind, side in ph.step(b):
                if kind == "bounce":
                    self.events.append(("bounce", b.x, b.y, b.z))
                    self.bounce_marks.append((b.x, b.y, now))
                elif kind == "net":
                    self.events.append(("net", b.x, b.y, b.z))
                if rules:
                    self._rule(kind, side, now)
            if self.bounces_recv >= 1:
                self.apex = max(self.apex, b.z)
            if rules and self.state == "rally":
                if not b.alive or abs(b.x) > 1.8 or b.y < -1.4 or b.y > ph.TABLE_L + 1.4:
                    self._dead_ball(now)
                    break
                if b.vz == 0.0 and b.z <= ph.BALL_R + 1e-6:
                    # Rolling on the table (too slow to bounce): it can't be played any more.
                    winner = self.hitter if ph.side_of(b.y) == self.receiver else self.receiver
                    self._point(winner, "Ball died on the table", now)
                    break
                if ph.contact_ready(b, self.receiver, self.bounces_recv):
                    t_contact = now - dt + (k + 1) * ph.SUBSTEP / self.time_scale
                    if self.receiver == "player":
                        self.pending = Pending(t_contact, t_contact - LEAD_S, b.copy(),
                                               b.x - self.body["player"])
                        self._resolve_pending(now)
                    else:
                        self._bot_hit(now)
                    break
        self.trail.append((b.x, b.y, b.z))

    def _rule(self, kind: str, side: str | None, now: float) -> None:
        if self.state != "rally":
            return
        if kind == "net":
            self.net_touched = True
        elif kind == "bounce":
            if side == self.receiver:
                self.bounces_recv += 1
                if self.bounces_recv >= 2:
                    self._point(self.hitter, "Double bounce", now)
            else:
                self._point(self.receiver, "Net" if self.net_touched else "Own side", now)

    def _dead_ball(self, now: float) -> None:
        if self.bounces_recv == 0:
            self._point(self.receiver, "Net" if self.net_touched else "Out", now)
        else:
            self._point(self.hitter, "Winner", now)

    # ---- Player contact ------------------------------------------------------
    def _miss(self, why: str, now: float) -> None:
        p = self.pending
        self.plans["player"] = None
        side = self.player_side(p.ball.x)
        self.side_stats[side][1] += 1
        self.stats.misses += 1
        self._set_feedback("MISS", why, (240, 100, 90), now)
        self._log(p.ball, None, None, why)
        held = self.held_pos(now)
        self.pending = None
        self.ball = p.ball.copy()
        self.ball.x, self.ball.y, self.ball.z = held     # carry on from where it is drawn
        self.swings = []
        self._point("bot", f"Missed: {why}", now)

    def held_pos(self, now: float) -> tuple[float, float, float]:
        """Where the held ball is drawn: it eases on along its path onto the racket
        face (at most EASE_M) rather than freezing in mid-air while the swing is read."""
        p = self.pending
        b = p.ball
        speed = math.sqrt(b.vx * b.vx + b.vy * b.vy + b.vz * b.vz) or 1.0
        d = EASE_M * (1.0 - math.exp(-max(0.0, now - p.contact_time) / EASE_TAU_S)) / speed
        return b.x + b.vx * d, b.y + b.vy * d, b.z + b.vz * d

    def _resolve_pending(self, now: float) -> None:
        p = self.pending
        assert p is not None
        self.ball.x, self.ball.y, self.ball.z = self.held_pos(now)
        if abs(p.reach) > REACH_M:
            self._miss(f"out of reach ({abs(p.reach):.1f} m), move to the ball", now)
            return
        if self.motion_mode:
            st = self.paddle_state_fn(p.contact_time)
            if st is not None:
                if st.t < p.contact_time - 0.005 and now - p.contact_time < self.max_wait:
                    return                    # the samples covering the contact are not in yet
                self._motion_hit(st, now)
                return
        best, best_err = None, None
        for s in self.swings:
            if not self._usable(s):
                continue
            err = s.onset - p.ideal_onset
            if abs(err) <= shots.WEAK_S and (best is None or abs(err) < abs(best_err)):
                best, best_err = s, err
        if best is None and self.early_swing is not None:
            s = self.early_swing(now)
            if s is not None and self._usable(s) and abs(s.onset - p.ideal_onset) <= shots.WEAK_S:
                best, best_err = s, s.onset - p.ideal_onset
        if best is not None:
            self._player_hit(best, best_err, now)
            return
        if now - p.contact_time < self.max_wait:
            return
        errs = [s.onset - p.ideal_onset for s in self.swings if self._usable(s)
                and -1.0 < s.onset - p.ideal_onset < 0.8]
        if errs:
            e = min(errs, key=abs)
            why = f"too {'early' if e < 0 else 'late'} ({abs(e) * 1000:.0f} ms)"
        elif any(not self._usable(s) for s in self.swings):
            why = "stroke not recognised"
        else:
            why = "no swing"
        self._miss(why, now)

    def _player_hit(self, s: SwingEvent, err: float, now: float) -> None:
        p = self.pending
        contact = p.ball
        side = self.player_side(contact.x)
        guessed = s.cls == AUTO_CLASS            # no recognised stroke: drive on the ball's side
        cls = (1 if side == "fh" else 2) if guessed else s.cls
        if s.probs is not None:
            cls, conf = self.stroke_in_context(s.probs, contact.z, side)
            s = replace(s, cls=cls, confidence=conf)
        stretched = abs(p.reach) > STRETCH_M
        aim = self._swing_aim(side, s.turn_deg)
        if self.paddle_dir is not None:
            # Live paddle: the way the face points at contact aims the shot, as with a real paddle.
            across = -self.hand_sign if side == "fh" else self.hand_sign    # x direction of cross-court
            aim = max(-1.0, min(1.0, across * self.paddle_dir[0][0] * 2.5))
        aim_x, force, speed_mult = None, ("net" if s.soft else None), 1.0
        shot = shots.hit(contact, "player", cls, s.power, err, side, contact.spin, self.apex, self.rng,
                         speed_mult=speed_mult, extra_error=STRETCH_ERROR if stretched else 0.0,
                         force_error=force, aim=aim, aim_x=aim_x,
                         incoming_side=contact.side, incoming_speed=contact.speed())
        held = self.held_pos(now)
        self.pending = None
        self._used_onset = s.onset
        self.swings = [x for x in self.swings if x.onset > s.onset + 0.25]
        self.side_stats[side][1] += 1
        if shot is None:
            return
        if shot.error is None:
            self.side_stats[side][0] += 1
        self.stats.hits += 1
        self.stats.timing_abs_ms.append(abs(err) * 1000)
        ms = f"{'early' if err < 0 else 'late'} {abs(err) * 1000:.0f} ms"
        if aim is not None:
            direction = "cross-court" if aim > 0.3 else "down the line" if aim < -0.3 else "middle"
        else:
            direction = "cross-court" if err < -0.04 else "down the line" if err > 0.04 else "middle"
        sub = f"{ms}  ·  {direction}" + ("  ·  stretched" if stretched else "")
        if s.soft:
            self._set_feedback("TOO SOFT", f"{s.effort}: swing with your arm, not just the wrist", (245, 190, 80), now)
        elif shot.grade == "clean":
            self.stats.clean += 1
            label = "PERFECT" if abs(err) <= 0.04 else "GOOD"
            self._set_feedback(label, sub, (110, 230, 140), now)
        else:
            self.stats.weak += 1
            self._set_feedback("WEAK", sub, (245, 190, 80), now)
        self.plans["player"] = StrokePlan(CLASS_TO_KIND.get(cls, "fh_drive"), p.contact_time,
                                          (contact.x, contact.y, contact.z), power=s.power, start_time=s.onset)
        name = shots.STROKES[cls].name if not guessed else f"Auto {shots.STROKES[cls].short}"
        self.last_stroke = (name, s.confidence, s.power)
        self.last_effort = s.effort
        # The swing animation already started at the swing's onset; give it the recognised stroke.
        t0 = self.swing_anim.get("player", (cls, now))[1]
        self.swing_anim["player"] = (cls, t0 if now - t0 < SWING_ANIM_S else now)
        self.ball = contact.copy()
        self.ball.x, self.ball.y, self.ball.z = held     # leave from the racket face, no jump back
        self._log(contact, cls, s, shot.grade + (f"/{shot.error}" if shot.error else ""), err)
        self.last_cls = cls
        self._launch(shot, "player", now)

    def _motion_hit(self, st, now: float) -> None:
        """The real paddle meets the ball: contact physics decides everything."""
        from .strike import paddle_strike
        p = self.pending
        contact = p.ball
        res = paddle_strike(contact, st.vel, st.normal, "player", self.rng, assist=self.assist)
        self.last_strike = res
        side = "bh" if res.kind.startswith("bh") else "fh"
        held = self.held_pos(now)
        self.pending = None
        errs = [s.onset - p.ideal_onset for s in self.swings if -0.4 < s.onset - p.ideal_onset < 0.4]
        self.swings = []
        self.side_stats[side][1] += 1
        if res.error is None:
            self.side_stats[side][0] += 1
        self.stats.hits += 1
        if errs:
            self.stats.timing_abs_ms.append(abs(min(errs, key=abs)) * 1000)
        title = {"smash": "SMASH!", "lob": "LOB"}.get(res.kind, res.kind.split("_")[-1].upper())
        if res.error == "edge":
            self._set_feedback("MISHIT", "the paddle met the ball edge-on: show it a face", (240, 100, 90), now)
        elif res.error:
            words = {"net": "INTO THE NET", "long": "LONG", "wide": "WIDE"}
            self._set_feedback(words.get(res.error, "MISS"), res.label, (240, 100, 90), now)
        else:
            self.stats.clean += 1
            self._set_feedback(title, res.label + ("  ·  just in" if res.assisted else ""),
                               (245, 190, 80) if res.assisted else (110, 230, 140), now)
        self.last_stroke = (res.label.split("  ·  ")[0], 1.0, min(1.0, res.speed_kmh / 110.0))
        self.last_effort = f"paddle {st.speed:.1f} m/s"
        self.last_cls = (5 if res.kind == "smash" else 3 if "loop" in res.kind else
                         4 if ("chop" in res.kind or "push" in res.kind) else 1 if side == "fh" else 2)
        self.plans["player"] = None          # the real paddle drives the animation
        self.ball = contact.copy()
        self.ball.x, self.ball.y, self.ball.z = held
        self._log(contact, res.kind, None, "ok" if res.error is None else res.error)
        self._launch_vel(res.vel, res.spin, res.side, "player", now)

    def _motion_serve(self, now: float) -> bool:
        """Serve with the real paddle: any swing through the ball, spin from its path."""
        swung = bool(self.swings) or (self.early_swing is not None and self.early_swing(now) is not None)
        if not swung:
            return False
        st = self.paddle_state_fn(None)
        if st is None or st.speed < 1.2:
            return False
        from .strike import paddle_strike
        b = self.ball
        res = paddle_strike(b, st.vel, st.normal, "player", self.rng, assist=1.0, serve=True)
        self.last_strike = res
        self.swings = []
        self.last_cls = 1
        self._set_feedback("SERVE", res.label, (110, 230, 140), now)
        self._launch_vel(res.vel, res.spin, res.side, "player", now)
        self.state = "rally"
        return True

    def _bot_hit(self, now: float) -> None:
        b = self.ball
        if abs(b.x - self.body["bot"]) > REACH_M:
            self._point("player", "Winner: out of the bot's reach", now)
            return
        sw = self._bot_plan or self.bot.swing(b, b.spin, self.player_weak_x(), b.x - self.body["bot"],
                                              incoming_side=b.side)
        self._bot_plan = None
        stretched = abs(b.x - self.body["bot"]) > STRETCH_M
        shot = shots.hit(b, "bot", sw.cls, sw.power, sw.timing_err, self.bot.body_side(b.x - self.body["bot"]),
                         b.spin, self.apex, self.rng, speed_mult=self.level.speed, force_error=sw.force_error,
                         aim_x=sw.aim_x, extra_error=STRETCH_ERROR if stretched else 0.0,
                         incoming_side=b.side, incoming_speed=b.speed())
        if shot is None:
            self._point("player", "Bot missed", now)
            return
        self.swing_anim["bot"] = (sw.cls, now)
        self.last_cls = sw.cls
        self._launch(shot, "bot", now)

    def _log(self, contact: ph.Ball, cls, s: SwingEvent | None, outcome: str, err: float | None = None) -> None:
        if self.log is None:
            return
        self.log.write(incoming_speed=f"{contact.speed_h():.2f}", incoming_spin=f"{contact.spin:.2f}",
                       bounce_depth=f"{contact.y:.2f}", contact_x=f"{contact.x - self.body['player']:.2f}",
                       contact_z=f"{contact.z:.2f}",
                       score_you=self.score["player"], score_opp=self.score["bot"],
                       stroke=cls if cls is not None else "", power=f"{s.power:.2f}" if s else "",
                       timing_err_ms=f"{err * 1000:.0f}" if err is not None else "", outcome=outcome)

    # ---- Movement ----------------------------------------------------------------
    def _move_bodies(self, dt: float) -> None:
        frozen = self.pending is not None
        # Player: keys, or assist that walks towards the predicted contact.
        if self.auto_move and self.move_axis == 0:
            if self.predicted is not None and self.state == "rally":
                if self.motion_mode:      # the face you show decides forehand or backhand
                    fh = self.live_side == "fh"
                else:
                    fh = self.predicted[1].x >= self.body["player"]
                goal = self.predicted[1].x - 0.35 * self.hand_sign * (1 if fh else -1)
            else:
                goal = 0.0
            want = max(-1.0, min(1.0, (goal - self.body["player"]) * 4)) * PLAYER_SPEED
        else:
            want = self.move_axis * PLAYER_SPEED
        if frozen:
            want = 0.0
        self._approach("player", want, PLAYER_ACCEL, dt)
        # Bot: runs towards the predicted contact at its level's speed.
        speed = self.level.move_speed
        if self.state == "rally" and self.receiver == "bot":
            off = 0.3 if self.bot_target_x < self.body["bot"] else -0.3   # meet it on the forehand when it can
            goal = self.bot_target_x + off * 0.5
        else:
            goal = 0.0
        want = max(-1.0, min(1.0, (goal - self.body["bot"]) * 5)) * speed
        self._approach("bot", want, 12.0, dt)

    def _approach(self, who: str, want: float, accel: float, dt: float) -> None:
        v = self.body_v[who]
        dv = max(-accel * dt, min(accel * dt, want - v))
        v += dv
        x = self.body[who] + v * dt
        if abs(x) > BODY_LIMIT:
            x = math.copysign(BODY_LIMIT, x)
            v = 0.0
        self.body[who], self.body_v[who] = x, v

    def _move_paddles(self, dt: float, now: float) -> None:
        b = self.ball
        k = min(1.0, dt * 12)
        # Player paddle: reaches for the ball as far as the arm allows.
        bx = self.body["player"]
        if self.pending is not None:
            tx, _, tz = self.held_pos(now)
        elif self.predicted is not None:
            tx, tz = self.predicted[1].x, self.predicted[1].z
        elif self.state == "serve" and self.server == "player":
            tx, tz = b.x + 0.05 * self.hand_sign, b.z - 0.05
        else:
            tx, tz = bx + 0.3 * self.hand_sign, 0.15
        tx = bx + max(-REACH_M, min(REACH_M, tx - bx))
        pp = self.paddle["player"]
        pp[0] += (tx - pp[0]) * k
        pp[1] += (tz - pp[1]) * k
        # Bot paddle
        bb = self.body["bot"]
        if self.state == "rally" and self.receiver == "bot":
            tx, tz = self.bot_target_x, max(0.08, min(0.5, b.z if b.y > ph.HALF_L else 0.18))
        elif self.state == "serve" and self.server == "bot":
            tx, tz = b.x - 0.05, b.z - 0.05
        else:
            tx, tz = bb - 0.3, 0.18
        tx = bb + max(-REACH_M, min(REACH_M, tx - bb))
        bp = self.paddle["bot"]
        bp[0] += (tx - bp[0]) * k
        bp[1] += (tz - bp[1]) * k
        self.swing_anim = {k2: v for k2, v in self.swing_anim.items() if now - v[1] < SWING_ANIM_S}

    # ---- For the HUD -----------------------------------------------------------
    def board_score(self) -> tuple[int, int, bool]:
        return self.score["player"], self.score["bot"], self.state == "over"

    def swing_offset(self, side: str, now: float) -> tuple[float, float, float]:
        return swing_offset(self.swing_anim, self.hand_sign, side, now)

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
"""
from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field

from common import protocol as P
from . import physics as ph
from . import shots
from .bots import LEVELS, ScriptedBot
from .link import AUTO_CLASS, SwingEvent
from .rally_log import RallyLog

LEAD_S = 0.12            # swing onset comes this long before ball contact
MAX_WAIT_S = 0.60        # longest hold at the paddle while a swing message arrives
MIN_CONFIDENCE = 0.60
WIN_POINTS = 11
POINT_PAUSE_S = 1.6
BOT_SERVE_DELAY_S = 1.2
REACH_M = 0.62           # body centre to ball, arm plus paddle
STRETCH_M = 0.45
STRETCH_ERROR = 0.15
PLAYER_SPEED = 3.0       # m/s sideways
PLAYER_ACCEL = 16.0      # m/s^2
POINT_SPEED = 5.0        # when following the paddle's pointing
POINT_ACCEL = 40.0
BODY_LIMIT = 1.5         # how far the players can move from the centre line
BOT_SPEED = {"easy": 1.8, "medium": 2.4, "hard": 3.0}
SWING_ANIM_S = 0.28

# Live paddle (board): the paddle sits at the end of an arm from the shoulder.
# In the ready pose the arm reaches forward and down to a point in front of you,
# with the paddle face towards the net. The board's rotation since the ready
# pose turns this arm and the paddle face together.
PADDLE_HIT_X = 0.26      # paddle centre within this of the ball sideways = hit
PADDLE_HIT_Z = 0.45      # ... and vertically (the arm model height is approximate)
BODY_STEP_SPEED = 2.6    # with the live paddle your feet step towards the ball (assisted)


def _rot(q, v):
    from .motion import _rotate
    return _rotate(q, v)


def arm_model(body_x: float, hand: float, q):
    """Shoulder, paddle centre, face normal and handle direction for a game-frame rotation q."""
    shoulder = (body_x + hand * 0.18, -0.62, 0.42)
    arm0 = (hand * 0.14, 0.40, -0.27)               # shoulder -> paddle centre, ready pose
    a = _rot(q, arm0)
    centre = (shoulder[0] + a[0], shoulder[1] + a[1], shoulder[2] + a[2])
    n = _rot(q, (0.0, 1.0, 0.0))                    # face towards the net in the ready pose
    L = math.sqrt(sum(c * c for c in arm0))
    u = _rot(q, tuple(-c / L for c in arm0))        # from the face towards the hand
    return shoulder, centre, n, u


@dataclass
class Pending:
    """Ball held at the player's paddle, waiting for a swing."""
    contact_time: float
    ideal_onset: float
    ball: ph.Ball
    reach: float          # signed distance from the body centre to the ball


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
    def __init__(self, level: str = "easy", rng: random.Random | None = None, hand: str = "R",
                 time_scale: float = 1.0, log: RallyLog | None = None, auto_move: bool = False) -> None:
        self.rng = rng or random.Random()
        self.level_key = level
        self.level = LEVELS[level]
        self.bot = ScriptedBot(level, self.rng)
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
        self.move_target: float | None = None      # from pointing the paddle
        self.pose_q = None                          # live board paddle rotation (game frame)
        self.live = None                            # (shoulder, centre, normal, handle) of the live paddle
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

    # ---- Helpers -------------------------------------------------------------
    def _serve_ball(self) -> ph.Ball:
        if self.server == "player":
            return ph.Ball(self.body["player"] + 0.3 * self.hand_sign, -0.12, 0.24)
        return ph.Ball(self.body["bot"] - 0.3, ph.TABLE_L + 0.12, 0.24)

    def set_move(self, axis: float, target: float | None = None) -> None:
        """axis: keys (-1..1). target: sideways position the paddle points at; keys win when pressed."""
        self.move_axis = max(-1.0, min(1.0, axis))
        self.move_target = target if axis == 0 else None

    def set_paddle_pose(self, q) -> None:
        self.pose_q = q

    def stroke_from_motion(self, s: SwingEvent, side: str) -> tuple[int, str]:
        """Recognise the stroke from how the paddle moved (until the board's model does it):
        forehand vs backhand by which way the paddle crosses, topspin = low to high,
        slice = high to low with an open face, smash = from above and down."""
        if s.pose_start is None or s.pose_contact is None:
            return (1 if side == "fh" else 2), "side"
        bx = self.body["player"]
        _, p0, _, _ = arm_model(bx, self.hand_sign, s.pose_start)
        _, p1, n1, _ = arm_model(bx, self.hand_sign, s.pose_contact)
        dx, dz = p1[0] - p0[0], p1[2] - p0[2]
        fh = dx * self.hand_sign < 0 if abs(dx) > 0.05 else side == "fh"
        if p0[2] > 0.42 and dz < -0.15:
            return 5, "motion"
        if fh:
            return (3 if dz > 0.10 else 1), "motion"
        if dz < -0.06 and n1[2] > 0.12:
            return 4, "motion"
        return 2, "motion"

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
        b = self.ball
        b.vx, b.vy, b.vz = shot.vel
        b.spin = shot.spin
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
        if pred is not None:
            t, cb = pred
            if self.receiver == "player":
                self.predicted = (now + t / self.time_scale - LEAD_S, cb)
            else:
                self.bot_target_x = cb.x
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
        self.swings += new_swings
        self.swings = [s for s in self.swings if s.onset > now - 3.0]
        self.timer += dt
        if new_swings:
            s = new_swings[-1]
            name = "Auto" if s.cls == AUTO_CLASS else P.CLASS_LABELS[s.cls] if 0 <= s.cls < 6 else "?"
            self.last_stroke = (name, s.confidence, s.power)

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
        self._move_paddles(dt, now)

    def _usable(self, s: SwingEvent) -> bool:
        return s.cls == AUTO_CLASS or (1 <= s.cls <= 5 and s.confidence >= MIN_CONFIDENCE)

    def _update_serve(self, now: float) -> None:
        b = self.ball
        # The server holds the ball beside their body, bouncing it in the hand.
        if self.server == "player":
            b.x = self.body["player"] + 0.3 * self.hand_sign
        else:
            b.x = self.body["bot"] - 0.3
        b.z = 0.24 + 0.07 * abs(math.sin(self.timer * 3.0))
        if self.server == "player":
            for s in self.swings:
                if not self._usable(s):
                    continue
                cls = 1 if s.cls == AUTO_CLASS else s.cls
                if cls not in shots.FOREHAND_STROKES:
                    if now - self.hint_time > 2:
                        self.hint_time = now
                        self._set_feedback("Serve with a forehand", "", (240, 200, 90), now)
                    continue
                shot = shots.hit(b, "player", cls, s.power, None, "fh", 0.0, 1.0, self.rng, serve=True)
                self.swings = []
                self.swing_anim["player"] = (cls, now)
                self._launch(shot, "player", now)
                self.state = "rally"
                return
            self.swings = []
        elif self.timer > BOT_SERVE_DELAY_S:
            shot = shots.hit(b, "bot", 1, self.rng.uniform(0.4, 0.8), None, "fh", 0.0, 1.0, self.rng,
                             speed_mult=self.level.speed, force_error=self.bot.serve_fault(), serve=True)
            self.swing_anim["bot"] = (1, now)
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
        side = self.player_side(p.ball.x)
        self.side_stats[side][1] += 1
        self.stats.misses += 1
        self._set_feedback("MISS", why, (240, 100, 90), now)
        self._log(p.ball, None, None, why)
        self.pending = None
        self.ball = p.ball.copy()
        self.swings = []
        self._point("bot", f"Missed: {why}", now)

    def _resolve_pending(self, now: float) -> None:
        p = self.pending
        assert p is not None
        self.ball.x, self.ball.y, self.ball.z = p.ball.x, p.ball.y, p.ball.z
        if abs(p.reach) > REACH_M:
            self._miss(f"out of reach ({abs(p.reach):.1f} m), move to the ball", now)
            return
        best, best_err = None, None
        for s in self.swings:
            if not self._usable(s):
                continue
            err = s.onset - p.ideal_onset
            if abs(err) <= shots.WEAK_S and (best is None or abs(err) < abs(best_err)):
                best, best_err = s, err
        if best is not None:
            self._player_hit(best, best_err, now)
            return
        if now - p.contact_time < MAX_WAIT_S:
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
        how = "model"
        if s.cls == AUTO_CLASS:
            cls, how = self.stroke_from_motion(s, side)
        else:
            cls = s.cls
        stretched = abs(p.reach) > STRETCH_M
        aim = self._swing_aim(side, s.turn_deg)
        aim_x, force, speed_mult = None, ("net" if s.soft else None), 1.0
        if s.pose_contact is not None:
            # Live paddle: was it at the ball, and where did the face point?
            _, c, n, _ = arm_model(self.body["player"], self.hand_sign, s.pose_contact)
            off_x, off_z = c[0] - contact.x, c[2] - contact.z
            if abs(off_x) > PADDLE_HIT_X or abs(off_z) > PADDLE_HIT_Z:
                if abs(off_x) > PADDLE_HIT_X:
                    where = f"{abs(off_x) * 100:.0f} cm {'right' if off_x > 0 else 'left'}"
                else:
                    where = f"{abs(off_z) * 100:.0f} cm too {'high' if off_z > 0 else 'low'}"
                self._miss(f"paddle {where} of the ball", now)
                return
            stretched = stretched or abs(off_x) > PADDLE_HIT_X * 0.6
            if n[1] < 0.25:
                force = force or "wide"                       # face not towards the net
            else:
                depth_y = ph.TABLE_L * 0.8
                aim_x = contact.x + (depth_y - contact.y) * n[0] / n[1]
                if abs(aim_x) > ph.TABLE_W / 2 + 0.05:
                    force = force or "wide"
                aim = None
            if n[2] > 0.25:                                   # open face: higher, slower
                speed_mult *= 0.85
            elif n[2] < -0.3 and shots.STROKES[cls].spin <= 0 and self.rng.random() < min(0.9, -n[2]):
                force = force or "net"                        # closed face without topspin
        shot = shots.hit(contact, "player", cls, s.power, err, side, contact.spin, self.apex, self.rng,
                         speed_mult=speed_mult, extra_error=STRETCH_ERROR if stretched else 0.0,
                         force_error=force, aim=aim, aim_x=aim_x)
        self.pending = None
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
        name = shots.STROKES[cls].name if how != "side" else f"Auto {shots.STROKES[cls].short}"
        self.last_stroke = (name, s.confidence, s.power)
        self.last_effort = s.effort
        self.swing_anim["player"] = (cls, now)
        self.ball = contact.copy()
        self._log(contact, cls, s, shot.grade + (f"/{shot.error}" if shot.error else ""), err)
        self._launch(shot, "player", now)

    def _bot_hit(self, now: float) -> None:
        b = self.ball
        if abs(b.x - self.body["bot"]) > REACH_M:
            self._point("player", "Winner: out of the bot's reach", now)
            return
        sw = self.bot.swing(b, b.spin, self.player_weak_x(), b.x - self.body["bot"])
        stretched = abs(b.x - self.body["bot"]) > STRETCH_M
        shot = shots.hit(b, "bot", sw.cls, sw.power, sw.timing_err, self.bot.body_side(b.x - self.body["bot"]),
                         b.spin, self.apex, self.rng, speed_mult=self.level.speed, force_error=sw.force_error,
                         aim_x=sw.aim_x, extra_error=STRETCH_ERROR if stretched else 0.0)
        if shot is None:
            self._point("player", "Bot missed", now)
            return
        self.swing_anim["bot"] = (sw.cls, now)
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
        live = self.pose_q is not None and self.move_axis == 0
        if self.auto_move or live:
            if self.predicted is not None and self.state == "rally":
                goal = self.predicted[1].x - 0.35 * self.hand_sign * (1 if self.predicted[1].x >= self.body["player"] else -1)
            else:
                goal = 0.0
            speed = BODY_STEP_SPEED if live and not self.auto_move else PLAYER_SPEED
            want = max(-1.0, min(1.0, (goal - self.body["player"]) * 4)) * speed
        elif self.move_target is not None:
            # Pointing: follow the paddle closely (still limited to a fast sprint).
            want = max(-1.0, min(1.0, (self.move_target - self.body["player"]) * 8)) * POINT_SPEED
        else:
            want = self.move_axis * PLAYER_SPEED
        if frozen:
            want = 0.0
        self._approach("player", want, POINT_ACCEL if self.move_target is not None else PLAYER_ACCEL, dt)
        # Bot: runs towards the predicted contact at its level's speed.
        speed = BOT_SPEED[self.level_key]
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
            tx, tz = self.pending.ball.x, self.pending.ball.z
        elif self.predicted is not None:
            tx, tz = self.predicted[1].x, self.predicted[1].z
        elif self.state == "serve" and self.server == "player":
            tx, tz = b.x + 0.05 * self.hand_sign, b.z - 0.05
        else:
            tx, tz = bx + 0.3 * self.hand_sign, 0.15
        tx = bx + max(-REACH_M, min(REACH_M, tx - bx))
        pp = self.paddle["player"]
        if self.pose_q is not None:
            self.live = arm_model(bx, self.hand_sign, self.pose_q)
            pp[0], pp[1] = self.live[1][0], self.live[1][2]
        else:
            self.live = None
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
        """Paddle offset (dx, dy, dz) for the swing animation; forward is towards the net."""
        if side not in self.swing_anim:
            return 0.0, 0.0, 0.0
        cls, t0 = self.swing_anim[side]
        p = max(0.0, min(1.0, (now - t0) / SWING_ANIM_S))
        arc = math.sin(math.pi * p)            # out and back
        fwd = (p - 0.35) * 0.55                # through the ball and forward
        dz = {1: 0.0, 2: 0.0, 3: (p - 0.4) * 0.45, 4: (0.4 - p) * 0.35, 5: (0.5 - p) * 0.7}.get(cls, 0.0)
        hand = self.hand_sign if side == "player" else -1.0
        across = -hand * (p - 0.4) * 0.35       # follow-through across the body
        sign = 1.0 if side == "player" else -1.0
        return across, sign * fwd, dz + 0.05 * arc

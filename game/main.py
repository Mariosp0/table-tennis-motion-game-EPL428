"""Table tennis game: the board (or the keyboard) is the paddle.

    python -m game.main                      # menu: pick a rival and the input
    python -m game.main --input board        # straight into a game with the board
    python -m game.main --input demo         # watch the auto player

You climb a ladder of rival bots (game/career.py); every match moves your skill
rating. Long rallies and smash winners get a slow-motion replay.

Keys: A/D or arrows move, V switch camera, P pause, Esc menu. Keyboard strokes:
J F U V Space (see the input card); press = swing start, hold for more power.
Timing aims the shot (early = cross-court, late = down the line), power sets depth.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import pygame

from .bots import LEVELS
from .calibrate import Calibration
from .career import RIVAL_BY_KEY, RIVALS, Profile
from .link import AutoInput, BoardInput, Clock, KeyboardInput
from .match import REPLAY_S, Match, swing_offset
from .rally_log import RallyLog
from .render import Renderer
from .sounds import Sounds

SIZE = (1280, 800)
INPUTS = {"keyboard": "Keyboard", "board": "Board", "demo": "Demo"}
# With the board only the swing's start has to arrive (onset + 50 ms + link), so a
# missed ball is called sooner than for the keyboard, whose swing ends on key release.
BOARD_MAX_WAIT_S = 0.40
REPLAY_SPEED = 0.45      # slow motion
TRAIL = 18


class ReplayFrame:
    """A recorded match frame dressed up for the renderer (see match.Snap)."""

    def __init__(self, frames: list, i: int, m: Match) -> None:
        f = frames[i]
        self.ball, self.body, self.body_v, self.paddle = f.ball, f.body, f.body_v, f.paddle
        self.swing_anim, self.t = f.swing_anim, f.t
        self.trail = [(g.ball.x, g.ball.y, g.ball.z) for g in frames[max(0, i - TRAIL):i]]
        self.hand_sign, self.rival = m.hand_sign, m.rival
        self.paddle_dir = f.pdir
        self.skel = f.skel or {}
        self.state = "rally"

    def swing_offset(self, side: str, now: float):
        return swing_offset(self.swing_anim, self.hand_sign, side, self.t)


class App:
    def __init__(self, args) -> None:
        self.args = args
        self.headless = args.frames is not None
        if self.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        pygame.init()
        pygame.display.set_caption("Table Tennis Motion Game")
        self.renderer = self._make_renderer(args.renderer)
        if args.view == "top":
            self.renderer.toggle_view()
        self.sounds = Sounds(enabled=not self.headless and not args.mute)
        self.clock = Clock(virtual=self.headless)
        self.rng = random.Random(args.seed)
        self.profile = Profile.load()
        self.classic = args.level in LEVELS            # --level easy/medium/hard: no rival, no rating
        self.rival_i = (RIVALS.index(RIVAL_BY_KEY[args.level]) if args.level in RIVAL_BY_KEY
                        else self.profile.next_index())
        self.result = None
        self.replay: dict | None = None
        self.calib: Calibration | None = None
        self._anim_broken = False
        self.choreo = None
        self.assist = args.move == "assist"
        self.input_name = INPUTS[args.input] if args.input else "Keyboard"
        self.input = None
        self._make_input()
        self.match = self._new_match()
        self.screen_state = "menu" if args.input is None and not self.headless else "play"
        self.paused = False

    def _make_renderer(self, want: str):
        """The 3D renderer (OpenGL via moderngl) when it can start, else the 2D one."""
        if want == "auto":
            want = "2d" if self.headless else "3d"
        if want == "3d":
            try:
                from .gl3d.renderer3d import Renderer3D
                if self.headless:
                    import moderngl
                    self.screen = pygame.display.set_mode(SIZE)
                    return Renderer3D(SIZE, ctx=moderngl.create_standalone_context())
                self.screen = pygame.display.set_mode(SIZE, pygame.OPENGL | pygame.DOUBLEBUF)
                return Renderer3D(SIZE)
            except Exception as e:                      # no OpenGL 3.3, or moderngl missing
                print(f"3D renderer unavailable ({e}); using the 2D renderer")
        self.screen = pygame.display.set_mode(SIZE)
        return Renderer(self.screen)

    def _make_choreo(self, m: Match):
        if self._anim_broken:
            return None
        try:
            from .choreo import Choreographer
            return Choreographer(m)
        except Exception as e:
            self._anim_broken = True
            print(f"animation unavailable ({e}); players use the simple poses")
            return None

    def _animate(self, now: float, dt: float) -> None:
        if self.choreo is None or self.screen_state == "replay":
            return
        live = None
        if isinstance(self.input, BoardInput) and self.input.calibrated():
            live = self.input.paddle_state(now)
        try:
            self.choreo.update(now, dt, live)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"animation stopped ({e})")
            self.choreo = None
            self._anim_broken = True

    def _make_input(self) -> None:
        if self.input is not None:
            self.input.close()
        if self.input_name == "Board":
            self.input = BoardInput(self.args.board)
        elif self.input_name == "Demo":
            self.input = AutoInput(self.rng)
        else:
            self.input = KeyboardInput()

    def _new_match(self) -> Match:
        rival = None if self.classic else RIVALS[self.rival_i]
        name = self.args.level if self.classic else rival.key
        log = RallyLog(self.input_name, name, enabled=self.input_name != "Demo" and not self.headless)
        auto = self.assist or self.input_name in ("Demo", "Board")   # board: feet move for you, A/D overrides
        m = Match(self.args.level if self.classic else rival.level, self.rng, hand=self.args.hand,
                  time_scale=self.args.speed, log=log, auto_move=auto)
        m.rival = rival
        self.result = None
        self.replay = None
        self.choreo = self._make_choreo(m)
        return m

    def run(self) -> int:
        fps = pygame.time.Clock()
        frame = 0
        last = self.clock.now()
        while True:
            if self.headless:
                self.clock.advance(1 / 60)
            now = self.clock.now()
            dt = min(0.05, max(0.0, now - last))
            last = now
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return self._quit()
                if not self._handle(event, now):
                    return self._quit()
            self._update(now, dt)
            self._animate(now, dt)
            self._draw(now, dt)
            present = getattr(self.renderer, "present", None)
            if present is not None:
                present()
            frame += 1
            if self.headless and frame >= self.args.frames:
                if self.args.screenshot:
                    snap = getattr(self.renderer, "snapshot", None)
                    if snap is not None:
                        snap(self.args.screenshot)
                    else:
                        pygame.image.save(self.screen, self.args.screenshot)
                m = self.match
                print(f"frames {frame}: score {m.score['player']}-{m.score['bot']}, state {m.state}, "
                      f"hits {m.stats.hits}, misses {m.stats.misses}, longest rally {m.stats.longest_rally}")
                return self._quit()
            if not self.headless:
                pygame.display.flip()
                fps.tick(60)

    def _quit(self) -> int:
        self.input.close()
        pygame.quit()
        return 0

    def _handle(self, event, now: float) -> bool:
        if event.type != pygame.KEYDOWN:
            self.input.handle(event, now)
            return True
        k = event.key
        if self.screen_state == "menu":
            if k == pygame.K_ESCAPE:
                return False
            if k in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_a, pygame.K_d):
                step = -1 if k in (pygame.K_LEFT, pygame.K_a) else 1
                self.rival_i = max(0, min(len(RIVALS) - 1, self.rival_i + step))
            elif k in (pygame.K_k, pygame.K_b, pygame.K_d):
                name = {pygame.K_k: "Keyboard", pygame.K_b: "Board", pygame.K_d: "Demo"}[k]
                if name != self.input_name:
                    self.input_name = name
                    self._make_input()
            elif k == pygame.K_v:
                self.renderer.toggle_view()
            elif k == pygame.K_m:
                self.assist = not self.assist
            elif k == pygame.K_c and isinstance(self.input, BoardInput):
                self.calib = Calibration(self.input.motion)
                self.screen_state = "calib"
            elif k in (pygame.K_RETURN, pygame.K_KP_ENTER) and self.profile.unlocked(self.rival_i):
                self.classic = False
                self.match = self._new_match()
                self.screen_state = "play"
                self.paused = False
            return True
        if self.screen_state == "calib":
            if k == pygame.K_ESCAPE:
                self.calib = None
                self.screen_state = "menu"
            return True
        if self.screen_state == "replay":
            if k == pygame.K_ESCAPE:
                self.screen_state = "menu"
            else:
                self._end_replay()
            return True
        if self.screen_state == "over":
            if k in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.match = self._new_match()
                self.screen_state = "play"
            elif k in (pygame.K_m, pygame.K_ESCAPE):
                self.screen_state = "menu"
            return True
        # Playing
        if k == pygame.K_ESCAPE:
            self.screen_state = "menu"
            return True
        if k == pygame.K_p:
            self.paused = not self.paused
            return True
        if k == pygame.K_v:
            self.renderer.toggle_view()
            return True
        self.input.handle(event, now)
        return True

    def _start_replay(self, now: float) -> None:
        m = self.match
        frames = list(m.history)
        if len(frames) < 30:
            return
        end_t = frames[-1].t
        frames = [f for f in frames if f.t >= end_t - REPLAY_S]
        title = "Smash winner!" if m.last_cls == 5 and m.rally < 5 else f"Rally of {m.rally} shots"
        self.replay = {"frames": frames, "t": frames[0].t, "title": title}
        self.screen_state = "replay"

    def _end_replay(self) -> None:
        self.replay = None
        self.screen_state = "play"

    def _replay_frame(self):
        r = self.replay
        frames = r["frames"]
        i = next((k for k, f in enumerate(frames) if f.t >= r["t"]), len(frames) - 1)
        return ReplayFrame(frames, i, self.match), (r["t"] - frames[0].t) / max(1e-6, frames[-1].t - frames[0].t)

    def _cheer(self, winner: str) -> None:
        m = self.match
        amount = 0.3 + 0.07 * m.rally + (0.2 if winner == "player" else 0.0)
        self.renderer.cheer(amount)
        self.sounds.play("cheer_big" if amount >= 0.65 else "cheer")

    def _finish(self) -> None:
        """Match over: update the skill rating (ladder games with a real player only)."""
        m = self.match
        if m.rival is not None and self.input_name != "Demo" and not self.headless and self.result is None:
            self.result = self.profile.record(m.rival, m.winner == "player", m.score["player"], m.score["bot"])
            if self.result.unlocked:
                self.rival_i = RIVALS.index(self.result.unlocked)

    def _update(self, now: float, dt: float) -> None:
        m = self.match
        swings = self.input.poll(now)
        if self.screen_state == "calib":
            if self.calib.update(dt):
                self.calib = None
                self.screen_state = "menu"
            return
        if self.screen_state == "replay":
            self.replay["t"] += dt * REPLAY_SPEED
            swung = swings or (isinstance(self.input, BoardInput) and self.input.onsets())
            if swung or self.replay["t"] >= self.replay["frames"][-1].t:
                self._end_replay()
            return
        if self.screen_state != "play" or self.paused:
            return
        if isinstance(self.input, AutoInput):
            ideal = m.predicted[0] if m.predicted else None
            cx = m.predicted[1].x if m.predicted else 0.0
            self.input.plan(ideal, cx, m.state == "serve" and m.server == "player", now)
        keys = pygame.key.get_pressed()
        right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
        left = keys[pygame.K_a] or keys[pygame.K_LEFT]
        m.set_move(float(right) - float(left))
        if isinstance(self.input, BoardInput):
            # Calibrated board: motion mode, the real paddle's motion decides every shot.
            m.paddle_state_fn = self.input.paddle_state if self.input.calibrated() else None
            m.paddle_dir = self.input.paddle_dirs()
            m.early_swing = self.input.early_swing
            m.max_wait = BOARD_MAX_WAIT_S
            if self.input.onsets():
                m.swing_started(now)
        m.update(now, dt, swings)
        for kind, who, *_ in m.events:
            self.sounds.play({"bounce": "bounce", "hit": "hit", "point": "point", "over": "over"}.get(kind, ""))
            if kind == "point":
                self._cheer(who)
        self.input.send_score(*m.board_score())
        if m.replay_ready:
            m.replay_ready = False
            if not self.headless:
                self._start_replay(now)
                return
        if m.state == "over" and m.timer > 1.2:
            self._finish()
            self.screen_state = "over"

    def _draw(self, now: float, dt: float) -> None:
        m = self.match
        status = self.input.status()
        keyboard = isinstance(self.input, KeyboardInput)
        if self.screen_state == "replay":
            frame, progress = self._replay_frame()
            self.renderer.draw_replay(frame, frame.t, dt * REPLAY_SPEED, progress, self.replay["title"])
            return
        self.renderer.draw(m, now, dt, status, keyboard, self.input.held_power(now),
                           hud=self.screen_state == "play")
        self.renderer.paddle_live = isinstance(self.input, BoardInput) and self.input.motion.calibrated()
        if self.screen_state == "calib":
            self.renderer.calibration(self.calib, self.input.paddle_dirs())
            return
        if self.screen_state == "menu":
            self.renderer.menu(self.rival_i, self.profile, self.input_name, status, self.assist)
        elif self.screen_state == "over":
            self.renderer.game_over(m, self.result)
        elif self.paused:
            self.renderer.paused()



def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", choices=list(INPUTS), help="skip the menu and use this input")
    ap.add_argument("--level", choices=list(LEVELS) + list(RIVAL_BY_KEY),
                    help="a rival (pip, rosa, ...) or easy/medium/hard for a plain bot without rating; "
                         "default: your next rival")
    ap.add_argument("--board", default="auto", help="board IP, auto, or ble / ble:TTPaddle-XXXX for Bluetooth")
    ap.add_argument("--hand", choices=["R", "L"], default="R")
    ap.add_argument("--speed", type=float, default=1.0, help="game speed; below 1 slows the ball")
    ap.add_argument("--view", choices=["3d", "top"], default="3d")
    ap.add_argument("--renderer", choices=["auto", "3d", "2d"], default="auto",
                    help="3d: OpenGL (default in a window); 2d: the simple renderer (default headless)")
    ap.add_argument("--move", choices=["keys", "assist"], default="keys",
                    help="keys: move with A/D or arrows; assist: your player moves to the ball")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--frames", type=int, help="headless test: run N frames with a virtual clock, then exit")
    ap.add_argument("--screenshot", help="with --frames: save the last frame to this PNG")
    args = ap.parse_args()
    return App(args).run()


if __name__ == "__main__":
    sys.exit(main())

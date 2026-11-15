"""Table tennis game: the board (or the keyboard) is the paddle.

    python -m game.main                      # menu: pick opponent and input
    python -m game.main --input board        # straight into a game with the board
    python -m game.main --input demo         # watch the auto player

Keys: A/D or arrows move, V switch view, P pause, Esc menu. Keyboard strokes:
J F U V Space (see the input card); press = swing start, hold for more power.
Timing aims the shot (early = cross-court, late = down the line), power sets depth.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import pygame

from .link import AutoInput, BoardInput, Clock, KeyboardInput
from .match import Match
from .rally_log import RallyLog
from .render import Renderer
from .sounds import Sounds

SIZE = (1280, 800)
INPUTS = {"keyboard": "Keyboard", "board": "Board", "demo": "Demo"}


class App:
    def __init__(self, args) -> None:
        self.args = args
        self.headless = args.frames is not None
        if self.headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
            os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
        pygame.init()
        pygame.display.set_caption("Table Tennis Motion Game")
        self.screen = pygame.display.set_mode(SIZE)
        self.renderer = Renderer(self.screen)
        if args.view == "top":
            self.renderer.toggle_view()
        self.sounds = Sounds(enabled=not self.headless and not args.mute)
        self.clock = Clock(virtual=self.headless)
        self.rng = random.Random(args.seed)
        self.level = args.level
        self.assist = args.move == "assist"
        self.input_name = INPUTS[args.input] if args.input else "Keyboard"
        self.input = None
        self._make_input()
        self.match = self._new_match()
        self.screen_state = "menu" if args.input is None and not self.headless else "play"
        self.paused = False

    def _make_input(self) -> None:
        if self.input is not None:
            self.input.close()
        if self.input_name == "Board":
            self.input = BoardInput(self.args.board, self.args.invert_point)
        elif self.input_name == "Demo":
            self.input = AutoInput(self.rng)
        else:
            self.input = KeyboardInput()

    def _new_match(self) -> Match:
        log = RallyLog(self.input_name, self.level, enabled=self.input_name != "Demo" and not self.headless)
        auto = self.assist or self.input_name == "Demo"
        return Match(self.level, self.rng, hand=self.args.hand, time_scale=self.args.speed, log=log,
                     auto_move=auto)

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
            self._draw(now, dt)
            frame += 1
            if self.headless and frame >= self.args.frames:
                if self.args.screenshot:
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
            if k in (pygame.K_1, pygame.K_2, pygame.K_3):
                self.level = ("easy", "medium", "hard")[k - pygame.K_1]
            elif k in (pygame.K_k, pygame.K_b, pygame.K_d):
                name = {pygame.K_k: "Keyboard", pygame.K_b: "Board", pygame.K_d: "Demo"}[k]
                if name != self.input_name:
                    self.input_name = name
                    self._make_input()
            elif k == pygame.K_v:
                self.renderer.toggle_view()
            elif k == pygame.K_m:
                self.assist = not self.assist
            elif k in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.match = self._new_match()
                self.screen_state = "play"
                self.paused = False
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
        if k == pygame.K_c and isinstance(self.input, BoardInput):
            self.input.start_calibration()
            return True
        self.input.handle(event, now)
        return True

    def _update(self, now: float, dt: float) -> None:
        m = self.match
        swings = self.input.poll(now)
        if self.screen_state != "play" or self.paused:
            return
        if isinstance(self.input, BoardInput) and not self.input.ready():
            return                                    # calibrating: the match waits
        if isinstance(self.input, AutoInput):
            ideal = m.predicted[0] if m.predicted else None
            cx = m.predicted[1].x if m.predicted else 0.0
            self.input.plan(ideal, cx, m.state == "serve" and m.server == "player", now)
        keys = pygame.key.get_pressed()
        right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
        left = keys[pygame.K_a] or keys[pygame.K_LEFT]
        target = self.input.point_x(dt) if isinstance(self.input, BoardInput) else None
        m.set_move(float(right) - float(left), target)
        m.update(now, dt, swings)
        for kind, *_ in m.events:
            self.sounds.play({"bounce": "bounce", "hit": "hit", "point": "point", "over": "over"}.get(kind, ""))
        self.input.send_score(*m.board_score())
        if m.state == "over" and m.timer > 1.2:
            self.screen_state = "over"

    def _draw(self, now: float, dt: float) -> None:
        m = self.match
        status = self.input.status()
        keyboard = isinstance(self.input, KeyboardInput)
        self.renderer.draw(m, now, dt, status, keyboard, self.input.held_power(now),
                           hud=self.screen_state == "play")
        if self.screen_state == "menu":
            self.renderer.menu(self.level, self.input_name, status, self.assist)
        elif self.screen_state == "over":
            self.renderer.game_over(m)
        elif self.paused:
            self.renderer.paused()
        elif isinstance(self.input, BoardInput) and self.input.calib_prompt():
            self.renderer.calibration(self.input.calib_prompt(), self.input.motion.heading())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", choices=list(INPUTS), help="skip the menu and use this input")
    ap.add_argument("--level", choices=["easy", "medium", "hard"], default="easy")
    ap.add_argument("--board", default="auto", help="board IP, or auto")
    ap.add_argument("--hand", choices=["R", "L"], default="R")
    ap.add_argument("--speed", type=float, default=1.0, help="game speed; below 1 slows the ball")
    ap.add_argument("--view", choices=["3d", "top"], default="3d")
    ap.add_argument("--move", choices=["keys", "assist"], default="keys",
                    help="keys: move with A/D or arrows; assist: your player moves to the ball")
    ap.add_argument("--mute", action="store_true")
    ap.add_argument("--invert-point", action="store_true",
                    help="flip left/right if pointing the paddle moves you the wrong way")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--frames", type=int, help="headless test: run N frames with a virtual clock, then exit")
    ap.add_argument("--screenshot", help="with --frames: save the last frame to this PNG")
    args = ap.parse_args()
    return App(args).run()


if __name__ == "__main__":
    sys.exit(main())

"""Drawing: a 3D camera behind the player (default) or the plan's top-down view.

Everything is drawn through view.project(x, y, z) -> (screen x, screen y, depth),
so both views share all drawing code. Static parts (floor, table, net) are
pre-rendered once per view.
"""
from __future__ import annotations

import math

import pygame

from . import physics as ph
from .link import KEY_HELP
from .match import MAX_WAIT_S, Match

# Palette
BG_TOP = (14, 20, 38)
BG_BOTTOM = (28, 36, 60)
FLOOR = (34, 40, 58)
FLOOR_LINE = (46, 54, 76)
TABLE = (24, 92, 160)
TABLE_EDGE = (16, 60, 110)
TABLE_LINE = (236, 242, 250)
LEG = (20, 24, 32)
NET_FILL = (230, 235, 245, 60)
NET_TAPE = (245, 248, 252)
BALL = (255, 160, 60)
BALL_HI = (255, 232, 200)
PLAYER_RUBBER = (214, 48, 58)
BOT_RUBBER = (28, 30, 36)
BOT_BODY = (70, 82, 108)
BOT_VISOR = (90, 220, 240)
WHITE = (240, 244, 250)
DIM = (150, 160, 182)
CARD = (12, 16, 30, 190)
GREEN = (110, 230, 140)
AMBER = (245, 190, 80)
RED = (240, 100, 90)
BALL_DRAW_SCALE = 1.9         # the real ball is tiny on screen; draw it a bit larger


def _norm(v):
    n = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / n for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class Camera3D:
    name = "3D"

    def __init__(self, w: int, h: int) -> None:
        self.eye = (0.0, -2.6, 1.45)
        target = (0.0, 1.3, -0.1)
        self.f = _norm(tuple(t - e for t, e in zip(target, self.eye)))
        self.r = _norm(_cross(self.f, (0, 0, 1)))
        self.u = _cross(self.r, self.f)
        fov = math.radians(40)
        self.focal = (h / 2) / math.tan(fov / 2)
        self.cx, self.cy = w / 2, h * 0.52

    def project(self, x: float, y: float, z: float):
        d = (x - self.eye[0], y - self.eye[1], z - self.eye[2])
        depth = _dot(d, self.f)
        if depth < 0.05:
            return None
        return (self.cx + self.focal * _dot(d, self.r) / depth,
                self.cy - self.focal * _dot(d, self.u) / depth, depth)

    def size(self, metres: float, depth: float) -> float:
        return self.focal * metres / depth


class TopDown:
    name = "Top-down"

    def __init__(self, w: int, h: int) -> None:
        self.s = (h - 150) / (ph.TABLE_L + 0.9)
        self.cx, self.cy = w / 2, h / 2 + 20

    def project(self, x: float, y: float, z: float):
        zz = max(z, ph.FLOOR_Z)
        return (self.cx + x * self.s,
                self.cy + (ph.HALF_L - y) * self.s - max(0.0, zz) * self.s * 0.35,
                2.0 / (1.0 + 1.4 * max(0.0, zz)))

    def size(self, metres: float, depth: float) -> float:
        return metres * self.s * 2.0 / depth


class Renderer:
    def __init__(self, screen: pygame.Surface) -> None:
        self.screen = screen
        self.w, self.h = screen.get_size()
        pygame.font.init()
        face = "segoeui,helveticaneue,arial"
        self.f_score = pygame.font.SysFont(face, 46, bold=True)
        self.f_big = pygame.font.SysFont(face, 64, bold=True)
        self.f_mid = pygame.font.SysFont(face, 26, bold=True)
        self.f_text = pygame.font.SysFont(face, 20)
        self.f_small = pygame.font.SysFont(face, 16)
        self.views = [Camera3D(self.w, self.h), TopDown(self.w, self.h)]
        self.view_index = 0
        self.flashes: list[list] = []          # [x, y, z, age]
        self._build_static()

    # ---- Static layers -----------------------------------------------------------
    @property
    def view(self):
        return self.views[self.view_index]

    def toggle_view(self) -> None:
        self.view_index = (self.view_index + 1) % len(self.views)
        self._build_static()

    def _poly(self, surf, color, pts3, width=0):
        pts = [self.view.project(*p) for p in pts3]
        if any(p is None for p in pts):
            return
        pygame.draw.polygon(surf, color, [(p[0], p[1]) for p in pts], width)

    def _line(self, surf, color, a, b, width=1):
        pa, pb = self.view.project(*a), self.view.project(*b)
        if pa and pb:
            pygame.draw.line(surf, color, pa[:2], pb[:2], width)

    def _build_static(self) -> None:
        w, h = self.w, self.h
        far = pygame.Surface((w, h))
        for yy in range(h):
            t = yy / h
            c = tuple(int(BG_TOP[i] + (BG_BOTTOM[i] - BG_TOP[i]) * t) for i in range(3))
            pygame.draw.line(far, c, (0, yy), (w, yy))
        W2, L, fz = ph.TABLE_W / 2, ph.TABLE_L, ph.FLOOR_Z
        if isinstance(self.view, Camera3D):
            self._poly(far, FLOOR, [(-4, -1.4, fz), (4, -1.4, fz), (4, 7, fz), (-4, 7, fz)])
            for i in range(-8, 9):
                self._line(far, FLOOR_LINE, (i * 0.5, -1.4, fz), (i * 0.5, 7, fz))
            for j in range(0, 17):
                self._line(far, FLOOR_LINE, (-4, -1.4 + j * 0.5, fz), (4, -1.4 + j * 0.5, fz))
        else:
            self._poly(far, FLOOR, [(-1.6, -0.9, fz), (1.6, -0.9, fz), (1.6, L + 0.9, fz), (-1.6, L + 0.9, fz)])
        self.far = far

        table = pygame.Surface((w, h), pygame.SRCALPHA)
        th = 0.035
        if isinstance(self.view, Camera3D):
            for lx, ly in ((-W2 + 0.15, 0.3), (W2 - 0.15, 0.3), (-W2 + 0.15, L - 0.3), (W2 - 0.15, L - 0.3)):
                self._line(table, LEG, (lx, ly, -th), (lx, ly, fz), 6)
            self._poly(table, TABLE_EDGE, [(-W2, 0, 0), (W2, 0, 0), (W2, 0, -th), (-W2, 0, -th)])
            self._poly(table, TABLE_EDGE, [(W2, 0, 0), (W2, L, 0), (W2, L, -th), (W2, 0, -th)])
            self._poly(table, TABLE_EDGE, [(-W2, 0, 0), (-W2, L, 0), (-W2, L, -th), (-W2, 0, -th)])
        self._poly(table, TABLE, [(-W2, 0, 0), (W2, 0, 0), (W2, L, 0), (-W2, L, 0)])
        lw = 3 if isinstance(self.view, TopDown) else 2
        self._poly(table, TABLE_LINE, [(-W2, 0, 0), (W2, 0, 0), (W2, L, 0), (-W2, L, 0)], lw)
        self._line(table, TABLE_LINE, (0, 0, 0), (0, L, 0), 1)
        self.table = table

        net = pygame.Surface((w, h), pygame.SRCALPHA)
        xo = W2 + ph.NET_OVERHANG
        self._poly(net, NET_FILL, [(-xo, ph.HALF_L, 0), (xo, ph.HALF_L, 0), (xo, ph.HALF_L, ph.NET_H),
                                   (-xo, ph.HALF_L, ph.NET_H)])
        if isinstance(self.view, Camera3D):
            for i in range(25):
                x = -xo + 2 * xo * i / 24
                self._line(net, (220, 226, 240, 70), (x, ph.HALF_L, 0), (x, ph.HALF_L, ph.NET_H))
            for zz in (0.04, 0.08, 0.12):
                self._line(net, (220, 226, 240, 70), (-xo, ph.HALF_L, zz), (xo, ph.HALF_L, zz))
        self._line(net, NET_TAPE, (-xo, ph.HALF_L, ph.NET_H), (xo, ph.HALF_L, ph.NET_H), 3)
        for x in (-xo, xo):
            self._line(net, (200, 205, 215), (x, ph.HALF_L, -0.03), (x, ph.HALF_L, ph.NET_H + 0.01), 4)
        self.net = net

    # ---- Dynamic objects -----------------------------------------------------------
    def _shadow(self, surf, x, y, z):
        on_table = abs(x) <= ph.TABLE_W / 2 and 0 <= y <= ph.TABLE_L and z >= 0
        gz = 0.0 if on_table else ph.FLOOR_Z
        p = self.view.project(x, y, gz)
        if not p:
            return
        r = self.view.size(ph.BALL_R * BALL_DRAW_SCALE, p[2]) * (1.2 + 0.6 * max(0, z - gz))
        alpha = int(max(30, 120 - 90 * max(0, z - gz)))
        rect = pygame.Rect(0, 0, r * 2.2, r * 1.1)
        rect.center = (p[0], p[1])
        pygame.draw.ellipse(surf, (0, 0, 0, alpha), rect)

    def _ball(self, surf, x, y, z, glow=False):
        p = self.view.project(x, y, z)
        if not p:
            return
        r = max(3.0, self.view.size(ph.BALL_R * BALL_DRAW_SCALE, p[2]))
        if glow:
            pygame.draw.circle(surf, (255, 200, 120, 70), (p[0], p[1]), r * 2.2)
        pygame.draw.circle(surf, BALL, (p[0], p[1]), r)
        pygame.draw.circle(surf, BALL_HI, (p[0] - r * 0.35, p[1] - r * 0.35), max(1.0, r * 0.35))

    def _trail(self, surf, trail):
        n = len(trail)
        for i, (x, y, z) in enumerate(trail):
            p = self.view.project(x, y, z)
            if not p:
                continue
            a = int(90 * (i + 1) / n)
            r = max(1.5, self.view.size(ph.BALL_R * BALL_DRAW_SCALE, p[2]) * (0.4 + 0.6 * i / n))
            pygame.draw.circle(surf, (255, 170, 80, a), (p[0], p[1]), r)

    def _paddle(self, surf, x, y, z, rubber, handle_dir):
        p = self.view.project(x, y, z)
        if not p:
            return
        r = self.view.size(0.08, p[2])
        hp = self.view.project(x + handle_dir * 0.07, y, z - 0.11)
        if hp:
            pygame.draw.line(surf, (150, 105, 60), (p[0], p[1]), hp[:2], max(3, int(r * 0.35)))
        pygame.draw.circle(surf, (20, 20, 24), (p[0], p[1]), r + 2)
        pygame.draw.circle(surf, rubber, (p[0], p[1]), r)
        pygame.draw.circle(surf, (255, 255, 255, 40), (p[0] - r * 0.3, p[1] - r * 0.3), r * 0.45)

    def _player_paddle(self, s, x, z, hand_sign):
        """Your paddle plus a forearm coming in from the bottom of the screen (3D view)."""
        layer = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        y = ph.Y_HIT["player"] - 0.06
        if isinstance(self.view, Camera3D):
            grip = self.view.project(x + hand_sign * 0.07, y - 0.02, z - 0.12)
            if grip:
                elbow = (grip[0] + hand_sign * 150, self.h + 30)
                pygame.draw.line(layer, (196, 150, 120, 235), elbow, grip[:2], 30)
                pygame.draw.circle(layer, (196, 150, 120, 235), grip[:2], 17)
        self._paddle(layer, x, y, z, PLAYER_RUBBER, hand_sign)
        layer.set_alpha(215)
        s.blit(layer, (0, 0))

    def _bot(self, surf, x, paddle):
        """A simple robot opponent; its right arm reaches for its paddle."""
        if isinstance(self.view, TopDown):
            p = self.view.project(x, ph.TABLE_L + 0.42, 0)
            pygame.draw.circle(surf, BOT_BODY, (p[0], p[1]), self.view.size(0.2, p[2]))
            pygame.draw.circle(surf, BOT_VISOR, (p[0], p[1] + 4), self.view.size(0.07, p[2]))
            return
        y = ph.TABLE_L + 0.6
        a = self.view.project(x - 0.22, y, 0.40)
        b = self.view.project(x + 0.22, y, -0.40)
        if not (a and b):
            return
        torso = pygame.Rect(a[0], a[1], b[0] - a[0], b[1] - a[1])
        pygame.draw.rect(surf, BOT_BODY, torso, border_radius=int(torso.w * 0.3))
        pygame.draw.rect(surf, (88, 102, 132), torso.inflate(-torso.w * 0.5, -torso.h * 0.6).move(0, -torso.h * 0.12),
                         border_radius=6)
        hp = self.view.project(x, y, 0.60)
        if hp:
            r = self.view.size(0.12, hp[2])
            pygame.draw.circle(surf, BOT_BODY, hp[:2], r)
            pygame.draw.rect(surf, BOT_VISOR, (hp[0] - r * 0.7, hp[1] - r * 0.25, r * 1.4, r * 0.4), border_radius=5)
        # Arm: shoulder on the bot's right (screen left) to its paddle
        sh = self.view.project(x - 0.2, y, 0.32)
        pd = self.view.project(paddle[0], ph.Y_HIT["bot"] + 0.05, paddle[1])
        if sh and pd:
            pygame.draw.line(surf, (88, 102, 132), sh[:2], pd[:2], max(4, int(self.view.size(0.06, sh[2]))))

    def _cue_ring(self, surf, m: Match, now: float):
        """A ring that closes on the hitting point: start the swing as it closes."""
        if m.pending is not None:
            p = self.view.project(m.pending.ball.x, m.pending.ball.y, m.pending.ball.z)
            if p:
                waited = (now - m.pending.contact_time) / MAX_WAIT_S
                r = self.view.size(0.06, p[2])
                pygame.draw.circle(surf, (255, 255, 255, int(160 * (1 - waited))), p[:2], r * (1 + waited), 3)
            return
        if m.predicted is None:
            return
        ideal, cb = m.predicted
        left = ideal - now
        if left < -0.3 or left > 1.6:
            return
        p = self.view.project(cb.x, cb.y, cb.z)
        if not p:
            return
        base = self.view.size(0.06, p[2])
        r = base + max(0.0, left) * self.view.size(0.55, p[2])
        color = GREEN if abs(left) <= 0.12 else AMBER if abs(left) <= 0.25 else WHITE
        alpha = 220 if left > 0 else int(220 * (1 + left / 0.3))
        pygame.draw.circle(surf, (*color, max(0, alpha)), p[:2], r, 3)
        pygame.draw.circle(surf, (*color, 90), p[:2], base, 2)

    # ---- HUD -------------------------------------------------------------------
    def _text(self, surf, font, text, color, pos, anchor="topleft", alpha=255):
        img = font.render(text, True, color)
        if alpha < 255:
            img.set_alpha(alpha)
        rect = img.get_rect(**{anchor: pos})
        surf.blit(img, rect)
        return rect

    def _card(self, rect):
        card = pygame.Surface(rect.size, pygame.SRCALPHA)
        pygame.draw.rect(card, CARD, card.get_rect(), border_radius=14)
        self.screen.blit(card, rect.topleft)

    def _bar(self, x, y, w, value, color):
        pygame.draw.rect(self.screen, (40, 48, 70), (x, y, w, 8), border_radius=4)
        pygame.draw.rect(self.screen, color, (x, y, max(4, w * max(0.0, min(1.0, value))), 8), border_radius=4)

    def _hud(self, m: Match, now: float, input_status: str, keyboard: bool, held_power: float):
        s = self.screen
        # Scoreboard
        rect = pygame.Rect(18, 14, 330, 74)
        self._card(rect)
        self._text(s, self.f_score, f"{m.score['player']}", WHITE, (rect.centerx - 34, rect.centery), "midright")
        self._text(s, self.f_score, ":", DIM, (rect.centerx, rect.centery - 3), "center")
        self._text(s, self.f_score, f"{m.score['bot']}", WHITE, (rect.centerx + 34, rect.centery), "midleft")
        self._text(s, self.f_mid, "YOU", DIM, (rect.left + 22, rect.centery), "midleft")
        self._text(s, self.f_mid, "BOT", DIM, (rect.right - 22, rect.centery), "midright")
        dot_x = rect.left + 11 if m.server == "player" else rect.right - 11
        pygame.draw.circle(s, BALL, (dot_x, rect.centery), 5)
        self._text(s, self.f_small, f"{m.level.name}  ·  rally {m.rally}", DIM, (rect.left + 6, rect.bottom + 6))

        # Timing feedback
        fb = m.feedback
        if fb and now - fb.time < 1.4:
            a = int(255 * min(1.0, 1.6 - (now - fb.time) / 1.4 * 1.6 + 0.6))
            self._text(s, self.f_big, fb.text, fb.color, (self.w // 2, self.h - 250), "center", a)
            if fb.sub:
                self._text(s, self.f_text, fb.sub, WHITE, (self.w // 2, self.h - 205), "center", a)

        # Point banner
        bn = m.banner
        if bn and m.state in ("point",) and now - bn.time < 1.3:
            self._text(s, self.f_big, bn.text, bn.color, (self.w // 2, self.h // 2 - 40), "center")
            self._text(s, self.f_mid, bn.sub, WHITE, (self.w // 2, self.h // 2 + 14), "center")

        # Serve hint
        if m.state == "serve" and m.server == "player":
            self._text(s, self.f_mid, "Your serve: swing a forehand", WHITE, (self.w // 2, self.h - 150), "center")
        elif m.state == "serve":
            self._text(s, self.f_text, "Bot serves...", DIM, (self.w // 2, self.h - 150), "center")

        # Last stroke card
        rect = pygame.Rect(18, self.h - 132, 300, 114)
        self._card(rect)
        self._text(s, self.f_small, "LAST STROKE", DIM, (rect.left + 16, rect.top + 12))
        if m.last_stroke:
            name, conf, power = m.last_stroke
            self._text(s, self.f_mid, name, WHITE, (rect.left + 16, rect.top + 30))
            self._text(s, self.f_small, f"Confidence {conf * 100:.0f}%", DIM, (rect.left + 16, rect.top + 66))
            self._bar(rect.left + 150, rect.top + 72, 132, conf, GREEN if conf >= 0.6 else RED)
            self._text(s, self.f_small, f"Power {power * 100:.0f}%", DIM, (rect.left + 16, rect.top + 88))
            self._bar(rect.left + 150, rect.top + 94, 132, power, AMBER)
        else:
            self._text(s, self.f_text, "No swing yet", DIM, (rect.left + 16, rect.top + 36))

        # Input card
        rect = pygame.Rect(self.w - 318, self.h - 132, 300, 114)
        self._card(rect)
        self._text(s, self.f_small, "INPUT", DIM, (rect.left + 16, rect.top + 12))
        self._text(s, self.f_text, input_status, WHITE, (rect.left + 16, rect.top + 30))
        if keyboard:
            for i, (k, label) in enumerate(KEY_HELP):
                col, row = i % 2, i // 2
                self._text(s, self.f_small, f"{k}  {label}", DIM, (rect.left + 16 + col * 140, rect.top + 58 + row * 18))
        else:
            self._text(s, self.f_small, "Swing the paddle as the ring closes", DIM, (rect.left + 16, rect.top + 60))

        # Keyboard power charge
        if keyboard and held_power > 0:
            self._bar(self.w // 2 - 120, self.h - 40, 240, held_power, AMBER)

        self._text(s, self.f_small, f"V view ({self.view.name})   P pause   Esc menu", DIM, (self.w - 18, 14), "topright")

    # ---- Frame ------------------------------------------------------------------
    def draw(self, m: Match, now: float, dt: float, input_status: str, keyboard: bool, held_power: float,
             hud: bool = True) -> None:
        s = self.screen
        for kind, x, y, z in m.events:
            if kind == "hit":
                self.flashes.append([x, y, z, 0.0])
        s.blit(self.far, (0, 0))
        self._bot(s, m.paddle["bot"][0] * 0.5 + 0.12, m.paddle["bot"])
        s.blit(self.table, (0, 0))

        overlay = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        b = m.ball
        far_side = b.y > ph.HALF_L
        trail_far = [p for p in m.trail if p[1] > ph.HALF_L]
        trail_near = [p for p in m.trail if p[1] <= ph.HALF_L]

        # Far half: shadow, trail, ball, bot paddle (behind the net)
        bx, bz = m.paddle["bot"]
        self._paddle(overlay, bx, ph.Y_HIT["bot"], bz, BOT_RUBBER, 1)
        self._trail(overlay, trail_far)
        if far_side:
            self._shadow(overlay, b.x, b.y, b.z)
            self._ball(overlay, b.x, b.y, b.z)
        s.blit(overlay, (0, 0))
        s.blit(self.net, (0, 0))

        near = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        self._trail(near, trail_near)
        if not far_side:
            self._shadow(near, b.x, b.y, b.z)
            self._ball(near, b.x, b.y, b.z, glow=m.pending is not None)
        for f in self.flashes:
            p = self.view.project(f[0], f[1], f[2])
            if p:
                r = self.view.size(0.05 + f[3] * 0.6, p[2])
                pygame.draw.circle(near, (255, 240, 200, int(200 * (1 - f[3] / 0.3))), p[:2], r, 3)
            f[3] += dt
        self.flashes = [f for f in self.flashes if f[3] < 0.3]
        self._cue_ring(near, m, now)
        s.blit(near, (0, 0))
        px, pz = m.paddle["player"]
        self._player_paddle(s, px, pz, m.hand_sign)
        if not far_side:
            top = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
            self._ball(top, b.x, b.y, b.z, glow=m.pending is not None)
            s.blit(top, (0, 0))
        if hud:
            self._hud(m, now, input_status, keyboard, held_power)

    # ---- Screens ------------------------------------------------------------------
    def dim(self, alpha=160):
        d = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
        d.fill((8, 10, 20, alpha))
        self.screen.blit(d, (0, 0))

    def menu(self, level: str, input_name: str, board_status: str) -> None:
        s = self.screen
        self.dim(170)
        cx = self.w // 2
        self._text(s, self.f_big, "TABLE TENNIS", WHITE, (cx, 120), "center")
        self._text(s, self.f_mid, "the board is the paddle", BALL, (cx, 170), "center")
        rect = pygame.Rect(0, 0, 560, 330)
        rect.center = (cx, self.h // 2 + 60)
        self._card(rect)
        y = rect.top + 28
        self._text(s, self.f_small, "OPPONENT", DIM, (rect.left + 32, y))
        for i, key in enumerate(("easy", "medium", "hard")):
            sel = key == level
            r = pygame.Rect(rect.left + 32 + i * 170, y + 24, 154, 44)
            pygame.draw.rect(s, (60, 120, 200) if sel else (36, 44, 66), r, border_radius=10)
            self._text(s, self.f_text, f"{i + 1}  {key.title()}", WHITE, r.center, "center")
        y += 96
        self._text(s, self.f_small, "INPUT", DIM, (rect.left + 32, y))
        for i, (key, name) in enumerate((("K", "Keyboard"), ("B", "Board"), ("D", "Demo"))):
            sel = name == input_name
            r = pygame.Rect(rect.left + 32 + i * 170, y + 24, 154, 44)
            pygame.draw.rect(s, (60, 120, 200) if sel else (36, 44, 66), r, border_radius=10)
            self._text(s, self.f_text, f"{key}  {name}", WHITE, r.center, "center")
        y += 92
        if input_name == "Board":
            self._text(s, self.f_small, board_status, DIM, (rect.left + 32, y))
        self._text(s, self.f_mid, "Enter  to play", GREEN, (cx, rect.bottom - 40), "center")
        self._text(s, self.f_small, "Game to 11, win by 2, serve changes every 2 points. Swing as the ring closes.",
                   DIM, (cx, rect.bottom + 24), "center")

    def paused(self) -> None:
        self.dim(140)
        self._text(self.screen, self.f_big, "PAUSED", WHITE, (self.w // 2, self.h // 2 - 20), "center")
        self._text(self.screen, self.f_text, "P to resume   Esc for menu", DIM, (self.w // 2, self.h // 2 + 30), "center")

    def game_over(self, m: Match) -> None:
        s = self.screen
        self.dim(170)
        win = m.winner == "player"
        cx = self.w // 2
        self._text(s, self.f_big, "YOU WIN" if win else "BOT WINS", GREEN if win else RED, (cx, 170), "center")
        self._text(s, self.f_score, f"{m.score['player']} : {m.score['bot']}", WHITE, (cx, 240), "center")
        st = m.stats
        attempts = st.hits + st.misses
        avg = sum(st.timing_abs_ms) / len(st.timing_abs_ms) if st.timing_abs_ms else 0
        rows = [("Returns", f"{st.hits} of {attempts}"),
                ("Clean hits", f"{st.clean}"), ("Weak hits", f"{st.weak}"),
                ("Average timing error", f"{avg:.0f} ms"), ("Longest rally", f"{st.longest_rally} shots")]
        rect = pygame.Rect(0, 0, 420, 40 + 34 * len(rows))
        rect.midtop = (cx, 290)
        self._card(rect)
        for i, (k, v) in enumerate(rows):
            y = rect.top + 22 + i * 34
            self._text(s, self.f_text, k, DIM, (rect.left + 28, y))
            self._text(s, self.f_text, v, WHITE, (rect.right - 28, y), "topright")
        self._text(s, self.f_mid, "Enter  play again     M  menu", WHITE, (cx, rect.bottom + 50), "center")

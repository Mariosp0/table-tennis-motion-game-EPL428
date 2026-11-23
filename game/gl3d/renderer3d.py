"""Renderer3D: the game drawn in real 3D with moderngl.

Same public API as render.Renderer (the 2D fallback), plus present() — call it
right before pygame.display.flip() — and snapshot(path).

Frame: a shadow pass (directional key light, 2048 map), then the lit scene into
a multisampled framebuffer — hall, court, stands and an instanced crowd, the
table and net, both players built from skeletons (tapered limbs and shaped
volumes), paddles, the ball with its trail and the guides — then a resolve, and
finally the HUD/menus, drawn by the 2D renderer onto a transparent pygame
surface, composited on top.
"""
from __future__ import annotations

import math

import moderngl
import numpy as np
import pygame

from .. import physics as ph
from ..career import PLAYER_LOOK, Look
from ..match import REACH_M, STRETCH_M
from ..render import Renderer as HudRenderer
from . import meshes
from . import shaders as S
from .characters import PartLists, build_character, paddle_model, ready_skeleton
from .mathutil import (cross, gl, look_at, model_cols, model_np, mul, ortho, perspective, rotate_axis, sub,
                       unit)
from .scene_static import FAR_BARRIER_Y, build_static, crowd_seats

PLAYER_Y = -0.62
BOT_Y = ph.TABLE_L + 0.62
BALL_SCALE = 1.6
BALL_COL = (255, 158, 56)
DEFAULT_BOT_LOOK = Look((70, 82, 108), (40, 44, 60), (40, 40, 50), (205, 165, 130), (28, 30, 36))
BACK_RUBBER = (28, 28, 32)
WOOD = (200, 156, 104)
HANDLE = (178, 126, 74)
WHITE = (240, 244, 250)
AMBER = (245, 190, 80)
GREEN = (110, 230, 140)
RED = (240, 100, 90)
CYAN = (90, 210, 240)
PLAYER_ALPHA = 0.6
MAX_LIMBS, MAX_ELLIPS, MAX_FLAT = 192, 256, 160
LIGHT_DIR = unit((0.22, 0.38, -1.0))


class Cam:
    """A camera choice: the HUD shows .name, the scene logic switches on .kind."""

    def __init__(self, name: str, kind: str) -> None:
        self.name, self.kind = name, kind


def _set(prog, name, value):
    m = prog.get(name, None)
    if m is None:
        return
    if isinstance(value, (bytes, bytearray)):
        m.write(value)
    else:
        m.value = value


def _rgb(c):
    return (c[0] / 255.0, c[1] / 255.0, c[2] / 255.0)


def _rgba(c, a):
    return (c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, a)


class Renderer3D:
    def __init__(self, size, ctx: moderngl.Context | None = None, samples: int | None = None) -> None:
        self.w, self.h = size
        self.size = (int(size[0]), int(size[1]))
        if ctx is None:
            ctx = moderngl.create_context()
            self.standalone = False
            self.target = ctx.screen
        else:
            self.standalone = True
            self._tcol = ctx.renderbuffer(self.size, 4)
            self._tdep = ctx.depth_renderbuffer(self.size)
            self.target = ctx.framebuffer([self._tcol], self._tdep)
        self.ctx = ctx
        if samples is None:
            samples = 4 if getattr(ctx, "max_samples", 0) >= 4 else 0
        try:
            self.msaa = ctx.framebuffer([ctx.renderbuffer(self.size, 4, samples=samples)],
                                        ctx.depth_renderbuffer(self.size, samples=samples))
        except Exception:
            self.msaa = ctx.framebuffer([ctx.renderbuffer(self.size, 4)], ctx.depth_renderbuffer(self.size))
        self.samples = samples

        # Programs (lit, and depth-only for the shadow pass)
        p = ctx.program
        self.p_static = p(vertex_shader=S.STATIC_VS, fragment_shader=S.STATIC_FS)
        self.p_static_d = p(vertex_shader=S.STATIC_VS, fragment_shader=S.DEPTH_FS)
        self.p_ellip = p(vertex_shader=S.ELLIP_VS, fragment_shader=S.ELLIP_FS)
        self.p_ellip_d = p(vertex_shader=S.ELLIP_VS, fragment_shader=S.DEPTH_FS)
        self.p_limb = p(vertex_shader=S.LIMB_VS, fragment_shader=S.LIMB_FS)
        self.p_limb_d = p(vertex_shader=S.LIMB_VS, fragment_shader=S.DEPTH_FS)
        self.p_paddle = p(vertex_shader=S.PADDLE_VS, fragment_shader=S.PADDLE_FS)
        self.p_paddle_d = p(vertex_shader=S.PADDLE_VS, fragment_shader=S.DEPTH_FS)
        self.p_flat = p(vertex_shader=S.FLAT_VS, fragment_shader=S.FLAT_FS)
        self.p_net = p(vertex_shader=S.NET_VS, fragment_shader=S.NET_FS)
        self.p_decal = p(vertex_shader=S.DECAL_VS, fragment_shader=S.DECAL_FS)
        self.p_crowd = p(vertex_shader=S.CROWD_VS, fragment_shader=S.CROWD_FS)
        self.p_overlay = p(vertex_shader=S.OVERLAY_VS, fragment_shader=S.OVERLAY_FS)
        self.lit = [self.p_static, self.p_ellip, self.p_limb, self.p_paddle, self.p_crowd]

        def vbo(arr):
            return ctx.buffer(arr.tobytes())

        # Static scene: near part (table, barriers, court; also casts shadows) and far part (stands, walls)
        near, far = build_static()
        fmt = ("3f 3f 3f 2f", "in_pos", "in_norm", "in_col", "in_mat")
        v, i = near.arrays()
        sv, si = vbo(v), ctx.buffer(i.tobytes())
        self.va_static = ctx.vertex_array(self.p_static, [(sv, *fmt)], si)
        self.va_static_d = ctx.vertex_array(self.p_static_d, [(sv, *fmt)], si, skip_errors=True)
        v, i = far.arrays()
        fv, fi = vbo(v), ctx.buffer(i.tobytes())
        self.va_far = ctx.vertex_array(self.p_static, [(fv, *fmt)], fi)
        # Instanced spheres and limbs: one instance buffer (and VAO) per group
        v, i = meshes.sphere(16, 24)
        sph_v, sph_i = vbo(v), ctx.buffer(i.tobytes())
        v, i = meshes.limb(18, 6)
        lmb_v, lmb_i = vbo(v), ctx.buffer(i.tobytes())
        self.ebuf, self.lbuf = {}, {}
        self.va_e, self.va_e_d, self.va_l, self.va_l_d = {}, {}, {}, {}
        for g in ("opaque", "player", "trans", "xray"):
            eb = ctx.buffer(reserve=MAX_ELLIPS * 24 * 4, dynamic=True)
            self.ebuf[g] = eb
            fmt = [(sph_v, "3f 3f", "in_pos", "in_norm"), (eb, "16f 4f 4f/i", "i_model", "i_col", "i_par")]
            self.va_e[g] = ctx.vertex_array(self.p_ellip, fmt, sph_i)
            self.va_e_d[g] = ctx.vertex_array(self.p_ellip_d, fmt, sph_i, skip_errors=True)
        for g in ("opaque", "player"):
            lb = ctx.buffer(reserve=MAX_LIMBS * 16 * 4, dynamic=True)
            self.lbuf[g] = lb
            fmt = [(lmb_v, "3f", "in_p"), (lb, "4f 4f 4f 4f/i", "i_a", "i_b", "i_col", "i_par")]
            self.va_l[g] = ctx.vertex_array(self.p_limb, fmt, lmb_i)
            self.va_l_d[g] = ctx.vertex_array(self.p_limb_d, fmt, lmb_i, skip_errors=True)
        # Paddle
        v, i = meshes.paddle()
        pv, pi = vbo(v), ctx.buffer(i.tobytes())
        self.va_paddle = ctx.vertex_array(self.p_paddle, [(pv, "3f 3f 1f", "in_pos", "in_norm", "in_mat")], pi)
        self.va_paddle_d = ctx.vertex_array(self.p_paddle_d, [(pv, "3f 3f 1f", "in_pos", "in_norm", "in_mat")], pi,
                                            skip_errors=True)
        # Flat guides: rings and quads
        v, i = meshes.annulus(48)
        rv, ri = vbo(v), ctx.buffer(i.tobytes())
        v, i = meshes.unit_quad_flat()
        qv, qi = vbo(v), ctx.buffer(i.tobytes())
        self.fbuf = {k: ctx.buffer(reserve=MAX_FLAT * 24 * 4, dynamic=True) for k in ("ring", "quad")}
        self.va_ring = ctx.vertex_array(self.p_flat, [(rv, "3f", "in_p"),
                                                      (self.fbuf["ring"], "16f 4f 4f/i", "i_model", "i_col", "i_par")], ri)
        self.va_quad = ctx.vertex_array(self.p_flat, [(qv, "3f", "in_p"),
                                                      (self.fbuf["quad"], "16f 4f 4f/i", "i_model", "i_col", "i_par")], qi)
        # Net and decals share a textured quad
        v, i = meshes.textured_quad()
        tv, ti = vbo(v), ctx.buffer(i.tobytes())
        self.va_net = ctx.vertex_array(self.p_net, [(tv, "3f 2f", "in_pos", "in_uv")], ti)
        self.va_decal = ctx.vertex_array(self.p_decal, [(tv, "3f 2f", "in_pos", "in_uv")], ti)
        self.decals = self._make_decals()
        # Crowd
        v, i = meshes.spectator()
        cv, ci = vbo(v), ctx.buffer(i.tobytes())
        seats = crowd_seats()
        inst = []
        for x, y, z, yaw, shirt, skin, phase, k in seats:
            inst += [x, y, z, yaw, *_rgb(shirt), phase, *_rgb(skin), k]
        cb = ctx.buffer(np.array(inst, "f4").tobytes())
        self.n_crowd = len(seats)
        self.va_crowd = ctx.vertex_array(self.p_crowd, [(cv, "3f 3f 1f", "in_pos", "in_norm", "in_part"),
                                                        (cb, "4f 4f 4f/i", "i_pos", "i_shirt", "i_skin")], ci)
        # Overlay
        v, i = meshes.screen_quad()
        ov, oi = vbo(v), ctx.buffer(i.tobytes())
        self.va_overlay = ctx.vertex_array(self.p_overlay, [(ov, "2f 2f", "in_pos", "in_uv")], oi)
        self.overlay_tex = ctx.texture(self.size, 4)
        self.overlay_tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        self.overlay = pygame.Surface(self.size, pygame.SRCALPHA)
        # Upload the surface's own pixel memory (no copy): pick the channel order from its masks.
        self._overlay_raw = False
        masks = self.overlay.get_masks()
        if self.overlay.get_pitch() == self.size[0] * 4 and self.overlay.get_bytesize() == 4:
            order = {0x000000FF: 0, 0x0000FF00: 1, 0x00FF0000: 2, 0xFF000000: 3}
            try:
                pos = [order[mk] for mk in masks]          # byte index of R, G, B, A
                swz = ["?"] * 4
                for ch, p in zip("RGBA", pos):
                    swz[p] = ch
                self.overlay_tex.swizzle = "".join(swz)
                self._overlay_raw = True
            except (KeyError, Exception):
                self._overlay_raw = False
        self.hud = HudRenderer(self.overlay, hud_only=True)
        self._ops: list = []                  # deferred overlay drawing for this frame
        self._last_key = None                 # HUD content key of the uploaded overlay
        # Calibration preview target
        self.prev_size = (440, 330)
        self.prev_tex = ctx.texture(self.prev_size, 4)
        self.prev_fbo = ctx.framebuffer([self.prev_tex], ctx.depth_renderbuffer(self.prev_size))
        self._preview_dirs = None

        # Shadow map
        self.shadow_tex = ctx.depth_texture((2048, 2048))
        self.shadow_tex.compare_func = "<="
        self.shadow_tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self.shadow_tex.repeat_x = False
        self.shadow_tex.repeat_y = False
        self.shadow_fbo = ctx.framebuffer(depth_attachment=self.shadow_tex)
        self.light_vp = self._light_matrix()

        # State
        self.views = [Cam("Close", "first")]       # first person only: your forearm and paddle
        self.replay_cam = Cam("Replay", "replay")
        self.view_index = 0
        self.t = 0.0
        self.excite = 0.0
        self.spin_angle = 0.0
        self.flashes: list[list] = []
        self._cam_x: float | None = None
        self.paddle_live = False
        self.opt = {"crowd": True, "shadows": True}      # feature switches (profiling, low-end fallback)

    # ---- Setup helpers -----------------------------------------------------------------
    def _light_matrix(self) -> np.ndarray:
        center = (0.0, 1.8, 0.0)
        eye = sub(center, mul(LIGHT_DIR, 12.0))
        view = look_at(eye, center, (0.0, 1.0, 0.0))
        pts = []
        for x in (-3.9, 3.9):
            for y in (-3.0, 6.5):
                for z in (ph.FLOOR_Z - 0.05, 2.4):
                    pts.append(view @ np.array([x, y, z, 1.0], "f4"))
        pts = np.array(pts)
        lo, hi = pts.min(0), pts.max(0)
        proj = ortho(lo[0], hi[0], lo[1], hi[1], -hi[2] - 0.5, -lo[2] + 0.5)
        return proj @ view

    def _make_decals(self):
        """Barrier text as textures on quads: (texture, model matrix, tint)."""
        pygame.font.init()
        font = pygame.font.SysFont("arialblack,arial", 110, bold=True)
        out = []

        def tex_for(text, color):
            img = font.render(text, True, color)
            data = pygame.image.tobytes(img, "RGBA")
            t = self.ctx.texture(img.get_size(), 4, data)
            t.build_mipmaps()
            t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            t.anisotropy = 8.0
            return t, img.get_width() / img.get_height()

        t, aspect = tex_for("EPL428  ·  TABLE TENNIS MOTION GAME", (228, 236, 255))
        hgt = 0.30
        wid = hgt * aspect
        m = model_np((wid, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, hgt), (0.0, FAR_BARRIER_Y - 0.004, ph.FLOOR_Z + 0.35))
        out.append((t, m, (1.0, 1.0, 1.0, 0.95)))
        t2, aspect2 = tex_for("EPL428", (228, 236, 255))
        hgt2 = 0.34
        wid2 = hgt2 * aspect2
        for y in (0.4, 2.9):
            # left barrier (faces +x) and right barrier (faces -x)
            out.append((t2, model_np((0.0, wid2, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, hgt2),
                                     (-3.5 + 0.004, y, ph.FLOOR_Z + 0.34)), (1.0, 1.0, 1.0, 0.9)))
            out.append((t2, model_np((0.0, -wid2, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, hgt2),
                                     (3.5 - 0.004, y, ph.FLOOR_Z + 0.34)), (1.0, 1.0, 1.0, 0.9)))
        return out

    # ---- Public API (as render.Renderer) --------------------------------------------------
    @property
    def view(self):
        return self.views[self.view_index]

    def toggle_view(self) -> None:
        self.view_index = (self.view_index + 1) % len(self.views)
        self._cam_x = None

    def cheer(self, amount: float) -> None:
        self.excite = max(self.excite, min(1.0, amount))

    def dim(self, alpha=160) -> None:
        self._ops.append((self.hud.dim, (alpha,), None))

    def draw(self, m, now: float, dt: float, input_status: str, keyboard: bool, held_power: float,
             hud: bool = True) -> None:
        self._begin_frame()
        self._tick(m.ball, dt, m.events)
        self._render_scene(m, now, dt, self.view.kind, guides=True)
        if hud:
            key = self._hud_key(m, now, input_status, keyboard, held_power)
            self._ops.append((self._draw_hud, (m, now, input_status, keyboard, held_power), key))

    def draw_replay(self, frame, now: float, dt: float, progress: float, title: str) -> None:
        self._begin_frame()
        self._tick(frame.ball, dt, [])
        self._render_scene(frame, now, dt, "replay", guides=False)
        self.hud.t = self.t
        self._ops.append((self.hud.replay_overlay, (progress, title), None))

    def menu(self, sel: int, profile, input_name: str, board_status: str, assist: bool) -> None:
        self.hud.paddle_live = getattr(self, "paddle_live", False)
        self._ops.append((self.hud.menu, (sel, profile, input_name, board_status, assist), None))

    def game_over(self, m, result=None) -> None:
        self._ops.append((self.hud.game_over, (m, result), None))

    def calibration(self, cal, dirs) -> None:
        self.hud.t = self.t
        self._ops.append((self.hud.calibration, (cal, dirs, False), None))
        self._preview_dirs = dirs

    def paused(self) -> None:
        self._ops.append((self.hud.paused, (), None))

    def _draw_hud(self, m, now, input_status, keyboard, held_power) -> None:
        self.hud._override.name = self.view.name
        self.hud._hud(m, now, input_status, keyboard, held_power)

    def _hud_key(self, m, now, input_status, keyboard, held_power):
        """Everything render.Renderer._hud shows, so an unchanged HUD is not re-drawn or re-uploaded.
        The fading feedback text is keyed in 11 alpha steps."""
        fb = m.feedback
        fbk = None
        if fb and now - fb.time < 1.4:
            a = max(0, int(255 * min(1.0, 2.2 - (now - fb.time) / 1.4 * 1.6)))
            fbk = (fb.text, fb.sub, fb.color, a // 24)
        bn = m.banner
        bnk = (bn.text, bn.sub, bn.color) if (bn and m.state == "point" and now - bn.time < 1.5) else None
        return (m.score["player"], m.score["bot"], m.server, m.rally, m.level.name, m.auto_move, fbk, bnk,
                m.state == "serve", m.last_stroke, m.last_effort, input_status, keyboard,
                round(held_power * 24) if keyboard else 0, self.view.name, getattr(m.rival, "name", None))

    def present(self) -> None:
        """Composite the HUD/menu overlay (and the calibration preview) onto the frame."""
        ctx = self.ctx
        self.target.use()
        ctx.viewport = (0, 0, self.w, self.h)
        ctx.disable(moderngl.DEPTH_TEST)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ops, self._ops = self._ops, []
        if ops:
            key = ops[0][2] if len(ops) == 1 else None
            if key is None or key != self._last_key:
                self.overlay.fill((0, 0, 0, 0))
                for fn, args, _ in ops:
                    fn(*args)
                if self._overlay_raw:
                    self.overlay_tex.write(self.overlay.get_view("0"))
                else:
                    self.overlay_tex.write(pygame.image.tobytes(self.overlay, "RGBA"))
                self._last_key = key
            self.overlay_tex.use(location=2)
            _set(self.p_overlay, "u_tex", 2)
            _set(self.p_overlay, "u_flip", 1.0)
            _set(self.p_overlay, "u_rect", (-1.0, -1.0, 1.0, 1.0))
            self.va_overlay.render()
        if self._preview_dirs is not None:
            self._render_preview(self._preview_dirs)
            self.target.use()
            ctx.viewport = (0, 0, self.w, self.h)
            ctx.disable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
            pw, ph_ = self.prev_size
            x0 = (self.w - pw) / 2
            y0 = self.h * 0.30 - ph_ / 2          # from the bottom of the screen (GL)
            rect = (x0 / self.w * 2 - 1, y0 / self.h * 2 - 1, (x0 + pw) / self.w * 2 - 1, (y0 + ph_) / self.h * 2 - 1)
            self.prev_tex.use(location=2)
            _set(self.p_overlay, "u_tex", 2)
            _set(self.p_overlay, "u_flip", 0.0)
            _set(self.p_overlay, "u_rect", rect)
            self.va_overlay.render()
            self._preview_dirs = None
        ctx.disable(moderngl.BLEND)

    def snapshot(self, path: str) -> None:
        data = self.target.read(components=3)
        img = pygame.image.frombuffer(data, self.size, "RGB")
        pygame.image.save(pygame.transform.flip(img, False, True), path)

    # ---- Frame state -------------------------------------------------------------------------
    def _begin_frame(self) -> None:
        self._ops = []
        self._preview_dirs = None

    def _tick(self, b, dt: float, events) -> None:
        self.t += dt
        self.excite = max(0.0, self.excite - dt * 0.35)
        self.spin_angle += dt * (6 + 30 * abs(b.spin) + 1.5 * b.speed_h()) * (1 if b.spin >= 0 else -1)
        for ev in events:
            if ev[0] == "hit":
                self.flashes.append([ev[1], ev[2], ev[3], 0.0])
        for f in self.flashes:
            f[3] += dt
        self.flashes = [f for f in self.flashes if f[3] < 0.3]

    def _camera(self, kind: str, sc, dt: float):
        bx = sc.body["player"]
        hand = getattr(sc, "hand_sign", 1.0)
        if self._cam_x is None or kind in ("replay", "top"):
            self._cam_x = bx
        else:
            self._cam_x += (bx - self._cam_x) * min(1.0, dt * 7.0)
        cx = self._cam_x
        up = (0.0, 0.0, 1.0)
        if kind == "third":
            return (cx * 0.85 - 0.62 * hand, -4.35, 1.62), (cx * 0.45, 1.75, -0.38), 44.0, up, 0.2
        if kind == "first":
            # Wider lens than a normal eye so your racket stays in view in the ready position.
            return ((cx * 0.75 + 0.12 * hand, PLAYER_Y - 0.42, 0.90), (cx * 0.4, ph.HALF_L + 0.5, -0.26), 70.0, up,
                    0.3)
        if kind == "top":
            return (0.0, ph.HALF_L - 0.95, 5.6), (0.0, ph.HALF_L - 0.05, 0.0), 42.0, (0.0, 1.0, 0.0), 0.0
        return (3.7, ph.HALF_L - 0.9, 1.25), (0.0, ph.HALF_L, -0.25), 46.0, up, 0.0

    @staticmethod
    def _paddle_pos(sc, side: str, now: float):
        px, pz = sc.paddle[side]
        dx, dy, dz = sc.swing_offset(side, now)
        if side == "player":
            return (px + dx, ph.Y_HIT["player"] - 0.06 + dy, pz + dz)
        return (px + dx, ph.Y_HIT["bot"] + 0.04 + dy, pz + dz)

    @staticmethod
    def _crouch(sc, side: str) -> float:
        rallying = getattr(sc, "state", "rally") == "rally"
        return 0.09 if rallying and getattr(sc, "receiver", side) == side else 0.06 if rallying else 0.03

    def _skeletons(self, sc, now: float):
        skel = getattr(sc, "skel", None)
        if isinstance(skel, dict) and skel.get("player") is not None and skel.get("bot") is not None:
            return skel["player"], skel["bot"]
        ball = (sc.ball.x, sc.ball.y, sc.ball.z)
        dirs = getattr(sc, "paddle_dir", None)
        sp = ready_skeleton(sc.body["player"], PLAYER_Y, 1.0, getattr(sc, "hand_sign", 1.0),
                            self._paddle_pos(sc, "player", now),
                            normal=dirs[0] if dirs else None, handle=dirs[1] if dirs else None, ball=ball,
                            crouch=self._crouch(sc, "player"), now=now, body_vx=sc.body_v["player"])
        sb = ready_skeleton(sc.body["bot"], BOT_Y, -1.0, -1.0, self._paddle_pos(sc, "bot", now), ball=ball,
                            crouch=self._crouch(sc, "bot"), now=now + 1.7, body_vx=sc.body_v["bot"])
        return sp, sb

    # ---- Scene ---------------------------------------------------------------------------------
    def _set_lit(self, vp: np.ndarray, eye) -> None:
        vpb = gl(vp)
        lvp = gl(self.light_vp)
        for prog in self.lit:
            _set(prog, "u_vp", vpb)
            _set(prog, "u_cam", tuple(eye))
            _set(prog, "u_light_dir", LIGHT_DIR)
            _set(prog, "u_light_col", (1.0, 0.96, 0.9))
            _set(prog, "u_sky", (0.30, 0.33, 0.42))
            _set(prog, "u_ground", (0.14, 0.09, 0.08))
            _set(prog, "u_rim_col", (0.16, 0.19, 0.28))
            _set(prog, "u_pool_center", (0.0, ph.HALF_L, 0.0))
            _set(prog, "u_pool_radius", 5.6)
            _set(prog, "u_pool_col", (0.16, 0.14, 0.11))
            _set(prog, "u_exposure", 1.0)
            _set(prog, "u_light_vp", lvp)
            _set(prog, "u_shadow", 0)
            _set(prog, "u_shadow_on", 1.0)
            _set(prog, "u_alpha", 1.0)
        _set(self.p_paddle, "u_hide", -1.0)
        for prog in (self.p_flat, self.p_net, self.p_decal):
            _set(prog, "u_vp", vpb)

    def _ball_instance(self, out: PartLists, b) -> None:
        r = ph.BALL_R * BALL_SCALE
        vh = (b.vx, b.vy, 0.0)
        axis = unit(cross((0.0, 0.0, 1.0), vh), (1.0, 0.0, 0.0))
        a = self.spin_angle
        ax = rotate_axis((1.0, 0.0, 0.0), axis, a)
        ay = rotate_axis((0.0, 1.0, 0.0), axis, a)
        az = rotate_axis((0.0, 0.0, 1.0), axis, a)
        out.ellip((b.x, b.y, b.z), (ax, ay, az), (r, r, r), _rgba(BALL_COL, 1.0), 0.45, 40.0, 0.18, 1.0)

    def _render_scene(self, sc, now: float, dt: float, kind: str, guides: bool) -> None:
        ctx = self.ctx
        eye, target, fov, up, shift = self._camera(kind, sc, dt)
        proj = perspective(fov, self.w / self.h, 0.05, 60.0, 0.0, shift)
        view = look_at(eye, target, up)
        vp = proj @ view
        c_right = tuple(float(x) for x in view[0, :3])
        c_up = tuple(float(x) for x in view[1, :3])
        c_fwd = tuple(float(-x) for x in view[2, :3])

        # ---- Build instances
        skel_p, skel_b = self._skeletons(sc, now)
        look_b = sc.rival.look if getattr(sc, "rival", None) else DEFAULT_BOT_LOOK
        opaque, player, trans = PartLists(), PartLists(), PartLists()
        build_character(skel_b, look_b, opaque, show_face=True)
        if kind == "third":
            build_character(skel_p, PLAYER_LOOK, player, show_face=True)
        elif kind == "first":
            build_character(skel_p, PLAYER_LOOK, opaque, show_face=False, forearms_only=True)
        else:
            build_character(skel_p, PLAYER_LOOK, opaque, show_face=True)
        b = sc.ball
        self._ball_instance(opaque, b)
        xray = PartLists()
        if kind == "third":
            self._ball_instance(xray, b)
        trail = list(getattr(sc, "trail", []))
        n = len(trail)
        rb = ph.BALL_R * BALL_SCALE
        for k, (x, y, z) in enumerate(trail):
            s = rb * (0.35 + 0.6 * k / max(1, n))
            trans.ellip((x, y, z), ((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0)), (s, s, s),
                        _rgba((255, 176, 92), 0.30 * (k + 1) / n), 0.0, 8.0, 0.6, 0.0)
        paddles = [(paddle_model(skel_p.paddle), PLAYER_LOOK.rubber), (paddle_model(skel_b.paddle), look_b.rubber)]

        rings_tab: list[float] = []      # flat on surfaces (drawn before the net)
        quads_tab: list[float] = []
        rings_bb: list[float] = []       # billboards (camera-facing)
        quads_bb: list[float] = []

        def ring(lst, center, r, color, a, inner, billboard=False):
            if billboard:
                lst += model_cols(mul(c_right, r), mul(c_up, r), c_fwd, center)
            else:
                lst += model_cols((r, 0.0, 0.0), (0.0, r, 0.0), (0.0, 0.0, 1.0), center)
            lst += [color[0] / 255.0, color[1] / 255.0, color[2] / 255.0, a, inner, 0.0, 0.0, 0.0]

        def quad(lst, center, xa, ya, color, a, za=(0.0, 0.0, 1.0)):
            lst += model_cols(xa, ya, za, center)
            lst += [color[0] / 255.0, color[1] / 255.0, color[2] / 255.0, a, 0.0, 0.0, 0.0, 0.0]

        # Ball's contact shadow (vertical, a gameplay depth cue)
        on_table = abs(b.x) <= ph.TABLE_W / 2 and 0 <= b.y <= ph.TABLE_L and b.z >= 0
        gz = 0.0 if on_table else ph.FLOOR_Z
        hgt = max(0.0, b.z - gz)
        ring(rings_tab, (b.x, b.y, gz + 0.0015), rb * (1.25 + 0.7 * hgt), (0, 0, 0), max(0.10, 0.42 - 0.3 * hgt), 0.0)

        if guides and hasattr(sc, "bounce_marks"):
            self._guides(sc, now, kind, ring, quad, rings_tab, quads_tab, rings_bb, quads_bb, c_right)
        for f in self.flashes:
            ring(rings_bb, (f[0], f[1], f[2]), 0.05 + f[3] * 0.6, (255, 240, 200), 0.78 * (1 - f[3] / 0.3), 0.86, True)

        def upload(buf, data, stride, cap):
            cnt = min(len(data) // stride, cap)
            if cnt:
                buf.write(np.array(data[:cnt * stride], "f4").tobytes())
            return cnt

        n_le = {"opaque": upload(self.lbuf["opaque"], opaque.limbs, 16, MAX_LIMBS),
                "player": upload(self.lbuf["player"], player.limbs, 16, MAX_LIMBS)}
        n_el = {"opaque": upload(self.ebuf["opaque"], opaque.ellips, 24, MAX_ELLIPS),
                "player": upload(self.ebuf["player"], player.ellips, 24, MAX_ELLIPS),
                "trans": upload(self.ebuf["trans"], trans.ellips, 24, MAX_ELLIPS),
                "xray": upload(self.ebuf["xray"], xray.ellips, 24, MAX_ELLIPS)}

        # ---- Shadow pass
        shadows = self.opt["shadows"]
        self.shadow_fbo.use()
        ctx.viewport = (0, 0, 2048, 2048)
        self.shadow_fbo.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        lvp = gl(self.light_vp)
        for prog in (self.p_static_d, self.p_ellip_d, self.p_limb_d, self.p_paddle_d):
            _set(prog, "u_vp", lvp)
        if shadows:
            self.va_static_d.render()
            for g in ("opaque", "player"):
                if n_le[g]:
                    self.va_l_d[g].render(instances=n_le[g])
                if n_el[g]:
                    self.va_e_d[g].render(instances=n_el[g])
            for (x, h, nrm, c), _ in paddles:
                _set(self.p_paddle_d, "u_model", gl(model_np(x, h, nrm, c)))
                self.va_paddle_d.render()

        # ---- Main pass
        fbo = self.msaa
        fbo.use()
        ctx.viewport = (0, 0, self.w, self.h)
        fbo.clear(0.05, 0.06, 0.10, 1.0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.depth_func = "<"
        self._set_lit(vp, eye)
        if not shadows:
            for prog in self.lit:
                _set(prog, "u_shadow_on", 0.0)
        self.shadow_tex.use(location=0)
        # nearest first, so hidden fragments are rejected early
        if n_le["opaque"]:
            self.va_l["opaque"].render(instances=n_le["opaque"])
        if n_el["opaque"]:
            self.va_e["opaque"].render(instances=n_el["opaque"])
        for (x, h, nrm, c), rubber in paddles:
            self._draw_paddle(model_np(x, h, nrm, c), rubber)
        self.va_static.render()
        if self.opt["crowd"]:
            _set(self.p_crowd, "u_time", self.t)
            _set(self.p_crowd, "u_excite", self.excite)
            self.va_crowd.render(instances=self.n_crowd)
        self.va_far.render()

        # ---- Translucent layers
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        fbo.depth_mask = False
        for tex, m, tint in self.decals:
            tex.use(location=1)
            _set(self.p_decal, "u_tex", 1)
            _set(self.p_decal, "u_model", gl(m))
            _set(self.p_decal, "u_tint", tint)
            self.va_decal.render()
        self._draw_flat(rings_tab, quads_tab)
        xo = ph.TABLE_W / 2 + ph.NET_OVERHANG
        _set(self.p_net, "u_model", gl(model_np((2 * xo, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, ph.NET_H - 0.012),
                                               (0.0, ph.HALF_L, (ph.NET_H - 0.012) / 2))))
        _set(self.p_net, "u_cells", (2 * xo / 0.022, (ph.NET_H - 0.012) / 0.022))
        self.va_net.render()
        if n_el["trans"]:
            self.va_e["trans"].render(instances=n_el["trans"])
        self._draw_flat(rings_bb, quads_bb)
        fbo.depth_mask = True
        # The player seen from behind: depth first, then blended, so only the nearest surface shows
        if n_le["player"] or n_el["player"]:
            fbo.color_mask = (False, False, False, False)
            ctx.disable(moderngl.BLEND)
            if n_le["player"]:
                self.va_l["player"].render(instances=n_le["player"])
            if n_el["player"]:
                self.va_e["player"].render(instances=n_el["player"])
            fbo.color_mask = (True, True, True, True)
            ctx.enable(moderngl.BLEND)
            ctx.depth_func = "<="
            fbo.depth_mask = False
            _set(self.p_limb, "u_alpha", PLAYER_ALPHA)
            _set(self.p_ellip, "u_alpha", PLAYER_ALPHA)
            if n_le["player"]:
                self.va_l["player"].render(instances=n_le["player"])
            if n_el["player"]:
                self.va_e["player"].render(instances=n_el["player"])
            _set(self.p_limb, "u_alpha", 1.0)
            _set(self.p_ellip, "u_alpha", 1.0)
            fbo.depth_mask = True
            # x-ray: where the body covers the paddle or the ball, show them as a faint silhouette
            ctx.depth_func = ">"
            fbo.depth_mask = False
            (px, ph_, pn, pc), prub = paddles[0]
            facing_cam = (pn[0] * (pc[0] - eye[0]) + pn[1] * (pc[1] - eye[1]) + pn[2] * (pc[2] - eye[2])) < 0
            _set(self.p_paddle, "u_hide", 1.0 if facing_cam else 0.0)
            self._draw_paddle(model_np(px, ph_, pn, pc), prub, 0.45)
            _set(self.p_paddle, "u_hide", -1.0)
            if n_el["xray"]:
                _set(self.p_ellip, "u_alpha", 0.55)
                self.va_e["xray"].render(instances=n_el["xray"])
                _set(self.p_ellip, "u_alpha", 1.0)
            fbo.depth_mask = True
            ctx.depth_func = "<"
        ctx.disable(moderngl.BLEND)
        ctx.copy_framebuffer(self.target, self.msaa)

    def _draw_paddle(self, model: np.ndarray, rubber, alpha: float = 1.0) -> None:
        p = self.p_paddle
        _set(p, "u_model", gl(model))
        _set(p, "u_front", _rgb(rubber))
        _set(p, "u_back", _rgb(BACK_RUBBER))
        _set(p, "u_wood", _rgb(WOOD))
        _set(p, "u_handle", _rgb(HANDLE))
        _set(p, "u_alpha", alpha)
        self.va_paddle.render()

    def _draw_flat(self, rings: list, quads: list) -> None:
        nr = min(len(rings) // 24, MAX_FLAT)
        nq = min(len(quads) // 24, MAX_FLAT)
        if nr:
            self.fbuf["ring"].write(np.array(rings[:nr * 24], "f4").tobytes())
            self.va_ring.render(instances=nr)
        if nq:
            self.fbuf["quad"].write(np.array(quads[:nq * 24], "f4").tobytes())
            self.va_quad.render(instances=nq)

    def _guides(self, m, now, kind, ring, quad, rings_tab, quads_tab, rings_bb, quads_bb, c_right) -> None:
        """3D versions of the 2D renderer's guides: bounce marks, landing rings, the reach band,
        the ghost paddle, height line and closing timing ring, and the held-ball ring."""
        for x, y, t in m.bounce_marks:
            if not (abs(x) <= ph.TABLE_W / 2 and 0 <= y <= ph.TABLE_L):
                continue
            age = now - t
            if age < 2.5:
                ring(rings_tab, (x, y, 0.002), 0.035, (255, 255, 255), 0.45 * (1 - age / 2.5), 0.72)
        if m.landing and m.state == "rally":
            x, y, hitter = m.landing
            pulse = 0.5 + 0.5 * math.sin(now * 10)
            if hitter == "bot":
                ring(rings_tab, (x, y, 0.0025), 0.07 + 0.015 * pulse, AMBER, 0.85, 0.80)
                ring(rings_tab, (x, y, 0.0025), 0.03, AMBER, 0.55, 0.55)
            else:
                ring(rings_tab, (x, y, 0.0025), 0.06, CYAN, 0.7, 0.80)
        # Reach band: on the floor round your feet (behind view), a rail behind your end line otherwise
        bx = m.body["player"]
        if kind == "third":
            yb, zb, half = PLAYER_Y, ph.FLOOR_Z + 0.004, 0.07
        else:
            yb, zb, half = -0.34, 0.001, 0.03
        for lo, hi, col, a in ((-REACH_M, -STRETCH_M, AMBER, 0.32), (-STRETCH_M, STRETCH_M, GREEN, 0.28),
                               (STRETCH_M, REACH_M, AMBER, 0.32)):
            quad(quads_tab, (bx + (lo + hi) / 2, yb, zb), (hi - lo, 0.0, 0.0), (0.0, 2 * half, 0.0), col, a)
        # Hit guide
        if m.pending is not None:
            hp = m.held_pos(now)
            waited = (now - m.pending.contact_time) / m.max_wait
            ring(rings_bb, hp, 0.06 * (1 + waited), WHITE, 0.65 * max(0.0, 1 - waited), 0.84, True)
            return
        if m.predicted is None or m.state != "rally":
            return
        ideal, cb = m.predicted
        reach = abs(cb.x - bx)
        color = GREEN if reach <= STRETCH_M else AMBER if reach <= REACH_M else RED
        top = (cb.x, cb.y, cb.z)
        steps = 8
        for i in range(0, steps, 2):
            z0 = cb.z * (1 - i / steps)
            z1 = cb.z * (1 - (i + 1) / steps)
            quad(quads_bb, (cb.x, cb.y, (z0 + z1) / 2), mul(c_right, 0.007), (0.0, 0.0, z0 - z1), color, 0.6,
                 za=unit(cross(c_right, (0.0, 0.0, 1.0))))
        ring(rings_bb, top, 0.08, WHITE, 0.45, 0.9, True)            # ghost paddle outline
        left = ideal - now
        if -0.3 <= left <= 1.6:
            r = 0.06 + max(0.0, left) * 0.55
            rc = GREEN if abs(left) <= 0.12 else AMBER if abs(left) <= 0.25 else WHITE
            a = 0.86 if left > 0 else 0.86 * (1 + left / 0.3)
            ring(rings_bb, top, r, rc, max(0.0, a), 1.0 - 0.012 / r, True)

    # ---- Calibration preview ---------------------------------------------------------------
    def _render_preview(self, dirs) -> None:
        ctx = self.ctx
        n, h = dirs
        fbo = self.prev_fbo
        fbo.use()
        pw, ph_ = self.prev_size
        ctx.viewport = (0, 0, pw, ph_)
        fbo.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.BLEND)
        eye = (0.0, -0.40, 0.07)
        vp = perspective(36.0, pw / ph_, 0.02, 5.0) @ look_at(eye, (0.0, 0.0, -0.01))
        self._set_lit(vp, eye)
        _set(self.p_paddle, "u_shadow_on", 0.0)
        from ..skeleton import PaddlePose
        x, hh, nn, c = paddle_model(PaddlePose((0.0, 0.0, 0.0), tuple(n), tuple(h)))
        self._draw_paddle(model_np(x, hh, nn, c), PLAYER_LOOK.rubber)
        _set(self.p_paddle, "u_shadow_on", 1.0)

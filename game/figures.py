"""Cartoon players, drawn from 3D joints through any view.

A figure is a handful of joints (feet, knees, hips, shoulders, elbows, hands,
head) placed in metres around the player's body position, posed for the ready
stance, footwork and the swing, then projected and drawn as outlined capsules
and circles. Because only the joints are 3D, the same figure works for the
camera behind you, the bot facing you, and the side camera of the replays.

Proportions are cartoon-like (big head, short legs) and all looks are our own:
see career.Look for the colours.
"""
from __future__ import annotations

import math

import pygame

from . import physics as ph
from .career import Look


def _mix(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def _dark(c, t=0.45):
    return _mix(c, (20, 16, 24), t)


SHOE = (36, 38, 48)
HEAD_R = 0.14
FLOOR = ph.FLOOR_Z


class Pose:
    """World positions of the joints for one frame."""

    def __init__(self, bx: float, by: float, facing: float, paddle_pos, now: float, speed: float,
                 crouch: float, hand: float, dirs=None) -> None:
        """facing: +1 looks towards +y (you), -1 towards -y (the bot). hand: +1 right-handed
        in world x for the player's view; the bot passes its own sign."""
        f = facing
        bob = 0.025 * abs(math.sin(now * 9.0)) * min(1.0, abs(speed) / 1.5)
        step = math.sin(now * 12.0) * min(1.0, abs(speed) / 1.2)
        hip_z = FLOOR + 0.70 - crouch + bob
        self.hip_c = (bx, by, hip_z)
        self.hips = [(bx - 0.12, by, hip_z), (bx + 0.12, by, hip_z)]
        # Feet a little wider than the hips, the leading foot (paddle side) a bit forward.
        self.feet, self.knees = [], []
        for i, side in enumerate((-1.0, 1.0)):
            lift = max(0.0, step * (1 if i == 0 else -1)) * 0.07
            fx = bx + side * 0.17 + (step * 0.04 * (1 if i == 0 else -1))
            fy = by + f * (0.08 if side * hand > 0 else -0.06)
            self.feet.append((fx, fy, FLOOR + lift))
            # Knees bend forward (towards the table) when crouching.
            self.knees.append(((fx + self.hips[i][0]) / 2 + side * 0.015, by + f * (0.05 + crouch * 0.35),
                               (FLOOR + lift + hip_z) / 2 + 0.02))
        lean = f * (0.06 + crouch * 0.5)            # lean towards the table in the ready stance
        sh_z = hip_z + 0.46
        self.chest = (bx, by + lean * 0.8, sh_z - 0.12)
        self.shoulders = [(bx - 0.19, by + lean, sh_z), (bx + 0.19, by + lean, sh_z)]
        self.head = (bx, by + lean * 1.2, sh_z + 0.07 + HEAD_R)
        # Paddle arm: from the shoulder on the paddle side to the hand below the blade.
        pi = 1 if hand > 0 else 0
        sh = self.shoulders[pi]
        px, py, pz = paddle_pos
        self.dirs = dirs                         # live (face normal, handle axis), or None
        if dirs is not None:
            h = dirs[1]
            self.hand = (px - h[0] * 0.13, py - h[1] * 0.13, pz - h[2] * 0.13)
        else:
            self.hand = (px + hand * 0.02, py - f * 0.02, pz - 0.10)
        mx, my, mz = ((sh[0] + self.hand[0]) / 2, (sh[1] + self.hand[1]) / 2, (sh[2] + self.hand[2]) / 2)
        reach = math.dist(sh, self.hand)
        sag = max(0.0, 0.52 - reach) * 0.8          # the closer the hand, the more the elbow bends
        self.elbow = (mx + hand * 0.10 * sag / 0.3, my - f * 0.05, mz - sag)
        self.paddle_shoulder = sh
        # Free arm: bent in front of the body for balance.
        osh = self.shoulders[1 - pi]
        self.free_elbow = (osh[0] - hand * 0.06, osh[1] + f * 0.12, osh[2] - 0.22)
        self.free_hand = (osh[0] + hand * 0.04, osh[1] + f * 0.28, osh[2] - 0.20)
        self.paddle = paddle_pos


class FigureDrawer:
    def __init__(self, view, surf: pygame.Surface) -> None:
        self.view = view
        self.surf = surf

    def _p(self, pt):
        return self.view.project(*pt)

    def _limb(self, a, b, width_m, color, outline=True):
        pa, pb = self._p(a), self._p(b)
        if not (pa and pb):
            return
        w = max(2, int(self.view.size(width_m, (pa[2] + pb[2]) / 2)))
        if outline:
            dc = _dark(color)
            pygame.draw.line(self.surf, dc, pa[:2], pb[:2], w + 4)
            pygame.draw.circle(self.surf, dc, pa[:2], (w + 4) / 2)
            pygame.draw.circle(self.surf, dc, pb[:2], (w + 4) / 2)
        pygame.draw.line(self.surf, color, pa[:2], pb[:2], w)
        pygame.draw.circle(self.surf, color, pa[:2], w / 2)
        pygame.draw.circle(self.surf, color, pb[:2], w / 2)

    def _blob(self, pt, r_m, color, outline=True):
        p = self._p(pt)
        if not p:
            return None
        r = max(2.0, self.view.size(r_m, p[2]))
        if outline:
            pygame.draw.circle(self.surf, _dark(color), p[:2], r + 2)
        pygame.draw.circle(self.surf, color, p[:2], r)
        return p, r

    def _live_paddle(self, pose: Pose, rubber) -> bool:
        """The blade as a 3D disc turned like the real paddle: red side or black side
        towards the camera, tilted and angled with the hand."""
        eye = getattr(self.view, "eye", None)
        if pose.dirs is None or eye is None:
            return False
        n, h = pose.dirs
        sx, sy, sz = n[1] * h[2] - n[2] * h[1], n[2] * h[0] - n[0] * h[2], n[0] * h[1] - n[1] * h[0]
        sn = math.sqrt(sx * sx + sy * sy + sz * sz) or 1.0
        sx, sy, sz = sx / sn, sy / sn, sz / sn
        cx, cy, cz = pose.paddle
        rim = []
        for i in range(24):
            a = 2 * math.pi * i / 24
            ca, sa = math.cos(a) * 0.08, math.sin(a) * 0.08
            p = self._p((cx + ca * h[0] + sa * sx, cy + ca * h[1] + sa * sy, cz + ca * h[2] + sa * sz))
            if not p:
                return False
            rim.append(p[:2])
        neck = self._p((cx - h[0] * 0.075, cy - h[1] * 0.075, cz - h[2] * 0.075))
        grip = self._p(pose.hand)
        front = (n[0] * (cx - eye[0]) + n[1] * (cy - eye[1]) + n[2] * (cz - eye[2])) < 0
        color = rubber if front else (26, 26, 30)
        if neck and grip:
            c = self._p(pose.paddle)
            w = max(3, int(self.view.size(0.03, c[2]))) if c else 4
            pygame.draw.line(self.surf, (112, 76, 42), neck[:2], grip[:2], w + 2)
            pygame.draw.line(self.surf, (178, 128, 74), neck[:2], grip[:2], w)
        pygame.draw.polygon(self.surf, (20, 20, 24), rim, 0)
        inner = [(x + (sum(q[0] for q in rim) / 24 - x) * 0.08, y + (sum(q[1] for q in rim) / 24 - y) * 0.08)
                 for x, y in rim]
        pygame.draw.polygon(self.surf, color, inner, 0)
        return True

    def paddle(self, pose: Pose, rubber, hand: float, facing: float):
        """Blade as a disc facing the opponent, handle down to the hand (or the live paddle)."""
        if self._live_paddle(pose, rubber):
            return
        c = self._p(pose.paddle)
        h = self._p(pose.hand)
        if not (c and h):
            return
        r = max(3.0, self.view.size(0.08, c[2]))
        pygame.draw.line(self.surf, (112, 76, 42), c[:2], h[:2], max(3, int(r * 0.4)))
        pygame.draw.line(self.surf, (178, 128, 74), c[:2], h[:2], max(2, int(r * 0.25)))
        pygame.draw.circle(self.surf, (20, 20, 24), c[:2], r + max(2, r * 0.08))
        pygame.draw.circle(self.surf, rubber, c[:2], r)
        pygame.draw.circle(self.surf, _mix(rubber, (255, 255, 255), 0.14), (c[0] - r * 0.3, c[1] - r * 0.3), r * 0.42)

    def paddle_arm(self, pose: Pose, look: Look, hand: float, facing: float) -> None:
        self._limb(pose.paddle_shoulder, pose.elbow, 0.085, look.shirt)
        self._limb(pose.elbow, pose.hand, 0.07, look.skin)
        self.paddle(pose, look.rubber, hand, facing)
        self._blob(pose.hand, 0.045, look.skin)

    def figure(self, pose: Pose, look: Look, facing_camera: bool, hand: float, facing: float,
               paddle_first: bool = False, with_arm: bool = True):
        """Draw the figure. facing_camera: draw a face (the bot) or the back of the head.
        with_arm=False leaves the paddle arm out, to be drawn on its own (see paddle_arm)."""
        skin, shirt, shorts = look.skin, look.shirt, look.shorts

        def paddle_arm():
            if with_arm:
                self.paddle_arm(pose, look, hand, facing)

        if paddle_first:
            paddle_arm()
        # Legs and shoes
        for i in range(2):
            self._limb(pose.hips[i], pose.knees[i], 0.11, shorts if i == 0 else shorts)
            self._limb(pose.knees[i], pose.feet[i], 0.085, skin)
            self._blob(pose.feet[i], 0.06, SHOE)
        # Shorts and torso (a fat capsule), shoulders
        self._limb(pose.hips[0], pose.hips[1], 0.2, shorts)
        self._limb(pose.hip_c, pose.chest, 0.36, shirt)
        self._limb(pose.shoulders[0], pose.shoulders[1], 0.15, shirt)
        # Free arm
        osh = pose.shoulders[0] if hand > 0 else pose.shoulders[1]
        self._limb(osh, pose.free_elbow, 0.08, shirt)
        self._limb(pose.free_elbow, pose.free_hand, 0.065, skin)
        self._blob(pose.free_hand, 0.04, skin)
        # Head
        got = self._blob(pose.head, HEAD_R, skin)
        if got:
            (hx, hy, _), r = got
            if facing_camera:
                # Hair on top, then the face: eyes and a small smile.
                pygame.draw.circle(self.surf, look.hair, (hx, hy - r * 0.35), r * 0.86, draw_top_left=True,
                                   draw_top_right=True)
                for ex in (-0.36, 0.36):
                    pygame.draw.circle(self.surf, (30, 30, 40), (hx + ex * r, hy + r * 0.05), max(1.5, r * 0.13))
                pygame.draw.arc(self.surf, (120, 50, 50), (hx - r * 0.35, hy + r * 0.05, r * 0.7, r * 0.5),
                                math.pi * 1.1, math.pi * 1.9, max(1, int(r * 0.09)))
            else:
                pygame.draw.circle(self.surf, look.hair, (hx, hy - r * 0.08), r * 0.95)
                # Ears peeking out at the sides
                for ex in (-1, 1):
                    pygame.draw.circle(self.surf, skin, (hx + ex * r * 0.95, hy + r * 0.12), max(1.5, r * 0.2))
            if look.band:
                pygame.draw.line(self.surf, look.band, (hx - r * 0.95, hy - r * 0.38), (hx + r * 0.95, hy - r * 0.38),
                                 max(2, int(r * 0.22)))
        if not paddle_first:
            paddle_arm()


    # ---- Skeletons (game/anim.py) ----------------------------------------------------
    # (bone, width in metres, colour key); the torso is drawn as two fat capsules.
    SKELETON_PARTS = (
        (("l_ankle", "l_toe"), 0.085, "shoe"), (("r_ankle", "r_toe"), 0.085, "shoe"),
        (("l_knee", "l_ankle"), 0.085, "skin"), (("r_knee", "r_ankle"), 0.085, "skin"),
        (("l_hip", "l_knee"), 0.125, "shorts"), (("r_hip", "r_knee"), 0.125, "shorts"),
        (("l_hip", "r_hip"), 0.19, "shorts"),
        (("pelvis", "spine"), 0.29, "shirt"), (("spine", "chest"), 0.32, "shirt"),
        (("chest", "neck"), 0.075, "skin"),
        (("chest", "l_shoulder"), 0.13, "shirt"), (("chest", "r_shoulder"), 0.13, "shirt"),
        (("l_shoulder", "l_elbow"), 0.085, "skin"), (("r_shoulder", "r_elbow"), 0.085, "skin"),
        (("l_elbow", "l_wrist"), 0.07, "skin"), (("r_elbow", "r_wrist"), 0.07, "skin"),
        (("l_wrist", "l_hand"), 0.06, "skin"), (("r_wrist", "r_hand"), 0.06, "skin"),
    )

    def skeleton(self, skel, look: Look, facing_camera: bool | None = None) -> None:
        """Draw an anim.Skeleton: depth-sorted outlined capsules, a head with hair (and a face
        when it looks towards the camera), short sleeves, and the paddle with its red forehand /
        black backhand rubber, whichever faces the camera. facing_camera overrides the face test
        (needed for views without an eye position, such as the top-down view)."""
        j = skel.joints
        colours = {"skin": look.skin, "shirt": look.shirt, "shorts": look.shorts, "shoe": SHOE}
        items = []
        for (a, b), w, key in self.SKELETON_PARTS:
            pa, pb = self._p(j[a]), self._p(j[b])
            if pa and pb:
                items.append(((pa[2] + pb[2]) / 2, "limb", (j[a], j[b], w, colours[key])))
        for side in "lr":
            sh, el = j[side + "_shoulder"], j[side + "_elbow"]
            sleeve_end = tuple(sh[i] + (el[i] - sh[i]) * 0.42 for i in range(3))
            p = self._p(sleeve_end)
            if p:
                items.append((p[2] - 0.002, "limb", (sh, sleeve_end, 0.10, look.shirt)))
            ph_ = self._p(j[side + "_hand"])
            if ph_:
                items.append((ph_[2] - 0.001, "blob", (j[side + "_hand"], 0.042, look.skin)))
        phd = self._p(j["head"])
        if phd:
            items.append((phd[2], "head", None))
        pc = self._p(skel.paddle.center)
        if pc:
            items.append((pc[2], "paddle", None))
        items.sort(key=lambda it: -it[0])
        for _, kind, data in items:
            if kind == "limb":
                self._limb(*data)
            elif kind == "blob":
                self._blob(*data)
            elif kind == "head":
                self._skel_head(skel, look, facing_camera)
            else:
                self._skel_paddle(skel, look)

    def _skel_head(self, skel, look: Look, facing_camera: bool | None) -> None:
        head = skel.joints["head"]
        got = self._blob(head, 0.105, look.skin)
        if not got:
            return
        (hx, hy, _), r = got
        eye = getattr(self.view, "eye", None)
        if facing_camera is None:
            if eye is None:
                facing_camera = False
            else:
                d = (head[0] - eye[0], head[1] - eye[1], head[2] - eye[2])
                facing_camera = skel.head_dir[0] * d[0] + skel.head_dir[1] * d[1] + skel.head_dir[2] * d[2] < 0
        if facing_camera:
            pygame.draw.circle(self.surf, look.hair, (hx, hy - r * 0.35), r * 0.86, draw_top_left=True,
                               draw_top_right=True)
            for ex in (-0.36, 0.36):
                pygame.draw.circle(self.surf, (30, 30, 40), (hx + ex * r, hy + r * 0.05), max(1.5, r * 0.13))
            pygame.draw.arc(self.surf, (120, 50, 50), (hx - r * 0.35, hy + r * 0.05, r * 0.7, r * 0.5),
                            math.pi * 1.1, math.pi * 1.9, max(1, int(r * 0.09)))
        else:
            pygame.draw.circle(self.surf, look.hair, (hx, hy - r * 0.08), r * 0.95)
            for ex in (-1, 1):
                pygame.draw.circle(self.surf, look.skin, (hx + ex * r * 0.95, hy + r * 0.12), max(1.5, r * 0.2))
        if look.band:
            pygame.draw.line(self.surf, look.band, (hx - r * 0.95, hy - r * 0.38), (hx + r * 0.95, hy - r * 0.38),
                             max(2, int(r * 0.22)))

    def _skel_paddle(self, skel, look: Look) -> None:
        pad = skel.paddle
        n, h = pad.normal, pad.handle
        t = (h[1] * n[2] - h[2] * n[1], h[2] * n[0] - h[0] * n[2], h[0] * n[1] - h[1] * n[0])
        cx, cy, cz = pad.center
        rim = []
        for i in range(20):
            a = 2 * math.pi * i / 20
            ca, sa = math.cos(a) * 0.078, math.sin(a) * 0.078
            p = self._p((cx + ca * h[0] + sa * t[0], cy + ca * h[1] + sa * t[1], cz + ca * h[2] + sa * t[2]))
            if not p:
                return
            rim.append(p[:2])
        neck = self._p((cx - h[0] * 0.075, cy - h[1] * 0.075, cz - h[2] * 0.075))
        grip = self._p(skel.joints[skel.paddle_hand + "_hand"])
        c = self._p(pad.center)
        eye = getattr(self.view, "eye", None)
        if eye is not None:
            front = n[0] * (cx - eye[0]) + n[1] * (cy - eye[1]) + n[2] * (cz - eye[2]) < 0
        else:
            front = n[2] > 0
        colour = look.rubber if front else (26, 26, 30)
        if neck and grip and c:
            w = max(3, int(self.view.size(0.028, c[2])))
            pygame.draw.line(self.surf, (112, 76, 42), neck[:2], grip[:2], w + 2)
            pygame.draw.line(self.surf, (178, 128, 74), neck[:2], grip[:2], w)
        pygame.draw.polygon(self.surf, (20, 20, 24), rim, 0)
        mx = sum(q[0] for q in rim) / len(rim)
        my = sum(q[1] for q in rim) / len(rim)
        pygame.draw.polygon(self.surf, colour, [(x + (mx - x) * 0.09, y + (my - y) * 0.09) for x, y in rim], 0)


def portrait(surf: pygame.Surface, center, size: float, look: Look, locked: bool = False) -> None:
    """Head-and-shoulders picture for the menu (screen space)."""
    cx, cy = center
    shirt = (70, 74, 90) if locked else look.shirt
    skin = (90, 94, 110) if locked else look.skin
    hair = (60, 64, 80) if locked else look.hair
    body = pygame.Rect(0, 0, size * 1.5, size * 1.0)
    body.midtop = (cx, cy + size * 0.35)
    pygame.draw.ellipse(surf, _dark(shirt), body.inflate(6, 6))
    pygame.draw.ellipse(surf, shirt, body)
    r = size * 0.5
    pygame.draw.circle(surf, _dark(skin), (cx, cy), r + 3)
    pygame.draw.circle(surf, skin, (cx, cy), r)
    pygame.draw.circle(surf, hair, (cx, cy - r * 0.35), r * 0.86, draw_top_left=True, draw_top_right=True)
    if locked:
        pygame.draw.circle(surf, (200, 205, 220), (cx, cy + r * 0.15), r * 0.28, 3)
        return
    for ex in (-0.36, 0.36):
        pygame.draw.circle(surf, (30, 30, 40), (cx + ex * r, cy + r * 0.05), max(2, r * 0.13))
    pygame.draw.arc(surf, (120, 50, 50), (cx - r * 0.35, cy + r * 0.05, r * 0.7, r * 0.5), math.pi * 1.1,
                    math.pi * 1.9, max(2, int(r * 0.09)))
    if look.band:
        pygame.draw.line(surf, look.band, (cx - r * 0.95, cy - r * 0.38), (cx + r * 0.95, cy - r * 0.38),
                         max(3, int(r * 0.22)))

"""Characters for the 3D renderer.

ready_skeleton() builds a plain ready pose (used whenever the scene has no
skeletons from game/anim.py yet). build_character() turns a Skeleton into body
parts: tapered limbs (rendered by the limb shader) and shaped volumes (scaled
spheres: torso, pelvis, head, hair, face, hands, shoes). Proportions are our own
sporty style: a slightly large head, a neck, real limbs.
"""
from __future__ import annotations

import math

from .. import physics as ph
from ..skeleton import PaddlePose, Skeleton
from .mathutil import add, cross, dot, frame_from, length, lerp, model_cols, mul, sub, unit

FLOOR = ph.FLOOR_Z
UPPER_ARM, FOREARM, HAND = 0.29, 0.26, 0.07
THIGH, SHIN = 0.44, 0.43
SHOE = (40, 42, 54)
SOLE = (236, 236, 240)
SOCK = (244, 244, 248)


def _c(rgb, a=1.0):
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0, a)


def _scale(rgb, k):
    return tuple(max(0, min(255, int(c * k))) for c in rgb)


def ik2(root, target, la, lb, pole):
    """Two-bone IK: middle joint and the (reach-clamped) end for a chain root -> target."""
    d = sub(target, root)
    dist = length(d)
    dirv = unit(d, (0.0, 0.0, -1.0))
    dist = max(abs(la - lb) + 1e-3, min(la + lb - 1e-4, dist))
    x = (la * la - lb * lb + dist * dist) / (2 * dist)
    h = math.sqrt(max(0.0, la * la - x * x))
    p = sub(pole, root)
    perp = sub(p, mul(dirv, dot(p, dirv)))
    perp = unit(perp, unit(cross(dirv, (1.0, 0.0, 0.0)), (0.0, 1.0, 0.0)))
    mid = add(add(root, mul(dirv, x)), mul(perp, h))
    return mid, add(root, mul(dirv, dist))


def ready_skeleton(body_x: float, base_y: float, facing: float, hand_world: float, paddle_center,
                   normal=None, handle=None, ball=None, crouch: float = 0.06, now: float = 0.0,
                   body_vx: float = 0.0) -> Skeleton:
    """A ready stance with the paddle hand on the paddle at paddle_center.
    facing: +1 looks towards +y (the player), -1 towards -y (the bot).
    hand_world: +1 if the paddle is on the +x side of the body, -1 if on the -x side."""
    f = 1.0 if facing >= 0 else -1.0
    fwd = (0.0, f, 0.0)
    right = (f, 0.0, 0.0)                     # the character's own right
    speed = min(1.0, abs(body_vx) / 1.5)
    step = math.sin(now * 12.0) * speed
    bob = 0.02 * abs(math.sin(now * 9.0)) * speed
    lean = 0.05 + crouch * 0.9
    pz = 0.17 - crouch + bob
    pelvis = (body_x, base_y + f * 0.02, pz)
    spine = (body_x, base_y + f * (0.02 + lean * 0.35), pz + 0.17)
    chest = (body_x, base_y + f * (0.02 + lean * 0.8), pz + 0.36)
    neck = (body_x, base_y + f * (0.02 + lean * 0.95), chest[2] + 0.12)
    head = (body_x, base_y + f * (0.035 + lean), neck[2] + 0.115)
    J = {"pelvis": pelvis, "spine": spine, "chest": chest, "neck": neck, "head": head}
    paddle_side = "r" if hand_world * f > 0 else "l"
    free_side = "l" if paddle_side == "r" else "r"
    for side, s in (("l", -1.0), ("r", 1.0)):
        J[f"{side}_shoulder"] = add(chest, add(mul(right, s * 0.185), (0.0, 0.0, 0.035)))
        hip = add(pelvis, add(mul(right, s * 0.095), (0.0, 0.0, -0.05)))
        J[f"{side}_hip"] = hip
        lift = max(0.0, step * s) * 0.06
        back = -0.07 if side == paddle_side else 0.05          # paddle-side foot a little back
        ankle = (body_x + right[0] * s * 0.22 + step * 0.04 * s, base_y + f * back, FLOOR + 0.075 + lift)
        knee, ankle = ik2(hip, ankle, THIGH, SHIN, add(hip, add(mul(fwd, 0.6), mul(right, s * 0.12))))
        J[f"{side}_knee"], J[f"{side}_ankle"] = knee, ankle
        J[f"{side}_toe"] = (ankle[0] + right[0] * s * 0.035, ankle[1] + f * 0.15, FLOOR + 0.03 + lift)

    side_w = (hand_world, 0.0, 0.0)
    if handle is None:
        handle = unit((hand_world * 0.30, f * 0.10, 0.95))
    handle = unit(handle)
    if normal is None:
        normal = fwd
    normal = unit(sub(normal, mul(handle, dot(normal, handle))), fwd)
    sh = J[f"{paddle_side}_shoulder"]
    hand_t = sub(paddle_center, mul(handle, 0.115))
    fdir = unit(add(mul(unit(sub(hand_t, sh)), 0.75), mul(handle, 0.25)))
    wrist_t = sub(hand_t, mul(fdir, HAND))
    pole = add(sh, add(mul(side_w, 0.35), add(mul(fwd, -0.10), (0.0, 0.0, -0.45))))
    elbow, wrist = ik2(sh, wrist_t, UPPER_ARM, FOREARM, pole)
    J[f"{paddle_side}_elbow"], J[f"{paddle_side}_wrist"] = elbow, wrist
    J[f"{paddle_side}_hand"] = add(wrist, mul(unit(sub(hand_t, wrist)), HAND))
    osh = J[f"{free_side}_shoulder"]
    oel = add(osh, add((0.0, 0.0, -0.26), add(mul(fwd, 0.03), mul(side_w, -0.04))))
    owr = add(oel, add(mul(fwd, 0.17), add((0.0, 0.0, 0.09), mul(side_w, 0.07))))
    J[f"{free_side}_elbow"], J[f"{free_side}_wrist"] = oel, owr
    J[f"{free_side}_hand"] = add(owr, mul(unit(add(mul(fwd, 1.0), mul(side_w, 0.3))), HAND))
    head_dir = fwd
    if ball is not None:
        head_dir = unit(add(mul(unit(sub(ball, head)), 0.7), mul(fwd, 0.3)), fwd)
    return Skeleton(J, fwd, head_dir, PaddlePose(paddle_center, normal, handle), paddle_side)


class PartLists:
    """Instance data for the limb and ellipsoid shaders."""

    def __init__(self) -> None:
        self.limbs: list[float] = []
        self.ellips: list[float] = []

    def limb(self, p0, r0, p1, r1, color, spec=0.08, shin=14.0, emit=0.0):
        self.limbs += [p0[0], p0[1], p0[2], r0, p1[0], p1[1], p1[2], r1,
                       color[0], color[1], color[2], color[3], spec, shin, emit, 0.0]

    def ellip(self, center, axes, radii, color, spec=0.08, shin=14.0, emit=0.0, pattern=0.0):
        ax, ay, az = axes
        self.ellips += model_cols(mul(ax, radii[0]), mul(ay, radii[1]), mul(az, radii[2]), center)
        self.ellips += [color[0], color[1], color[2], color[3], spec, shin, emit, pattern]

    @property
    def n_limbs(self) -> int:
        return len(self.limbs) // 16

    @property
    def n_ellips(self) -> int:
        return len(self.ellips) // 24


def build_character(skel: Skeleton, look, out: PartLists, show_face: bool = True, arms_only: bool = False,
                    forearms_only: bool = False) -> None:
    """arms_only: just the arms (first-person); forearms_only: just forearms and hands."""
    J = skel.joints
    skin, shirt, shorts, hair = _c(look.skin), _c(look.shirt), _c(look.shorts), _c(look.hair)
    shirt_dark = _c(_scale(look.shirt, 0.82))
    up_w = (0.0, 0.0, 1.0)

    # Torso frame: side from the shoulder line, up from the spine
    side_t = unit(sub(J["r_shoulder"], J["l_shoulder"]), (1.0, 0.0, 0.0))
    up_t = unit(sub(J["neck"], J["pelvis"]), up_w)
    fwd_t = unit(cross(up_t, side_t), skel.facing)
    side_t = unit(cross(fwd_t, up_t))
    hip_side = unit(sub(J["r_hip"], J["l_hip"]), side_t)
    up_p = unit(sub(J["spine"], J["pelvis"]), up_t)
    fwd_p = unit(cross(up_p, hip_side), fwd_t)
    side_p = unit(cross(fwd_p, up_p))

    def arm(side):
        sh, el, wr, hd = J[f"{side}_shoulder"], J[f"{side}_elbow"], J[f"{side}_wrist"], J[f"{side}_hand"]
        if not forearms_only:
            out.limb(sh, 0.049, el, 0.041, skin)
            out.limb(sh, 0.063, lerp(sh, el, 0.42), 0.056, shirt, 0.05, 10.0)
            out.limb(el, 0.041, wr, 0.031, skin)
        elif side == skel.paddle_hand:
            out.limb(lerp(el, wr, 0.25), 0.038, wr, 0.031, skin)
        else:
            return
        out.limb(wr, 0.031, lerp(wr, hd, 0.6), 0.03, skin)
        if side == skel.paddle_hand:
            h = skel.paddle.handle
            s, f, u = frame_from(h, skel.paddle.normal)
            out.ellip(hd, (s, f, u), (0.044, 0.05, 0.041), skin)
        else:
            hdir = unit(sub(hd, wr), fwd_t)
            s, f, u = frame_from(hdir, up_w)
            out.ellip(hd, (s, f, u), (0.04, 0.052, 0.028), skin)

    arm("l")
    arm("r")
    if arms_only or forearms_only:
        return

    # Torso: an upper body that tapers to the waist, a shoulder yoke, then the hips in shorts
    up_m = unit(sub(J["chest"], J["pelvis"]), up_t)
    side_m = unit(add(side_t, side_p))
    fwd_m = unit(cross(up_m, side_m), fwd_t)
    side_m = unit(cross(fwd_m, up_m))
    out.ellip(add(J["chest"], mul(up_t, -0.05)), (side_t, fwd_t, up_t), (0.166, 0.106, 0.21), shirt, 0.05, 10.0)
    out.ellip(lerp(J["pelvis"], J["chest"], 0.42), (side_m, fwd_m, up_m), (0.148, 0.099, 0.19), shirt, 0.05, 10.0)
    out.limb(J["l_shoulder"], 0.06, J["r_shoulder"], 0.06, shirt, 0.05, 10.0)
    out.ellip(add(J["neck"], mul(up_t, -0.03)), (side_t, fwd_t, up_t), (0.062, 0.055, 0.028), shirt_dark, 0.05, 10.0)
    out.ellip(add(J["pelvis"], mul(up_p, -0.02)), (side_p, fwd_p, up_p), (0.152, 0.094, 0.104), shorts, 0.05, 10.0)
    for side in ("l", "r"):
        out.ellip(J[f"{side}_shoulder"], (side_t, fwd_t, up_t), (0.064, 0.062, 0.062), shirt, 0.05, 10.0)

    # Legs
    for side in ("l", "r"):
        hip, knee, ankle, toe = J[f"{side}_hip"], J[f"{side}_knee"], J[f"{side}_ankle"], J[f"{side}_toe"]
        out.limb(hip, 0.07, knee, 0.051, skin)
        out.limb(hip, 0.08, lerp(hip, knee, 0.48), 0.074, shorts, 0.05, 10.0)
        out.limb(knee, 0.054, ankle, 0.037, skin)
        out.limb(lerp(ankle, knee, 0.24), 0.043, ankle, 0.040, _c(SOCK), 0.04, 8.0)
        fd = sub(toe, ankle)
        fd = unit((fd[0], fd[1], 0.0), skel.facing)
        s, f, u = frame_from(fd, up_w)
        c = add(add(ankle, mul(sub(toe, ankle), 0.40)), (0.0, 0.0, -0.028))
        out.ellip(c, (s, f, u), (0.051, 0.132, 0.046), _c(SHOE), 0.28, 30.0)
        out.ellip(add(c, (0.0, 0.0, -0.03)), (s, f, u), (0.055, 0.138, 0.019), _c(SOLE), 0.1, 12.0)

    # Neck and head
    hd = skel.head_dir
    h_fwd = unit((hd[0] * 0.8 + fwd_t[0] * 0.2, hd[1] * 0.8 + fwd_t[1] * 0.2, hd[2] * 0.5), fwd_t)
    h_side, h_fwd, h_up = frame_from(h_fwd, unit(add(up_t, up_w)))
    head = J["head"]
    out.limb(add(J["neck"], mul(up_t, -0.02)), 0.05, add(head, mul(h_up, -0.075)), 0.046, skin)
    out.ellip(head, (h_side, h_fwd, h_up), (0.104, 0.110, 0.118), skin, 0.09, 16.0)
    # ears
    for s in (-1.0, 1.0):
        out.ellip(add(head, add(mul(h_side, s * 0.102), add(mul(h_fwd, -0.006), mul(h_up, -0.006)))),
                  (h_side, h_fwd, h_up), (0.016, 0.024, 0.031), skin)
    # hair: a cap set back and up, so the face stays clear
    out.ellip(add(head, add(mul(h_up, 0.025), mul(h_fwd, -0.031))), (h_side, h_fwd, h_up), (0.111, 0.117, 0.108),
              hair, 0.18, 20.0)
    if look.band:
        out.ellip(add(head, add(mul(h_up, 0.054), mul(h_fwd, -0.006))), (h_side, h_fwd, h_up), (0.114, 0.12, 0.016),
                  _c(look.band), 0.12, 16.0)
    if show_face:
        dark = _c((30, 26, 34))
        brow = _c(_scale(look.hair, 0.7))
        for s in (-1.0, 1.0):
            e = add(head, add(mul(h_fwd, 0.091), add(mul(h_up, 0.016), mul(h_side, s * 0.037))))
            out.ellip(e, (h_side, h_fwd, h_up), (0.019, 0.011, 0.022), _c((246, 246, 248)), 0.5, 50.0)
            p = add(head, add(mul(h_fwd, 0.1), add(mul(h_up, 0.014), mul(h_side, s * 0.036))))
            out.ellip(p, (h_side, h_fwd, h_up), (0.011, 0.006, 0.0135), dark, 1.0, 90.0)
            b0 = add(head, add(mul(h_fwd, 0.095), add(mul(h_up, 0.05), mul(h_side, s * 0.017))))
            b1 = add(head, add(mul(h_fwd, 0.088), add(mul(h_up, 0.047), mul(h_side, s * 0.056))))
            out.limb(b0, 0.0065, b1, 0.0055, brow)
        out.ellip(add(head, add(mul(h_fwd, 0.108), mul(h_up, -0.006))), (h_side, h_fwd, h_up), (0.013, 0.014, 0.018),
                  _c(_scale(look.skin, 0.93)))
        out.ellip(add(head, add(mul(h_fwd, 0.098), mul(h_up, -0.044))), (h_side, h_fwd, h_up), (0.023, 0.007, 0.0065),
                  _c((150, 62, 62)), 0.2, 20.0)


def paddle_model(pose: PaddlePose):
    """(x, y, z, origin) axes of the paddle's local frame (y = handle, z = forehand normal)."""
    h = unit(pose.handle, (0.0, 0.0, 1.0))
    n = unit(sub(pose.normal, mul(h, dot(pose.normal, h))), (0.0, 1.0, 0.0))
    x = unit(cross(h, n))
    return x, h, n, pose.center

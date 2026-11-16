"""Small vector and matrix helpers. Matrices are numpy float32, math convention
(v' = M @ v); gl() turns one into the column-major bytes GLSL expects."""
from __future__ import annotations

import math

import numpy as np


# ---- Tuples (cheap per-part maths in Python) ---------------------------------
def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def length(a):
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def unit(a, fallback=(0.0, 0.0, 1.0)):
    n = length(a)
    if n < 1e-9:
        return fallback
    return (a[0] / n, a[1] / n, a[2] / n)


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def frame_from(fwd, up_hint=(0.0, 0.0, 1.0)):
    """Orthonormal (side, fwd, up) with fwd kept exactly, up as close to up_hint as possible."""
    f = unit(fwd, (0.0, 1.0, 0.0))
    s = cross(f, up_hint)
    if length(s) < 1e-6:
        s = cross(f, (1.0, 0.0, 0.0))
    s = unit(s)
    u = cross(s, f)
    return s, f, u


def rotate_axis(v, axis, ang):
    """Rodrigues rotation of v about a unit axis."""
    c, s = math.cos(ang), math.sin(ang)
    k = axis
    kv = cross(k, v)
    kd = dot(k, v)
    return (v[0] * c + kv[0] * s + k[0] * kd * (1 - c),
            v[1] * c + kv[1] * s + k[1] * kd * (1 - c),
            v[2] * c + kv[2] * s + k[2] * kd * (1 - c))


# ---- Matrices ------------------------------------------------------------------
def gl(m: np.ndarray) -> bytes:
    return np.ascontiguousarray(m.T, dtype="f4").tobytes()


def perspective(fovy_deg: float, aspect: float, near: float, far: float, shift_x: float = 0.0,
                shift_y: float = 0.0) -> np.ndarray:
    """OpenGL perspective; shift_x/shift_y move the principal point (in NDC units)."""
    f = 1.0 / math.tan(math.radians(fovy_deg) / 2)
    m = np.zeros((4, 4), dtype="f4")
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[0, 2] = -shift_x
    m[1, 2] = -shift_y
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def ortho(l, r, b, t, n, f) -> np.ndarray:
    m = np.eye(4, dtype="f4")
    m[0, 0] = 2 / (r - l)
    m[1, 1] = 2 / (t - b)
    m[2, 2] = -2 / (f - n)
    m[0, 3] = -(r + l) / (r - l)
    m[1, 3] = -(t + b) / (t - b)
    m[2, 3] = -(f + n) / (f - n)
    return m


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    f = unit(sub(target, eye))
    s = cross(f, up)
    if length(s) < 1e-6:
        s = cross(f, (0.0, 1.0, 0.0))
    s = unit(s)
    u = cross(s, f)
    m = np.eye(4, dtype="f4")
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = (-f[0], -f[1], -f[2])
    m[0, 3] = -dot(s, eye)
    m[1, 3] = -dot(u, eye)
    m[2, 3] = dot(f, eye)
    return m


def model_cols(x_axis, y_axis, z_axis, origin) -> list[float]:
    """Column-major mat4 as 16 floats from three (scaled) axes and an origin."""
    return [x_axis[0], x_axis[1], x_axis[2], 0.0,
            y_axis[0], y_axis[1], y_axis[2], 0.0,
            z_axis[0], z_axis[1], z_axis[2], 0.0,
            origin[0], origin[1], origin[2], 1.0]


def model_np(x_axis, y_axis, z_axis, origin) -> np.ndarray:
    m = np.eye(4, dtype="f4")
    m[:3, 0] = x_axis
    m[:3, 1] = y_axis
    m[:3, 2] = z_axis
    m[:3, 3] = origin
    return m

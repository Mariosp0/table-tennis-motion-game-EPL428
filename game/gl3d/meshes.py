"""Mesh generators. Each returns (vertices float32 array, indices int32 array)."""
from __future__ import annotations

import math

import numpy as np


def sphere(n_lat: int = 14, n_lon: int = 22):
    """Unit sphere: position (3) + normal (3)."""
    v, idx = [], []
    for i in range(n_lat + 1):
        th = math.pi * i / n_lat
        for j in range(n_lon + 1):
            ph = 2 * math.pi * j / n_lon
            x, y, z = math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)
            v += [x, y, z, x, y, z]
    for i in range(n_lat):
        for j in range(n_lon):
            a = i * (n_lon + 1) + j
            b = a + n_lon + 1
            idx += [a, b, a + 1, a + 1, b, b + 1]
    return np.array(v, "f4"), np.array(idx, "i4")


def limb(n_lon: int = 18, n_lat: int = 6):
    """Parametric tapered capsule: (theta, s, end). The vertex shader builds the
    sphere-swept cone between two end spheres of different radii (see shaders.LIMB_VS)."""
    v, rings = [], []
    for end in (0, 1):
        for i in range(n_lat + 1):
            s = i / n_lat
            ring = []
            for j in range(n_lon + 1):
                ring.append(len(v) // 3)
                v += [2 * math.pi * j / n_lon, s, float(end)]
            rings.append(ring)
    idx = []
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for j in range(n_lon):
            idx += [r0[j], r1[j], r0[j + 1], r0[j + 1], r1[j], r1[j + 1]]
    return np.array(v, "f4"), np.array(idx, "i4")


def annulus(n: int = 48):
    """Flat ring in the xy plane, parametric: (angle, edge 0 inner / 1 outer, 0)."""
    v, idx = [], []
    for j in range(n + 1):
        a = 2 * math.pi * j / n
        v += [a, 0.0, 0.0, a, 1.0, 0.0]
    for j in range(n):
        i0 = 2 * j
        idx += [i0, i0 + 1, i0 + 2, i0 + 2, i0 + 1, i0 + 3]
    return np.array(v, "f4"), np.array(idx, "i4")


def unit_quad_flat():
    """Square -0.5..0.5 in xy, flagged for the flat shader: (x, y, 2)."""
    v = [-0.5, -0.5, 2.0, 0.5, -0.5, 2.0, 0.5, 0.5, 2.0, -0.5, 0.5, 2.0]
    return np.array(v, "f4"), np.array([0, 1, 2, 0, 2, 3], "i4")


def screen_quad():
    """Full-screen quad: position (2) + uv (2)."""
    v = [-1, -1, 0, 0, 1, -1, 1, 0, 1, 1, 1, 1, -1, 1, 0, 1]
    return np.array(v, "f4"), np.array([0, 1, 2, 0, 2, 3], "i4")


def textured_quad():
    """Quad in the xz plane facing -y, x -0.5..0.5, z -0.5..0.5: position (3) + uv (2)."""
    v = [-0.5, 0, -0.5, 0, 0, 0.5, 0, -0.5, 1, 0, 0.5, 0, 0.5, 1, 1, -0.5, 0, 0.5, 0, 1]
    return np.array(v, "f4"), np.array([0, 1, 2, 0, 2, 3], "i4")


# ---- Paddle: blade (two rubbers and a wooden edge) and handle ---------------------
def paddle(n: int = 40):
    """Local frame: x across the blade, y along the handle (towards the tip), z = forehand normal.
    Vertex: position (3), normal (3), material (1): 0 forehand rubber, 1 backhand rubber,
    2 wood (edge), 3 handle."""
    rx, ry = 0.075, 0.079
    t_wood, t_rub = 0.0028, 0.0022           # half thickness of the wood, rubber thickness
    v, idx = [], []

    def vert(p, nrm, mat):
        v.extend([p[0], p[1], p[2], nrm[0], nrm[1], nrm[2], float(mat)])
        return len(v) // 7 - 1

    def ell(a, k=1.0):
        return (math.cos(a) * rx * k, math.sin(a) * ry * k)

    # Faces: forehand (+z) and backhand (-z)
    for sign, mat in ((1.0, 0), (-1.0, 1)):
        z = sign * (t_wood + t_rub)
        c = vert((0.0, 0.0, z), (0.0, 0.0, sign), mat)
        ring = []
        for j in range(n + 1):
            x, y = ell(2 * math.pi * j / n, 0.985)
            ring.append(vert((x, y, z), (0.0, 0.0, sign), mat))
        for j in range(n):
            if sign > 0:
                idx += [c, ring[j], ring[j + 1]]
            else:
                idx += [c, ring[j + 1], ring[j]]
    # Edge: rubber band then wood band, each a short cylinder around the rim
    bands = ((t_wood, t_wood + t_rub, 0), (-t_wood - t_rub, -t_wood, 1), (-t_wood, t_wood, 2))
    for z0, z1, mat in bands:
        k = 0.985 if mat != 2 else 1.0
        top, bot = [], []
        for j in range(n + 1):
            a = 2 * math.pi * j / n
            x, y = ell(a, k)
            nx, ny = math.cos(a) / rx, math.sin(a) / ry
            nn = math.hypot(nx, ny)
            nrm = (nx / nn, ny / nn, 0.0)
            bot.append(vert((x, y, z0), nrm, mat))
            top.append(vert((x, y, z1), nrm, mat))
        for j in range(n):
            idx += [bot[j], bot[j + 1], top[j], top[j], bot[j + 1], top[j + 1]]
    # Handle: a slightly flared rounded box from the blade bottom to 10.5 cm below it
    y0, y1 = -ry + 0.006, -ry - 0.100
    segs = 10
    prof = []
    for i in range(segs + 1):
        t = i / segs
        y = y0 + (y1 - y0) * t
        hw = 0.0135 + 0.004 * t * t           # half width across
        hd = 0.0125 + 0.003 * t * t           # half depth (thickness direction)
        prof.append((y, hw, hd))
    m = 16
    rings = []
    for y, hw, hd in prof:
        ring = []
        for j in range(m + 1):
            a = 2 * math.pi * j / m
            ca, sa = math.cos(a), math.sin(a)
            # superellipse-ish rounded rectangle
            ex = math.copysign(abs(ca) ** 0.6, ca)
            ez = math.copysign(abs(sa) ** 0.6, sa)
            p = (ex * hw, y, ez * hd)
            nrm = (ca / hw, 0.0, sa / hd)
            nn = math.hypot(nrm[0], nrm[2])
            ring.append(vert(p, (nrm[0] / nn, 0.0, nrm[2] / nn), 3))
        rings.append(ring)
    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for j in range(m):
            idx += [r0[j], r1[j], r0[j + 1], r0[j + 1], r1[j], r1[j + 1]]
    # End cap of the handle
    y, hw, hd = prof[-1]
    c = vert((0.0, y, 0.0), (0.0, -1.0, 0.0), 3)
    for j in range(m):
        idx += [c, rings[-1][j + 1], rings[-1][j]]
    return np.array(v, "f4"), np.array(idx, "i4")


# ---- Static geometry builder (per-vertex colour) ---------------------------------
class StaticBuilder:
    """Collects boxes and quads with colours into one vertex array:
    position (3), normal (3), colour (3, sRGB 0..1), material (2: specular, emissive)."""

    def __init__(self) -> None:
        self.v: list[float] = []
        self.idx: list[int] = []

    def _vert(self, p, n, c, mat):
        self.v.extend([p[0], p[1], p[2], n[0], n[1], n[2], c[0], c[1], c[2], mat[0], mat[1]])
        return len(self.v) // 11 - 1

    def quad(self, p0, p1, p2, p3, normal, color, spec=0.1, emit=0.0):
        c = tuple(x / 255.0 for x in color)
        m = (spec, emit)
        a = self._vert(p0, normal, c, m)
        b = self._vert(p1, normal, c, m)
        d = self._vert(p2, normal, c, m)
        e = self._vert(p3, normal, c, m)
        self.idx += [a, b, d, a, d, e]

    def box(self, lo, hi, color, spec=0.1, emit=0.0, top=None, skip=()):
        """Axis-aligned box; top: optional different colour for the +z face; skip: faces to leave out
        among "+x" "-x" "+y" "-y" "+z" "-z"."""
        x0, y0, z0 = lo
        x1, y1, z1 = hi
        faces = {
            "+z": ((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0, 0, 1)),
            "-z": ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0), (0, 0, -1)),
            "+x": ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1), (1, 0, 0)),
            "-x": ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (-1, 0, 0)),
            "+y": ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (0, 1, 0)),
            "-y": ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (0, -1, 0)),
        }
        for name, (a, b, c, d, n) in faces.items():
            if name in skip:
                continue
            col = top if (name == "+z" and top is not None) else color
            self.quad(a, b, c, d, n, col, spec, emit)

    def cylinder_z(self, cx, cy, z0, z1, r, color, n=16, spec=0.2):
        c = tuple(x / 255.0 for x in color)
        ring0, ring1 = [], []
        for j in range(n + 1):
            a = 2 * math.pi * j / n
            nx, ny = math.cos(a), math.sin(a)
            ring0.append(self._vert((cx + nx * r, cy + ny * r, z0), (nx, ny, 0), c, (spec, 0.0)))
            ring1.append(self._vert((cx + nx * r, cy + ny * r, z1), (nx, ny, 0), c, (spec, 0.0)))
        for j in range(n):
            self.idx += [ring0[j], ring0[j + 1], ring1[j], ring1[j], ring0[j + 1], ring1[j + 1]]

    def arrays(self):
        return np.array(self.v, "f4"), np.array(self.idx, "i4")


# ---- Crowd: one seated spectator, instanced ---------------------------------------
def _ellipsoid_into(v, idx, center, radii, part, n_lat=5, n_lon=8):
    base = len(v) // 7
    for i in range(n_lat + 1):
        th = math.pi * i / n_lat
        for j in range(n_lon + 1):
            ph = 2 * math.pi * j / n_lon
            ux, uy, uz = math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)
            p = (center[0] + ux * radii[0], center[1] + uy * radii[1], center[2] + uz * radii[2])
            nx, ny, nz = ux / radii[0], uy / radii[1], uz / radii[2]
            nn = math.sqrt(nx * nx + ny * ny + nz * nz)
            v.extend([p[0], p[1], p[2], nx / nn, ny / nn, nz / nn, float(part)])
    for i in range(n_lat):
        for j in range(n_lon):
            a = base + i * (n_lon + 1) + j
            b = a + n_lon + 1
            idx += [a, b, a + 1, a + 1, b, b + 1]


def _capsule_into(v, idx, p0, p1, r, part, n_lat=2, n_lon=6):
    """Simple capsule from p0 to p1 (both ends spheres, joined)."""
    ax = tuple(b - a for a, b in zip(p0, p1))
    L = math.sqrt(sum(c * c for c in ax)) or 1e-6
    ax = tuple(c / L for c in ax)
    up = (0, 0, 1) if abs(ax[2]) < 0.95 else (1, 0, 0)
    u = (up[1] * ax[2] - up[2] * ax[1], up[2] * ax[0] - up[0] * ax[2], up[0] * ax[1] - up[1] * ax[0])
    un = math.sqrt(sum(c * c for c in u))
    u = tuple(c / un for c in u)
    w = (ax[1] * u[2] - ax[2] * u[1], ax[2] * u[0] - ax[0] * u[2], ax[0] * u[1] - ax[1] * u[0])
    base = len(v) // 7
    rows = []
    for end, c in ((0, p0), (1, p1)):
        for i in range(n_lat + 1):
            lat = (-math.pi / 2 + (math.pi / 2) * i / n_lat) if end == 0 else (math.pi / 2) * i / n_lat
            row = []
            for j in range(n_lon + 1):
                th = 2 * math.pi * j / n_lon
                d = tuple(math.cos(lat) * (math.cos(th) * u[k] + math.sin(th) * w[k]) + math.sin(lat) * ax[k]
                          for k in range(3))
                row.append(len(v) // 7)
                v.extend([c[0] + r * d[0], c[1] + r * d[1], c[2] + r * d[2], d[0], d[1], d[2], float(part)])
            rows.append(row)
    for k in range(len(rows) - 1):
        r0, r1 = rows[k], rows[k + 1]
        for j in range(n_lon):
            idx += [r0[j], r1[j], r0[j + 1], r0[j + 1], r1[j], r1[j + 1]]
    return base


def spectator():
    """Seated spectator facing +y, hips at the origin. Vertex: position, normal, part:
    0 torso (shirt), 1 head (skin), 2 left arm, 3 right arm (shirt), 4 hands (skin), 5 hair, 6 legs."""
    v: list[float] = []
    idx: list[int] = []
    _ellipsoid_into(v, idx, (0.0, 0.0, 0.25), (0.165, 0.105, 0.24), 0)
    _ellipsoid_into(v, idx, (0.0, 0.015, 0.62), (0.098, 0.105, 0.112), 1)
    _ellipsoid_into(v, idx, (0.0, -0.012, 0.648), (0.102, 0.104, 0.098), 5)
    for side, part in ((-1, 2), (1, 3)):
        _capsule_into(v, idx, (side * 0.175, 0.0, 0.41), (side * 0.19, 0.07, 0.15), 0.045, part)
        _ellipsoid_into(v, idx, (side * 0.19, 0.085, 0.12), (0.038, 0.038, 0.04), part + 10, 3, 5)
        _capsule_into(v, idx, (side * 0.09, 0.02, 0.02), (side * 0.1, 0.36, 0.02), 0.07, 6)
        _capsule_into(v, idx, (side * 0.1, 0.36, 0.02), (side * 0.1, 0.40, -0.36), 0.055, 6)
    arr = np.array(v, "f4").reshape(-1, 7)
    # hands attached to arms: parts 12, 13 -> rotate with the arm but use skin colour
    return arr.ravel(), np.array(idx, "i4")

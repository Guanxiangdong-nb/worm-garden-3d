"""Small, testable 3D maths helpers (NumPy only).

World convention: X = east, Y = up, Z = south.
Homogeneous column vectors: positions have w = 1, directions have w = 0.
"""
from __future__ import annotations

import math
import numpy as np


# ----------------------------------------------------------------- vectors
def vec3(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    return np.array([x, y, z], dtype=np.float64)


def normalized(v) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("cannot normalise a zero-length vector")
    return v / n


def safe_normalized(v, fallback=(0.0, 0.0, 1.0)) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        return np.array(fallback, dtype=np.float64)
    return v / n


# ----------------------------------------------------------------- matrices
def translation(tx, ty, tz) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[0, 3], m[1, 3], m[2, 3] = tx, ty, tz
    return m


def scale(sx, sy=None, sz=None) -> np.ndarray:
    if sy is None:
        sy = sx
    if sz is None:
        sz = sx
    return np.diag([sx, sy, sz, 1.0]).astype(np.float64)


def rotation_x(a) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0, 0],
                     [0, c, -s, 0],
                     [0, s, c, 0],
                     [0, 0, 0, 1]], dtype=np.float64)


def rotation_y(a) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s, 0],
                     [0, 1, 0, 0],
                     [-s, 0, c, 0],
                     [0, 0, 0, 1]], dtype=np.float64)


def rotation_z(a) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0, 0],
                     [s, c, 0, 0],
                     [0, 0, 1, 0],
                     [0, 0, 0, 1]], dtype=np.float64)


def transform_point(m, xyz) -> np.ndarray:
    v = np.append(np.asarray(xyz, dtype=np.float64), 1.0)
    return (m @ v)[:3]


def transform_direction(m, xyz) -> np.ndarray:
    v = np.append(np.asarray(xyz, dtype=np.float64), 0.0)
    return (m @ v)[:3]


def normal_matrix(m) -> np.ndarray:
    """Inverse-transpose of the upper-left 3x3 block (for normals)."""
    return np.linalg.inv(np.asarray(m, dtype=np.float64)[:3, :3]).T


# ----------------------------------------------------------------- camera
def camera_basis(eye, target, world_up=(0.0, 1.0, 0.0)):
    """Return (right, up, forward) unit vectors for eye -> target.

    Camera space: +X right, +Y up, +Z forward (positive depth in front).
    """
    eye = np.asarray(eye, dtype=np.float64)
    f = normalized(np.asarray(target, dtype=np.float64) - eye)
    up0 = np.asarray(world_up, dtype=np.float64)
    r = np.cross(f, up0)
    if np.linalg.norm(r) < 1e-8:            # looking straight up/down
        alt = np.array([0.0, 0.0, 1.0]) if abs(f[1]) > 0.9 else up0
        r = np.cross(f, alt)
    r = normalized(r)
    u = np.cross(r, f)
    return r, u, f


def view_matrix(eye, target, world_up=(0.0, 1.0, 0.0)) -> np.ndarray:
    """4x4 world -> camera matrix (camera looks down +Z)."""
    r, u, f = camera_basis(eye, target, world_up)
    eye = np.asarray(eye, dtype=np.float64)
    m = np.eye(4, dtype=np.float64)
    m[0, :3], m[1, :3], m[2, :3] = r, u, f
    m[0, 3] = -float(r @ eye)
    m[1, 3] = -float(u @ eye)
    m[2, 3] = -float(f @ eye)
    return m


def project_perspective(cam_xyz, width, height, fov_y_deg, near=0.08):
    """Camera space (x, y, z>0) -> (screen_x, screen_y, depth)."""
    x, y, z = cam_xyz
    if z <= near:
        return None
    focal = (height * 0.5) / math.tan(math.radians(fov_y_deg) * 0.5)
    return (width * 0.5 + focal * x / z,
            height * 0.5 - focal * y / z,
            z)


def project_orthographic(cam_xyz, width, height, pixels_per_unit, near=0.08):
    x, y, z = cam_xyz
    if z <= near:
        return None
    return (width * 0.5 + pixels_per_unit * x,
            height * 0.5 - pixels_per_unit * y,
            z)


def focal_pixels(height, fov_y_deg):
    return (height * 0.5) / math.tan(math.radians(fov_y_deg) * 0.5)


# ----------------------------------------------------------------- clipping
def clip_triangle_near(triangle, near=0.08):
    """Sutherland-Hodgman clip of one camera-space triangle against z=near.

    Returns a list of (3,3) triangles; interpolates positions only (the
    rasteriser re-derives attributes from the clipped polygon because flat
    shading and perspective-correct UVs are carried per vertex).
    """
    pts = [np.asarray(v, dtype=np.float64) for v in triangle]
    visible = []
    for start, end in zip(pts, pts[1:] + pts[:1]):
        a = start[2] >= near
        b = end[2] >= near
        if a != b:
            t = (near - start[2]) / (end[2] - start[2])
            visible.append(start + t * (end - start))
        if b:
            visible.append(end)
    if len(visible) < 3:
        return []
    return [(visible[0], visible[i], visible[i + 1])
            for i in range(1, len(visible) - 1)]


# ----------------------------------------------------------------- face maths
def face_normal(a, b, c) -> np.ndarray:
    n = np.cross(np.asarray(b) - np.asarray(a), np.asarray(c) - np.asarray(a))
    ln = float(np.linalg.norm(n))
    if ln < 1e-12:
        return np.zeros(3)
    return n / ln


def face_area(a, b, c) -> float:
    n = np.cross(np.asarray(b) - np.asarray(a), np.asarray(c) - np.asarray(a))
    return 0.5 * float(np.linalg.norm(n))


def ray_aabb_distance(origin, direction, box_min, box_max, max_t=1e9):
    """Slab ray/AABB test for a batch of boxes -> (t_hit_array, hit_mask)."""
    o = np.asarray(origin, dtype=np.float64)[None, :]
    d = np.asarray(direction, dtype=np.float64)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / d
        t0 = (box_min - o) * inv
        t1 = (box_max - o) * inv
    tmin = np.minimum(t0, t1).max(axis=1)
    tmax = np.maximum(t0, t1).min(axis=1)
    hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin <= max_t) & (tmax > 0.0)
    t = np.where(tmin > 0.0, tmin, tmax)
    return t, hit


def clip_triangle_near_uv(triangle, uvs, near=0.08):
    """Near-plane clip of one camera-space triangle with UV interpolation.

    Returns a list of ((3,3) positions, (3,2) uvs).  One triangle that crosses
    the plane becomes one or two triangles; UVs are interpolated with the same
    parameter as the positions so textured edges stay seamless.
    """
    pts = [np.asarray(v, dtype=np.float64) for v in triangle]
    uv = [np.asarray(t, dtype=np.float64) for t in uvs]
    out_p = []
    out_uv = []
    for i in range(3):
        s, e = pts[i], pts[(i + 1) % 3]
        su, eu = uv[i], uv[(i + 1) % 3]
        s_in = s[2] >= near
        e_in = e[2] >= near
        if s_in != e_in:
            t = (near - s[2]) / (e[2] - s[2])
            out_p.append(s + t * (e - s))
            out_uv.append(su + t * (eu - su))
        if e_in:
            out_p.append(e)
            out_uv.append(eu)
    if len(out_p) < 3:
        return []
    return [((out_p[0], out_p[i], out_p[i + 1]),
             (out_uv[0], out_uv[i], out_uv[i + 1]))
            for i in range(1, len(out_p) - 1)]

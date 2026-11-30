"""Procedural geometry: quads, boxes, spheres, discs, cylinders.

A MeshBuilder accumulates triangles in WORLD space (each helper takes world
positions), together with per-vertex UVs, a base colour, a texture id, and a
chunk key used for spatial culling.  finalize() returns flat numpy arrays and
a chunk table so the renderer can skip whole neighbourhoods of the maze.
"""
# 几何模块：三角形汤、网格构建与实例化 / geometry: triangle soup, mesh building and instancing
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from mathx import face_normal


# 三角形汤容器：顶点/UV/颜色/贴图/法线/分块 / triangle-soup container for the renderer
@dataclass
class Geometry:
    """Flat triangle soup ready for the renderer."""
    verts: np.ndarray       # (M, 3, 3) 每三角形世界坐标 / world positions per triangle
    uvs: np.ndarray         # (M, 3, 2) 每顶点 UV / per-vertex UVs
    colors: np.ndarray      # (M, 3) 基础色调 0..1 / base tint (0..1)
    tex: np.ndarray         # (M,) 贴图索引，-1 表示无贴图 / texture index, -1 = untextured
    normals: np.ndarray     # (M, 3) 单位面法线（世界） / unit face normals (world)
    centers: np.ndarray     # (M, 3) 三角形质心 / triangle centroids
    chunks: list = field(default_factory=list)   # (start, end, center(3), radius) 分块范围 / chunk range and bounds

    # 三角形数量 / number of triangles
    def __len__(self):
        return len(self.verts)


# 构造零三角形的空几何 / build a zero-triangle empty geometry
def empty_geometry() -> Geometry:
    return Geometry(np.zeros((0, 3, 3)), np.zeros((0, 3, 2)), np.zeros((0, 3)),
                    np.zeros((0,), dtype=np.int16), np.zeros((0, 3)),
                    np.zeros((0, 3)), [])


# 逐三角形累积网格，世界坐标 / accumulates triangles in world space
class MeshBuilder:
    # 内部列表：顶点、UV、颜色、贴图、chunk / internal python lists
    def __init__(self):
        self._v = []
        self._uv = []
        self._col = []
        self._tex = []
        self._chunk = []

    # ---------------------------------------------------------------- 核心 / core
    # 加入单条三角形并记录属性 / append one triangle with its attributes
    def add_triangle(self, a, b, c, uv=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)),
                     color=(1.0, 1.0, 1.0), tex=-1, chunk=(0, 0), flip=False):
        # 统一为 float64 数组 / normalize to float64 arrays
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        c = np.asarray(c, dtype=np.float64)
        # 翻转绕序并对应旋转 UV / flip winding and rotate UVs
        if flip:
            a, c = c, a
            uv = (uv[2], uv[1], uv[0])
        self._v.append((a, b, c))
        self._uv.append(np.asarray(uv, dtype=np.float64).reshape(3, 2))
        self._col.append(color)
        self._tex.append(tex)
        self._chunk.append(chunk)

    # 四边形拆成两个三角形，可按法线提示纠正绕序 / split quad into two triangles
    def add_quad(self, a, b, c, d, uv=((0, 0), (1, 0), (1, 1), (0, 1)),
                 color=(1.0, 1.0, 1.0), tex=-1, chunk=(0, 0),
                 normal_hint=None):
        """Quad a-b-c-d (consistent order).  If normal_hint is given the
        winding is corrected so the geometric normal agrees with it."""
        # 法线与提示相反则反序 / reverse order when normal opposes hint
        if normal_hint is not None:
            n = face_normal(a, b, c)
            if float(np.dot(n, np.asarray(normal_hint, dtype=np.float64))) < 0.0:
                a, b, c, d = d, c, b, a
                uv = (uv[3], uv[2], uv[1], uv[0])
        self.add_triangle(a, b, c, (uv[0], uv[1], uv[2]), color, tex, chunk)
        self.add_triangle(a, c, d, (uv[0], uv[2], uv[3]), color, tex, chunk)

    # ---------------------------------------------------------------- 形状 / shapes
    # 轴对齐盒子，UV 用世界单位以便相邻盒子连续平铺 / axis-aligned box with world-unit UVs
    def add_box(self, center, size, tex_side=-1, tex_top=-1, tex_bottom=-1,
                color=(1.0, 1.0, 1.0), chunk=(0, 0), uv_scale=1.0,
                top_color=None, only_faces=None):
        """Axis-aligned box.  UVs are in world units so textures tile
        consistently between adjacent boxes."""
        cx, cy, cz = center   # 中心 / center
        sx, sy, sz = size     # 尺寸 / size
        x0, x1 = cx - sx * 0.5, cx + sx * 0.5
        y0, y1 = cy - sy * 0.5, cy + sy * 0.5
        z0, z1 = cz - sz * 0.5, cz + sz * 0.5
        faces = only_faces or ("px", "nx", "py", "ny", "pz", "nz")  # 要生成的面 / face mask
        s = uv_scale  # UV 缩放 / uv scale
        # +X / -X  (u 沿 Z，v 沿 Y) / u along Z, v along Y
        if "px" in faces:
            self.add_quad((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1),
                          ((z1 * s, y0 * s), (z0 * s, y0 * s), (z0 * s, y1 * s), (z1 * s, y1 * s)),
                          color, tex_side, chunk, normal_hint=(1, 0, 0))
        if "nx" in faces:
            self.add_quad((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0),
                          ((z0 * s, y0 * s), (z1 * s, y0 * s), (z1 * s, y1 * s), (z0 * s, y1 * s)),
                          color, tex_side, chunk, normal_hint=(-1, 0, 0))
        # +Y / -Y (u 沿 X，v 沿 Z) / u along X, v along Z
        if "py" in faces:
            c_top = color if top_color is None else top_color
            self.add_quad((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0),
                          ((x0 * s, z1 * s), (x1 * s, z1 * s), (x1 * s, z0 * s), (x0 * s, z0 * s)),
                          c_top, tex_top, chunk, normal_hint=(0, 1, 0))
        if "ny" in faces:
            self.add_quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1),
                          ((x0 * s, z0 * s), (x1 * s, z0 * s), (x1 * s, z1 * s), (x0 * s, z1 * s)),
                          color, tex_bottom, chunk, normal_hint=(0, -1, 0))
        # +Z / -Z (u 沿 X，v 沿 Y) / u along X, v along Y
        if "pz" in faces:
            self.add_quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
                          ((x0 * s, y0 * s), (x1 * s, y0 * s), (x1 * s, y1 * s), (x0 * s, y1 * s)),
                          color, tex_side, chunk, normal_hint=(0, 0, 1))
        if "nz" in faces:
            self.add_quad((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0),
                          ((x1 * s, y0 * s), (x0 * s, y0 * s), (x0 * s, y1 * s), (x1 * s, y1 * s)),
                          color, tex_side, chunk, normal_hint=(0, 0, -1))

    # 朝上的水平四边形，用于地面 / upward-facing horizontal quad
    def add_flat_quad(self, x0, z0, x1, z1, y=0.0, tex=-1, color=(1, 1, 1),
                      chunk=(0, 0), uv_scale=1.0):
        """Horizontal quad facing up, UVs in world units."""
        self.add_quad((x0, y, z1), (x1, y, z1), (x1, y, z0), (x0, y, z0),
                      ((x0 * uv_scale, z1 * uv_scale), (x1 * uv_scale, z1 * uv_scale),
                       (x1 * uv_scale, z0 * uv_scale), (x0 * uv_scale, z0 * uv_scale)),
                      color, tex, chunk, normal_hint=(0, 1, 0))

    # 经纬球体：可选压扁与 yaw 旋转 / lat-long sphere with squash and yaw
    def add_sphere(self, center, radius, tex=-1, color=(1, 1, 1), chunk=(0, 0),
                   bands=4, segments=8, squash=(1.0, 1.0, 1.0), yaw=0.0):
        cx, cy, cz = center
        rx, ry, rz = radius * squash[0], radius * squash[1], radius * squash[2]  # 三轴半径 / axis radii
        ca, sa = math.cos(yaw), math.sin(yaw)
        verts = {}  # 顶点缓存，避免重复 / vertex cache

        # 球坐标转世界坐标，带缓存 / spherical coords to world position
        def vert(i, j):
            key = (i, j)
            if key in verts:
                return verts[key]
            # 经纬角映射到单位球面 / map lat-long angles to unit sphere
            theta = math.pi * i / bands
            phi = 2.0 * math.pi * j / segments
            sx = math.sin(theta) * math.sin(phi)
            sy = math.cos(theta)
            sz = math.sin(theta) * math.cos(phi)
            wx = cx + (sx * ca + sz * sa) * rx
            wz = cz + (-sx * sa + sz * ca) * rz
            wy = cy + sy * ry
            p = np.array([wx, wy, wz])
            verts[key] = p
            return p

        # 按外向法线纠正三角形绕序 / fix winding against outward direction
        def emit(tri_verts, uv_tri):
            a, b, c = tri_verts
            n = face_normal(a, b, c)
            cen = (a + b + c) / 3.0
            if np.dot(n, np.array([cen[0] - cx, cen[1] - cy, cen[2] - cz])) < 0:
                self.add_triangle(a, c, b, (uv_tri[0], uv_tri[2], uv_tri[1]),
                                  color, tex, chunk)
            else:
                self.add_triangle(a, b, c, uv_tri, color, tex, chunk)

        # 极点环（i = 0）退化为单点，需要单独的三角扇； / The pole ring (i = 0) degenerates to a single point, so it needs its
        # 否则每个球体都会留下一个开口盖 / own triangle fan; without it every sphere is left with an open cap.
        pole = vert(0, 0)  # 极点 / north pole
        v1 = 1.0 / bands
        for j in range(segments):
            j1 = (j + 1) % segments
            a, b = vert(1, j), vert(1, j1)
            u0, u1 = j / segments, (j + 1) / segments
            emit((pole, a, b), ((0.5, 0.0), (u0, v1), (u1, v1)))

        # 逐纬度带生成四边形再拆三角形 / quad strip per band, split into triangles
        for i in range(1, bands):
            for j in range(segments):
                j1 = (j + 1) % segments
                a, b = vert(i, j), vert(i, j1)
                c, d = vert(i + 1, j1), vert(i + 1, j)
                u0, u1 = j / segments, (j + 1) / segments
                v0, v1 = i / bands, (i + 1) / bands
                emit((a, b, c), ((u0, v0), (u1, v0), (u1, v1)))
                emit((a, c, d), ((u0, v0), (u1, v1), (u0, v1)))

    # 水平圆盘扇面 / flat disc as a triangle fan
    def add_disc(self, center, radius, tex=-1, color=(1, 1, 1), chunk=(0, 0),
                 segments=20, y=0.0, uv_scale=1.0, normal_down=False):
        cx, cy, cz = center
        ring = []  # 圆周顶点 / rim vertices
        for j in range(segments):
            a = 2.0 * math.pi * j / segments
            ring.append(np.array([cx + math.cos(a) * radius, y,
                                  cz + math.sin(a) * radius]))
        for j in range(segments):
            a = ring[j]
            b = ring[(j + 1) % segments]
            u = (math.cos(2 * math.pi * j / segments) * 0.5 + 0.5) * uv_scale
            v = (math.sin(2 * math.pi * j / segments) * 0.5 + 0.5) * uv_scale
            u2 = (math.cos(2 * math.pi * (j + 1) / segments) * 0.5 + 0.5) * uv_scale
            v2 = (math.sin(2 * math.pi * (j + 1) / segments) * 0.5 + 0.5) * uv_scale
            uvs = ((0.5 * uv_scale, 0.5 * uv_scale), (u, v), (u2, v2))  # 圆心与两点 / center and rim uvs
            n = face_normal((cx, y, cz), a, b)
            want_up = 0.0 if normal_down else 1.0  # 期望朝向 / wanted normal sign
            if n[1] * want_up < 0:
                self.add_triangle((cx, y, cz), b, a,
                                  (uvs[0], uvs[2], uvs[1]), color, tex, chunk)
            else:
                self.add_triangle((cx, y, cz), a, b, uvs, color, tex, chunk)

    # 竖直圆柱侧面，可选顶盖 / vertical cylinder wall with optional cap
    def add_cylinder(self, base, radius, height, tex=-1, color=(1, 1, 1),
                     chunk=(0, 0), segments=8, top=True):
        bx, by, bz = base
        for j in range(segments):
            a0 = 2 * math.pi * j / segments
            a1 = 2 * math.pi * (j + 1) / segments
            p0 = np.array([bx + math.cos(a0) * radius, by, bz + math.sin(a0) * radius])
            p1 = np.array([bx + math.cos(a1) * radius, by, bz + math.sin(a1) * radius])
            q0 = p0 + np.array([0, height, 0])  # 顶部对应点 / top ring points
            q1 = p1 + np.array([0, height, 0])
            u0, u1 = j / segments, (j + 1) / segments
            self.add_quad(p0, p1, q1, q0,
                          ((u0, 0), (u1, 0), (u1, 1), (u0, 1)),
                          color, tex, chunk)
            if top:
                self.add_triangle((bx, by + height, bz), q1, q0,
                                  ((0.5, 0.5), (u1, 1), (u0, 1)), color, tex, chunk)

    # 圆锥侧面：底圆到尖端 / cone side from base ring to tip
    def add_cone(self, base, radius, height, tex=-1, color=(1, 1, 1),
                 chunk=(0, 0), segments=6, direction=(0, 1, 0)):
        bx, by, bz = base
        tip = np.array(base) + np.asarray(direction, dtype=np.float64) * height
        for j in range(segments):
            a0 = 2 * math.pi * j / segments
            a1 = 2 * math.pi * (j + 1) / segments
            p0 = np.array([bx + math.cos(a0) * radius, by, bz + math.sin(a0) * radius])
            p1 = np.array([bx + math.cos(a1) * radius, by, bz + math.sin(a1) * radius])
            self.add_triangle(p0, p1, tip, ((0, 0), (1, 0), (0.5, 1)), color, tex, chunk)

    # ---------------------------------------------------------------- 构建 / build
    def __len__(self):
        return len(self._v)

    # 汇总为扁平数组并生成 chunk 表 / flatten into arrays and build chunk table
    def finalize(self) -> Geometry:
        n = len(self._v)
        if n == 0:
            return empty_geometry()
        verts = np.array(self._v, dtype=np.float64)
        uvs = np.array(self._uv, dtype=np.float64)
        colors = np.array(self._col, dtype=np.float64)
        tex = np.array(self._tex, dtype=np.int16)
        # 叉积得面法线再归一化 / face normals via cross product, then normalize
        normals = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
        ln = np.linalg.norm(normals, axis=1)
        ln[ln < 1e-12] = 1.0
        normals = normals / ln[:, None]
        centers = verts.mean(axis=1)

        # chunk key 编码为一维整数 / encode chunk key as one integer
        keys = np.array(self._chunk, dtype=np.int64)
        key_ids = keys[:, 0] * 100000 + keys[:, 1]
        order = np.argsort(key_ids, kind="stable")
        verts, uvs, colors, tex, normals, centers = (
            verts[order], uvs[order], colors[order], tex[order],
            normals[order], centers[order])
        key_ids = key_ids[order]

        # 连续同 key 的三角形归为一个 chunk / group runs of equal key into chunks
        chunks = []
        start = 0
        for i in range(1, len(key_ids) + 1):
            if i == len(key_ids) or key_ids[i] != key_ids[start]:
                sub_c = centers[start:i]
                centre = sub_c.mean(axis=0)
                radius = float(np.sqrt(((sub_c - centre) ** 2).sum(axis=1).max())) + 0.75
                chunks.append((start, i, centre, radius))
                start = i
        return Geometry(verts, uvs, colors, tex, normals, centers, chunks)


# --------------------------------------------------------------------- 辅助函数 / helpers
# 以 tile 格为一组生成地面四边形 / ground quads grouped per tile
def ground_tiles(cols, rows, tile=2, y=0.0, tex=0, uv_scale=1.0, builder=None):
    """Flat grass quads in 2x2-cell groups (few triangles, big pixel coverage)."""
    b = builder or MeshBuilder()
    for r in range(0, rows, tile):
        for c in range(0, cols, tile):
            x0, z0 = float(c), float(r)
            x1 = min(float(cols), c + tile)  # 裁到边界 / clamp to bounds
            z1 = min(float(rows), r + tile)
            b.add_flat_quad(x0, z0, x1, z1, y=y, tex=tex, chunk=(c // tile, r // tile),
                            uv_scale=uv_scale)
    return b


# 按模板网格逐帧实例化，仅做矩阵变换 / per-frame instancing of template meshes
class DynBatch:
    """Fast per-frame assembly of repeated template meshes.

    Instead of rebuilding vertices triangle by triangle in Python we keep one
    template mesh per object part and only transform its vertex array with a
    model matrix.  Used for the worm, apples, birds and their shadows.
    """

    # 累积待拼接的实例数组 / accumulate instance arrays
    def __init__(self):
        self._v = []
        self._uv = []
        self._c = []
        self._t = []
        self.count = 0

    # 用 model 矩阵变换模板顶点后加入批次 / transform template verts and append
    def add(self, part, matrix, scale=None, offset=None):
        m3 = matrix[:3, :3]   # 旋转缩放 / rotation and scale
        t3 = matrix[:3, 3]    # 平移 / translation
        v = part.verts.reshape(-1, 3) @ m3.T + t3
        self._v.append(v.reshape(-1, 3, 3))
        self._uv.append(part.uvs)
        if scale is None:
            self._c.append(part.colors)
        else:
            self._c.append(part.colors * np.asarray(scale, dtype=np.float64))
        self._t.append(part.tex)
        self.count += len(part)

    # 拼接所有实例并计算法线 / concatenate instances and compute normals
    def build(self):
        if not self._v:  # 无实例 / nothing to build
            return empty_geometry()
        verts = np.concatenate(self._v)
        uvs = np.concatenate(self._uv)
        cols = np.concatenate(self._c)
        tex = np.concatenate(self._t)
        # 实例拼接后重新计算法线 / recompute normals after concatenation
        normals = np.cross(verts[:, 1] - verts[:, 0], verts[:, 2] - verts[:, 0])
        ln = np.linalg.norm(normals, axis=1)
        ln[ln < 1e-12] = 1.0
        normals = normals / ln[:, None]
        centers = verts.mean(axis=1)
        return Geometry(verts, uvs, cols, tex, normals, centers, [])


# 把 MeshBuilder 转为可复用局部模板 / turn builder into a reusable template
def template(builder):
    """Turn a MeshBuilder into a reusable local-space template."""
    return builder.finalize()

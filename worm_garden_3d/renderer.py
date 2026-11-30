"""NumPy software renderer: transform, clip, project, rasterise, shade.

Pipeline per triangle:
  world verts -> camera space (4x4 view) -> near-plane clip -> perspective
  divide -> screen-space viewport clip -> barycentric rasterisation with a
  per-pixel depth buffer -> perspective-correct UV sampling -> fog.

All per-pixel work writes into pre-allocated scratch buffers.  Allocating a
few megabytes per triangle dominates the frame time in NumPy, so the renderer
uses in-place ufuncs and a reusable framebuffer-sized workspace instead.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pygame

import config
from mathx import clip_triangle_near_uv
from raster_fast import raster_triangle

INF = float("inf")



def _region(arr, h, w):
    """2-D view of the top-left h x w block: slicing a flat array is cheaper
    than slicing the 2-D array on every call."""
    flat = arr.reshape(-1)
    return flat[:h * arr.shape[1]].reshape(h, arr.shape[1])[:, :w]

def _clip_rect(poly, w, h):
    """Sutherland-Hodgman clip of (x, y, iz, uz, vz) tuples to the viewport."""
    edges = ((-1.0, 0, 1), (w + 1.0, 0, -1), (-1.0, 1, 1), (h + 1.0, 1, -1))
    for (limit, axis, sign) in edges:
        if not poly:
            return []
        out = []
        prev = poly[-1]
        prev_in = (prev[axis] - limit) * sign >= 0.0
        for cur in poly:
            cur_in = (cur[axis] - limit) * sign >= 0.0
            if cur_in != prev_in:
                denom = cur[axis] - prev[axis]
                if abs(denom) > 1e-12:
                    t = (limit - prev[axis]) / denom
                    out.append(tuple(prev[i] + (cur[i] - prev[i]) * t for i in range(5)))
            if cur_in:
                out.append(cur)
            prev, prev_in = cur, cur_in
        poly = out
    return poly


class Renderer:
    def __init__(self, width: int, height: int, textures: dict, tex_ids: dict):
        self.w = int(width)
        self.h = int(height)
        self.textures = textures
        self.tex_ids = tex_ids
        self.tex_list = [textures[k] for k in
                         sorted(textures, key=lambda n: tex_ids[n])]
        self.tex_mips = [self._mip_chain(t) for t in self.tex_list]
        self.white_tex = np.full((1, 1, 3), 255.0, dtype=np.float32)
        self.water_tex_id = tex_ids.get("water", -1)
        self.cbuf = np.zeros((self.h, self.w, 3), dtype=np.float32)
        self.zbuf = np.full((self.h, self.w), INF, dtype=np.float32)
        self.sky = self._make_sky()
        self.lines = []
        self.stats = {"tris": 0, "chunks": 0, "ms": 0.0}
        self.wireframe = False
        self.depth_view = False
        self.fog = True
        self.bilinear = True
        self.time = 0.0
        self.light_dir = np.array(config.LIGHT_DIR, dtype=np.float64)
        self.light_dir /= np.linalg.norm(self.light_dir)
        self.fog_start = config.FOG_START
        self.fog_k = 1.0 / max(0.001, config.FOG_END - config.FOG_START)
        self.fog_col = np.array(config.FOG_COLOR, dtype=np.float32)
        self._surfs = {}
        self._flat_keys = []
        self.white = np.array([255.0, 255.0, 255.0], dtype=np.float32)
        self._t0 = 0.0
        self._dbg = 0
        self._alloc_buffers()

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _mip_chain(tex):
        """4-level box-filtered mip chain used for texture minification."""
        levels = [tex]
        cur = tex
        for _ in range(4):
            h, w, _ = cur.shape
            if h <= 8 or w <= 8:
                break
            cur = (cur[0::2, 0::2] + cur[1::2, 0::2] +
                   cur[0::2, 1::2] + cur[1::2, 1::2]) * 0.25
            levels.append(np.ascontiguousarray(cur, dtype=np.float32))
        return levels

    def _alloc_buffers(self):
        h, w = self.h, self.w
        f = np.float32
        self._xs = (np.arange(w, dtype=f) + 0.5)
        self._ys = (np.arange(h, dtype=f) + 0.5)
        n = h * w
        self._e0 = np.empty((h, w), f)
        self._e1 = np.empty((h, w), f)
        self._e2 = np.empty((h, w), f)
        self._invz = np.empty((h, w), f)
        self._z = np.empty((h, w), f)
        self._un = np.empty((h, w), f)
        self._vn = np.empty((h, w), f)
        self._tmp = np.empty((h, w), f)
        self._fx = np.empty((h, w), f)
        self._fy = np.empty((h, w), f)
        self._mask = np.empty((h, w), dtype=bool)
        self._mask2 = np.empty((h, w), dtype=bool)
        self._mask3 = np.empty((h, w, 1), dtype=bool)
        self._tx = np.empty((h, w), dtype=np.int32)
        self._ty = np.empty((h, w), dtype=np.int32)
        self._idx = np.empty((h, w), dtype=np.int32)
        self._idx2 = np.empty((h, w), dtype=np.int32)
        self._tx1 = np.empty((h, w), dtype=np.int32)
        self._ty1 = np.empty((h, w), dtype=np.int32)
        self._col = np.empty((h, w, 3), f)
        self._fog3 = np.empty((h, w, 3), f)
        self._top = np.empty((h, w, 3), f)
        self._fog_alpha = np.empty((h, w), dtype=np.uint8)
        self._midx = np.empty((h, w), dtype=np.int64)
        self._roff = (np.arange(h, dtype=np.int64) * (w * 3))[:, None]
        self._roff = np.empty((h, w), dtype=np.int64)
        self._roff[:] = (np.arange(h, dtype=np.int64) * (w * 3))[:, None]
        self._c03 = np.array([0, 1, 2], dtype=np.int64)
        self._flat = [np.empty((n, 3), f) for _ in range(4)]

    def _build_bufs(self):
        off = np.arange(self.h, dtype=np.int64) * self.w
        self._bufs = {
            k: (arr, off) for k, arr in (
                (0, self._e0), (1, self._e1), (2, self._e2), (3, self._mask),
                (4, self._mask2), (5, self._invz), (6, self._z), (7, self._un),
                (8, self._vn), (9, self._tmp))
        }

    def _make_sky(self):
        h, w = self.h, self.w
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        top = np.array(config.SKY_TOP, dtype=np.float32)
        bottom = np.array(config.SKY_BOTTOM, dtype=np.float32)
        grad = top[None, :] * (1.0 - yy) + bottom[None, :] * yy
        sky = np.repeat(grad[:, None, :], w, axis=1)
        xs = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        for (sx, sy, rad, strength) in ((0.24, 0.16, 0.20, 0.55),
                                        (0.78, 0.10, 0.14, 0.25)):
            d = np.sqrt((xs - sx) ** 2 + (yy - sy) ** 2)
            glow = np.clip(1.0 - d / rad, 0.0, 1.0) ** 2 * strength
            sky = sky + glow[:, :, None] * np.array([255, 248, 214], dtype=np.float32)
        return np.ascontiguousarray(np.clip(sky, 0, 255), dtype=np.float32)

    def resize(self, width, height):
        if width == self.w and height == self.h:
            return
        self.w, self.h = int(width), int(height)
        self.cbuf = np.zeros((self.h, self.w, 3), dtype=np.float32)
        self.zbuf = np.full((self.h, self.w), INF, dtype=np.float32)
        self._alloc_buffers()
        self.sky = self._make_sky()

    # ------------------------------------------------------------------ frame
    def begin(self, camera, dt):
        self._t0 = time.perf_counter()
        self.time += dt
        self.cbuf[:] = self.sky
        self.zbuf.fill(INF)
        self.lines = []
        self._flat_keys = []
        self.stats = {"tris": 0, "chunks": 0, "ms": 0.0}
        self.camera = camera
        self.view = camera.view
        self._rot = self.view[:3, :3]
        self._tr = self.view[:3, 3]
        self.eye = np.asarray(camera.eye, dtype=np.float64)
        self.kind, self.k, self.cx, self.cy = camera.projection_params(self.w, self.h)
        if self.kind == "persp":
            self.tan_x = (self.w * 0.5) / self.k
            self.tan_y = (self.h * 0.5) / self.k
            self.half_w = self.half_h = 0.0
        else:
            self.half_w = (self.w * 0.5) / self.k
            self.half_h = (self.h * 0.5) / self.k
            self.tan_x = self.tan_y = 0.0

    def end(self):
        # Build one fog overlay from the completed depth buffer. Generating a
        # temporary SDL surface for every triangle was the largest avoidable
        # cost in the software-rendering path.
        self._update_fog_layer()
        self.stats["ms"] = (time.perf_counter() - self._t0) * 1000.0
        return self.cbuf

    def _update_fog_layer(self):
        # Fog is a distance cue, so it only makes sense for the perspective
        # projection: in orthographic mode every pixel has (almost) the same
        # camera depth and the layer would tint the whole screen uniformly.
        if (not self.fog or self.kind != "persp" or self.wireframe
                or self.depth_view):
            self._fog_layer = None
            return
        layer = getattr(self, "_fog_layer", None)
        if layer is None or layer.get_size() != (self.w, self.h):
            layer = pygame.Surface((self.w, self.h), pygame.SRCALPHA)
            rgb = pygame.surfarray.pixels3d(layer)
            rgb[:] = np.asarray(self.fog_col, dtype=np.uint8)[None, None, :]
            del rgb
            self._fog_layer = layer
        tmp = self._tmp
        np.subtract(self.zbuf, self.fog_start, out=tmp)
        np.multiply(tmp, self.fog_k, out=tmp)
        np.clip(tmp, 0.0, 0.48, out=tmp)
        np.multiply(tmp, 255.0, out=tmp)
        alpha = self._fog_alpha
        np.copyto(alpha, tmp, casting="unsafe")
        alpha[~np.isfinite(self.zbuf)] = 0
        pixels = pygame.surfarray.pixels_alpha(layer)
        np.copyto(pixels, alpha.T)
        del pixels

    def _surf(self, key):
        """Small solid-grey surface used as texture modulation (tint * light)."""
        s = self._surfs.get(key)
        if s is None:
            v = key
            s = pygame.Surface((4, 4))
            s.fill((v, v, v))
            self._surfs[key] = s
        return s

    # ------------------------------------------------------------------ culling
    def _chunk_visible(self, centre, radius):
        d = centre - self.eye
        dist = float(np.sqrt(d @ d))
        if dist - radius > config.FOG_END + 1.0:
            return False
        zc = float(self._rot[2] @ d)
        if zc < -radius:
            return False
        xc = float(self._rot[0] @ d)
        yc = float(self._rot[1] @ d)
        if self.kind == "persp":
            if zc > radius:
                if abs(xc) - radius > zc * self.tan_x * 1.1:
                    return False
                if abs(yc) - radius > zc * self.tan_y * 1.1:
                    return False
        else:
            if abs(xc) - radius > self.half_w * 1.05:
                return False
            if abs(yc) - radius > self.half_h * 1.05:
                return False
        return True

    # ------------------------------------------------------------------ draw
    def draw_static(self, geom):
        if len(geom) == 0:
            return
        for (start, end, centre, radius) in geom.chunks:
            if not self._chunk_visible(centre, radius):
                continue
            self.stats["chunks"] += 1
            self._draw_range(geom, start, end)

    def draw_dynamic(self, geom):
        if len(geom) == 0:
            return
        self._draw_range(geom, 0, len(geom))

    def _draw_range(self, geom, start, end):
        verts = geom.verts[start:end]
        uvs = geom.uvs[start:end]
        cols = geom.colors[start:end]
        tex = geom.tex[start:end]
        nrm = geom.normals[start:end]
        cen = geom.centers[start:end]

        to_eye = self.eye[None, :] - cen
        facing = np.einsum("ij,ij->i", nrm, to_eye) > 0.0
        idx = np.nonzero(facing)[0]
        if idx.size == 0:
            return
        verts = verts[idx]
        uvs = uvs[idx]
        cols = cols[idx]
        tex = tex[idx]
        nrm = nrm[idx]

        flat = verts.reshape(-1, 3) @ self._rot.T + self._tr
        cam_l = flat.reshape(-1, 3, 3).tolist()
        uv_l = uvs.tolist()
        col_l = cols.tolist()
        tex_l = tex.tolist()
        shade_l = (config.AMBIENT + config.DIFFUSE *
                   np.clip(nrm @ self.light_dir, 0.0, 1.0)).tolist()
        # two-tone fills: final colour = white * (base * shade); the flat
        # textured path paints the whole triangle in one "shade" so split by tone
        tone_l = [int(round(s * 20)) for s in shade_l]
        surf = None

        persp = self.kind == "persp"
        far_clip = config.FOG_END + 2.0
        near = config.NEAR
        # per-triangle frustum rejection in camera space (cheap, python only)
        tx, ty = self.tan_x, self.tan_y
        hw, hh = self.half_w, self.half_h
        for i in range(len(cam_l)):
            a, b, c = cam_l[i]
            az = a[2]
            bz = b[2]
            cz = c[2]
            if az <= near or bz <= near or cz <= near:
                if az <= near and bz <= near and cz <= near:
                    continue
                for tri, tuv in clip_triangle_near_uv((a, b, c), uv_l[i], near):
                    self._emit_triangle(tri, tuv, col_l[i], tex_l[i],
                                        shade_l[i], persp, True, tone_l[i])
                continue
            if az > far_clip and bz > far_clip and cz > far_clip:
                continue
            if persp:
                if (a[0] > az * tx and b[0] > bz * tx and c[0] > cz * tx) or \
                   (a[0] < -az * tx and b[0] < -bz * tx and c[0] < -cz * tx) or \
                   (a[1] > az * ty and b[1] > bz * ty and c[1] > cz * ty) or \
                   (a[1] < -az * ty and b[1] < -bz * ty and c[1] < -cz * ty):
                    continue
            else:
                if (a[0] > hw and b[0] > hw and c[0] > hw) or \
                   (a[0] < -hw and b[0] < -hw and c[0] < -hw) or \
                   (a[1] > hh and b[1] > hh and c[1] > hh) or \
                   (a[1] < -hh and b[1] < -hh and c[1] < -hh):
                    continue
            self._emit_triangle((a, b, c), uv_l[i], col_l[i], tex_l[i],
                                shade_l[i], persp, True, tone_l[i])

    def _emit_triangle(self, tri, uv, colour, tex_id, shade, persp,
                       base_colour=None, ckey=None):
        a, b, c = tri
        az, bz, cz = a[2], b[2], c[2]
        if az <= 0.0 or bz <= 0.0 or cz <= 0.0:
            return
        k, cx, cy = self.k, self.cx, self.cy
        if persp:
            ax = cx + k * a[0] / az
            ay = cy - k * a[1] / az
            bx = cx + k * b[0] / bz
            by = cy - k * b[1] / bz
            dx = cx + k * c[0] / cz
            dy = cy - k * c[1] / cz
        else:
            ax = cx + k * a[0]
            ay = cy - k * a[1]
            bx = cx + k * b[0]
            by = cy - k * b[1]
            dx = cx + k * c[0]
            dy = cy - k * c[1]

        iz0, iz1, iz2 = 1.0 / az, 1.0 / bz, 1.0 / cz
        u0, v0 = uv[0]
        u1, v1 = uv[1]
        u2, v2 = uv[2]
        p0 = (ax, ay, iz0, u0 * iz0, v0 * iz0)
        p1 = (bx, by, iz1, u1 * iz1, v1 * iz1)
        p2 = (dx, dy, iz2, u2 * iz2, v2 * iz2)
        uv_area = abs((u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)) * 0.5

        if (ax < -1.0 or ax > self.w + 1.0 or bx < -1.0 or bx > self.w + 1.0 or
                dx < -1.0 or dx > self.w + 1.0 or ay < -1.0 or ay > self.h + 1.0 or
                by < -1.0 or by > self.h + 1.0 or dy < -1.0 or dy > self.h + 1.0):
            poly = _clip_rect([p0, p1, p2], self.w, self.h)
            for i in range(1, len(poly) - 1):
                self._raster(poly[0], poly[i], poly[i + 1], colour, tex_id,
                             shade, uv_area, base_colour, ckey)
            return
        self._raster(p0, p1, p2, colour, tex_id, shade, uv_area, base_colour, ckey)

    # ------------------------------------------------------------------ raster
    def _raster(self, p0, p1, p2, colour, tex_id, shade, uv_area=0.0,
                base_colour=None, ckey=None):
        ax, ay, iz0, uz0, vz0 = p0
        bx, by, iz1, uz1, vz1 = p1
        dx, dy, iz2, uz2, vz2 = p2

        if self.wireframe:
            self.lines.append(((ax, ay, 1.0 / iz0), (bx, by, 1.0 / iz1),
                               (dx, dy, 1.0 / iz2), shade))
            return

        if raster_triangle is not None:
            tint = np.asarray(colour, dtype=np.float32) * shade
            texarr = self.white_tex
            if tex_id >= 0:
                levels = self.tex_mips[tex_id]
                th0, tw0, _ = levels[0].shape
                screen_area = abs((bx - ax) * (dy - ay) - (by - ay) * (dx - ax)) * 0.5
                ratio = math.sqrt(max(1e-6, uv_area) * tw0 * th0 /
                                  max(1.0, screen_area))
                mip = 0
                while ratio < 0.75 and mip < len(levels) - 1:
                    ratio *= 2.0
                    mip += 1
                texarr = levels[mip]
            if tex_id == self.water_tex_id:
                p0 = (ax, ay, iz0, uz0 + self.time * 0.10 * iz0,
                      vz0 - self.time * 0.07 * iz0)
                p1 = (bx, by, iz1, uz1 + self.time * 0.10 * iz1,
                      vz1 - self.time * 0.07 * iz1)
                p2 = (dx, dy, iz2, uz2 + self.time * 0.10 * iz2,
                      vz2 - self.time * 0.07 * iz2)
            else:
                p0 = (ax, ay, iz0, uz0, vz0)
                p1 = (bx, by, iz1, uz1, vz1)
                p2 = (dx, dy, iz2, uz2, vz2)
            if raster_triangle(self.cbuf, self.zbuf, texarr, p0, p1, p2,
                               tint, self.bilinear and tex_id >= 0):
                self.stats["tris"] += 1
            return

        minx = ax if ax < bx else bx
        if dx < minx:
            minx = dx
        maxx = ax if ax > bx else bx
        if dx > maxx:
            maxx = dx
        miny = ay if ay < by else by
        if dy < miny:
            miny = dy
        maxy = ay if ay > by else by
        if dy > maxy:
            maxy = dy
        if maxx < 0.0 or minx >= self.w or maxy < 0.0 or miny >= self.h:
            return
        area = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
        if -1e-9 < area < 1e-9:
            return
        if area < 0.0:
            bx, by, iz1, uz1, vz1, dx, dy, iz2, uz2, vz2 = (
                dx, dy, iz2, uz2, vz2, bx, by, iz1, uz1, vz1)
            area = -area
        x0 = int(minx)
        x1 = int(maxx) + 1
        y0 = int(miny)
        y1 = int(maxy) + 1
        if x0 < 0:
            x0 = 0
        if y0 < 0:
            y0 = 0
        if x1 > self.w - 1:
            x1 = self.w - 1
        if y1 > self.h - 1:
            y1 = self.h - 1
        if x0 > x1 or y0 > y1:
            return
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        if bw <= 0 or bh <= 0:
            return
        tint = np.array(colour, dtype=np.float32) * shade
        subz = self.zbuf[y0:y1 + 1, x0:x1 + 1]
        subc = self.cbuf[y0:y1 + 1, x0:x1 + 1]

        # ---- cheap path: tiny/distant triangles get one texel each --------
        if bw * bh <= 240:
            if tex_id >= 0:
                izm = (iz0 + iz1 + iz2) / 3.0
                uu = (uz0 + uz1 + uz2) / (3.0 * izm)
                vv = (vz0 + vz1 + vz2) / (3.0 * izm)
                texarr = self.tex_list[tex_id]
                if tex_id == self.water_tex_id:
                    uu += self.time * 0.10
                    vv -= self.time * 0.07
                th, tw, _ = texarr.shape
                tx = int((uu - math.floor(uu)) * tw)
                ty = int((vv - math.floor(vv)) * th)
                if tx >= tw:
                    tx = tw - 1
                if ty >= th:
                    ty = th - 1
                base = texarr[ty, tx]
            else:
                base = self.white
            col = base * tint
            if self.fog and self.kind == "persp":
                depth = 3.0 / (iz0 + iz1 + iz2)
                t = (depth - self.fog_start) * self.fog_k
                if t > 1.0:
                    t = 1.0
                elif t < 0.0:
                    t = 0.0
                col = col * (1.0 - t) + self.fog_col * t
            zc = 3.0 / (iz0 + iz1 + iz2)
            e0 = _region(self._e0, bh, bw)
            e1 = _region(self._e1, bh, bw)
            e2 = _region(self._e2, bh, bw)
            xs = self._xs[x0:x1 + 1]
            ys = self._ys[y0:y1 + 1]
            a0 = by - dy
            b0 = dx - bx
            c0 = bx * dy - dx * by
            np.multiply(ys[:, None], b0, out=e0)
            np.add(e0, (a0 * xs + c0)[None, :], out=e0)
            a1 = dy - ay
            b1 = ax - dx
            c1 = dx * ay - ax * dy
            np.multiply(ys[:, None], b1, out=e1)
            np.add(e1, (a1 * xs + c1)[None, :], out=e1)
            a2 = ay - by
            b2 = bx - ax
            c2 = ax * by - bx * ay
            np.multiply(ys[:, None], b2, out=e2)
            np.add(e2, (a2 * xs + c2)[None, :], out=e2)
            mask = _region(self._mask, bh, bw)
            mask2 = _region(self._mask2, bh, bw)
            np.greater_equal(e0, 0.0, out=mask)
            np.greater_equal(e1, 0.0, out=mask2)
            np.logical_and(mask, mask2, out=mask)
            np.greater_equal(e2, 0.0, out=mask2)
            np.logical_and(mask, mask2, out=mask)
            if not bool(mask.any()):
                return
            mask2[:] = zc
            np.less(mask2, subz, out=mask2)
            np.logical_and(mask, mask2, out=mask)
            if not bool(mask.any()):
                return
            np.copyto(subz, zc, where=mask)
            np.copyto(subc, col, where=mask[:, :, None])
            self.stats["tris"] += 1
            return

        inv_area = 1.0 / area
        e0 = _region(self._e0, bh, bw)
        e1 = _region(self._e1, bh, bw)
        e2 = _region(self._e2, bh, bw)
        mask = _region(self._mask, bh, bw)
        mask2 = _region(self._mask2, bh, bw)
        iv = _region(self._invz, bh, bw)
        z = _region(self._z, bh, bw)
        xs = self._xs[x0:x1 + 1]
        ys = self._ys[y0:y1 + 1]
        a0 = by - dy
        b0 = dx - bx
        c0 = bx * dy - dx * by
        a1 = dy - ay
        b1 = ax - dx
        c1 = dx * ay - ax * dy
        a2 = ay - by
        b2 = bx - ax
        c2 = ax * by - bx * ay

        # ---- flat textured fill (texture modulation = tint * light) -------
        if bw * bh > 7000 and tex_id >= 0 and base_colour is not None:
            if uv_area > 0.10 or uv_area < 0.004:
                base_colour = None   # keep perspective-correct UVs there
        if base_colour is not None and tex_id >= 0:
            np.multiply(ys[:, None], b0, out=e0)
            np.add(e0, (a0 * xs + c0)[None, :], out=e0)
            np.multiply(ys[:, None], b1, out=e1)
            np.add(e1, (a1 * xs + c1)[None, :], out=e1)
            np.multiply(ys[:, None], b2, out=e2)
            np.add(e2, (a2 * xs + c2)[None, :], out=e2)
            np.greater_equal(e0, 0.0, out=mask)
            np.greater_equal(e1, 0.0, out=mask2)
            np.logical_and(mask, mask2, out=mask)
            np.greater_equal(e2, 0.0, out=mask2)
            np.logical_and(mask, mask2, out=mask)
            if not bool(mask.any()):
                return
            pa = (a0 * iz0 + a1 * iz1 + a2 * iz2) * inv_area
            pb = (b0 * iz0 + b1 * iz1 + b2 * iz2) * inv_area
            pc = (c0 * iz0 + c1 * iz1 + c2 * iz2) * inv_area
            np.multiply(ys[:, None], pb, out=iv)
            np.add(iv, (pa * xs + pc)[None, :], out=iv)
            np.reciprocal(iv, out=z)
            np.less(z, subz, out=mask2)
            np.logical_and(mask, mask2, out=mask)
            if not bool(mask.any()):
                return
            np.copyto(subz, z, where=mask)
            self.stats["tris"] += 1
            un = _region(self._un, bh, bw)
            vn = _region(self._vn, bh, bw)
            tmp = _region(self._tmp, bh, bw)
            np.multiply(e0, uz0, out=un)
            np.multiply(e1, uz1, out=tmp)
            np.add(un, tmp, out=un)
            np.multiply(e2, uz2, out=tmp)
            np.add(un, tmp, out=un)
            np.multiply(un, inv_area, out=un)
            np.multiply(e0, vz0, out=vn)
            np.multiply(e1, vz1, out=tmp)
            np.add(vn, tmp, out=vn)
            np.multiply(e2, vz2, out=tmp)
            np.add(vn, tmp, out=vn)
            np.multiply(vn, inv_area, out=vn)
            np.divide(un, iv, out=un)
            np.divide(vn, iv, out=vn)
            if tex_id == self.water_tex_id:
                np.add(un, self.time * 0.10, out=un)
                np.subtract(vn, self.time * 0.07, out=vn)
            np.floor(un, out=tmp)
            np.subtract(un, tmp, out=un)
            np.floor(vn, out=tmp)
            np.subtract(vn, tmp, out=vn)
            levels = self.tex_mips[tex_id]
            th0, tw0, _ = levels[0].shape
            ratio = math.sqrt(max(1e-6, uv_area) * tw0 * th0 / max(1.0, area * 0.5))
            mip = 0
            while ratio < 0.75 and mip < len(levels) - 1:
                ratio *= 2.0
                mip += 1
            texarr = levels[mip]
            h, w, _ = texarr.shape
            tx = _region(self._tx, bh, bw)
            ty = _region(self._ty, bh, bw)
            idx = _region(self._idx, bh, bw)
            tmp = _region(self._tmp, bh, bw)
            texflat = texarr.reshape(-1, 3)
            np.multiply(un, w, out=tmp)
            np.copyto(tx, tmp, casting="unsafe")
            np.multiply(vn, h, out=tmp)
            np.copyto(ty, tmp, casting="unsafe")
            np.clip(tx, 0, w - 1, out=tx)
            np.clip(ty, 0, h - 1, out=ty)
            np.multiply(ty, w, out=idx)
            np.add(idx, tx, out=idx)
            flatout = self._flat[0][:bw * bh]
            np.take(texflat, idx.reshape(-1), axis=0, out=flatout)
            col = flatout.reshape(bh, bw, 3)
            np.copyto(subc, col, where=mask[:, :, None])
            k = ckey
            if k not in self._flat_keys:
                self._flat_keys.append(k)
            return

        # ---- general path: per-triangle colour, perspective-correct UV ----
        un = _region(self._un, bh, bw)
        vn = _region(self._vn, bh, bw)
        tmp = _region(self._tmp, bh, bw)
        np.multiply(ys[:, None], b0, out=e0)
        np.add(e0, (a0 * xs + c0)[None, :], out=e0)
        np.multiply(ys[:, None], b1, out=e1)
        np.add(e1, (a1 * xs + c1)[None, :], out=e1)
        np.multiply(ys[:, None], b2, out=e2)
        np.add(e2, (a2 * xs + c2)[None, :], out=e2)
        np.greater_equal(e0, 0.0, out=mask)
        np.greater_equal(e1, 0.0, out=mask2)
        np.logical_and(mask, mask2, out=mask)
        np.greater_equal(e2, 0.0, out=mask2)
        np.logical_and(mask, mask2, out=mask)
        if not bool(mask.any()):
            return
        pa = (a0 * iz0 + a1 * iz1 + a2 * iz2) * inv_area
        pb = (b0 * iz0 + b1 * iz1 + b2 * iz2) * inv_area
        pc = (c0 * iz0 + c1 * iz1 + c2 * iz2) * inv_area
        np.multiply(ys[:, None], pb, out=iv)
        np.add(iv, (pa * xs + pc)[None, :], out=iv)
        np.reciprocal(iv, out=z)
        np.less(z, subz, out=mask2)
        np.logical_and(mask, mask2, out=mask)
        if not bool(mask.any()):
            return
        np.copyto(subz, z, where=mask)
        self.stats["tris"] += 1
        np.multiply(e0, uz0, out=un)
        np.multiply(e1, uz1, out=tmp)
        np.add(un, tmp, out=un)
        np.multiply(e2, uz2, out=tmp)
        np.add(un, tmp, out=un)
        np.multiply(un, inv_area, out=un)
        np.multiply(e0, vz0, out=vn)
        np.multiply(e1, vz1, out=tmp)
        np.add(vn, tmp, out=vn)
        np.multiply(e2, vz2, out=tmp)
        np.add(vn, tmp, out=vn)
        np.multiply(vn, inv_area, out=vn)
        np.divide(un, iv, out=un)
        np.divide(vn, iv, out=vn)
        if tex_id == self.water_tex_id:
            np.add(un, self.time * 0.10, out=un)
            np.subtract(vn, self.time * 0.07, out=vn)
        np.floor(un, out=tmp)
        np.subtract(un, tmp, out=un)
        np.floor(vn, out=tmp)
        np.subtract(vn, tmp, out=vn)
        if tex_id >= 0:
            levels = self.tex_mips[tex_id]
            th0, tw0, _ = levels[0].shape
            ratio = math.sqrt(max(1e-6, uv_area) * tw0 * th0 / max(1.0, area * 0.5))
            mip = 0
            while ratio < 0.75 and mip < len(levels) - 1:
                ratio *= 2.0
                mip += 1
            flatout = self._flat[0][:bw * bh]
            self._sample_buf(levels[mip], un, vn, tint, flatout,
                             self.bilinear and (bw * bh) < 60000)
            col = flatout.reshape(bh, bw, 3)
        else:
            col = self._col[:bh, :bw]
            col[:] = tint
        np.copyto(subc, col, where=mask[:, :, None])
    def _sample_buf(self, tex, u, v, tint, out, bilinear):
        th, tw, _ = tex.shape
        bh, bw = u.shape
        n = bh * bw
        tx = self._tx[:bh, :bw]
        ty = self._ty[:bh, :bw]
        idx = self._idx[:bh, :bw]
        tmp = self._tmp[:bh, :bw]
        texflat = tex.reshape(-1, 3)
        np.multiply(u, tw, out=tmp)
        np.copyto(tx, tmp, casting="unsafe")
        np.multiply(v, th, out=tmp)
        np.copyto(ty, tmp, casting="unsafe")
        np.clip(tx, 0, tw - 1, out=tx)
        np.clip(ty, 0, th - 1, out=ty)
        np.multiply(ty, tw, out=idx)
        np.add(idx, tx, out=idx)
        use_bilinear = (bilinear and (u.max() - u.min() < 0.5) and
                        (v.max() - v.min() < 0.5))
        if not use_bilinear:
            np.take(texflat, idx.ravel()[:n], axis=0, out=out)
            col = out.reshape(bh, bw, 3)
            np.multiply(col, tint, out=col)
            return
        tx1 = self._tx1[:bh, :bw]
        ty1 = self._ty1[:bh, :bw]
        idx2 = self._idx2[:bh, :bw]
        f0 = self._flat[0][:n]
        f1 = self._flat[1][:n]
        f2 = self._flat[2][:n]
        f3 = self._flat[3][:n]
        np.add(tx, 1, out=tx1)
        np.remainder(tx1, tw, out=tx1)
        np.add(ty, 1, out=ty1)
        np.remainder(ty1, th, out=ty1)
        np.take(texflat, idx.ravel()[:n], axis=0, out=f0)
        np.multiply(ty, tw, out=idx2)
        np.add(idx2, tx1, out=idx2)
        np.take(texflat, idx2.ravel()[:n], axis=0, out=f1)
        np.multiply(ty1, tw, out=idx)
        np.add(idx, tx, out=idx)
        np.take(texflat, idx.ravel()[:n], axis=0, out=f2)
        np.multiply(ty1, tw, out=idx)
        np.add(idx, tx1, out=idx)
        np.take(texflat, idx.ravel()[:n], axis=0, out=f3)

        fx = self._fx[:bh, :bw]
        fy = self._fy[:bh, :bw]
        np.multiply(u, tw, out=fx)
        fx -= tx
        np.multiply(v, th, out=fy)
        fy -= ty
        c00 = f0.reshape(bh, bw, 3)
        c10 = f1.reshape(bh, bw, 3)
        c01 = f2.reshape(bh, bw, 3)
        c11 = f3.reshape(bh, bw, 3)
        work = self._col[:bh, :bw]
        top = self._top[:bh, :bw]
        np.subtract(c10, c00, out=work)
        np.multiply(work, fx[:, :, None], out=work)
        np.add(work, c00, out=top)
        np.subtract(c11, c01, out=work)
        np.multiply(work, fx[:, :, None], out=work)
        np.add(work, c01, out=work)
        np.subtract(work, top, out=work)
        np.multiply(work, fy[:, :, None], out=work)
        np.add(work, top, out=work)
        np.multiply(work, tint, out=work)
        np.copyto(out.reshape(bh, bw, 3), work)

    # ------------------------------------------------------------------ debug
    def make_depth_image(self):
        z = self.zbuf
        finite = np.isfinite(z)
        d = np.zeros_like(z)
        d[finite] = np.clip(1.0 - (z[finite] - 0.2) / (config.FOG_END + 2.0), 0.0, 1.0)
        img = np.zeros((self.h, self.w, 3), dtype=np.float32)
        img[:, :, 0] = d * 255.0
        img[:, :, 1] = (d ** 2) * 220.0
        img[:, :, 2] = (1.0 - d) * 90.0
        return img

"""Optional Numba-compiled triangle rasterizer for the CPU software renderer."""
# numba 是可选加速依赖，缺失时降级 / Numba is optional, fall back when absent
try:
    from numba import njit
except Exception:  # 可选加速依赖，缺失时降级 / Numba is an optional acceleration dependency.
    njit = None


# 仅在 numba 可用时编译光栅核 / compile the kernel only when Numba exists
if njit is not None:
    # 编译并缓存三角形光栅化核 / compile and cache the triangle kernel
    @njit(cache=True)
    def raster_triangle(cbuf, zbuf, tex, p0, p1, p2, tint, bilinear):
        # 顶点数据：屏幕 x/y、1/z、u/z、v/z / vertex payload
        x0, y0, iz0, uq0, vq0 = p0
        x1, y1, iz1, uq1, vq1 = p1
        x2, y2, iz2, uq2, vq2 = p2
        # 有向面积，退化三角形直接丢弃 / signed area, reject degenerate triangles
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        if abs(area) < 1e-9:
            return False

        # 包围盒并裁剪到屏幕内 / bounding box clipped to the screen
        minx = max(0, int(min(x0, x1, x2)))
        miny = max(0, int(min(y0, y1, y2)))
        maxx = min(cbuf.shape[1] - 1, int(max(x0, x1, x2)) + 1)
        maxy = min(cbuf.shape[0] - 1, int(max(y0, y1, y2)) + 1)
        if minx > maxx or miny > maxy:
            return False

        # 按绕序统一边函数符号 / normalise the winding sign
        sign = 1.0 if area > 0.0 else -1.0
        inv_area = 1.0 / area
        th, tw = tex.shape[0], tex.shape[1]
        # UV 跨度小时才启用双线性，避免纹理过采样 / bilinear only for small UV spans
        uv_span_u = max(uq0 / iz0, uq1 / iz1, uq2 / iz2) - min(uq0 / iz0, uq1 / iz1, uq2 / iz2)
        uv_span_v = max(vq0 / iz0, vq1 / iz1, vq2 / iz2) - min(vq0 / iz0, vq1 / iz1, vq2 / iz2)
        use_bilinear = bilinear and uv_span_u < 0.5 and uv_span_v < 0.5
        wrote = False

        # 逐像素行扫描三角形 / scan the triangle row by row
        for py in range(miny, maxy + 1):
            sy = py + 0.5
            for px in range(minx, maxx + 1):
                sx = px + 0.5
                # 三条边的边函数值 / edge functions for the three edges
                e0 = (x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx)
                e1 = (x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx)
                e2 = (x0 - sx) * (y1 - sy) - (y0 - sy) * (x1 - sx)
                # 任一为负说明像素在三角形外 / negative means outside the triangle
                if e0 * sign < 0.0 or e1 * sign < 0.0 or e2 * sign < 0.0:
                    continue
                # 重心权重与透视校正插值 / barycentrics and perspective-correct interpolation
                w0, w1, w2 = e0 * inv_area, e1 * inv_area, e2 * inv_area
                invz = w0 * iz0 + w1 * iz1 + w2 * iz2
                # 深度非正即在相机后方 / non-positive depth is behind the camera
                if invz <= 0.0:
                    continue
                depth = 1.0 / invz
                # Z-buffer 测试，保留最近表面 / Z-buffer test keeps the nearest surface
                if depth >= zbuf[py, px]:
                    continue
                # 透视校正 UV，再取小数部分平铺 / perspective-correct UV, then wrap
                u = (w0 * uq0 + w1 * uq1 + w2 * uq2) / invz
                v = (w0 * vq0 + w1 * vq1 + w2 * vq2) / invz
                u -= int(u) if u >= 0.0 else int(u) - 1
                v -= int(v) if v >= 0.0 else int(v) - 1
                # 最近邻纹理索引并夹紧 / nearest texel index, clamped
                tx = min(tw - 1, max(0, int(u * tw)))
                ty = min(th - 1, max(0, int(v * th)))
                # 双线性：四个纹素加权 / bilinear: blend four texels
                if use_bilinear:
                    tx1 = (tx + 1) % tw
                    ty1 = (ty + 1) % th
                    fx = u * tw - tx
                    fy = v * th - ty
                    for ch in range(3):
                        top = tex[ty, tx, ch] * (1.0 - fx) + tex[ty, tx1, ch] * fx
                        bottom = tex[ty1, tx, ch] * (1.0 - fx) + tex[ty1, tx1, ch] * fx
                        cbuf[py, px, ch] = (top * (1.0 - fy) + bottom * fy) * tint[ch]
                else:
                    # 最近邻采样并乘色调 / nearest sample with tint
                    cbuf[py, px, 0] = tex[ty, tx, 0] * tint[0]
                    cbuf[py, px, 1] = tex[ty, tx, 1] * tint[1]
                    cbuf[py, px, 2] = tex[ty, tx, 2] * tint[2]
                # 写回深度与写入标记 / write depth and the written flag
                zbuf[py, px] = depth
                wrote = True
        return wrote
# 无 numba 时置空，调用方回退纯 Python 路径 / None makes callers use Python raster
else:
    raster_triangle = None

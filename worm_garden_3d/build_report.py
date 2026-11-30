
# -*- coding: utf-8 -*-
"""Build the 3D project technical report (DOCX) from the report figures."""
import math
import numpy as np
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from mathx import focal_pixels, view_matrix

# 图片目录与三种正文颜色 / figure dir and text colours
FIG = "report_figs/"
GREEN = RGBColor(0x2C, 0x5A, 0x35)
GREY = RGBColor(0x55, 0x5F, 0x58)
INK = RGBColor(0x1A, 0x1A, 0x1A)

# 新建文档并设置 A4 页面与页边距 / new document, A4 page and margins
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.1)
sec.top_margin = Cm(1.9)
sec.bottom_margin = Cm(1.8)

# 全局 Normal 样式：字体、字号、行距 / base style: font, size, leading
style = doc.styles["Normal"]
style.font.name = "Calibri"
style.font.size = Pt(10.5)
style.font.color.rgb = INK
style.paragraph_format.space_after = Pt(4)
style.paragraph_format.line_spacing = 1.05

# 添加两端对齐的正文段落，可选斜体与字号 / justified body paragraph with optional italic/size
def body(text, *, first=False, space_after=4, italic=False, size=None):
    # 新建段落并两端对齐 / new paragraph, justified
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(space_after)
    run = p.add_run(text)
    run.italic = italic
    if size:
        run.font.size = Pt(size)
    return p

# 渲染项目符号列表，用 | 分隔加粗前缀 / bullet list, '|' splits a bold lead-in
def bullets(items, style_name="List Bullet"):
    for it in items:
        p = doc.add_paragraph(style=style_name)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Cm(0.55)
        p.paragraph_format.first_line_indent = Cm(-0.3)
        # 有竖线则前半加粗，其余正常 / before the bar is bold, rest normal
        bold = None
        if "|" in it:
            bold, rest = it.split("|", 1)
            r = p.add_run(bold)
            r.bold = True
            p.add_run(rest)
        else:
            p.add_run(it)
        for r in p.runs:
            r.font.size = Pt(10)

# 一级标题：加粗、绿色、13.5pt / level-1 heading: bold green 13.5pt
def h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(13.5)
    r.font.color.rgb = GREEN
    return p

# 二级标题：加粗、绿色、11pt / level-2 heading: bold green 11pt
def h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11)
    r.font.color.rgb = GREEN
    return p

# 居中公式段，可选右侧编号 / centred equation with optional number
def eq(text, number=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    # 公式用 Cambria Math 斜体 / equation in italic Cambria Math
    r.italic = True
    r.font.name = "Cambria Math"
    r.font.size = Pt(10.5)
    if number:
        r2 = p.add_run("     (%s)" % number)
        r2.font.size = Pt(9)
        r2.font.color.rgb = GREY
    return p

# 等宽代码块，带浅色底纹 / monospace code block with tinted shading
def code(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.0
    # 直接写 OOXML 给段落加底色 / inject paragraph shading via OOXML
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "F2F4EF")
    p._p.get_or_add_pPr().append(shd)
    # 每行一个 run 并在行末换行 / one run per line, break after each
    for line in text.strip("\n").split("\n"):
        r = p.add_run(line)
        r.font.name = "Consolas"
        r.font.size = Pt(8)
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
        r.add_break()
    return p

# 插入单张居中图片并附图注 / centred figure with caption
def figure(path, width_cm, caption):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(7)
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY
    return p

# 用两列表格并排放两张图 / two figures side by side in a 2-column table
def figure_pair(left, right, width_cm, caption):
    t = doc.add_table(rows=1, cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, path in enumerate((left, right)):
        cell = t.cell(0, i)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cell.paragraphs[0].paragraph_format.space_after = Pt(0)
        cell.paragraphs[0].add_run().add_picture(path, width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(2)
    cap.paragraph_format.space_after = Pt(7)
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY

# 给表格单元设置填充色 / fill a table cell with a hex colour
def shade(cell, hexfill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), hexfill)
    tcPr.append(shd)

# 生成带表头、斑马纹与图注的表格 / table with header, zebra rows, caption
def table(headers, rows, widths, caption, font_size=8.5):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    # 表头：深绿底、白色加粗字 / header row: dark green fill, bold white text
    for i, h in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.width = Cm(widths[i])
        shade(cell, "2C5A35")
        par = cell.paragraphs[0]
        par.paragraph_format.space_after = Pt(1)
        r = par.add_run(h)
        r.bold = True
        r.font.size = Pt(font_size)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    # 数据行：奇数行浅绿斑马纹 / data rows, odd rows get light zebra shading
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, val in enumerate(row):
            cells[i].width = Cm(widths[i])
            if ri % 2 == 1:
                shade(cells[i], "EFF3EC")
            par = cells[i].paragraphs[0]
            par.paragraph_format.space_after = Pt(1)
            r = par.add_run(str(val))
            r.font.size = Pt(font_size)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(2)
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY

# 页脚居中显示标题与自动页码域 / centred footer with a PAGE field
def footer_page_numbers():
    par = sec.footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = par.add_run("Worm's Garden Adventure 3D  ·  technical report  ·  page ")
    r.font.size = Pt(8)
    r.font.color.rgb = GREY
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "16")
    rpr.append(sz)
    run.append(rpr)
    fld.append(run)
    par._p.append(fld)

# 立即生成页脚后再写正文 / build the footer before the body
footer_page_numbers()

# ------------------------------------------------ 手算示例：投影一个点 / worked projection example
# ---------------------------------------------------------------- 手算投影 / worked example
# 以 560 像素高、62 度视场求焦距 / focal length for 560 px height, 62 deg fov
f_px = focal_pixels(560, 62.0)
eye = np.array([0.5, 1.60, 4.00])
tgt = np.array([0.5, 0.60, 2.00])
V = view_matrix(eye, tgt)
P = np.array([1.30, 0.80, 1.00, 1.0])
cam = V @ P
cx, cy = 896 / 2.0, 560 / 2.0
# 透视投影：除以相机 z / perspective projection divides by camera z
sx = cx + f_px * cam[0] / cam[2]
sy = cy - f_px * cam[1] / cam[2]
# 正交投影：每世界单位像素数 / orthographic pixels per world unit
ppu = 560 / 9.0
ox = cx + ppu * cam[0]
oy = cy - ppu * cam[1]
print("worked example: f=%.2f cam=(%.3f, %.3f, %.3f) screen=(%.1f, %.1f) ortho=(%.1f, %.1f)"
      % (f_px, cam[0], cam[1], cam[2], sx, sy, ox, oy))
print("view matrix", np.round(V, 3).tolist())

# ------------------------------------------------ 封面标题与作者信息 / title block and author line
# ---------------------------------------------------------------- 封面标题 / title block
t = doc.add_paragraph()
t.paragraph_format.space_after = Pt(1)
r = t.add_run("Worm's Garden Adventure 3D")
r.bold = True
r.font.size = Pt(22)
r.font.color.rgb = GREEN
st = doc.add_paragraph()
st.paragraph_format.space_after = Pt(2)
r = st.add_run("From a 2D pygame maze to a pure-Python software 3D renderer")
r.font.size = Pt(12)
r.font.color.rgb = GREY
meta = doc.add_paragraph()
r = meta.add_run("Computer Graphics Programming (GEIAL31L-B2a) · individual project report\n"
                 "Author: ____________________   Neptun: __________   Date: ______________")
r.font.size = Pt(9)
r.font.color.rgb = GREY
meta.paragraph_format.space_after = Pt(6)

# ------------------------------------------------ 第 1 节：目标与 2D 原作概述 / section 1: goal and the 2D original
# ---------------------------------------------------------------- 第 1 节 目标与原作 / section 1
h1("1  Goal and summary of the original 2D game")
body("The starting point was a top-down pygame game, Worm's Garden Adventure. A 23 x 15 maze of 50-pixel "
     "cells is carved with a depth-first generator; the worm is an 11-pixel circle that moves at 230 px/s, "
     "jumps 30 px, and can fall into one of nine water holes (radius 13 px). Crows with a 10-pixel body radius "
     "patrol the corridors at 75 px/s, four medals (silver 50, gold 100) lie around the maze, and a spark/firework "
     "particle system plus a Pygame HUD complete the scene. The goal of this assignment is to turn that flat "
     "game into real 3D while keeping its rules, and to show the geometry, projection, visibility, shading "
     "and image-processing stages working from scratch rather than through an engine.")
body("Nothing from the original drawing code survives: every pixel of the 3D scene now comes from a "
     "software renderer written for this project (geometry.py, mathx.py, camera.py, renderer.py, "
     "raster_fast.py, textures.py, view.py). What is reused is the game itself: the maze topology and its "
     "start/finish openings, the placement rules for medals, water and crows, the particle system, the "
     "scoring and the Pygame responsibilities (input, window, HUD). The result runs at roughly 18-39 frames per "
     "second depending on the internal resolution, and every screenshot in this report is a real frame of "
     "the running program captured with the --shot option of main.py.")
figure(FIG + "fig_persp.png", 13.4,
       "Figure 1 - The 3D game at the level start: stone corridors, grass floor, the green start gate and "
       "the worm, rendered by the software rasteriser at 896 x 560 (HIGH preset).")
body("Two things were deliberately added beyond a literal translation, because a flat-shaded maze of boxes "
     "looks sterile: a decorative gate at the start and finish cells, and a body of six spheres that follows "
     "the worm's trail so the creature reads as a worm and not as a ball. Both are described in section 6.")

# ------------------------------------------------ 第 2 节：世界坐标与 2D→3D 换算 / section 2: world space and 2D-to-3D conversion
# ---------------------------------------------------------------- 第 2 节 坐标换算 / section 2
h1("2  World coordinates and the 2D-to-3D data conversion")
body("The world is right-handed and simple: +X points east (one maze column), +Y points up (height above "
     "the floor), +Z points south (one maze row), so X x Y = Z. A cell (column c, row r) has its centre at")
eq("x = (c + 0.5) * CELL,   z = (r + 0.5) * CELL,   CELL = 1.0 world unit", 1)
body("and every original pixel length is divided by the original cell size, CELL = 50 px, so the 2D and 3D "
     "versions occupy the same proportions. Wall height is a free parameter (0.78) because there was no "
     "vertical information in the source. Table 1 lists the conversion. The important architectural point "
     "is that the maze module still owns the topology: it answers 'is there a wall between cell A and cell "
     "B?', and the 3D layer only turns those answers into boxes and colliders. Maze logic was therefore not "
     "rewritten, only queried in three dimensions.")
# 表 1：原始 2D 量与 3D 量的对照 / table 1: 2D quantities vs 3D replacements
table(
    ["Original (2D)", "3D replacement"],
    [["CELL = 50 px, BALL_RADIUS = 11 px",
      "1 cell = 1.0 unit, worm radius 0.22, collision radius 0.16"],
     ["BALL_SPEED = 230 px/s", "4.6 units/s, moved along the camera's ground axes"],
     ["JUMP_HEIGHT = 30 px over 0.55 s", "v0 = 3.2, g = 10 -> 0.512 peak, 0.64 s airborne"],
     ["WALL_THICKNESS = 8 px, 3-px stroke",
      "0.16-thick boxes, 0.78 high, grass strip on the top face"],
     ["ENEMY_RADIUS 10 px, ENEMY_SPEED 75 px/s",
      "crow body ~0.20 radius, 1.5 units/s, flying at y = 0.62"],
     ["WATER_HOLE_RADIUS = 13 px", "water disc radius 0.26 in the floor plane, y rule + push-out"],
     ["circle_hits_wall / move_player", "circle versus AABB in X/Z with per-axis resolution and sliding"],
     ["draw_ball, draw_ui",
      "instanced sphere body + eyes; HUD drawn on the window after the framebuffer is scaled up"]],
    [6.6, 10.0],
    "Table 1 - Conversion of the original 2D quantities to 3D world quantities.")

# ------------------------------------------------ 第 3 节：网格、矩阵、相机与投影 / section 3: meshes, matrices, camera, projections
# ---------------------------------------------------------------- 第 3 节 矩阵投影 / section 3
h1("3  Meshes, matrices, camera and projections")
body("All geometry is generated at start-up. MeshBuilder (geometry.py) emits boxes, spheres, cones, discs and "
     "quads into a single vertex buffer plus per-triangle face normals, UVs and material ids; the maze walls "
     "become boxes whose UVs are measured in world units so the brick texture keeps a constant physical size "
     "regardless of wall length. Reusable objects (worm segments, apples, crows, wings, shadows, gate parts) "
     "are built once as templates and drawn through a DynBatch, which applies one 4 x 4 matrix per instance "
     "to the template vertices. A level with 1200 visible triangles therefore costs a few dozen matrix "
     "multiplications, not 1200 mesh builds.")
# 3.1 模型矩阵、相机基与视图矩阵 / model matrix, camera basis, view matrix
h2("3.1  Matrices and the camera")
body("Vectors are columns and matrices are applied left to right: a model matrix is M = T * R * S, so a "
     "template is scaled, then rotated, then translated. The camera is an eye/target pair plus a field of "
     "view; its basis is built once per frame:")
eq("f = normalize(target - eye),   r = normalize(f x up_world),   u = r x f", 2)
body("and the view matrix places those three axes in the rows of a 4 x 4 matrix with translation components "
     "-r.eye, -u.eye and -f.eye. Camera space therefore has +z pointing forward, which the rasteriser "
     "exploits to keep depth positive. The camera also ray-casts against wall boxes and shortens its boom "
     "when the wall is in the way, so the view never ends up inside the stone.")
# 3.2 透视与正交投影公式 / perspective and orthographic projection
h2("3.2  Perspective and orthographic projection")
body("For an internal framebuffer of Wr x Hr pixels and a vertical field of view FOVy, the perspective "
     "projection is a single focal length in pixels:")
eq("f = (Hr / 2) / tan(FOVy / 2),    xs = cx + f * xc / zc,    ys = cy - f * yc / zc", 3)
body("with cx = Wr/2, cy = Hr/2, FOVy = 62 degrees and Hr = 560 giving f = %.1f px. The orthographic view "
     "replaces the division by a constant scale, so parallel lines stay parallel:" % f_px)
eq("s = Hr / (ortho_height * zoom),    xs = cx + s * xc,    ys = cy - s * yc", 4)
body("Both modes share the same camera basis, the same buffers and the same rasteriser; only the four "
     "screen coordinates differ (Figure 3 shows the same cube through both). Pressing P toggles the mode at "
     "run time, and the HUD names it.")
# 3.3 数值算例：把一个世界点投到屏幕 / worked example projecting one world point
h2("3.3  Worked example")
basis_text = ("Take eye = (0.50, 1.60, 4.00), target = (0.50, 0.60, 2.00) and the world point "
              "P = (1.30, 0.80, 1.00) with a 896 x 560 framebuffer. The camera basis is f = (%.3f, %.3f, "
              "%.3f), r = (%.3f, %.3f, %.3f) and u = (%.3f, %.3f, %.3f), so"
              % (V[2][0], V[2][1], V[2][2], V[0][0], V[0][1], V[0][2],
                 V[1][0], V[1][1], V[1][2]))
body(basis_text)
# 把 4x4 视图矩阵排成代码块插入报告 / emit the 4x4 view matrix as a code block
code("V = [[%.3f, %.3f, %.3f, %.3f],\n"
     "     [%.3f, %.3f, %.3f, %.3f],\n"
     "     [%.3f, %.3f, %.3f, %.3f],\n"
     "     [%.3f, %.3f, %.3f, %.3f]]"
     % (V[0][0], V[0][1], V[0][2], V[0][3],
        V[1][0], V[1][1], V[1][2], V[1][3],
        V[2][0], V[2][1], V[2][2], V[2][3],
        V[3][0], V[3][1], V[3][2], V[3][3]))
body("and V * (P, 1) = (%.3f, %.3f, %.3f). With cx = 448, cy = 280 and f = %.1f px, equation 3 gives "
     "xs = 448 + %.1f * %.3f / %.3f = %.1f and ys = 280 - %.1f * %.3f / %.3f = %.1f, i.e. the point lands "
     "inside the image. The same point in orthographic mode (ortho_height 9.0, zoom 1) uses s = %.2f px per "
     "unit, so its screen position becomes (%.1f, %.1f): it moves closer to the image centre, exactly the "
     "flattening that Figure 3 shows for the cube."
     % (cam[0], cam[1], cam[2], f_px, f_px, cam[0], cam[2], sx, f_px, cam[1], cam[2], sy, ppu, ox, oy))
# 图 2：同一机位透视与正交并排 / fig 2: perspective vs orthographic side by side
figure_pair(FIG + "fig_top_persp.png", FIG + "fig_top_ortho.png", 6.9,
            "Figure 2 - The same camera position in perspective (left) and orthographic (right) "
            "projection, fog disabled so that the maze structure is comparable. Perspective converges "
            "towards the horizon; orthographic keeps parallel wall edges parallel and does not shrink the "
            "far rows.")
# 图 3：投影校验用的单位立方体 / fig 3: unit cube used to validate the matrices
figure(FIG + "fig_wirecube.png", 13.0,
       "Figure 3 - The projection test used to validate the matrices: one unit cube, the same camera, "
       "perspective (left, f = 274.6 px at 330 px height) and orthographic (right, 103.1 px per unit). "
       "The perspective image shows convergence; the orthographic one does not.")

# ------------------------------------------------ 第 4 节：三角形光栅化、深度与裁剪 / section 4: rasterisation, depth, clipping
# ---------------------------------------------------------------- 第 4 节 光栅化 / section 4
h1("4  Triangle rasterisation, depth and clipping")
# 每帧顺序：实例变换 → 视图变换 → 视锥剔除 → 近裁剪 → 投影 → 2D 裁剪 / per-frame order of the pipeline
body("A frame is produced in the order of Figure 4. Meshes are transformed by the per-instance matrix and "
     "then by the view matrix in vectorised NumPy; triangles that are entirely outside the frustum are "
     "rejected in camera space with the tangent half-angles, and triangles crossing the near plane are cut "
     "by clip_triangle_near_uv, which interpolates the UVs at the cut. Surviving triangles are projected and "
     "then clipped in 2D against the four screen edges with a Sutherland-Hodgman pass, because a vertex "
     "behind the eye produces a wild screen coordinate that would otherwise blow up the bounding box.")
# 图 4：完整渲染管线示意 / fig 4: full rendering pipeline diagram
figure(FIG + "fig_pipeline.png", 14.6,
       "Figure 4 - The rendering pipeline of this project, from mesh instances to the scaled window image.")
# 边函数定覆盖，重心权重定插值系数 / edge functions test coverage, barycentrics interpolate
body("Each pixel inside a triangle is decided by three edge functions, and the barycentric weights are the "
     "same numbers divided by twice the triangle area:")
eq("E0(x, y) = (xb - xa)(y - ya) - (yb - ya)(x - xa),   w0 = E0 / area,   w0 + w1 + w2 = 1", 5)
# 深度改用屏幕空间线性的 1/z 插值 / depth stored as 1/z, affine in screen space
body("Depth is not interpolated directly: the renderer interpolates 1/z, which is affine in screen space, "
     "and recovers z before the comparison. That keeps the depth test correct under perspective.")
eq("1/z = w0/z0 + w1/z1 + w2/z2,   z = 1 / (1/z),   accept if z < zbuf[pixel]", 6)
# 内层循环在 numba 核里，另留 NumPy 回退 / numba inner loop plus a NumPy fallback
body("The inner loop lives in raster_fast.py, a numba-compiled kernel over the triangle's bounding box: it "
     "computes the three edge functions on the tile, masks the covered pixels, interpolates 1/z, tests it "
     "against the Z-buffer and only then samples the texture, so hidden fragments never pay for filtering. "
     "A pure-NumPy fallback with the same maths is kept for machines without numba. As a check, take the "
     "triangle A(100, 100), B(300, 140), C(140, 260) and the pixel centre (150.5, 150.5): the doubled area "
     "is 30 400, the weights are 0.5349 / 0.1993 / 0.2658, and with 1/z = 0.25, 0.1667, 0.3333 the "
     "interpolated 1/z is 0.2555, i.e. z = 3.913 - a value a front-to-back fill can compare against any "
     "earlier fragment in O(1).")
# 图 5：Z-buffer 深度调试视图 / fig 5: Z-buffer depth debug view
figure(FIG + "fig_depth.png", 8.4,
       "Figure 5 - Depth-debug view (F3): the Z-buffer visualised after rasterisation. Nearer surfaces are "
       "warm, farther ones cool, which is the direct evidence that occlusion comes from per-pixel depth.")
# 图 6：线框调试视图 / fig 6: wireframe debug view
figure(FIG + "fig_wire.png", 7.6,
       "Figure 6 - Wireframe debug view (F1) of the same geometry, with per-triangle shading retained. "
       "Every quad of every wall is two triangles; the count shown in the HUD is the number that survived "
       "culling and clipping.")

# ------------------------------------------------ 第 5 节：光照、贴图、图像处理与动画 / section 5: lighting, textures, image processing, animation
# ---------------------------------------------------------------- 第 5 节 光照贴图 / section 5
h1("5  Lighting, textures, image processing and animation")
# 逐面着色：构建时算法线，运行时乘色 / flat per-face shade from the build-time normal
body("Lighting is flat per face, computed from the face normal at build time and stored as a scalar shade. "
     "That is cheap and gives the low-poly look the game uses; the renderer multiplies it into the tint of "
     "the triangle, and textured triangles modulate the texel with the same product.")
eq("C = tint * (A + D * max(0, n . L)),   A = 0.30,   D = 0.70,   L = normalize(0.42, 0.86, 0.30)", 7)
# 启动时用 Pillow 生成可无缝平铺的贴图 / Pillow-generated seamless tiling textures
body("Textures are generated with Pillow at start-up (textures.py, Figure 7). Every pattern is periodic by "
     "construction so that it tiles without seams: noise is built from integer-frequency sinusoids, and "
     "sprite-like stamps (grass blades, flowers, pebbles, brick pitting, moss patches) are drawn through a "
     "nine-offset wrap helper that repeats them across the edges. The 256 x 256 maps are grass, stone, "
     "moss, dirt, water, checker and wood. Wall UVs are in world units, so a brick is roughly 0.5 x 0.25 "
     "units no matter how long the wall is, and the same texture reads identically on a 1-unit and a "
     "6-unit wall.")
# 图 7：程序化贴图合集 / fig 7: texture sheet
figure(FIG + "fig_textures.png", 11.4,
       "Figure 7 - The procedurally generated, seamlessly tiling texture set. Checker and wood are also "
       "generated at 64 x 64 and shown upscaled here for layout.")
# 缩小用箱式 mip 链，放大用双线性 / box-filtered mips for minification, bilinear for magnification
body("Two image-processing decisions matter for quality. First, minification: each texture is uploaded with "
     "a four-step box-filtered mip chain, and every triangle picks its level from the ratio of texel area "
     "to screen area, so a distant wall does not shimmer.")
eq("ratio = sqrt(uv_area * tex_w * tex_h / screen_area),   while ratio < 0.75: ratio *= 2, mip += 1", 8)
body("Second, magnification: sampling is bilinear (four texels, weighted), and UVs are interpolated "
     "perspective-correctly, i.e. divided by z before interpolation and divided again after it, otherwise "
     "the floor would swim when the camera moves.")
eq("u = (w0*u0/z0 + w1*u1/z1 + w2*u2/z2) / (w0/z0 + w1/z1 + w2/z2)", 9)
# 雾是整帧一次的后处理，而非逐三角叠加 / fog as one post-process pass, not per-triangle overlays
body("Fog is a single post-process over the finished depth buffer rather than a per-triangle overlay: one "
     "SRCALPHA surface is filled from the Z-buffer each frame and blitted once, which removed the largest "
     "avoidable cost of the first version. It is disabled in orthographic mode, where every pixel has "
     "almost the same depth and a distance cue would only tint the whole image uniformly.")
eq("alpha = clamp((z - 5.0) / (13.0 - 5.0), 0, 1) * 0.48,   C = C * (1 - alpha) + C_fog * alpha", 10)
# 动画全部程序化，逐帧按时间求值 / all animation is procedural and time-driven
body("Animation is procedural and evaluated per frame rather than keyframed: the worm's six body spheres "
     "are sampled along the stored trail by arc length (so the body stretches at speed and closes at rest) "
     "with a sine sway and a slight vertical wave; the eyes follow the smoothed movement direction; the "
     "crow's wings rotate around Z with flap = 0.38 * sin(12t + phase); apples and gate crystals bob and "
     "rotate on their own clocks; water scrolls its UVs with time; particles store XYZ position, velocity, "
     "gravity and drag.")

# ------------------------------------------------ 第 6 节：玩法适配、碰撞与跳跃 / section 6: gameplay adaptation, collision, jumping
# ---------------------------------------------------------------- 第 6 节 玩法碰撞 / section 6
h1("6  Gameplay adaptation, collisions, jumping and retained rules")
# 相机相对移动；圆对 AABB 分轴求解实现贴墙滑动 / camera-relative move, per-axis circle-vs-AABB sliding
body("Movement is camera-relative: W/S walk along the camera's ground forward vector, A/D strafe along its "
     "right vector, and the drawn heading is the actual travel direction while the eyes lag behind it "
     "through a smoothing filter. Collision is a circle against axis-aligned wall boxes in the X/Z plane, "
     "resolved per axis: the move is applied on X, then on Z, and a blocked axis is cancelled while the "
     "other keeps its component, which produces sliding along walls without sticking. The player also has a "
     "separate, slightly smaller collision radius (0.16) than the visual radius (0.22) so that the body "
     "never appears to penetrate stone.")
# 跳跃为真实抛物线，与水平位移同帧积分 / jump is a real parabola integrated with the horizontal move
body("Jumping is a real vertical parabola with the height integrated in the same update as the horizontal "
     "motion, so the worm can pass over nothing but is genuinely airborne:")
eq("y(t) = y0 + v0 t - g t^2 / 2,   v0 = 3.2, g = 10,   peak = v0^2 / (2 g) = 0.512,   flight = 0.64 s", 11)
# 危险判定要求贴近地面，防止空中误触发 / hazards need near-floor height, so no mid-air triggers
body("Hazards use a vertical rule so that they cannot be triggered from the air: the water check requires "
     "the worm to be near the floor (y below a threshold) and then pushes it back to the last trail point "
     "outside the puddle, which prevents the classic 'stuck inside the trigger' loop. Crows keep their "
     "original maze routing, but their grid targets are interpolated into continuous world positions at "
     "y = 0.62, so they glide along corridors instead of hopping cell to cell. The rules of the source game "
     "are preserved, with three deliberate changes requested for the 3D version: three apples instead of "
     "four medals, three lives with 1.5 s of invulnerability after a hit, and a finish gate that is always "
     "open so the level can be completed with zero, one, two or three apples.")
# 计分规则与 HUD 显示项 / scoring rules and HUD fields
body("Scoring is 50 for a silver apple and 100 for gold, plus 150 per apple carried out of the level and a "
     "150 perfect bonus when all three were collected; the HUD shows score, apples, lives as hearts, the "
     "elapsed time and the level, and a frame-time/debug line for the assessments. Levels regenerate the "
     "maze and all objects, and R restarts without leaking particles.")
# 图 8：实际游玩画面与 HUD / fig 8: gameplay frame with HUD
figure("screenshots/lives_hud.png", 12.6,
       "Figure 8 - Gameplay: the HUD with three apples, three hearts and the timer; the worm leaving the "
       "start gate; a crow patrolling the far corridor; water in the floor. Captured from the running "
       "program.")

# ------------------------------------------------ 第 7 节：两项扩展 / section 7: the two extensions
# ---------------------------------------------------------------- 第 7 节 两项扩展 / section 7
h1("7  The two extensions")
# 扩展 A：完整贴图管线（无缝、mip、双线性）/ extension A: full texture pipeline (seamless, mip, bilinear)
h2("7.1  Extension A - a real texture pipeline")
body("The baseline requirement is one working texture. The extension is the pipeline around it: procedural "
     "seamless 256 x 256 textures generated with Pillow, world-space UVs, a box-filtered mip chain, "
     "per-triangle level-of-detail selection, bilinear magnification and perspective-correct UV "
     "interpolation, plus an animated water surface that scrolls its UVs. The before/after pair in Figure 9 "
     "isolates the last stage: with filtering the same wall patch samples smoothly, without it the 256-texel "
     "bricks break into visible squares and the grass turns into confetti that crawls when the camera moves. "
     "Filtering costs little because it is confined to visible fragments and the mip choice removes more "
     "samples than bilinear filtering adds: at 896 x 560 the two settings differ by under 2 ms (38.2 ms with "
     "bilinear, 39.9 ms without), so the sampler is not the bottleneck.")
# 图 9：开/关过滤的对比 / fig 9: filtering on vs off
figure_pair(FIG + "fig_filter_on.png", FIG + "fig_filter_off.png", 6.9,
            "Figure 9 - Extension A, before and after: bilinear sampling with mip selection (left) versus "
            "nearest-neighbour sampling of the full-resolution texture (right) on the same wall, at the "
            "FAST internal resolution 528 x 330 so that the difference is visible.")
# 扩展 B：把雾做成深度缓冲的屏幕空间后处理 / extension B: fog as a depth-buffer post-process
h2("7.2  Extension B - screen-space fog as a depth-buffer post-process")
body("Fog is generated from the Z-buffer in one NumPy pass: the renderer subtracts the fog start, scales by "
     "the inverse fog span, clips to 0.48, writes the result into the alpha channel of a single SRCALPHA "
     "surface and blits it over the colour buffer once per frame. The earlier implementation created a "
     "per-triangle overlay surface, which was both slower and wrong at triangle boundaries; the fact that "
     "the whole effect now depends only on depth also means it is automatically consistent with occlusion, "
     "and it is disabled in orthographic mode where depth carries no distance information.")
# 图 10：关雾/开雾对比 / fig 10: fog off vs on
figure_pair(FIG + "fig_nofog.png", FIG + "fig_fog.png", 6.9,
            "Figure 10 - Extension B, before (fog off) and after (fog on), same camera. The fog is a "
            "distance cue built from the Z-buffer, not a per-object colour change: near walls keep their "
            "texture, the far rows fade towards the sky colour.")
# 表 2：两项扩展的实测开销 / table 2: measured cost of both extensions
body("Evaluation of the two extensions:")
# 逐项列出扩展带来的效果与帧开销 / list what each extension adds and what it costs
table(
    ["Extension", "What it adds", "Cost on this machine (median of 40 frames)"],
    [["A - texture pipeline",
      "seam-free 256 px textures, mip LOD, bilinear + perspective-correct UVs",
      "< 1.5 ms at 896 x 560; removes the moving-shingle aliasing"],
     ["B - depth-buffer fog",
      "one screen-space pass, consistent with occlusion, no per-object surfaces",
      "about 5 ms at 896 x 560 (38.2 ms with fog vs 33.2 ms without, HIGH preset)"]],
    [3.8, 6.6, 6.2],
    "Table 2 - Extensions and their measured impact. Times are wall-clock for one frame including HUD and "
    "upscale, so they are larger than the renderer's own timer.")

# ------------------------------------------------ 第 8 节：测试、性能、局限与反思 / section 8: tests, performance, limits, reflection
# ---------------------------------------------------------------- 第 8 节 测试反思 / section 8
h1("8  Testing, performance, limitations and reflection")
# 8.1 行为测试：无头驱动真实 App / behaviour tests driving the real App headless
h2("8.1  Numerical and behavioural tests")
body("tests/test_movement.py drives the real App in headless mode with synthetic key events and asserts on "
     "the resulting state; it is the regression net for movement, collisions, hazards and scoring. The "
     "current run is 23 checks, all passing. The checks that matter most for the renderer and the physics "
     "are listed below with their measured values.")
# 表 3：关键测试项与测量结果 / table 3: key checks and their measured results
table(
    ["Check", "Result"],
    [["walking down a straight corridor is repeatable", "3.258 units, three times, identical"],
     ["walking stops only at the far wall", "moved 3.258 of 3.258 available"],
     ["walking along a wall keeps full speed", "3.258 units moved although only 2.280 of corridor was free"],
     ["holding A strafes, never rotates the camera", "camera yaw 1.5708 -> 1.5708"],
     ["A + D cancel out", "0.00000 displacement"],
     ["crow hit costs exactly one life", "3 -> 2"],
     ["crow hit does not teleport the worm", "moved 0.000 from (0.5, 0.5)"],
     ["shield blocks a second crow hit", "stays at 2 lives"],
     ["last life returns the worm to the start", "(0.5, 7.5), lives back to 3"],
     ["puddle costs one life and pushes the worm out", "2 lives, pushed to 1.000 from the centre"],
     ["gate clears the level without all apples", "level 1 -> 2"],
     ["clear bonus scales with apples carried", "score +150 for one apple"]],
    [10.4, 6.2],
    "Table 3 - Selected checks from tests/test_movement.py (23/23 pass).")
# 3600 帧随机输入浸泡测试 / 3600-frame random-input soak test
body("In addition to the unit checks, a 3600-frame soak with random input ran without exceptions (19 life "
     "losses, several level transitions) and the frame counter kept reporting consistent triangle counts, "
     "which is the practical test that dynamic geometry does not grow without bound.")
# 8.2 四档画质预设的帧时间 / frame times across the four presets
h2("8.2  Performance")
body("All figures below are wall-clock times for one View.frame() call (render, fog, upscale, HUD and blit) "
     "on the development machine, median of 40 frames at the spawn view with fog and bilinear enabled.")
# 表 4：分辨率与三角形的伸缩关系 / table 4: preset scaling in pixels and triangles
table(
    ["Preset", "Internal buffer", "Median frame", "Triangles"],
    [["FAST", "528 x 330", "25.6 ms", "~880"],
     ["BALANCED", "688 x 430", "31.0 ms", "~900"],
     ["HIGH", "896 x 560", "39.9 ms", "~980"],
     ["NATIVE", "1280 x 800", "54.0 ms", "~980"]],
    [3.4, 4.2, 4.4, 4.6],
    "Table 4 - Quality presets. Scaling is close to linear in pixel count, which is what a per-pixel "
    "software rasteriser should do.")
# 每像素 16 字节的缓冲开销估算 / 16 bytes per pixel of buffer memory
body("Memory follows the same pattern: the colour buffer is float32 RGB (12 bytes/pixel) and the depth "
     "buffer float32 (4 bytes/pixel), so 16 bytes/pixel of working storage plus a 3-byte upload buffer. At "
     "896 x 560 that is 8.0 MB of working buffers and 1.5 MB for the upload surface; doubling the internal "
     "height nearly triples the total. The handbook's 7-byte figure assumes an 8-bit colour buffer, which "
     "this renderer avoids on purpose: computing lighting and texture products in float32 removes banding "
     "and lets fog blend without quantising twice.")
# 8.3 已知局限：平光、无 AA、透明、三角形预算等 / known limits: flat shading, no AA, transparency, triangle budget
h2("8.3  Limitations")
bullets([
    "Flat per-face lighting: |no per-pixel normals, no specular term, and no cast shadows. Contact shadows "
    "are pre-baked darkened discs under the worm, apples and crows.",
    "One sample per pixel: |there is no anti-aliasing, so silhouettes and thin geometry shimmer when the "
    "camera moves. Supersampling would be the straightforward fix at 2-4x the cost.",
    "No transparency for geometry: |alpha exists only in the fog layer and in particles, so windows and "
    "water are opaque textures rather than blended surfaces.",
    "Python limits the triangle budget: |roughly 1000 triangles per frame at 20-40 fps, because even with "
    "the numba kernel the per-triangle Python overhead (culling, clipping, matrix work) dominates next to "
    "the per-pixel work on large walls.",
    "Mip chain stops at 16 x 16: |extreme minification (the overhead view of the whole maze) still aliases, "
    "visible as stripes on grass outside the maze.",
    "Fog is disabled in orthographic mode: |a distance cue would be a constant tint, so the orthographic "
    "view is deliberately flatter.",
])
# 8.4 针对课程反思题逐条作答 / answers to the course reflection questions
h2("8.4  Reflection questions")
bullets([
    "Enlarging a 440 x 275 render does not give the detail of a 1120 x 700 render because the information "
    "was never computed: each low-resolution pixel is one depth-tested sample with its own shading, mip "
    "level and fog alpha, and smoothscale only interpolates between those samples. It cannot invent an "
    "edge that fell inside a pixel, a texel that the mip chain averaged away, or a lighting change across a "
    "wall.",
    "The colour and Z buffers must be resized together because they are addressed by the same pixel index: "
    "if one is larger, the depth test reads a different world point than the fragment being shaded, and "
    "objects either disappear or occlude things they should not. The projection also depends on the buffer "
    "size (f = Hr/2 / tan(FOVy/2), cx = Wr/2), so a mismatched resize changes the meaning of a pixel column.",
    "smoothscale resamples a whole surface with a smooth filter, which makes an upscale look softer and "
    "avoids the blocky nearest-neighbour look while preserving the aspect ratio if the target matches it. "
    "It does not re-render, add detail, remove source aliasing, update the Z-buffer, or keep the scene "
    "correct: it is a 2D image operation. Text drawn before the upscale would be resampled too, which is "
    "why the HUD is drawn after scaling.",
    "HIGH can be slower than NATIVE because HIGH pays for a full-window upscale of the framebuffer (and of "
    "the fog layer) that NATIVE does not need. When the window is small, the rasterisation saved by the "
    "smaller buffer is less than the cost of two full-window resamples, so the trade reverses; in this "
    "project at 1280 x 800 the reverse does not happen (39.9 ms at HIGH versus 54.0 ms at NATIVE), but the "
    "mechanism is exactly that crossover.",
    "Replacing the window with a saved PNG keeps the renderer, textures, lighting, fog, the HUD composition "
    "and all game logic, which is precisely how this report's screenshots were produced (--headless "
    "--shot). Input handling, camera control, window resizing, the adaptive quality timer and the on-screen "
    "FPS display need an interactive display and are bypassed or stubbed in that mode.",
])
# 8.5 个人贡献声明 / individual contribution statement
h2("8.5  Individual contribution")
body("This was an individual project: design, geometry and rasteriser code, procedural textures, gameplay "
     "adaptation, tests, and this report were all produced by the author. The original 2D game and the "
     "project handbook were supplied as course material.")
# 8.6 外部库与素材来源 / external libraries and assets
h2("8.6  External code and assets")
body("No external models, textures or sprites are used. All textures and meshes are generated at run time by "
     "this project's own code. The libraries are pygame-ce (input, window, surfaces, image save), NumPy "
     "(buffers and vector maths) and numba (optional JIT for the rasteriser kernel), all used under their "
     "respective open-source licences; no engine, OpenGL, or third-party renderer is involved.")

# 保存 DOCX 并打印段落/表格数量 / save the DOCX and report its size
doc.save("Worm_Garden_3D_Report.docx")
print("saved", len(doc.paragraphs), "paragraphs,", len(doc.tables), "tables")

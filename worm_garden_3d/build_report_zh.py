
# -*- coding: utf-8 -*-
"""Build the Chinese translation of the technical report."""
import math
import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from mathx import focal_pixels, view_matrix

# 图片目录、配色与中文字体 / figure dir, colours and the CJK font
FIG = "report_figs/"
GREEN = RGBColor(0x2C, 0x5A, 0x35)
GREY = RGBColor(0x55, 0x5F, 0x58)
INK = RGBColor(0x1A, 0x1A, 0x1A)
ZH = "Microsoft YaHei"

# 新建文档并设置 A4 页面与页边距 / new document, A4 page and margins
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.1)
sec.top_margin = Cm(1.9)
sec.bottom_margin = Cm(1.8)

# 全局 Normal 样式：中文字体、字号、行距 / base style: CJK font, size, leading
style = doc.styles["Normal"]
style.font.name = ZH
style.font.size = Pt(10)
style.font.color.rgb = INK
style.paragraph_format.space_after = Pt(4)
style.paragraph_format.line_spacing = 1.18
style._element.rPr.rFonts.set(qn("w:eastAsia"), ZH)


# 给 run 同时设置西文与 eastAsia 字体 / set both latin and eastAsia fonts on a run
def cjk(run, name=ZH):
    # 直接写 rFonts 的 eastAsia 属性 / write the eastAsia attribute in rFonts
    run.font.name = name
    rPr = run._element.get_or_add_rPr()
    rPr.rFonts.set(qn("w:eastAsia"), name)
    return run


# 添加两端对齐的中文正文段落 / justified Chinese body paragraph
def body(text, space_after=4, size=10):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_after = Pt(space_after)
    cjk(p.add_run(text)).font.size = Pt(size)
    return p


# 渲染带圆点前缀的中文列表，| 前加粗 / dotted list, '|' splits a bold lead-in
def bullets(items):
    for it in items:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.35)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        # 竖线前作为加粗小标题 / text before the bar becomes a bold lead-in
        if "|" in it:
            head, rest = it.split("|", 1)
            cjk(p.add_run("· " + head)).bold = True
            cjk(p.add_run(rest))
        else:
            cjk(p.add_run("· " + it))
        for r in p.runs:
            r.font.size = Pt(9.5)


# 一级标题：加粗、绿色、13pt / level-1 heading: bold green 13pt
def h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = cjk(p.add_run(text))
    r.bold = True
    r.font.size = Pt(13)
    r.font.color.rgb = GREEN
    return p


# 二级标题：加粗、绿色、10.8pt / level-2 heading: bold green 10.8pt
def h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = cjk(p.add_run(text))
    r.bold = True
    r.font.size = Pt(10.8)
    r.font.color.rgb = GREEN
    return p


# 居中公式段，可选右侧编号 / centred equation with optional number
def eq(text, number=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    r = p.add_run(text)
    r.italic = True
    r.font.name = "Cambria Math"
    r.font.size = Pt(10)
    if number:
        r2 = p.add_run("     (%s)" % number)
        r2.font.size = Pt(8.5)
        r2.font.color.rgb = GREY
    return p


# 等宽代码块，带浅色底纹 / monospace code block with tinted shading
def code(text):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.0
    # 写 OOXML 给段落加底色 / inject paragraph shading via OOXML
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "F2F4EF")
    p._p.get_or_add_pPr().append(shd)
    # 每行一个 run，行末强制换行 / one run per line with a manual break
    for line in text.strip("\n").split("\n"):
        cjk(p.add_run(line), "Consolas").font.size = Pt(8)
        p.runs[-1].add_break()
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
    r = cjk(cap.add_run(caption))
    r.italic = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY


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
    r = cjk(cap.add_run(caption))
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


# 生成带表头、斑马纹与图注的中文表格 / table with header, zebra rows, caption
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
        r = cjk(par.add_run(h))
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
            cjk(par.add_run(str(val))).font.size = Pt(font_size)
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(2)
    cap.paragraph_format.space_after = Pt(8)
    r = cjk(cap.add_run(caption))
    r.italic = True
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY


# 页脚居中显示标题与自动页码域 / centred footer with a PAGE field
def footer():
    par = sec.footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = cjk(par.add_run("Worm's Garden Adventure 3D · 技术报告 · 第 "))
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
footer()

# ------------------------------------------------ 手算示例：投影一个点 / worked projection example
# ---------------------------------------------------------------- 手算投影 / worked example
f_px = focal_pixels(560, 62.0)
eye = np.array([0.5, 1.60, 4.00])
tgt = np.array([0.5, 0.60, 2.00])
V = view_matrix(eye, tgt)
P = np.array([1.30, 0.80, 1.00, 1.0])
cam = V @ P
cx, cy = 896 / 2.0, 560 / 2.0
sx = cx + f_px * cam[0] / cam[2]
sy = cy - f_px * cam[1] / cam[2]
ppu = 560 / 9.0
# 正交投影的屏幕坐标 / screen position in orthographic mode
ox, oy = cx + ppu * cam[0], cy - ppu * cam[1]

# ------------------------------------------------ 封面标题与作者信息 / title block and author line
t = doc.add_paragraph()
t.paragraph_format.space_after = Pt(1)
r = cjk(t.add_run("Worm's Garden Adventure 3D  ·  技术报告"))
r.bold = True
r.font.size = Pt(21)
r.font.color.rgb = GREEN

st = doc.add_paragraph()
st.paragraph_format.space_after = Pt(2)
r = cjk(st.add_run("从 2D pygame 迷宫到纯 Python 软件 3D 渲染器"))
r.font.size = Pt(11.5)
r.font.color.rgb = GREY

meta = doc.add_paragraph()
r = cjk(meta.add_run("计算机图形学编程（GEIAL31L-B2a）· 个人项目报告\n"
                     "作者：____________________    Neptun 码：__________    日期：______________"))
r.font.size = Pt(9)
r.font.color.rgb = GREY
meta.paragraph_format.space_after = Pt(6)

# ------------------------------------------------ 第 1 节：目标与 2D 原作概述 / section 1: goal and the 2D original
# ---------------------------------------------------------------- 第 1 节 目标原作 / section 1
h1("1  目标与原 2D 游戏概述")
body("起始工程是一个俯视视角的 pygame 游戏 Worm's Garden Adventure。迷宫为 23 × 15 格、每格 50 像素，用深度优先算法挖通；"
     "虫子是半径 11 像素的圆，速度 230 px/s，可跳起 30 像素，会掉进 9 个半径 13 像素的水坑；体半径 10 像素的乌鸦以 75 px/s "
     "在走廊里巡逻；场景中有 4 枚奖牌（银 50 分、金 100 分），再加上火花/烟花粒子系统和 pygame 的 HUD。"
     "本次作业的目标是在保留原有玩法规则的前提下把它变成真正的 3D，并且不使用任何图形引擎，从零展示几何、投影、可见性、"
     "着色与图像处理各个阶段如何工作。")
body("原绘制代码没有一行被留用：3D 场景的每个像素都来自本项目自己写的软件渲染器（geometry.py、mathx.py、camera.py、"
     "renderer.py、raster_fast.py、textures.py、view.py）。被保留的是游戏本身——迷宫拓扑及其起终点开口、奖牌/水坑/乌鸦的"
     "放置规则、粒子系统、计分，以及 pygame 的职责（输入、窗口、HUD）。程序按内部分辨率不同约为 18–39 fps，"
     "报告中每张截图都是运行中的程序用 main.py 的 --shot 参数抓取的真实帧。")
figure(FIG + "fig_persp.png", 13.4,
       "图 1  关卡起点的 3D 画面：石墙走廊、草地、绿色起点门与虫子，由软件光栅器以 896 × 560（HIGH 预设）渲染。")
body("在直译之外刻意增加了两样东西，因为纯平面着色的方块迷宫太“素”：起点与终点格上的装饰门，以及由 6 个球体组成、跟随虫子"
     "足迹的身体，让这个角色看起来像一条虫而不是一颗球。两者都在第 6 节说明。")

# ------------------------------------------------ 第 2 节：世界坐标与 2D→3D 换算 / section 2: world space and 2D-to-3D conversion
# ---------------------------------------------------------------- 第 2 节 坐标换算 / section 2
h1("2  世界坐标与 2D→3D 的数据换算")
body("世界采用简单而自洽的右手系：+X 指向东（迷宫的一列），+Y 指向上（离地高度），+Z 指向南（迷宫的一行），因此 X × Y = Z。"
     "格子（列 c、行 r）的中心为")
eq("x = (c + 0.5) · CELL,   z = (r + 0.5) · CELL,   CELL = 1.0 世界单位", 1)
body("所有原始像素长度都除以原格子边长 CELL = 50 px，于是 2D 与 3D 版本占据相同比例。墙高是一个自由参数（0.78），"
     "因为源工程没有垂直方向的信息。换算关系见表 1。架构上最重要的一点是：迷宫模块仍然负责拓扑——它回答“格 A 与格 B 之间"
     "是否有墙”，3D 层只把这些答案变成盒子和碰撞体。迷宫逻辑因此没有被重写，只是在三维里被查询。")
# 表 1：原始 2D 量与 3D 量的对照 / table 1: 2D quantities vs 3D replacements
table(
    ["原始（2D）", "3D 替换"],
    [["CELL = 50 px，BALL_RADIUS = 11 px", "1 格 = 1.0 单位，虫子半径 0.22，碰撞半径 0.16"],
     ["BALL_SPEED = 230 px/s", "4.6 单位/秒，沿相机的水平轴移动"],
     ["JUMP_HEIGHT = 30 px（0.55 s）", "v0 = 3.2、g = 10 → 峰值 0.512，滞空 0.64 s"],
     ["WALL_THICKNESS = 8 px，3 px 描边", "0.16 厚的盒子、高 0.78，顶面铺草"],
     ["ENEMY_RADIUS 10 px，ENEMY_SPEED 75 px/s", "乌鸦体半径约 0.20，1.5 单位/秒，飞行高度 y = 0.62"],
     ["WATER_HOLE_RADIUS = 13 px", "地板上的水盘半径 0.26，带高度判定与推出逻辑"],
     ["circle_hits_wall / move_player", "X/Z 平面上的圆与 AABB 碰撞，按轴分别求解并允许贴墙滑动"],
     ["draw_ball、draw_ui", "实例化球体身体 + 眼睛；HUD 在帧缓冲放大之后画到窗口上"]],
    [6.4, 10.2],
    "表 1  原始 2D 量到 3D 世界量的换算。")

# ------------------------------------------------ 第 3 节：网格、矩阵、相机与投影 / section 3: meshes, matrices, camera, projections
# ---------------------------------------------------------------- 第 3 节 矩阵投影 / section 3
h1("3  网格、矩阵、相机与投影")
body("所有几何在启动时生成。MeshBuilder（geometry.py）把盒子、球体、圆锥、圆盘和四边形写入同一个顶点缓冲，并附带逐三角形的"
     "面法线、UV 与材质编号；迷宫墙被生成为盒子，其 UV 以世界单位度量，因此砖块纹理保持固定的物理尺寸，与墙的长度无关。"
     "可复用的物体（虫身各节、苹果、乌鸦、翅膀、阴影、门部件）只做成一次模板，再通过 DynBatch 绘制：每个实例一个 4 × 4 矩阵，"
     "只变换模板顶点。因此一关约 1200 个可见三角形只需要几十次矩阵乘法，而不是 1200 次网格构建。")
# 3.1 模型矩阵、相机基与视图矩阵 / model matrix, camera basis, view matrix
h2("3.1  矩阵与相机")
body("向量按列书写，矩阵从左到右作用：模型矩阵 M = T · R · S，于是模板先缩放、再旋转、最后平移。相机由眼睛/目标点与视场角"
     "决定，其基底每帧计算一次：")
eq("f = normalize(target − eye),   r = normalize(f × up_world),   u = r × f", 2)
body("视图矩阵把这三个轴放进 4 × 4 矩阵的行里，平移分量分别为 −r·eye、−u·eye、−f·eye。于是相机空间里 +z 指向正前方，"
     "光栅器利用这一点让深度保持为正。相机还会与墙盒做射线求交，被墙挡住时自动缩短吊臂，因此视点不会跑进石头里面。")
# 3.2 透视与正交投影公式 / perspective and orthographic projection
h2("3.2  透视与正交投影")
body("对内部分辨率 Wr × Hr 与垂直视场角 FOVy，透视投影归结为一个以像素为单位的焦距：")
eq("f = (Hr / 2) / tan(FOVy / 2),    xs = cx + f · xc / zc,    ys = cy − f · yc / zc", 3)
body("其中 cx = Wr/2、cy = Hr/2，FOVy = 62°，Hr = 560 时 f = %.1f px。正交视图用常数比例代替除法，因此平行线保持平行：" % f_px)
eq("s = Hr / (ortho_height · zoom),    xs = cx + s · xc,    ys = cy − s · yc", 4)
body("两种模式共享同一套相机基底、同一组缓冲和同一个光栅器，区别只在这四个屏幕坐标（图 3 用同一个立方体展示了两者）。"
     "运行时按 P 切换模式，HUD 会显示当前模式。")
# 3.3 数值算例：把一个世界点投到屏幕 / worked example projecting one world point
h2("3.3  算例")
body("取 eye = (0.50, 1.60, 4.00)、target = (0.50, 0.60, 2.00)，世界点 P = (1.30, 0.80, 1.00)，帧缓冲 896 × 560。"
     "相机基底为 f = (%.3f, %.3f, %.3f)、r = (%.3f, %.3f, %.3f)、u = (%.3f, %.3f, %.3f)，于是"
     % (V[2][0], V[2][1], V[2][2], V[0][0], V[0][1], V[0][2], V[1][0], V[1][1], V[1][2]))
# 把 4x4 视图矩阵排成代码块插入报告 / emit the 4x4 view matrix as a code block
code("V = [[%.3f, %.3f, %.3f, %.3f],\n"
     "     [%.3f, %.3f, %.3f, %.3f],\n"
     "     [%.3f, %.3f, %.3f, %.3f],\n"
     "     [%.3f, %.3f, %.3f, %.3f]]"
     % (V[0][0], V[0][1], V[0][2], V[0][3], V[1][0], V[1][1], V[1][2], V[1][3],
        V[2][0], V[2][1], V[2][2], V[2][3], V[3][0], V[3][1], V[3][2], V[3][3]))
body("且 V · (P, 1) = (%.3f, %.3f, %.3f)。代入 cx = 448、cy = 280、f = %.1f px，按式 3 得到 "
     "xs = 448 + %.1f × %.3f / %.3f = %.1f、ys = 280 − %.1f × %.3f / %.3f = %.1f，该点落在画面内。"
     "同一个点在正交模式下（ortho_height 9.0、zoom 1）比例 s = %.2f px/单位，屏幕位置变为 (%.1f, %.1f)："
     "它更靠近画面中心，这正是图 3 中立方体所表现出的“压平”效果。"
     % (cam[0], cam[1], cam[2], f_px, f_px, cam[0], cam[2], sx, f_px, cam[1], cam[2], sy, ppu, ox, oy))
# 图 2：同一机位透视与正交并排 / fig 2: perspective vs orthographic side by side
figure_pair(FIG + "fig_top_persp.png", FIG + "fig_top_ortho.png", 6.9,
            "图 2  同一相机位置的透视（左）与正交（右）投影，关闭雾以便对比迷宫结构。透视会向地平线收敛；"
            "正交保持墙的平行边平行，远处的行不会变小。")
# 图 3：投影校验用的单位立方体 / fig 3: unit cube used to validate the matrices
figure(FIG + "fig_wirecube.png", 13.0,
       "图 3  用于验证矩阵的投影测试：一个单位立方体、同一相机，透视（左，330 px 高时 f = 274.6 px）"
       "与正交（右，103.1 px/单位）。透视图出现透视收敛，正交图没有。")

# ------------------------------------------------ 第 4 节：三角形光栅化、深度与裁剪 / section 4: rasterisation, depth, clipping
# ---------------------------------------------------------------- 第 4 节 光栅化 / section 4
h1("4  三角形光栅化、深度与裁剪")
# 每帧顺序：实例变换 → 视图变换 → 视锥剔除 → 近裁剪 → 投影 → 2D 裁剪 / per-frame order of the pipeline
body("一帧按图 4 的顺序产生。网格先经过每实例矩阵、再经过视图矩阵（用向量化的 NumPy 完成）；完全在视锥外的三角形用"
     "切半角在相机空间里剔除；跨越近平面的三角形由 clip_triangle_near_uv 切开，并在切点插值 UV。剩下的三角形被投影，"
     "再对屏幕四条边用 Sutherland–Hodgman 做 2D 裁剪——因为位于眼睛后方的顶点会产生离奇的屏幕坐标，"
     "不裁剪就会把包围盒撑爆。")
# 图 4：完整渲染管线示意 / fig 4: full rendering pipeline diagram
figure(FIG + "fig_pipeline.png", 14.6,
       "图 4  本项目的渲染管线：从网格实例一直到放大后的窗口图像。")
# 边函数定覆盖，重心权重定插值系数 / edge functions test coverage, barycentrics interpolate
body("三角形内部的每个像素由三个边函数决定，重心权重就是同样的数值除以三角形面积的两倍：")
eq("E0(x, y) = (xb − xa)(y − ya) − (yb − ya)(x − xa),   w0 = E0 / area,   w0 + w1 + w2 = 1", 5)
# 深度改用屏幕空间线性的 1/z 插值 / depth stored as 1/z, affine in screen space
body("深度不是直接插值：渲染器插值 1/z，它在屏幕空间是仿射的，比较前再还原出 z。这样透视下的深度测试才是正确的。")
eq("1/z = w0/z0 + w1/z1 + w2/z2,   z = 1 / (1/z),   当 z < zbuf[像素] 时通过", 6)
# 内层循环在 numba 核里，另留 NumPy 回退 / numba inner loop plus a NumPy fallback
body("内层循环位于 raster_fast.py，一个用 numba 编译的、遍历三角形包围盒的核：它在整块区域上算出三个边函数、生成覆盖掩码、"
     "插值 1/z、与 Z-buffer 比较，只有通过测试的片元才去采样纹理，因此被遮挡的片元完全不付出滤波代价。"
     "同一套数学还保留了纯 NumPy 的回退实现，供没有 numba 的机器使用。作为校验，取三角形 A(100, 100)、B(300, 140)、"
     "C(140, 260) 与像素中心 (150.5, 150.5)：二倍面积为 30 400，权重为 0.5349 / 0.1993 / 0.2658，"
     "若 1/z 分别为 0.25、0.1667、0.3333，插值得 1/z = 0.2555，即 z = 3.913——任何后画的片元都可以 O(1) 地与它比较。")
# 图 5：Z-buffer 深度调试视图 / fig 5: Z-buffer depth debug view
figure(FIG + "fig_depth.png", 8.4,
       "图 5  深度调试视图（F3）：光栅化之后的 Z-buffer 可视化。近处偏暖、远处偏冷，这直接证明了遮挡来自逐像素深度。")
# 图 6：线框调试视图 / fig 6: wireframe debug view
figure(FIG + "fig_wire.png", 7.6,
       "图 6  同一几何的线框调试视图（F1），保留了逐三角形的着色。每面墙的每个四边形都是两个三角形；"
       "HUD 上的计数就是经过剔除与裁剪后剩下的数量。")

# ------------------------------------------------ 第 5 节：光照、贴图、图像处理与动画 / section 5: lighting, textures, image processing, animation
# ---------------------------------------------------------------- 第 5 节 光照贴图 / section 5
h1("5  光照、纹理、图像处理与动画")
# 逐面着色：构建时算法线，运行时乘色 / flat per-face shade from the build-time normal
body("光照是逐面平的：在构建网格时用面法线算出一个标量 shade。这很便宜，也正好给出游戏需要的低多边形观感；"
     "渲染器把它乘进三角形的 tint，带纹理的三角形则用同一个乘积去调制纹素。")
eq("C = tint · (A + D · max(0, n · L)),   A = 0.30,   D = 0.70,   L = normalize(0.42, 0.86, 0.30)", 7)
# 启动时用 Pillow 生成可无缝平铺的贴图 / Pillow-generated seamless tiling textures
body("纹理由 Pillow 在启动时生成（textures.py，图 7）。每种图案在构造上就是周期性的，所以可以无缝平铺：噪声由整数频率的"
     "正弦叠加而成，而草叶、花、石子、砖面麻点、苔藓块这类“图章”通过九宫格环绕辅助函数绘制，会在边缘处重复。"
     "256 × 256 的贴图共有草地、石头、苔藓、泥土、水面、棋盘与木头七种。墙面的 UV 以世界单位度量，所以一块砖大约 0.5 × 0.25 "
     "单位，与墙长无关，同一张贴图在 1 单位长和 6 单位长的墙上看起来完全一致。")
# 图 7：程序化贴图合集 / fig 7: texture sheet
figure(FIG + "fig_textures.png", 11.4,
       "图 7  程序生成、可无缝平铺的贴图集合。棋盘与木头本身是 64 × 64，这里为排版放大显示。")
# 缩小用箱式 mip 链，放大用双线性 / box-filtered mips for minification, bilinear for magnification
body("对画质而言有两个图像处理决定很关键。第一是缩小：每张贴图都带有四级盒式滤波的 mip 链，每个三角形按纹素面积与屏幕面积"
     "之比挑层级，因此远处的墙不会闪烁。")
eq("ratio = sqrt(uv_area · tex_w · tex_h / screen_area),   当 ratio < 0.75：ratio ×= 2、mip += 1", 8)
body("第二是放大：采样使用双线性（四个纹素加权），并且 UV 是按透视正确的方式插值的——插值前先除以 z，插值后再除回来，"
     "否则镜头移动时地板会“游动”。")
eq("u = (w0·u0/z0 + w1·u1/z1 + w2·u2/z2) / (w0/z0 + w1/z1 + w2/z2)", 9)
# 雾是整帧一次的后处理，而非逐三角叠加 / fog as one post-process pass, not per-triangle overlays
body("雾是作用在已完成深度缓冲上的单次后处理，而不是逐三角形的叠加层：每帧从 Z-buffer 填一张 SRCALPHA 表面，然后整体混合一次。"
     "这也去掉了第一版里最大的一笔可避免开销。正交模式下雾被关闭——那里每个像素深度几乎相同，距离线索只会把整屏均匀染色。")
eq("alpha = clamp((z − 5.0) / (13.0 − 5.0), 0, 1) · 0.48,   C = C · (1 − alpha) + C_fog · alpha", 10)
# 动画全部程序化，逐帧按时间求值 / all animation is procedural and time-driven
body("动画是逐帧计算而非关键帧：虫子的 6 节身体沿存储的足迹按弧长采样（于是速度快时身体被拉开、停下时收拢），并叠加正弦摆动与"
     "轻微的垂直波动；眼睛跟随平滑后的移动方向；乌鸦的翅膀绕 Z 轴旋转，flap = 0.38 · sin(12t + phase)；苹果与门上的晶体按各自的"
     "时钟上下浮动、缓慢旋转；水面随时间滚动 UV；粒子保存 XYZ 位置、速度、重力与阻力。")

# ------------------------------------------------ 第 6 节：玩法适配、碰撞与跳跃 / section 6: gameplay adaptation, collision, jumping
# ---------------------------------------------------------------- 第 6 节 玩法碰撞 / section 6
h1("6  玩法改造、碰撞、跳跃与保留规则")
# 相机相对移动；圆对 AABB 分轴求解实现贴墙滑动 / camera-relative move, per-axis circle-vs-AABB sliding
body("移动是相机相对的：W/S 沿相机的地面朝前向量走，A/D 沿其右向量横移；绘制用的朝向取实际行进方向，眼睛则通过一个平滑滤波"
     "稍滞后于它。碰撞在 X/Z 平面上是圆与轴对齐墙盒，按轴分别求解：先在 X 上移动、再在 Z 上移动，被挡住的轴被取消而另一轴保留"
     "分量，于是可以贴着墙滑动而不粘住。玩家另有一个略小的碰撞半径（0.16）与视觉半径（0.22）区分，身体因此不会看起来插进石头。")
# 跳跃为真实抛物线，与水平位移同帧积分 / jump is a real parabola integrated with the horizontal move
body("跳跃是真正的垂直抛物线，高度与水平移动在同一个 update 里积分——虫子跳不过任何东西，但确实离地：")
eq("y(t) = y0 + v0·t − g·t² / 2,   v0 = 3.2, g = 10,   峰值 = v0²/(2g) = 0.512,   滞空 = 0.64 s", 11)
# 危险判定要求贴近地面，防止空中误触发 / hazards need near-floor height, so no mid-air triggers
body("危险物带有高度判定，因此不能在空中触发：水坑要求虫子贴近地面（y 低于阈值），触发后把它推到水坑外最后一个足迹点上，"
     "避免“卡在触发器里”的死循环。乌鸦保留原有迷宫寻路，但网格目标被插值为连续的世界坐标、高度 y = 0.62，于是它们沿走廊滑行，"
     "而不是逐格跳动。源游戏的规则被保留，只按 3D 版本的需求做了三处有意改动：奖牌改为 3 个苹果、加入 3 条命与受击后 1.5 s 的"
     "无敌时间、终点门始终开启，因此带着 0、1、2 或 3 个苹果都能过关。")
# 计分规则与 HUD 显示项 / scoring rules and HUD fields
body("计分为银苹果 50、金苹果 100，过关时每个苹果再加 150，收齐 3 个再得 150 满分奖励；HUD 显示分数、苹果、以红心表示的命数、"
     "已用时间与关卡，还有一行供评估用的帧时间/调试信息。每关重新生成迷宫与所有物体，按 R 重开不会泄漏粒子。")
# 图 8：实际游玩画面与 HUD / fig 8: gameplay frame with HUD
figure("screenshots/lives_hud.png", 12.6,
       "图 8  游戏进行中：HUD 上的三个苹果、三颗红心与计时器；虫子正从起点门走出；远处走廊里巡逻的乌鸦；地板上的水坑。"
       "截自运行中的程序。")

# ------------------------------------------------ 第 7 节：两项扩展 / section 7: the two extensions
# ---------------------------------------------------------------- 第 7 节 两项扩展 / section 7
h1("7  两个扩展")
# 扩展 A：完整贴图管线（无缝、mip、双线性）/ extension A: full texture pipeline (seamless, mip, bilinear)
h2("7.1  扩展 A——真正的纹理管线")
body("基线要求只是“至少一张能用的贴图”。扩展是围绕它的整条管线：用 Pillow 程序生成的无缝 256 × 256 贴图、世界坐标 UV、"
     "盒式滤波 mip 链、逐三角形的 LOD 选择、双线性放大与透视正确的 UV 插值，再加上随时间滚动 UV 的动态水面。"
     "图 9 的对比只隔离最后一环：开启滤波后同一块墙面采样平滑，关闭后 256 纹素的砖块碎裂成可见的方格，草地变成会随镜头蠕动的彩纸屑。"
     "滤波的代价很小，因为它只作用于可见片元，而 mip 选择省下的采样比双线性多花的更多：在 896 × 560 下两种设置相差不到 2 ms"
     "（开双线性 38.2 ms，关掉 39.9 ms），采样器并不是瓶颈。")
# 图 9：开/关过滤的对比 / fig 9: filtering on vs off
figure_pair(FIG + "fig_filter_on.png", FIG + "fig_filter_off.png", 6.9,
            "图 9  扩展 A 的前后对比：带 mip 选择的双线性采样（左）与对全分辨率贴图做最近邻采样（右），"
            "同一块墙面，使用 FAST 内部分辨率 528 × 330 以便看清差别。")
# 扩展 B：把雾做成深度缓冲的屏幕空间后处理 / extension B: fog as a depth-buffer post-process
h2("7.2  扩展 B——用深度缓冲做屏幕空间雾")
body("雾由 Z-buffer 在一次 NumPy 计算中生成：渲染器减去雾的起点、乘以雾跨度的倒数、截断到 0.48，把结果写入一张 SRCALPHA 表面的 "
     "alpha 通道，然后每帧整体混合到颜色缓冲之上。早先的实现为每个三角形创建叠加表面，既慢，又在三角形边界处出错；"
     "整个效果现在只依赖深度，因此天然与遮挡一致；在正交模式下则被关闭，因为那里的深度不携带距离信息。")
# 图 10：关雾/开雾对比 / fig 10: fog off vs on
figure_pair(FIG + "fig_nofog.png", FIG + "fig_fog.png", 6.9,
            "图 10  扩展 B 的前后对比：关雾（左）与开雾（右），相机相同。雾是由 Z-buffer 得到的距离线索，而不是逐物体改色："
            "近处的墙保留纹理，远处的墙逐排淡向天空色。")
# 表 2：两项扩展的实测开销 / table 2: measured cost of both extensions
body("两个扩展的评估：")
# 逐项列出扩展带来的效果与帧开销 / list what each extension adds and what it costs
table(
    ["扩展", "新增内容", "本机实测代价（40 帧中位数）"],
    [["A 纹理管线", "无缝 256 px 贴图、mip LOD、双线性 + 透视正确 UV", "896 × 560 下 < 1.5 ms；消除移动时的“瓦片闪烁”"],
     ["B 深度缓冲雾", "单次屏幕空间处理，与遮挡一致，无需逐物体表面", "896 × 560 下约 5 ms（HIGH 预设：开雾 38.2 ms，关雾 33.2 ms）"]],
    [3.4, 6.6, 6.6],
    "表 2  两个扩展及其实测影响。计时是包含 HUD 与放大的整帧墙钟时间，因此比渲染器自己的计时器数值大。")

# ------------------------------------------------ 第 8 节：测试、性能、局限与反思 / section 8: tests, performance, limits, reflection
# ---------------------------------------------------------------- 第 8 节 测试反思 / section 8
h1("8  测试、性能、局限与反思")
# 8.1 行为测试：无头驱动真实 App / behaviour tests driving the real App headless
h2("8.1  数值与行为测试")
body("tests/test_movement.py 在无头模式下驱动真实的 App，用合成的按键事件断言最终状态；它是移动、碰撞、危险物与计分的回归网。"
     "当前共 23 项检查，全部通过。下面列出与渲染和物理最相关的检查及其实测值。")
# 表 3：关键测试项与测量结果 / table 3: key checks and their measured results
table(
    ["检查项", "结果"],
    [["直走廊行走可重复", "3.258 单位，连续三次完全一致"],
     ["行走只在远端墙处停下", "3.258 / 3.258 全部可用距离"],
     ["贴墙行走仍保持全速", "实际移动 3.258 单位，而走廊只空出 2.280"],
     ["长按 A 只横移、不旋转相机", "相机 yaw 1.5708 → 1.5708"],
     ["A + D 互相抵消", "位移 0.00000"],
     ["被乌鸦撞到正好损失一条命", "3 → 2"],
     ["被乌鸦撞到不会传送虫子", "相对 (0.5, 0.5) 位移 0.000"],
     ["无敌时间挡住第二次撞击", "仍为 2 条命"],
     ["最后一条命耗尽后回到起点", "(0.5, 7.5)，命数恢复为 3"],
     ["水坑扣一条命并把虫子推出", "剩 2 条命，距坑心 1.000"],
     ["不集齐苹果也能过关", "关卡 1 → 2"],
     ["过关奖励随携带苹果数缩放", "带 1 个苹果：分数 +150"]],
    [10.2, 6.4],
    "表 3  取自 tests/test_movement.py 的部分检查（23/23 通过）。")
# 3600 帧随机输入浸泡测试 / 3600-frame random-input soak test
body("除单元检查外，还用随机输入跑了 3600 帧的浸泡测试，没有异常（掉了 19 次命，经历多次过关），帧计数报告的三角形数始终一致，"
     "这正是“动态几何不会无限增长”的实用检验。")
# 8.2 四档画质预设的帧时间 / frame times across the four presets
h2("8.2  性能")
body("下表是单次 View.frame() 调用的墙钟时间（渲染、雾、放大、HUD 与呈现），在开发机上取出生点视角、开启雾与双线性、40 帧的中位数。")
# 表 4：分辨率与三角形的伸缩关系 / table 4: preset scaling in pixels and triangles
table(
    ["预设", "内部缓冲", "帧时间中位数", "三角形数"],
    [["FAST", "528 × 330", "25.6 ms", "约 880"],
     ["BALANCED", "688 × 430", "31.0 ms", "约 900"],
     ["HIGH", "896 × 560", "39.9 ms", "约 980"],
     ["NATIVE", "1280 × 800", "54.0 ms", "约 980"]],
    [3.2, 4.2, 4.4, 4.4],
    "表 4  各画质预设。耗时与像素数大致成正比，这正是逐像素软件光栅器应有的表现。")
# 每像素 16 字节的缓冲开销估算 / 16 bytes per pixel of buffer memory
body("内存也是同样的规律：颜色缓冲是 float32 的 RGB（12 字节/像素），深度缓冲 float32（4 字节/像素），"
     "即 16 字节/像素的工作内存外加 3 字节/像素的上传缓冲。896 × 560 时工作缓冲 8.0 MB、上传表面 1.5 MB；内部高度翻倍，总量接近三倍。"
     "手册给出的 7 字节/像素假定颜色缓冲是 8 位，而本渲染器有意避开这一点：用 float32 计算光照与纹理乘积可以避免色带，"
     "雾混合也不会被二次量化。")
# 8.3 已知局限：平光、无 AA、透明、三角形预算等 / known limits: flat shading, no AA, transparency, triangle budget
h2("8.3  局限")
bullets([
    "逐面平坦着色：|没有逐像素法线、没有高光项，也没有投影阴影。接触阴影是预先压暗的圆盘，放在虫子、苹果与乌鸦下面。",
    "每像素一个采样：|没有抗锯齿，镜头运动时轮廓与细几何会闪烁。超采样是最直接的补救，代价是 2–4 倍。",
    "几何没有透明：|alpha 只存在于雾层和粒子里，因此窗与水都是不透明贴图，而不是混合表面。",
    "Python 限制了三角形预算：|每帧约 1000 个三角形、20–40 fps；即便有 numba 核，逐三角形的 Python 开销（剔除、裁剪、矩阵）"
    "在大墙面上仍然盖过逐像素开销。",
    "mip 链止于 16 × 16：|极端缩小时（俯视整座迷宫）仍会走样，表现为迷宫外草地上的条纹。",
    "正交模式关闭雾：|距离线索会退化成常量染色，因此正交视图被有意做得更“平”。",
])
# 8.4 针对课程反思题逐条作答 / answers to the course reflection questions
h2("8.4  反思题")
bullets([
    "把 440 × 275 的渲染结果放大，得不到 1120 × 700 的细节，因为那些信息从未被计算过：每个低分辨率像素只是一次深度测试的采样，"
    "带有它自己的着色、mip 层级与雾的 alpha，smoothscale 只能在采样之间插值。它无法凭空造出落在像素内部的边缘、"
    "被 mip 链平均掉的纹素，或墙面上的光照变化。",
    "颜色缓冲与 Z 缓冲必须一起改变尺寸，因为它们用同一个像素下标寻址：若其中一个更大，深度测试读取的世界点就与实际着色的片元不同，"
    "物体要么消失，要么遮挡本不该遮挡的东西。投影本身也依赖缓冲尺寸（f = Hr/2 / tan(FOVy/2)、cx = Wr/2），"
    "尺寸不匹配的缩放会改变“一列像素”的含义。",
    "smoothscale 用平滑滤波对整张表面重采样，因此放大后更柔和、避免了最近邻的块状观感，只要目标尺寸匹配还能保持长宽比。"
    "但它不会重新渲染、不会增加细节、不会消除源图的走样、不会更新 Z 缓冲，也不保证场景正确：它只是 2D 图像操作。"
    "放大之前画的文字同样会被重采样，所以 HUD 是在放大之后才画的。",
    "HIGH 可能比 NATIVE 更慢，因为 HIGH 多付出了把帧缓冲（以及雾层）放大到整窗的代价，而 NATIVE 不需要。窗口较小时，"
    "较小缓冲省下的光栅化时间会小于两次整窗重采样，权衡就反转了；本项目在 1280 × 800 下并未反转"
    "（HIGH 39.9 ms，NATIVE 54.0 ms），但机制正是那个交叉点。",
    "把窗口换成保存的 PNG 之后，渲染器、贴图、光照、雾、HUD 合成以及全部游戏逻辑都仍然工作——本报告的截图正是这么来的"
    "（--headless --shot）。输入处理、相机操作、窗口缩放、自适应画质计时与屏幕上的 FPS 显示则需要交互式窗口，在该模式下被跳过或桩化。",
])
# 8.5 个人贡献声明 / individual contribution statement
h2("8.5  个人贡献")
body("这是个人项目：设计、几何与光栅器代码、程序化贴图、玩法改造、测试以及本报告均由作者完成。原始 2D 游戏与项目手册由课程提供。")
# 8.6 外部库与素材来源 / external libraries and assets
h2("8.6  外部代码与素材")
body("没有使用任何外部模型、贴图或精灵。所有贴图与网格都由本项目自己的代码在运行时生成。使用的库为 pygame-ce（输入、窗口、表面、"
     "图像保存）、NumPy（缓冲与向量运算）和 numba（光栅器核的可选 JIT），均按其各自的开源许可使用；不涉及任何引擎、OpenGL "
     "或第三方渲染器。")

# 保存中文 DOCX 并打印段落/表格数量 / save the Chinese DOCX and report its size
doc.save("Worm_Garden_3D_Report_ZH.docx")
print("saved zh", len(doc.paragraphs), "paragraphs", len(doc.tables), "tables")

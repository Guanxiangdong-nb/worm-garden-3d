
# 生成报告用贴图合集与渲染管线示意图 / build the texture sheet and pipeline diagram
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from textures import make_all

# 输出目录与全部程序化贴图 / output directory and all procedural textures
out = "report_figs"
os.makedirs(out, exist_ok=True)
# 统一转成 uint8 数组，兼容 PIL 图像 / normalise to uint8 arrays, accepting PIL images
tex = {k: (np.asarray(v).clip(0, 255).astype(np.uint8) if not isinstance(v, Image.Image) else np.asarray(v))
       for k, v in make_all().items()}

# 优先 Arial 字体，失败则退回内置字体 / try Arial, fall back to the default font
try:
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
except Exception:
    font = ImageFont.load_default()
    small = font

# 贴图显示顺序与标签 / texture order and labels
order = [("grass", "grass / ground"), ("stone", "stone / walls"), ("moss", "moss"),
         ("dirt", "dirt"), ("water", "water"), ("checker", "checker"),
         ("wood", "wood")]
# 缩略图尺寸、间距与标签高度、列数 / thumbnail size, gaps, label height, columns
cell, gap, label = 256, 10, 26
cols = 4
# 4x2 的深色合集画布 / dark 4x2 collection canvas
sheet = Image.new("RGB", (cols * cell + (cols + 1) * gap,
                         2 * (cell + label) + 3 * gap), (24, 28, 26))
dr = ImageDraw.Draw(sheet)
# 逐格贴图、按需最近邻放大并标注名称 / paste each texture (nearest resize if needed) and label it
for i, (key, name) in enumerate(order):
    r, c = divmod(i, cols)
    arr = tex[key]
    src = Image.fromarray(arr)
    if src.size != (cell, cell):
        src = src.resize((cell, cell), Image.NEAREST)
    x = gap + c * (cell + gap)
    y = gap + r * (cell + label + gap)
    sheet.paste(src, (x, y))
    dr.text((x + 2, y + cell + 3), name, fill=(226, 232, 214), font=small)
sheet.save(os.path.join(out, "fig_textures.png"))

# 管线各阶段名称与框宽 / pipeline stage labels and box widths
stages = [
    ("world-space\nboxes / spheres", 210),
    ("4x4 view\nmatrix", 150),
    ("near-plane\nclip", 160),
    ("perspective\ndivide", 175),
    ("viewport\nclip (2-D)", 165),
    ("edge-function\nraster + z-test", 205),
    ("mip / bilinear\nUV, then fog", 195),
    ("smoothscale\n+ HUD", 160),
]
# 画布宽度按所有框与间距求和 / canvas width from box widths plus gaps
W = sum(w for _, w in stages) + 30 * (len(stages) - 1) + 40
H = 150
img = Image.new("RGB", (W, H), (250, 250, 248))
d = ImageDraw.Draw(img)
x = 20
# 逐阶段画圆角框、居中多行文字，再连箭头 / draw rounded boxes, centred text, then arrows
for text, w in stages:
    box_h = 76
    d.rounded_rectangle([x, 30, x + w, 30 + box_h], radius=9,
                        fill=(226, 238, 226), outline=(74, 122, 78), width=2)
    lines = text.split("\n")
    ty = 30 + box_h / 2 - (len(lines) * 15) / 2
    for ln in lines:
        tw = d.textlength(ln, font=small)
        d.text((x + w / 2 - tw / 2, ty), ln, fill=(32, 44, 34), font=small)
        ty += 15
    if x + w < W - 40:
        ax = x + w + 8
        d.line([ax, 68, ax + 14, 68], fill=(74, 122, 78), width=3)
        d.polygon([(ax + 14, 68), (ax + 6, 63), (ax + 6, 73)], fill=(74, 122, 78))
    x += w + 30
# 输出两张 PNG 并打印尺寸 / write both PNGs and print their sizes
img.save(os.path.join(out, "fig_pipeline.png"))
print("assets", sheet.size, img.size)

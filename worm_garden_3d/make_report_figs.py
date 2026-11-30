
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from textures import make_all

out = "report_figs"
os.makedirs(out, exist_ok=True)
tex = {k: (np.asarray(v).clip(0, 255).astype(np.uint8) if not isinstance(v, Image.Image) else np.asarray(v))
       for k, v in make_all().items()}

try:
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 17)
    small = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 15)
except Exception:
    font = ImageFont.load_default()
    small = font

order = [("grass", "grass / ground"), ("stone", "stone / walls"), ("moss", "moss"),
         ("dirt", "dirt"), ("water", "water"), ("checker", "checker"),
         ("wood", "wood")]
cell, gap, label = 256, 10, 26
cols = 4
sheet = Image.new("RGB", (cols * cell + (cols + 1) * gap,
                         2 * (cell + label) + 3 * gap), (24, 28, 26))
dr = ImageDraw.Draw(sheet)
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
W = sum(w for _, w in stages) + 30 * (len(stages) - 1) + 40
H = 150
img = Image.new("RGB", (W, H), (250, 250, 248))
d = ImageDraw.Draw(img)
x = 20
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
img.save(os.path.join(out, "fig_pipeline.png"))
print("assets", sheet.size, img.size)

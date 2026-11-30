"""Pillow-generated textures for the software renderer.

Every texture is produced procedurally at start-up (no binary assets needed),
converted to a float32 (H, W, 3) array in the 0..255 range, and sampled by
the rasteriser with nearest or bilinear filtering.

Seamless tiling: the low-frequency base is built from integer-frequency sine
waves, and elements that cross an edge are drawn again shifted by the texture
size, so the wrap-around shows no hard seam.
"""
# 纹理依赖：math、random、NumPy 与 Pillow / texture deps: math, random, NumPy, Pillow
from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw

# 默认贴图边长 256px / default texture size
TEX_SIZE = 256


# 边缘元素的环绕重复偏移 / wrap-around offsets for seamless edges
def _wrap_offsets(x, y, size, pad=10):
    """Return draw offsets that keep a small shape seamless at the edges."""
    xs = (0,)
    ys = (0,)
    # 靠边时额外平移一份副本 / add a shifted copy near the edge
    if x < pad:
        xs = (0, size)
    elif x > size - pad:
        xs = (0, -size)
    if y < pad:
        ys = (0, size)
    elif y > size - pad:
        ys = (0, -size)
    return [(dx, dy) for dx in xs for dy in ys]


# 整数频率正弦叠加的周期噪声 / seamless field from integer-frequency sines
def _periodic_noise(size, seed, octaves=4):
    """Seamless value field in 0..1 from integer-frequency sines."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size] / float(size) * (2.0 * math.pi)
    field = np.zeros((size, size), dtype=np.float32)
    # 逐层叠加：频率升、振幅降 / octaves: rising frequency, falling amplitude
    for octave in range(octaves):
        kx, ky = rng.integers(1 + octave * 2, 3 + octave * 3, 2)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        amp = 1.0 / (1.0 + octave * 1.1)
        field += amp * np.sin(kx * xx + ky * yy + phase)
    # 归一化到 0..1 / rescale to 0..1
    field -= field.min()
    span = max(1e-6, float(field.max()))
    return field / span


# PIL 图转 float32 RGB 数组 / PIL image to float32 RGB array
def _arr(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"), dtype=np.float32)


# ------------------------------------------------------------------ 草地 / grass
# 草地：噪声底色 + 草叶 + 小花 / grass: noise base, blades and flowers
def make_grass(size=TEX_SIZE, seed=12) -> np.ndarray:
    rng = random.Random(seed)
    # 细纹理与宽纹理混合 / blend fine and broad noise
    fine = _periodic_noise(size, seed + 3, octaves=3)
    broad = _periodic_noise(size, seed, octaves=5)
    n = 0.62 * fine + 0.38 * broad
    # 噪声调制出深浅绿色 / noise tints the green channels
    base = np.empty((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 32.0 + n * 34.0
    base[:, :, 1] = 80.0 + n * 50.0
    base[:, :, 2] = 36.0 + n * 32.0
    # 逐像素噪点避免特写像平涂 / per-pixel speckle keeps close-ups from looking like flat gradients
    speckle = np.random.default_rng(seed + 11).integers(-7, 8, (size, size, 1))
    base += speckle
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    tones = [(30, 78, 34), (46, 98, 44), (62, 120, 56), (82, 142, 66),
             (104, 160, 78), (126, 176, 92)]
    # 随机撒草叶，带倾斜与亮尖 / scatter blades with lean and bright tip
    for _ in range(6500):
        x, y = rng.randrange(size), rng.randrange(size)
        h = rng.randint(4, 11)
        lean = rng.randint(-2, 2)
        tone = rng.choice(tones)
        for dx, dy in _wrap_offsets(x, y, size, pad=12):
            draw.line((x + dx, y + dy, x + lean + dx, y - h + dy),
                      fill=tone, width=1)
        # 亮色叶尖受光 / lighter tip catches the light
        if rng.random() < 0.45:
            tip = (min(255, tone[0] + 34), min(255, tone[1] + 30),
                   min(255, tone[2] + 26))
            for dx, dy in _wrap_offsets(x, y, size, pad=12):
                draw.point((x + lean + dx, y - h + dy), fill=tip)

    flower_cols = [(240, 226, 118), (248, 246, 236), (238, 152, 200),
                   (176, 206, 246), (250, 198, 92)]
    # 小花：十字点阵加花心 / tiny flowers as a cross plus centre
    for _ in range(110):
        x, y = rng.randrange(3, size - 3), rng.randrange(3, size - 3)
        colour = rng.choice(flower_cols)
        centre = (186, 142, 58) if colour[0] > 235 else (236, 218, 120)
        for dx, dy in _wrap_offsets(x, y, size, pad=8):
            for ox, oy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                draw.point((x + ox + dx, y + oy + dy), fill=colour)
            draw.point((x + dx, y + dy), fill=centre)

    # 零星小石子 / scattered pebbles
    for _ in range(120):
        x, y = rng.randrange(4, size - 4), rng.randrange(4, size - 4)
        r = rng.randint(1, 3)
        shade = rng.randint(104, 140)
        for dx, dy in _wrap_offsets(x, y, size, pad=8):
            draw.ellipse((x - r + dx, y - r + dy, x + r + dx, y + r + dy),
                         fill=(shade, shade - 4, shade - 16))
    return _arr(img)


# ------------------------------------------------------------------ 石块 / stone
# 石墙：错缝砖块与倒角明暗 / stone bricks in staggered courses
def make_stone(size=TEX_SIZE, seed=7) -> np.ndarray:
    rng = random.Random(seed)
    # 石灰底加噪声颗粒 / grey base with noise grain
    grain = _periodic_noise(size, seed + 2, octaves=4)
    base = np.empty((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 112.0 + grain * 30.0
    base[:, :, 1] = 114.0 + grain * 30.0
    base[:, :, 2] = 110.0 + grain * 28.0
    base += np.random.default_rng(seed + 5).integers(-8, 9, (size, size, 1))
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)

    # 砖层高 16、砖宽 32 / course height 16, brick width 32
    course = 16
    width = 32
    rows = size // course
    # 逐层铺砖，奇数层错半砖 / lay courses, offset every other row
    for row in range(rows):
        y0 = row * course
        offset = (width // 2) if row % 2 else 0
        for col in range(-1, size // width + 1):
            x0 = col * width + offset
            tone = rng.randint(-20, 18)
            colr = (max(0, min(255, 132 + tone)),
                    max(0, min(255, 133 + tone)),
                    max(0, min(255, 128 + tone)))
            x1 = x0 + width - 2
            y1 = y0 + course - 2
            draw.rectangle((x0 + 1, y0 + 1, x1, y1), fill=colr)
            # 上亮下暗的倒角 / light top edge, dark bottom edge
            draw.line((x0 + 1, y0 + 1, x1 - 1, y0 + 1),
                      fill=(colr[0] + 24, colr[1] + 24, colr[2] + 22))
            draw.line((x0 + 1, y1, x1, y1),
                      fill=(colr[0] - 28, colr[1] - 28, colr[2] - 26))
            draw.line((x0 + 1, y0 + 2, x0 + 1, y1 - 1),
                      fill=(colr[0] + 10, colr[1] + 10, colr[2] + 8))
            draw.line((x1, y0 + 2, x1, y1 - 1),
                      fill=(colr[0] - 18, colr[1] - 18, colr[2] - 16))
            # 部分砖块点蚀并带细裂纹 / pitting and a hairline crack on some blocks
            for _ in range(10):
                px = rng.randint(x0 + 2, x1 - 2)
                py = rng.randint(y0 + 2, y1 - 2)
                v = rng.randint(-16, 12)
                draw.point((px, py), fill=(max(0, colr[0] + v),
                                           max(0, colr[1] + v),
                                           max(0, colr[2] + v)))
            if rng.random() < 0.22:
                px = rng.randint(x0 + 3, x1 - 4)
                py = rng.randint(y0 + 3, y1 - 4)
                for step in range(rng.randint(3, 7)):
                    draw.point((px + step, py + (step % 2)), fill=(92, 94, 90))

    # 底部与部分灰缝积苔藓 / moss gathers along the bottom edge and in a few mortar joints
    for _ in range(150):
        x = rng.randrange(size)
        y = size - rng.randint(0, 34)
        rx = rng.randint(2, 7)
        ry = rng.randint(2, 5)
        shade = rng.choice([(46, 92, 44), (56, 104, 50), (38, 78, 38)])
        draw.ellipse((x, y, x + rx, y + ry), fill=shade)
    # 灰缝处再点少量苔藓 / a few moss dots along the mortar joints
    for _ in range(60):
        x = rng.randrange(size)
        y = rng.randrange(0, size, course) + rng.choice([-1, 0, 1])
        draw.ellipse((x, y, x + rng.randint(1, 4), y + 1),
                     fill=(52, 98, 46))
    return _arr(img)


# ------------------------------------------------------------------ 苔藓顶面 / moss top
# 苔藓顶面：细密绿色噪点 / mossy top: fine green speckle
def make_moss(size=TEX_SIZE, seed=21) -> np.ndarray:
    rng = random.Random(seed)
    n = _periodic_noise(size, seed, octaves=5)
    base = np.empty((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 56.0 + n * 30.0
    base[:, :, 1] = 100.0 + n * 58.0
    base[:, :, 2] = 50.0 + n * 28.0
    base += np.random.default_rng(seed + 2).integers(-6, 7, (size, size, 1))
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    tones = [(40, 82, 40), (66, 122, 56), (88, 148, 72), (32, 68, 34),
             (108, 166, 84)]
    # 随机点撒苔藓色块 / scatter moss dots
    for _ in range(4200):
        x, y = rng.randrange(size), rng.randrange(size)
        tone = rng.choice(tones)
        for dx, dy in _wrap_offsets(x, y, size, pad=4):
            draw.point((x + dx, y + dy), fill=tone)
    return _arr(img)


# ------------------------------------------------------------------ 泥地 / dirt
# 泥地：噪声底加颗粒与小石 / dirt: noisy base with grain and pebbles
def make_dirt(size=TEX_SIZE, seed=4) -> np.ndarray:
    rng = random.Random(seed)
    n = _periodic_noise(size, seed, octaves=4)
    base = np.empty((size, size, 3), dtype=np.float32)
    base[:, :, 0] = 124.0 + n * 28.0
    base[:, :, 1] = 94.0 + n * 24.0
    base[:, :, 2] = 64.0 + n * 20.0
    base += np.random.default_rng(seed + 1).integers(-10, 11, (size, size, 1))
    img = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    # 逐点加随机明暗扰动 / per-pixel brightness jitter
    for _ in range(3200):
        x, y = rng.randrange(size), rng.randrange(size)
        v = rng.randint(-26, 26)
        px = img.getpixel((x, y))
        draw.point((x, y), fill=(max(0, min(255, px[0] + v)),
                                 max(0, min(255, px[1] + v)),
                                 max(0, min(255, px[2] + v))))
    # 小石子 / small pebbles
    for _ in range(90):
        x, y = rng.randrange(3, size - 3), rng.randrange(3, size - 3)
        r = rng.randint(1, 3)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(126, 120, 104))
    return _arr(img)


# ------------------------------------------------------------------ 水面 / water
# 水面：正弦波纹与焦散高光 / water ripples with caustic highlights
def make_water(size=TEX_SIZE, seed=9) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    t = xx / size * 2 * math.pi
    s = yy / size * 2 * math.pi
    # 多频正弦叠加出波纹 / multi-frequency sine ripples
    ripple = (np.sin(t * 3 + s * 2) + np.sin(t * 5 - s * 4 + 1.3) +
              0.6 * np.sin(t * 9 + s * 7 + 0.4))
    n = (ripple / 2.6 + 1.0) * 0.5
    arr = np.zeros((size, size, 3), dtype=np.float32)
    arr[:, :, 0] = 14 + n * 36
    arr[:, :, 1] = 76 + n * 70
    arr[:, :, 2] = 124 + n * 78
    # 焦散高光 / caustic highlights
    hi = (np.sin(t * 7 + s * 3) > 0.86)
    arr[hi] = arr[hi] + np.array([64, 76, 60], dtype=np.float32)
    return arr.clip(0, 255)


# ------------------------------------------------------------------ 棋盘格 / checker
# 棋盘格：8px 单元黑白交替 / checkerboard of alternating 8px cells
def make_checker(size=64, seed=1) -> np.ndarray:
    arr = np.zeros((size, size, 3), dtype=np.float32)
    cell = 8  # 单元边长 / cell size
    for y in range(0, size, cell):
        for x in range(0, size, cell):
            if ((x // cell) + (y // cell)) % 2 == 0:
                arr[y:y + cell, x:x + cell] = (238, 238, 232)
            else:
                arr[y:y + cell, x:x + cell] = (26, 28, 30)
    return arr


# ------------------------------------------------------------------ 木纹 / wood
# 木纹：正弦条纹产生年轮 / wood grain from sine stripes
def make_wood(size=64, seed=3) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    # 纵向条纹并轻微摆动 / vertical stripes with a slight wave
    grain = (np.sin(yy * 1.4 + np.sin(xx * 0.13) * 3.0) * 10)
    arr = np.zeros((size, size, 3), dtype=np.float32)
    arr[:, :, 0] = 120 + grain
    arr[:, :, 1] = 82 + grain * 0.8
    arr[:, :, 2] = 46 + grain * 0.5
    return arr.clip(0, 255)


# 贴图名到槽位 id / texture name to slot id
TEX_IDS = {"grass": 0, "stone": 1, "moss": 2, "dirt": 3,
           "water": 4, "checker": 5, "wood": 6}


# 生成全部贴图字典 / build the full texture dictionary
def make_all(quality_hint: int = 1) -> dict:
    """Build the texture atlas used by the renderer."""
    return {
        "grass": make_grass(),
        "stone": make_stone(),
        "moss": make_moss(),
        "dirt": make_dirt(),
        "water": make_water(),
        "checker": make_checker(),
        "wood": make_wood(),
    }

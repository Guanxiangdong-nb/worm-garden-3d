"""Pygame screen-space UI: HUD, minimap, help overlay, messages.

The HUD is drawn after the 3D image has been scaled to the window, so text
stays crisp and never rotates with the camera.
"""
# UI 依赖：math、pygame 与 config / UI deps: math, pygame, config
from __future__ import annotations

import math

import pygame

import config


FONT_CANDIDATES = ("segoeui,trebuchetms,arial", "segoeui", "arial", "dejavusans")


# 按候选列表加载系统字体 / load a system font from candidates
def load_font(size, bold=False):
    for name in FONT_CANDIDATES:
        try:
            f = pygame.font.SysFont(name, size, bold=bold)
            if f:
                return f
        except Exception:
            continue
    # 全部失败时退回默认字体 / fall back to the default font
    return pygame.font.Font(None, size)


# 画半透明圆角面板 / draw a translucent rounded panel
def panel(surface, rect, colour=(12, 26, 22), alpha=170, radius=10):
    s = pygame.Surface((rect[2], rect[3]), pygame.SRCALPHA)
    pygame.draw.rect(s, (*colour, alpha), (0, 0, rect[2], rect[3]),
                     border_radius=radius)
    pygame.draw.rect(s, (120, 210, 150, 90), (0, 0, rect[2], rect[3]),
                     1, border_radius=radius)
    surface.blit(s, (rect[0], rect[1]))


# 画带阴影的文字 / draw text with a drop shadow
def text(surface, font, string, pos, colour=(240, 250, 240), shadow=True):
    if shadow:
        surface.blit(font.render(string, True, (8, 16, 12)), (pos[0] + 2, pos[1] + 2))
    surface.blit(font.render(string, True, colour), pos)


# 画双瓣红心生命图标 / draw a two-lobe heart for life pips
def heart(surface, cx, cy, r, colour):
    """Small two-lobe heart used for the life pips."""
    pygame.draw.circle(surface, colour, (int(cx - r * 0.45), int(cy - r * 0.30)),
                       int(r * 0.62))
    pygame.draw.circle(surface, colour, (int(cx + r * 0.45), int(cy - r * 0.30)),
                       int(r * 0.62))
    pygame.draw.polygon(surface, colour, [
        (cx - r * 1.02, cy - r * 0.06),
        (cx + r * 1.02, cy - r * 0.06),
        (cx, cy + r * 1.02)])


# HUD 状态：字体、小地图缓存与开关 / HUD state: fonts, minimap cache, toggles
class Hud:
    # 预载各字号字体与开关 / preload fonts at each size and flags
    def __init__(self, game):
        self.f = load_font(22)
        self.f_small = load_font(16)
        self.f_big = load_font(30, bold=True)
        self.f_title = load_font(38, bold=True)
        self.minimap = None
        self.minimap_key = None
        self.minimap_on = True
        self.help_on = False
        self._game_ref = game

    # ------------------------------------------------------------- 小地图 / minimap
    # 把迷宫墙体预渲染成小地图表面 / pre-render maze walls into a minimap
    def _build_minimap(self, game, cell=8):
        w = game.cols * cell + 8
        h = game.rows * cell + 8
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        surf.fill((10, 20, 16, 205))
        pygame.draw.rect(surf, (90, 160, 110, 160), (0, 0, w, h), 2, border_radius=6)
        # 逐格画北墙与西墙 / draw north and west walls per cell
        for r in range(game.rows):
            for c in range(game.cols):
                walls = game.maze.grid[r][c]
                x0, y0 = 4 + c * cell, 4 + r * cell
                if walls["N"]:
                    pygame.draw.line(surf, (168, 196, 172), (x0, y0), (x0 + cell, y0), 2)
                if walls["W"]:
                    pygame.draw.line(surf, (168, 196, 172), (x0, y0), (x0, y0 + cell), 2)
                if c == game.cols - 1 and walls["E"]:
                    pygame.draw.line(surf, (168, 196, 172), (x0 + cell, y0), (x0 + cell, y0 + cell), 2)
                if r == game.rows - 1 and walls["S"]:
                    pygame.draw.line(surf, (168, 196, 172), (x0, y0 + cell), (x0 + cell, y0 + cell), 2)
        # 标出起点圆点与终点方块 / mark start dot and finish square
        sc = game.start_cell
        pygame.draw.circle(surf, (60, 230, 110), (4 + sc[0] * cell + cell // 2,
                                                  4 + sc[1] * cell + cell // 2), 4)
        fc = game.finish_cell
        pygame.draw.rect(surf, (250, 220, 110), (4 + fc[0] * cell + 1,
                                                 4 + fc[1] * cell + 1, cell - 2, cell - 2))
        return surf

    # 画小地图缓存与动态标记 / draw minimap cache and live markers
    def draw_minimap(self, surface, game, info, cell=8):
        key = (game.level, id(game.maze))
        if self.minimap_key != key:
            self.minimap = self._build_minimap(game, cell)
            self.minimap_key = key
        # 固定在右上角并留边距 / anchor at the top right with margin
        w = self.minimap.get_width()
        h = self.minimap.get_height()
        x = surface.get_width() - w - 16
        y = 84
        surface.blit(self.minimap, (x, y))
        # 动态标记 / dynamic markers
        def to_px(wx, wz):
            return (x + 4 + (wx / config.CELL) * cell,
                    y + 4 + (wz / config.CELL) * cell)
        # 苹果与鸟的实时位置 / live positions of apples and birds
        for a in game.apples:
            if a["collected"]:
                continue
            col = (250, 200, 40) if a["kind"] == "gold" else (240, 70, 80)
            px, py = to_px(a["x"], a["z"])
            pygame.draw.circle(surface, col, (int(px), int(py)), 4)
        for b in game.birds:
            px, py = to_px(b["x"], b["z"])
            pygame.draw.circle(surface, (20, 20, 24), (int(px), int(py)), 3)
        # 玩家箭头随朝向旋转 / player arrow follows yaw
        p = game.player
        px, py = to_px(p["x"], p["z"])
        ang = p["yaw"]
        tip = (px + math.sin(ang) * 9, py - math.cos(ang) * 9)
        left = (px + math.sin(ang + 2.5) * 7, py - math.cos(ang + 2.5) * 7)
        right = (px + math.sin(ang - 2.5) * 7, py - math.cos(ang - 2.5) * 7)
        pygame.draw.polygon(surface, (120, 255, 120), (tip, left, right))
        pygame.draw.polygon(surface, (10, 40, 14), (tip, left, right), 1)
        text(surface, self.f_small, "TAB  minimap", (x, y + h + 4), (170, 200, 175))

    # ------------------------------------------------------------- 主 HUD / main HUD
    # 绘制完整 HUD：顶栏、提示、准星与特效 / draw full HUD: bar, hints, crosshair
    def draw(self, surface, game, info):
        w, h = surface.get_size()
        # 顶栏 / top bar
        panel(surface, (12, 10, w - 24, 60))
        text(surface, self.f_big, "LEVEL %d" % game.level, (26, 22), (200, 250, 205))
        text(surface, self.f, "SCORE", (176, 18), (180, 210, 185))
        text(surface, self.f_big, "%05d" % game.score, (176, 36), (255, 220, 110))
        text(surface, self.f, "APPLES", (300, 18), (180, 210, 185))
        for i in range(config.TOTAL_MEDALS):
            col = (245, 90, 90) if i < game.collected else (78, 96, 82)
            cx = 318 + i * 24
            pygame.draw.circle(surface, col, (cx, 46), 9)
            pygame.draw.circle(surface, (30, 20, 20), (cx, 46), 9, 1)
            pygame.draw.circle(surface, (255, 255, 255), (cx - 3, 42), 2)
        # 奖章进度与生命红心 / medal progress and life hearts
        text(surface, self.f, "LIVES", (404, 18), (180, 210, 185))
        for i in range(config.START_LIVES):
            col = (248, 92, 100) if i < game.lives else (72, 88, 76)
            heart(surface, 412 + i * 22, 46, 9, col)
        text(surface, self.f, "TIME  %.1fs" % game.level_time, (494, 30), (225, 240, 225))

        # 右侧调试统计 / right-side debug stats
        stats = ("FPS %3d   render %5.1f ms   tris %4d   res %dx%d" %
                 (info["fps"], info["ms"], info["tris"], info["rw"], info["rh"]))
        text(surface, self.f_small, stats, (640, 14), (188, 216, 190))
        # 模式、相机与画质等运行状态 / runtime state: mode, camera, quality
        mode = ("PERSPECTIVE" if info["perspective"] else "ORTHOGRAPHIC")
        line2 = "%s   camera %s   quality %s%s" % (
            mode, info["camera_mode"], info["quality"],
            "  AUTO" if info.get("auto") else "")
        text(surface, self.f_small, line2, (640, 34), (150, 200, 170))
        flags = []
        flags.append("fog" if info["fog"] else "fog off")
        flags.append("bilinear" if info["bilinear"] else "nearest")
        if info["wireframe"]:
            flags.append("WIREFRAME")
        if info["depth_view"]:
            flags.append("DEPTH")
        text(surface, self.f_small, "  |  ".join(flags), (640, 52), (130, 180, 150))

        # 消息提示 / message
        if game.message_timer > 0 and game.message:
            # 消息框随剩余时间淡出 / message box fades with the remaining time
            alpha = min(1.0, game.message_timer * 2.0)
            # 居中渲染消息文本 / render the message text centered
            msg = self.f_big.render(game.message, True, (255, 255, 235))
            pad = 18
            bw = msg.get_width() + pad * 2
            bh = msg.get_height() + pad
            bx = (w - bw) // 2
            by = 92
            s = pygame.Surface((bw, bh), pygame.SRCALPHA)
            s.fill((10, 24, 18, int(190 * alpha)))
            pygame.draw.rect(s, (120, 220, 150, int(150 * alpha)), (0, 0, bw, bh), 2,
                             border_radius=12)
            surface.blit(s, (bx, by))
            msg.set_alpha(int(255 * alpha))
            surface.blit(msg, (bx + pad, by + pad // 2))

        # 准星（便于第一人称瞄准） / crosshair (helps first-person aiming)
        if info.get("first_person"):
            cx, cy = w // 2, h // 2
            pygame.draw.circle(surface, (240, 250, 235), (cx, cy), 4, 1)
            pygame.draw.line(surface, (240, 250, 235), (cx - 9, cy), (cx - 5, cy), 1)
            pygame.draw.line(surface, (240, 250, 235), (cx + 5, cy), (cx + 9, cy), 1)
            pygame.draw.line(surface, (240, 250, 235), (cx, cy - 9), (cx, cy - 5), 1)
            pygame.draw.line(surface, (240, 250, 235), (cx, cy + 5), (cx, cy + 9), 1)

        # 可选小地图 / optional minimap
        if self.minimap_on:
            self.draw_minimap(surface, game, info)

        # 底部提示栏 / bottom hint bar
        hint = ("W/S forward/back   A/D left/right   MOUSE look   WHEEL zoom   "
                "SPACE jump   TAB minimap   H help   ESC quit")
        text(surface, self.f_small, hint, (20, h - 26), (196, 224, 200))

        if self.help_on:
            self.draw_help(surface)

        # 受伤时的红色闪光 / red flash when hurt
        if game.flash > 0:
            a = int(120 * (game.flash / config.RESPAWN_FLASH))
            s = pygame.Surface((w, h), pygame.SRCALPHA)
            s.fill((150, 20, 20, a))
            surface.blit(s, (0, 0))

    # 画帮助层：按键说明列表 / draw the help overlay with the control list
    def draw_help(self, surface):
        w, h = surface.get_size()
        # 逐条列出按键说明 / list each key binding
        lines = [
            ("CONTROLS", self.f_big, (255, 240, 160)),
            ("W / Up            move toward camera-facing direction", self.f, None),
            ("S / Down          move opposite the camera", self.f, None),
            ("A / Left          move left relative to the camera", self.f, None),
            ("D / Right         move right relative to the camera", self.f, None),
            ("Mouse             look around; W/S follow horizontal view", self.f, None),
            ("Mouse wheel       zoom / orthographic scale", self.f, None),
            ("Space             jump (real gravity, 0.51 units high)", self.f, None),
            ("1 / 2 / 3         follow / top-down / first-person camera", self.f, None),
            ("P                 perspective <-> orthographic", self.f, None),
            ("T                 bilinear <-> nearest texture filter", self.f, None),
            ("F                 fog on / off", self.f, None),
            # 调试视图、画质与输入开关 / debug views, quality and input toggles
            ("F1 / F3           wireframe / depth-buffer debug view", self.f, None),
            ("F5                quality preset (FAST..NATIVE)", self.f, None),
            ("F2                save screenshot", self.f, None),
            ("Left click / F    launch a 3D firework at the ground", self.f, None),
            ("R                 restart run      TAB minimap      M mouse grab", self.f, None),
            ("H or ESC         close this help", self.f, None),
        ]
        # 计算居中面板尺寸 / compute the centered panel size
        pad = 22
        line_h = 30
        bw = 760
        bh = pad * 2 + line_h * len(lines)
        bx = (w - bw) // 2
        by = max(80, (h - bh) // 2)
        s = pygame.Surface((bw, bh), pygame.SRCALPHA)
        s.fill((8, 22, 16, 225))
        pygame.draw.rect(s, (120, 220, 150), (0, 0, bw, bh), 2, border_radius=14)
        surface.blit(s, (bx, by))
        # 逐行输出说明文字 / print each help line
        y = by + pad
        for (string, font, colour) in lines:
            text(surface, font, string, (bx + pad, y),
                 colour or (225, 240, 225))
            y += line_h

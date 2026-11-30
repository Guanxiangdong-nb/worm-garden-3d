"""The original maze topology, reused in 3D.

generate_maze() is a direct port of the supplied 2D source (depth-first
recursive backtracking over N/E/S/W wall flags).  Only the presentation
changes: cell (col, row) becomes the world position (col + 0.5, h, row + 0.5).
"""
from __future__ import annotations

import random
import numpy as np

from config import WALL_H, WALL_T

# 四邻方向：偏移量与对向 / four neighbours: offset and opposite
DIRECTIONS = {
    "N": (0, -1, "S"),
    "E": (1, 0, "W"),
    "S": (0, 1, "N"),
    "W": (-1, 0, "E"),
}


# 单元格中心的世界坐标（X 东、Y 上、Z 南）/ world-space cell centre
def cell_center_3d(col: int, row: int, height: float = 0.0) -> np.ndarray:
    """World-space centre of a maze cell (X = east, Y = up, Z = south)."""
    return np.array([col + 0.5, height, row + 0.5], dtype=np.float64)


# 迷宫拓扑：墙标记、3D 墙体盒与碰撞 AABB / maze topology, wall boxes and AABBs
class Maze:
    """Wall flags + derived 3D boxes + collision AABBs."""

    def __init__(self, cols: int, rows: int, start_cell, finish_cell, rng: random.Random):
        self.cols = cols
        self.rows = rows
        self.start_cell = start_cell
        self.finish_cell = finish_cell
        self.rng = rng
        # 生成拓扑后派生墙体盒 / build topology, then derive wall boxes
        self.grid = self._generate()
        self.wall_boxes = build_wall_boxes(self.grid, cols, rows)
        # 预取 AABB 数组供碰撞检测 / precompute AABBs for collision
        self.box_min = np.array([b[0] for b in self.wall_boxes], dtype=np.float64)
        self.box_max = np.array([b[1] for b in self.wall_boxes], dtype=np.float64)

    # ------------------------------------------------------------- 迷宫生成 / generation
    # 深度优先递归回溯生成完美迷宫 / DFS recursive backtracking spanning tree
    def _generate(self):
        cols, rows = self.cols, self.rows
        # 每格初始四面筑墙 / all four walls up at start
        grid = [[{"N": True, "E": True, "S": True, "W": True, "visited": False}
                 for _ in range(cols)] for _ in range(rows)]
        sx, sy = self.start_cell
        grid[sy][sx]["visited"] = True
        # 让起点开口直通东侧迷宫 / Make the opening from the checkerboard start point lead directly
        # 从该邻居起 DFS，其余格仍 / east into the maze. Seed DFS at that neighbour so all other cells
        # 由生成树连通 / still connect through a spanning tree.
        # 从起点东邻开搜，保证入口直通 / seed DFS at east neighbour of start
        if sx + 1 < cols:
            grid[sy][sx]["E"] = False
            grid[sy][sx + 1]["W"] = False
            grid[sy][sx + 1]["visited"] = True
            stack = [(sx + 1, sy)]
        else:
            stack = [(sx, sy)]
        while stack:
            x, y = stack[-1]
            neighbours = []
            for direction, (dx, dy, opposite) in DIRECTIONS.items():
                nx, ny = x + dx, y + dy
                if 0 <= nx < cols and 0 <= ny < rows and not grid[ny][nx]["visited"]:
                    neighbours.append((nx, ny, direction, opposite))
            # 随机挑未访问邻居打通墙 / carve a random unvisited neighbour
            if neighbours:
                nx, ny, direction, opposite = self.rng.choice(neighbours)
                grid[y][x][direction] = False
                grid[ny][nx][opposite] = False
                grid[ny][nx]["visited"] = True
                stack.append((nx, ny))
            else:
                stack.pop()
        # 打开入口与出口 / open entrance and exit
        # 入口在起点西侧，出口在终点东侧 / entrance (west of the start) and exit (east of the finish)
        fx, fy = self.finish_cell
        grid[sy][sx]["W"] = False
        grid[fy][fx]["E"] = False
        return grid

    # ------------------------------------------------------------- 查询 / queries
    # 读取单元格的四面墙标记 / wall flags of one cell
    def walls(self, col, row):
        return self.grid[row][col]

    # 返回无墙相隔且合法的邻居 / walkable neighbours across open walls
    def available_neighbours(self, cell):
        col, row = cell
        out = []
        for side, (dx, dy, _opp) in DIRECTIONS.items():
            if self.grid[row][col][side]:
                continue
            nx, ny = col + dx, row + dy
            if 0 <= nx < self.cols and 0 <= ny < self.rows:
                out.append((nx, ny))
        return out

    # 坐标是否落在网格内 / whether the cell lies inside the grid
    def is_walkable(self, col, row):
        return 0 <= col < self.cols and 0 <= row < self.rows


# 把墙标记合并成长条盒，减少三角形 / merge wall flags into long prisms
def build_wall_boxes(grid, cols, rows):
    """Return a list of ((min_x, min_y, min_z), (max_x, max_y, max_z)).

    Follows the source get_wall_rectangles() (N and W walls of every cell plus
    the E boundary of the last column and the S boundary of the last row), but
    merges collinear neighbour segments into one long prism.  The union is
    identical, so collision is unchanged, while the triangle count drops a lot.
    Walls extend half a thickness past the cell edge so corners close.
    """
    half = WALL_T * 0.5  # 半墙厚 / half wall thickness
    boxes = []

    # 水平墙段，两端各外伸半厚补角 / horizontal segment with half-thickness overhang
    def add_horizontal(x_from, x_to, z, sx_extra=0.0):
        cx = (x_from + x_to) * 0.5
        sx = (x_to - x_from) + WALL_T + sx_extra
        boxes.append(((cx - sx * 0.5, 0.0, z - WALL_T * 0.5),
                      (cx + sx * 0.5, WALL_H, z + WALL_T * 0.5)))

    # 垂直墙段，两端各外伸半厚补角 / vertical segment with half-thickness overhang
    def add_vertical(x, z_from, z_to):
        cz = (z_from + z_to) * 0.5
        sz = (z_to - z_from) + WALL_T
        boxes.append(((x - WALL_T * 0.5, 0.0, cz - sz * 0.5),
                      (x + WALL_T * 0.5, WALL_H, cz + sz * 0.5)))

    # 水平墙：每格 N 墙，末行补 S 墙 / N wall per cell, S wall on the last row
    # 水平墙：每格 N 墙，末行加 S 墙 / horizontal walls: N wall of every cell (z = row), S wall of the last row
    for row in range(rows + 1):
        col = 0
        while col < cols:
            if row < rows:
                has = grid[row][col]["N"]
            else:
                has = grid[rows - 1][col]["S"]
            if not has:
                col += 1
                continue
            start = col
            # 向后延伸连续墙段 / extend while the next cell also has a wall
            while col + 1 < cols:
                nxt = grid[row][col + 1]["N"] if row < rows else grid[rows - 1][col + 1]["S"]
                if not nxt:
                    break
                col += 1
            add_horizontal(float(start), float(col + 1), float(row))
            col += 1

    # 垂直墙：每格 W 墙，末列补 E 墙 / W wall per cell, E wall on the last column
    # 垂直墙：每格 W 墙，末列加 E 墙 / vertical walls: W wall of every cell (x = col), E wall of the last column
    for col in range(cols + 1):
        row = 0
        while row < rows:
            if col < cols:
                has = grid[row][col]["W"]
            else:
                has = grid[row][cols - 1]["E"]
            if not has:
                row += 1
                continue
            start = row
            # 向后延伸连续墙段 / extend while the next cell also has a wall
            while row + 1 < rows:
                nxt = grid[row + 1][col]["W"] if col < cols else grid[row + 1][cols - 1]["E"]
                if not nxt:
                    break
                row += 1
            add_vertical(float(col), float(start), float(row + 1))
            row += 1
    return boxes

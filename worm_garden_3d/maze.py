"""The original maze topology, reused in 3D.

generate_maze() is a direct port of the supplied 2D source (depth-first
recursive backtracking over N/E/S/W wall flags).  Only the presentation
changes: cell (col, row) becomes the world position (col + 0.5, h, row + 0.5).
"""
from __future__ import annotations

import random
import numpy as np

from config import WALL_H, WALL_T

DIRECTIONS = {
    "N": (0, -1, "S"),
    "E": (1, 0, "W"),
    "S": (0, 1, "N"),
    "W": (-1, 0, "E"),
}


def cell_center_3d(col: int, row: int, height: float = 0.0) -> np.ndarray:
    """World-space centre of a maze cell (X = east, Y = up, Z = south)."""
    return np.array([col + 0.5, height, row + 0.5], dtype=np.float64)


class Maze:
    """Wall flags + derived 3D boxes + collision AABBs."""

    def __init__(self, cols: int, rows: int, start_cell, finish_cell, rng: random.Random):
        self.cols = cols
        self.rows = rows
        self.start_cell = start_cell
        self.finish_cell = finish_cell
        self.rng = rng
        self.grid = self._generate()
        self.wall_boxes = build_wall_boxes(self.grid, cols, rows)
        self.box_min = np.array([b[0] for b in self.wall_boxes], dtype=np.float64)
        self.box_max = np.array([b[1] for b in self.wall_boxes], dtype=np.float64)

    # ------------------------------------------------------------- generation
    def _generate(self):
        cols, rows = self.cols, self.rows
        grid = [[{"N": True, "E": True, "S": True, "W": True, "visited": False}
                 for _ in range(cols)] for _ in range(rows)]
        sx, sy = self.start_cell
        grid[sy][sx]["visited"] = True
        # Make the opening from the checkerboard start point lead directly
        # east into the maze. Seed DFS at that neighbour so all other cells
        # still connect through a spanning tree.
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
            if neighbours:
                nx, ny, direction, opposite = self.rng.choice(neighbours)
                grid[y][x][direction] = False
                grid[ny][nx][opposite] = False
                grid[ny][nx]["visited"] = True
                stack.append((nx, ny))
            else:
                stack.pop()
        # entrance (west of the start) and exit (east of the finish)
        fx, fy = self.finish_cell
        grid[sy][sx]["W"] = False
        grid[fy][fx]["E"] = False
        return grid

    # ------------------------------------------------------------- queries
    def walls(self, col, row):
        return self.grid[row][col]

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

    def is_walkable(self, col, row):
        return 0 <= col < self.cols and 0 <= row < self.rows


def build_wall_boxes(grid, cols, rows):
    """Return a list of ((min_x, min_y, min_z), (max_x, max_y, max_z)).

    Follows the source get_wall_rectangles() (N and W walls of every cell plus
    the E boundary of the last column and the S boundary of the last row), but
    merges collinear neighbour segments into one long prism.  The union is
    identical, so collision is unchanged, while the triangle count drops a lot.
    Walls extend half a thickness past the cell edge so corners close.
    """
    half = WALL_T * 0.5
    boxes = []

    def add_horizontal(x_from, x_to, z, sx_extra=0.0):
        cx = (x_from + x_to) * 0.5
        sx = (x_to - x_from) + WALL_T + sx_extra
        boxes.append(((cx - sx * 0.5, 0.0, z - WALL_T * 0.5),
                      (cx + sx * 0.5, WALL_H, z + WALL_T * 0.5)))

    def add_vertical(x, z_from, z_to):
        cz = (z_from + z_to) * 0.5
        sz = (z_to - z_from) + WALL_T
        boxes.append(((x - WALL_T * 0.5, 0.0, cz - sz * 0.5),
                      (x + WALL_T * 0.5, WALL_H, cz + sz * 0.5)))

    # horizontal walls: N wall of every cell (z = row), S wall of the last row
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
            while col + 1 < cols:
                nxt = grid[row][col + 1]["N"] if row < rows else grid[rows - 1][col + 1]["S"]
                if not nxt:
                    break
                col += 1
            add_horizontal(float(start), float(col + 1), float(row))
            col += 1

    # vertical walls: W wall of every cell (x = col), E wall of the last column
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
            while row + 1 < rows:
                nxt = grid[row + 1][col]["W"] if col < cols else grid[row + 1][cols - 1]["E"]
                if not nxt:
                    break
                row += 1
            add_vertical(float(col), float(start), float(row + 1))
            row += 1
    return boxes

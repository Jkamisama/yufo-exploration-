"""
Frontier detection + clustering.

A frontier cell is a known free cell that is adjacent to at least one
unknown cell. We collect all frontier cells, then cluster connected
ones via BFS flood fill. Each cluster reports:
    - cells (list of (y,x))
    - centroid (y,x)
    - size
    - distance from drone (octile, on the known map)
    - representative cell (cell within cluster closest to centroid)
"""

from collections import deque
import math
import numpy as np
from config import GRID_W, GRID_H, UNKNOWN_CELL, is_passable


def _is_frontier_cell(known, y, x):
    h, w = known.shape
    b = int(known[y, x])
    if b == UNKNOWN_CELL or not is_passable(b):
        return False
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and int(known[ny, nx]) == UNKNOWN_CELL:
                return True
    return False


def detect_frontier_cells(known):
    h, w = known.shape
    cells = []
    for y in range(h):
        for x in range(w):
            if _is_frontier_cell(known, y, x):
                cells.append((y, x))
    return cells


def cluster_frontiers(known, drone_pos, min_size=3):
    """Return list of dict clusters."""
    cells = detect_frontier_cells(known)
    if not cells:
        return []
    cell_set = set(cells)
    visited = set()
    clusters = []
    h, w = known.shape

    for c in cells:
        if c in visited:
            continue
        comp = []
        q = deque([c])
        visited.add(c)
        while q:
            y, x = q.popleft()
            comp.append((y, x))
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nb = (y + dy, x + dx)
                    if nb in cell_set and nb not in visited:
                        visited.add(nb)
                        q.append(nb)

        if len(comp) < min_size:
            continue

        ys = [p[0] for p in comp]; xs = [p[1] for p in comp]
        cy = sum(ys) / len(ys); cx = sum(xs) / len(xs)
        # representative cell = the actual cluster cell closest to centroid
        rep = min(comp, key=lambda p: (p[0] - cy) ** 2 + (p[1] - cx) ** 2)
        dy = drone_pos[0] - rep[0]; dx = drone_pos[1] - rep[1]
        ady, adx = abs(dy), abs(dx)
        dist = (ady + adx) + (math.sqrt(2) - 2) * min(ady, adx)

        clusters.append({
            "cells": comp,
            "centroid": (cy, cx),
            "rep": rep,
            "size": len(comp),
            "dist": dist,
        })

    return clusters


def unexplored_density(known, cell, radius=8):
    """Fraction of unknown cells in a square window around `cell`. 0..1."""
    h, w = known.shape
    y0 = max(0, cell[0] - radius); y1 = min(h, cell[0] + radius + 1)
    x0 = max(0, cell[1] - radius); x1 = min(w, cell[1] + radius + 1)
    window = known[y0:y1, x0:x1]
    if window.size == 0:
        return 0.0
    return float(np.sum(window == UNKNOWN_CELL)) / float(window.size)

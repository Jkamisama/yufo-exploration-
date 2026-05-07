"""
A* pathfinding with biome costs (8-connected, octile heuristic).
D* Lite-style replanner: detects blocked path and incrementally repairs
by reusing the suffix when possible, otherwise falls back to A* from
the current position. Labelled D* Lite-style for the paper.
"""

import heapq
import math
from config import (
    GRID_W, GRID_H, BIOME_COST, UNKNOWN_CELL, is_passable,
    B_GRASS,
)

NEIGHBORS_8 = [(-1, -1), (-1, 0), (-1, 1),
               ( 0, -1),          ( 0, 1),
               ( 1, -1), ( 1, 0), ( 1, 1)]


def octile(a, b):
    dx = abs(a[1] - b[1]); dy = abs(a[0] - b[0])
    return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)


def _cost_of(known_grid, y, x):
    """Cost to ENTER cell (y,x) using the drone's known map.
    Unknown cells are assumed passable at grass cost (optimistic — standard
    in exploration planners)."""
    b = int(known_grid[y, x])
    if b == UNKNOWN_CELL:
        return BIOME_COST[B_GRASS]
    c = BIOME_COST[b]
    return c  # may be inf


def astar(known_grid, start, goal, max_expansions=20000):
    """Plain 8-connected A* on the drone's known map.
    Returns list of (y,x) cells from start to goal, or None."""
    h, w = known_grid.shape
    if start == goal:
        return [start]
    if not (0 <= goal[0] < h and 0 <= goal[1] < w):
        return None

    open_h = []
    heapq.heappush(open_h, (0.0, 0, start))
    came = {start: None}
    g = {start: 0.0}
    counter = 1
    expansions = 0

    while open_h:
        _, _, cur = heapq.heappop(open_h)
        if cur == goal:
            # reconstruct
            path = [cur]
            while came[path[-1]] is not None:
                path.append(came[path[-1]])
            path.reverse()
            return path

        expansions += 1
        if expansions > max_expansions:
            return None

        cy, cx = cur
        for dy, dx in NEIGHBORS_8:
            ny, nx = cy + dy, cx + dx
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            ec = _cost_of(known_grid, ny, nx)
            if math.isinf(ec):
                continue
            # diagonal corner-cutting block: don't squeeze between two impassables
            if dy != 0 and dx != 0:
                if math.isinf(_cost_of(known_grid, cy + dy, cx)) and \
                   math.isinf(_cost_of(known_grid, cy, cx + dx)):
                    continue
            step = ec * (math.sqrt(2) if dy != 0 and dx != 0 else 1.0)
            ng = g[cur] + step
            nb = (ny, nx)
            if ng < g.get(nb, float('inf')):
                g[nb] = ng
                came[nb] = cur
                f = ng + octile(nb, goal)
                heapq.heappush(open_h, (f, counter, nb))
                counter += 1
    return None


def path_is_valid(known_grid, path):
    """A path stays valid if every cell is currently passable in the known map."""
    if not path:
        return False
    h, w = known_grid.shape
    for (y, x) in path:
        if not (0 <= y < h and 0 <= x < w):
            return False
        b = int(known_grid[y, x])
        if b == UNKNOWN_CELL:
            continue
        if not is_passable(b):
            return False
    return True


def dstar_lite_repair(known_grid, current, path, goal):
    """D* Lite-style incremental repair.

    Strategy:
      1. If path is fully valid from current → goal, return it as-is.
      2. Else find the first blocked index k. Try to splice: A* from
         current → path[k+1] (a near reroute), then keep the suffix
         path[k+1:].
      3. If splice fails, fall back to full A* from current → goal.
    """
    if not path:
        return astar(known_grid, current, goal)

    # snap "current" onto the path if possible
    try:
        ci = path.index(current)
        path = path[ci:]
    except ValueError:
        # current isn't on the path — try to splice in
        head = astar(known_grid, current, path[0])
        if head:
            path = head[:-1] + path

    if path_is_valid(known_grid, path) and path[-1] == goal:
        return path

    # find first blocked cell
    blocked = None
    for i, (y, x) in enumerate(path):
        b = int(known_grid[y, x])
        if b != UNKNOWN_CELL and not is_passable(b):
            blocked = i
            break

    if blocked is None:
        # endpoint mismatch — just full replan
        return astar(known_grid, current, goal)

    # try local reroute: jump over the obstruction onto the existing path
    for j in range(blocked + 1, min(blocked + 12, len(path))):
        sub = astar(known_grid, current, path[j])
        if sub:
            return sub[:-1] + path[j:]

    # full fallback
    return astar(known_grid, current, goal)

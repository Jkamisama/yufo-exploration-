"""
Drone class — handles vision, known map, frontier-based planning, and stepping.

Two modes:
  - "ai"  : AI scorer + D* Lite-style replanner
  - "fbe" : Yamauchi standard scorer + plain A* replanning from scratch
"""

import os
from collections import deque
import numpy as np

from config import (
    GRID_W, GRID_H, VISION_RADIUS, TRAIL_LEN, UNKNOWN_CELL, is_passable,
)
from frontier import cluster_frontiers
import scorer_ai
import scorer_standard
import pathfinding

# Pick the AI scorer at import time. Default = V2 (transformer hybrid).
# Set YUFO_LEGACY=1 to fall back to V1 (numpy MLP residual policy).
_USE_LEGACY = os.environ.get("YUFO_LEGACY", "").lower() in ("1", "true", "yes")
if _USE_LEGACY:
    print("[drone] YUFO_LEGACY=1 -> using V1 scorer_ai")
    ai_scorer = scorer_ai
else:
    try:
        import scorer_v2 as ai_scorer
        if not getattr(ai_scorer, "is_loaded", lambda: False)():
            print("[drone] V2 weights missing -> falling back to V1 scorer_ai")
            ai_scorer = scorer_ai
    except Exception as e:
        print(f"[drone] V2 import failed ({e}) -> falling back to V1 scorer_ai")
        ai_scorer = scorer_ai


class Drone:
    def __init__(self, kind, name, start, color):
        assert kind in ("ai", "fbe")
        self.kind = kind
        self.name = name
        self.pos = tuple(start)            # (y, x)
        self.color = color
        self.known = np.full((GRID_H, GRID_W), UNKNOWN_CELL, dtype=np.int8)
        self.trail = deque(maxlen=TRAIL_LEN)
        self.path = []                     # list of (y,x), includes current cell at [0]
        self.target = None                 # selected frontier rep cell
        self.steps = 0
        self.prev_dir = None               # (dy, dx)
        self.replans = 0
        self.frontier_count = 0
        self.done = False                  # 95% reachable coverage hit
        self.coverage_history = []         # % over time, sampled

    # ----- vision -----
    def reveal(self, true_grid):
        """Reveal cells within VISION_RADIUS (Chebyshev) into self.known."""
        cy, cx = self.pos
        r = VISION_RADIUS
        y0 = max(0, cy - r); y1 = min(GRID_H, cy + r + 1)
        x0 = max(0, cx - r); x1 = min(GRID_W, cx + r + 1)
        # circular mask
        ys = np.arange(y0, y1)[:, None]
        xs = np.arange(x0, x1)[None, :]
        mask = ((ys - cy) ** 2 + (xs - cx) ** 2) <= r * r
        sub_true = true_grid[y0:y1, x0:x1]
        sub_known = self.known[y0:y1, x0:x1]
        # write where mask & still unknown OR true differs (so user-placed obstacles update)
        update = mask
        sub_known[update] = sub_true[update]

    # ----- planning -----
    def plan(self):
        """Choose a new target cluster and compute a path to it."""
        clusters = cluster_frontiers(self.known, self.pos)
        self.frontier_count = len(clusters)
        if not clusters:
            self.target = None
            self.path = []
            return

        if self.kind == "ai":
            chosen = ai_scorer.pick_target(clusters, self.known, self.pos, self.prev_dir)
        else:
            chosen = scorer_standard.pick_target(clusters, self.pos)

        if chosen is None:
            self.target = None
            self.path = []
            return

        self.target = chosen["rep"]
        path = pathfinding.astar(self.known, self.pos, self.target)
        if path is None:
            # try other clusters in score order until one is reachable
            if self.kind == "ai":
                ranked = sorted(
                    clusters,
                    key=lambda c: ai_scorer.score_cluster(c, self.known, self.pos, self.prev_dir),
                    reverse=True,
                )
            else:
                ranked = [c for _, c in sorted(
                    scorer_standard.score_clusters(clusters),
                    key=lambda t: t[0],
                    reverse=True,
                )]
            for c in ranked[1:]:
                p = pathfinding.astar(self.known, self.pos, c["rep"])
                if p is not None:
                    self.target = c["rep"]
                    self.path = p
                    return
            self.target = None
            self.path = []
        else:
            self.path = path

    def _path_blocked(self):
        return not pathfinding.path_is_valid(self.known, self.path)

    def replan(self):
        """Re-plan after detecting a blocked path or losing the target."""
        self.replans += 1
        if self.kind == "ai" and self.target is not None:
            print(f"[{self.name}] D* Lite-style repair (replan #{self.replans})")
            new_path = pathfinding.dstar_lite_repair(
                self.known, self.pos, self.path, self.target
            )
            if new_path:
                self.path = new_path
                return
            # repair failed -> fall through to a fresh plan
            print(f"[{self.name}] repair failed -> re-selecting frontier")
        else:
            print(f"[{self.name}] standard A* replan from scratch (replan #{self.replans})")
        self.plan()

    # ----- stepping -----
    def step(self, true_grid):
        """One simulation tick. Reveals, plans/replans as needed, and moves 1 cell."""
        if self.done:
            return

        # 1) sense
        self.reveal(true_grid)

        # 2) ensure we have a usable plan
        need_replan = (
            not self.path
            or self.target is None
            or self._path_blocked()
            or self.path[-1] != self.target
        )
        if need_replan and self.path:
            self.replan()
        elif not self.path or self.target is None:
            self.plan()

        if not self.path or self.target is None:
            return  # nothing to do this tick

        # 3) advance one cell along the path
        # path[0] is the current cell; we step to path[1]
        if self.path[0] != self.pos:
            # snap path
            try:
                idx = self.path.index(self.pos)
                self.path = self.path[idx:]
            except ValueError:
                self.replan()
                return

        if len(self.path) < 2:
            # arrived at target — clear so we re-plan next tick
            self.path = []
            self.target = None
            return

        nxt = self.path[1]
        # safety: confirm next cell is passable in the known map
        nb = int(self.known[nxt[0], nxt[1]])
        if nb != UNKNOWN_CELL and not is_passable(nb):
            self.replan()
            return

        dy = nxt[0] - self.pos[0]; dx = nxt[1] - self.pos[1]
        if dy != 0 or dx != 0:
            self.prev_dir = (dy, dx)
        self.trail.append(self.pos)
        self.pos = nxt
        self.path = self.path[1:]
        self.steps += 1

    # ----- stats -----
    def coverage(self, reachable_mask):
        """Fraction of REACHABLE cells that this drone has revealed."""
        rmask = reachable_mask
        seen = (self.known != UNKNOWN_CELL) & rmask
        total = int(rmask.sum())
        if total == 0:
            return 0.0
        return float(seen.sum()) / float(total)

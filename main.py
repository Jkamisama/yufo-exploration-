"""
YUFO Exploration Sim — main entry point.

Run:    python main.py

Controls:
  SPACE / [START PAUSE]    play / pause
  R     / [REGENERATE MAP] new procedural map
  F     / [TOGGLE FRONTIERS]
  P     / [TOGGLE PATHS]
  CLICK on map             place a rock cluster (forces both drones to replan)
  S     / [SAVE GRAPH]     write results/coverage_comparison.png
  RESET button             same map, drones back to center
  ESC                      quit
"""

import os
import sys
import time
import math
import argparse
import numpy as np
import pygame

# CLI: --legacy switches AI drone back to V1 scorer_ai (numpy MLP residual).
# Must be set BEFORE importing drone (drone reads this env var at import).
_cli = argparse.ArgumentParser(add_help=False)
_cli.add_argument("--legacy", action="store_true",
                  help="use V1 numpy-MLP scorer instead of V2 transformer hybrid")
_args, _rest = _cli.parse_known_args()
if _args.legacy:
    os.environ["YUFO_LEGACY"] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (
    WIN_W, WIN_H, MAP_W, MAP_H, CELL, GRID_W, GRID_H, FPS, SIM_TICKS_PER_FRAME,
    BIOME_COLOR, FOG_COLOR, UNKNOWN_CELL, TINT_AI_ONLY, TINT_FBE_ONLY,
    TINT_STRENGTH, DRONE_AI_COLOR, DRONE_FBE_COLOR, TRAIL_AI_COLOR,
    TRAIL_FBE_COLOR, PATH_AI_COLOR, PATH_FBE_COLOR, FRONTIER_COLOR,
    WIN_COVERAGE, B_OBSTACLE, is_passable,
)
from terrain import generate_map, reachable_mask
from drone import Drone
from frontier import cluster_frontiers
from ui import Panel


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def _make_terrain_surface(grid):
    """Pre-render the FULL terrain into a (MAP_W x MAP_H) surface for fast blit."""
    surf = pygame.Surface((MAP_W, MAP_H))
    arr = pygame.surfarray.pixels3d(surf)  # shape (W, H, 3)
    # Build (H, W, 3) color array, then transpose to (W, H, 3) at the end
    color_img = np.zeros((GRID_H, GRID_W, 3), dtype=np.uint8)
    for b, c in BIOME_COLOR.items():
        color_img[grid == b] = c
    # Upscale to CELL by repeat
    big = np.repeat(np.repeat(color_img, CELL, axis=0), CELL, axis=1)  # (MAP_H, MAP_W, 3)
    arr[:, :, :] = big.transpose(1, 0, 2)
    del arr
    return surf


def _make_fog_overlay():
    """A solid fog surface we'll punch holes in for known cells."""
    fog = pygame.Surface((MAP_W, MAP_H))
    fog.fill(FOG_COLOR)
    return fog


def _build_known_mask_surface(ai_known, fbe_known):
    """Returns a per-pixel ALPHA surface showing fog + tints.

    For each cell:
      known by both -> alpha=0 (full terrain shows)
      known by AI only -> partially transparent BLUE tint
      known by FBE only -> partially transparent RED tint
      unknown -> full FOG_COLOR
    """
    # Build at grid resolution then upscale
    a = (ai_known != UNKNOWN_CELL)
    b = (fbe_known != UNKNOWN_CELL)
    both = a & b
    only_a = a & ~b
    only_b = b & ~a
    none = ~(a | b)

    # 4-channel surface (RGBA)
    rgba = np.zeros((GRID_H, GRID_W, 4), dtype=np.uint8)
    # full fog where unknown to both
    rgba[none] = (FOG_COLOR[0], FOG_COLOR[1], FOG_COLOR[2], 255)
    # blue tint where AI-only
    ta = int(255 * TINT_STRENGTH)
    rgba[only_a] = (TINT_AI_ONLY[0], TINT_AI_ONLY[1], TINT_AI_ONLY[2], ta)
    # red tint where FBE-only
    rgba[only_b] = (TINT_FBE_ONLY[0], TINT_FBE_ONLY[1], TINT_FBE_ONLY[2], ta)
    # known to both -> alpha 0 (no overlay)
    # rgba[both] stays 0,0,0,0

    big = np.repeat(np.repeat(rgba, CELL, axis=0), CELL, axis=1)  # (MAP_H, MAP_W, 4)
    big = big.transpose(1, 0, 2).copy()
    surf = pygame.image.frombuffer(big.tobytes(), (MAP_W, MAP_H), "RGBA")
    return surf


def _draw_trail(surf, trail, color):
    n = len(trail)
    if n == 0:
        return
    for i, (y, x) in enumerate(trail):
        a = int(40 + (i / max(1, n - 1)) * 180)
        col = (color[0], color[1], color[2], a)
        s = pygame.Surface((CELL, CELL), pygame.SRCALPHA)
        pygame.draw.rect(s, col, (1, 1, CELL - 2, CELL - 2), border_radius=1)
        surf.blit(s, (x * CELL, y * CELL))


def _draw_path(surf, path, color):
    if len(path) < 2:
        return
    pts = [(x * CELL + CELL // 2, y * CELL + CELL // 2) for (y, x) in path]
    pygame.draw.lines(surf, color, False, pts, 2)


def _draw_drone(surf, drone, font):
    cy, cx = drone.pos
    px, py = cx * CELL + CELL // 2, cy * CELL + CELL // 2
    # halo
    halo = pygame.Surface((CELL * 6, CELL * 6), pygame.SRCALPHA)
    pygame.draw.circle(halo, (drone.color[0], drone.color[1], drone.color[2], 60),
                       (CELL * 3, CELL * 3), CELL * 2)
    surf.blit(halo, (px - CELL * 3, py - CELL * 3))
    # body
    pygame.draw.circle(surf, drone.color, (px, py), max(4, CELL))
    pygame.draw.circle(surf, (255, 255, 255), (px, py), max(4, CELL), 1)
    # label above
    lbl = "AI" if drone.kind == "ai" else "FBE"
    ts = font.render(lbl, True, drone.color)
    bg = pygame.Surface((ts.get_width() + 6, ts.get_height() + 2), pygame.SRCALPHA)
    bg.fill((0, 0, 0, 140))
    bg.blit(ts, (3, 1))
    surf.blit(bg, (px - bg.get_width() // 2, py - CELL * 3 - 2))


def _draw_frontiers(surf, drone, color):
    clusters = cluster_frontiers(drone.known, drone.pos)
    for c in clusters:
        for (y, x) in c["cells"]:
            pygame.draw.rect(surf, color,
                             (x * CELL + 2, y * CELL + 2, CELL - 4, CELL - 4))


def save_coverage_graph(ai_hist, fbe_hist, path):
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    ax.plot([v * 100 for v in ai_hist],  label="YUFO (AI)",     color="#4cc8ff", lw=2)
    ax.plot([v * 100 for v in fbe_hist], label="STANDARD (FBE)", color="#ff5555", lw=2)
    ax.set_xlabel("simulation samples")
    ax.set_ylabel("coverage %")
    ax.set_title("YUFO vs FBE — coverage over time")
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"[main] saved coverage graph -> {path}")


def main():
    pygame.init()
    pygame.display.set_caption("YUFO Exploration Sim — Bennett University CSET-306")
    screen = pygame.display.set_mode((WIN_W, WIN_H))
    clock = pygame.time.Clock()
    label_font = pygame.font.SysFont("Helvetica", 11, bold=True)

    grid, seed = generate_map()
    terrain_surf = _make_terrain_surface(grid)

    # spawn drones near the center, slightly offset
    cy, cx = GRID_H // 2, GRID_W // 2
    ai  = Drone("ai",  "YUFO",     (cy, cx - 2), DRONE_AI_COLOR)
    fbe = Drone("fbe", "STANDARD", (cy, cx + 2), DRONE_FBE_COLOR)

    rmask = reachable_mask(grid, ai.pos)
    ai.last_cov = 0.0; fbe.last_cov = 0.0

    panel = Panel()
    show_frontiers = True
    show_paths = True
    paused = True
    status = "PAUSED"
    finished = False
    sample_every = 4   # ticks between coverage samples

    tick = 0

    def reset_drones():
        nonlocal ai, fbe, rmask, finished, status, tick
        ai = Drone("ai",  "YUFO",     (cy, cx - 2), DRONE_AI_COLOR)
        fbe = Drone("fbe","STANDARD", (cy, cx + 2), DRONE_FBE_COLOR)
        ai.last_cov = 0.0; fbe.last_cov = 0.0
        rmask = reachable_mask(grid, ai.pos)
        finished = False
        status = "PAUSED"
        tick = 0

    def regenerate_map():
        nonlocal grid, seed, terrain_surf
        grid, seed = generate_map()
        terrain_surf = _make_terrain_surface(grid)
        reset_drones()

    running = True
    while running:
        mpos = pygame.mouse.get_pos()
        click = False
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    running = False
                elif ev.key == pygame.K_SPACE:
                    paused = not paused
                elif ev.key == pygame.K_r:
                    regenerate_map()
                elif ev.key == pygame.K_f:
                    show_frontiers = not show_frontiers
                elif ev.key == pygame.K_p:
                    show_paths = not show_paths
                elif ev.key == pygame.K_s:
                    save_coverage_graph(
                        ai.coverage_history, fbe.coverage_history,
                        os.path.join(RESULTS_DIR, "coverage_comparison.png"),
                    )
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                click = True

        # button hits
        b = panel.buttons
        for btn in b.values():
            btn.handle(mpos, False)
        if click:
            for btn in b.values():
                if btn.rect.collidepoint(mpos):
                    if btn is b["start"]:
                        paused = not paused
                    elif btn is b["reset"]:
                        reset_drones()
                    elif btn is b["regen"]:
                        regenerate_map()
                    elif btn is b["frontiers"]:
                        show_frontiers = not show_frontiers
                    elif btn is b["paths"]:
                        show_paths = not show_paths
                    elif btn is b["save"]:
                        save_coverage_graph(
                            ai.coverage_history, fbe.coverage_history,
                            os.path.join(RESULTS_DIR, "coverage_comparison.png"),
                        )
                    click = False  # consume
                    break

            # if the click landed on the map, place an obstacle cluster
            if click and mpos[0] < MAP_W:
                gx = mpos[0] // CELL
                gy = mpos[1] // CELL
                r = 2
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        if dx * dx + dy * dy <= r * r:
                            yy, xx = gy + dy, gx + dx
                            if 0 <= yy < GRID_H and 0 <= xx < GRID_W:
                                grid[yy, xx] = B_OBSTACLE
                terrain_surf = _make_terrain_surface(grid)
                # update reachable mask conservatively
                rmask = reachable_mask(grid, ai.pos)
                print(f"[main] user placed obstacle cluster at ({gy},{gx})")

        # ---- simulate ----
        if not paused and not finished:
            for _ in range(SIM_TICKS_PER_FRAME):
                ai.step(grid)
                fbe.step(grid)
                tick += 1
                if tick % sample_every == 0:
                    ai.last_cov  = ai.coverage(rmask)
                    fbe.last_cov = fbe.coverage(rmask)
                    ai.coverage_history.append(ai.last_cov)
                    fbe.coverage_history.append(fbe.last_cov)

                if not finished:
                    if ai.last_cov >= WIN_COVERAGE and fbe.last_cov >= WIN_COVERAGE:
                        status = "DRAW"
                        finished = True
                    elif ai.last_cov >= WIN_COVERAGE:
                        status = "AI WINS"
                        finished = True
                    elif fbe.last_cov >= WIN_COVERAGE:
                        status = "FBE WINS"
                        finished = True
                    if finished:
                        save_coverage_graph(
                            ai.coverage_history, fbe.coverage_history,
                            os.path.join(RESULTS_DIR, "coverage_comparison.png"),
                        )
                        print(f"[main] FINISHED -> {status}")

        # always refresh stats so the panel has current values
        if tick == 0 or paused:
            ai.last_cov  = ai.coverage(rmask)
            fbe.last_cov = fbe.coverage(rmask)

        if not finished:
            status = "PAUSED" if paused else "EXPLORING"

        # ---- render ----
        screen.fill((0, 0, 0))
        screen.blit(terrain_surf, (0, 0))
        # fog/tint overlay (union of both known maps)
        overlay = _build_known_mask_surface(ai.known, fbe.known)
        screen.blit(overlay, (0, 0))

        # frontiers
        if show_frontiers:
            _draw_frontiers(screen, ai,  FRONTIER_COLOR)
            _draw_frontiers(screen, fbe, FRONTIER_COLOR)

        # planned paths
        if show_paths:
            _draw_path(screen, ai.path,  PATH_AI_COLOR)
            _draw_path(screen, fbe.path, PATH_FBE_COLOR)

        # trails
        _draw_trail(screen, ai.trail,  TRAIL_AI_COLOR)
        _draw_trail(screen, fbe.trail, TRAIL_FBE_COLOR)

        # drones
        _draw_drone(screen, fbe, label_font)
        _draw_drone(screen, ai,  label_font)

        # banner if finished
        if finished:
            bf = pygame.font.SysFont("Helvetica", 48, bold=True)
            col = (255, 255, 255)
            if status == "AI WINS":  col = DRONE_AI_COLOR
            if status == "FBE WINS": col = DRONE_FBE_COLOR
            ts = bf.render(status, True, col)
            bg = pygame.Surface((ts.get_width() + 40, ts.get_height() + 24), pygame.SRCALPHA)
            bg.fill((0, 0, 0, 170))
            bg.blit(ts, (20, 12))
            screen.blit(bg, (MAP_W // 2 - bg.get_width() // 2,
                             MAP_H // 2 - bg.get_height() // 2))

        # panel
        panel.draw(screen, ai, fbe, status, clock.get_fps())

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()
    sys.exit(0)


if __name__ == "__main__":
    main()

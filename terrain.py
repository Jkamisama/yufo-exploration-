"""
Procedural terrain generation.
Numpy "value-noise" (smooth interpolated random grid) — no external libs.
Combines elevation + moisture into biomes, then scatters rock clusters.

`generate_map` accepts optional w/h so the trainer can build small 40x40
maps quickly while the live game uses the full GRID_W x GRID_H.
"""

import numpy as np
from config import (
    GRID_W, GRID_H,
    NOISE_OCTAVES, NOISE_PERSISTENCE, NOISE_LACUNARITY, NOISE_SCALE,
    OBSTACLE_CLUSTERS, OBSTACLE_CLUSTER_R,
    B_WATER, B_SAND, B_GRASS, B_FOREST, B_SNOW, B_MOUNTAIN, B_OBSTACLE,
    is_passable,
)


def _value_noise_2d(w, h, scale, rng):
    """One octave of value noise: random lattice + bilinear smoothstep interp."""
    lw = max(2, int(np.ceil(w * scale)) + 2)
    lh = max(2, int(np.ceil(h * scale)) + 2)
    lattice = rng.random((lh, lw)).astype(np.float32)

    xs = np.linspace(0, lw - 1, w, dtype=np.float32)
    ys = np.linspace(0, lh - 1, h, dtype=np.float32)
    xi = np.floor(xs).astype(np.int32); xf = xs - xi
    yi = np.floor(ys).astype(np.int32); yf = ys - yi
    xf = xf * xf * (3 - 2 * xf)
    yf = yf * yf * (3 - 2 * yf)

    x0 = xi; x1 = np.clip(xi + 1, 0, lw - 1)
    y0 = yi; y1 = np.clip(yi + 1, 0, lh - 1)

    a = lattice[np.ix_(y0, x0)]
    b = lattice[np.ix_(y0, x1)]
    c = lattice[np.ix_(y1, x0)]
    d = lattice[np.ix_(y1, x1)]

    XF = xf[None, :]; YF = yf[:, None]
    top = a + (b - a) * XF
    bot = c + (d - c) * XF
    return top + (bot - top) * YF


def fractal_noise(w, h, rng, octaves=NOISE_OCTAVES,
                  persistence=NOISE_PERSISTENCE,
                  lacunarity=NOISE_LACUNARITY,
                  scale=NOISE_SCALE):
    total = np.zeros((h, w), dtype=np.float32)
    amp = 1.0
    freq = scale
    norm = 0.0
    for _ in range(octaves):
        total += amp * _value_noise_2d(w, h, freq, rng)
        norm += amp
        amp *= persistence
        freq *= lacunarity
    total /= norm
    mn, mx = total.min(), total.max()
    if mx - mn > 1e-9:
        total = (total - mn) / (mx - mn)
    return total


def _classify_array(elev, moist):
    """Vectorized biome assignment from elevation + moisture arrays."""
    out = np.full(elev.shape, B_GRASS, dtype=np.int8)
    out[elev < 0.30] = B_WATER
    sand_low = (elev >= 0.30) & (elev < 0.36)
    out[sand_low] = B_SAND
    high = elev > 0.78
    out[high & (moist > 0.55)] = B_SNOW
    out[high & (moist <= 0.55)] = B_MOUNTAIN
    mid_high = (elev > 0.62) & (elev <= 0.78)
    out[mid_high & (moist < 0.45)] = B_MOUNTAIN
    out[mid_high & (moist >= 0.45)] = B_FOREST
    mid = (elev >= 0.36) & (elev <= 0.62)
    out[mid & (moist < 0.35)] = B_SAND
    out[mid & (moist > 0.62)] = B_FOREST
    return out


def _scatter_obstacles(grid, rng, n=OBSTACLE_CLUSTERS, r=OBSTACLE_CLUSTER_R):
    """Drop blob-shaped rock clusters on passable land."""
    h, w = grid.shape
    placed = 0
    tries = 0
    while placed < n and tries < n * 25:
        tries += 1
        cx = rng.integers(r + 2, w - r - 2)
        cy = rng.integers(r + 2, h - r - 2)
        if not is_passable(grid[cy, cx]):
            continue
        rr = int(rng.integers(2, r + 1))
        for dy in range(-rr, rr + 1):
            for dx in range(-rr, rr + 1):
                if dx * dx + dy * dy <= rr * rr + int(rng.integers(-1, 2)):
                    y, x = cy + dy, cx + dx
                    if 0 <= y < h and 0 <= x < w and grid[y, x] != B_WATER:
                        grid[y, x] = B_OBSTACLE
        placed += 1
    return grid


def generate_map(seed=None, w=None, h=None, n_obstacles=None, verbose=True):
    """Returns (grid HxW int8, seed_used).

    w, h default to the game-sized GRID_W, GRID_H but the trainer can pass
    smaller dims for fast oracle rollouts.
    """
    if w is None: w = GRID_W
    if h is None: h = GRID_H
    if seed is None:
        seed = int(np.random.SeedSequence().entropy & 0xFFFFFFFF)
    rng = np.random.default_rng(seed)

    elev  = fractal_noise(w, h, rng)
    moist = fractal_noise(w, h, rng, scale=NOISE_SCALE * 1.4)
    grid = _classify_array(elev, moist)

    # scale obstacle count to map area so small maps don't get over-cluttered
    if n_obstacles is None:
        n_obstacles = max(2, int(OBSTACLE_CLUSTERS * (w * h) / (GRID_W * GRID_H)))
    grid = _scatter_obstacles(grid, rng, n=n_obstacles)

    # ensure center area passable so drones have a home
    cy, cx = h // 2, w // 2
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            y, x = cy + dy, cx + dx
            if 0 <= y < h and 0 <= x < w:
                if not is_passable(grid[y, x]):
                    grid[y, x] = B_GRASS

    if verbose:
        print(f"[terrain] generated map {w}x{h} seed={seed}")
    return grid, seed


def reachable_mask(grid, start):
    """BFS flood fill from start over passable cells. Returns bool HxW."""
    h, w = grid.shape
    seen = np.zeros((h, w), dtype=bool)
    sy, sx = start
    if not (0 <= sy < h and 0 <= sx < w) or not is_passable(grid[sy, sx]):
        return seen
    stack = [(sy, sx)]
    seen[sy, sx] = True
    while stack:
        y, x = stack.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and not seen[ny, nx]:
                    if is_passable(grid[ny, nx]):
                        seen[ny, nx] = True
                        stack.append((ny, nx))
    return seen

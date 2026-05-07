"""
YUFO Exploration Sim — Global config.
Window, grid, biome colors, costs, drone parameters.
"""

# ---------- WINDOW ----------
WIN_W = 1200
WIN_H = 720
PANEL_W = 300
MAP_W = WIN_W - PANEL_W      # 900
MAP_H = WIN_H                # 720

# ---------- GRID ----------
CELL = 6
GRID_W = MAP_W // CELL       # 150
GRID_H = MAP_H // CELL       # 120

# ---------- SIM ----------
FPS = 60
SIM_TICKS_PER_FRAME = 2      # how many drone steps per render frame
VISION_RADIUS = 10           # cells
TRAIL_LEN = 120
WIN_COVERAGE = 0.95          # 95% of reachable area => win

# ---------- BIOMES ----------
# IDs
B_WATER    = 0
B_SAND     = 1   # desert
B_GRASS    = 2
B_FOREST   = 3
B_SNOW     = 4
B_MOUNTAIN = 5
B_OBSTACLE = 6   # rocks, debris, user-placed

# colors (R,G,B)
BIOME_COLOR = {
    B_WATER:    (32,  72, 140),
    B_SAND:     (224, 205, 140),
    B_GRASS:    (120, 180,  88),
    B_FOREST:   (44,  110,  60),
    B_SNOW:     (228, 236, 244),
    B_MOUNTAIN: (110, 100,  92),
    B_OBSTACLE: (60,  56,  54),
}

# movement costs (np.inf = impassable)
import math
BIOME_COST = {
    B_WATER:    math.inf,
    B_OBSTACLE: math.inf,
    B_GRASS:    1.0,
    B_SAND:     1.2,
    B_SNOW:     1.3,
    B_FOREST:   1.5,
    B_MOUNTAIN: 3.0,
}

def is_passable(b):
    return BIOME_COST[b] != math.inf

# ---------- FOG ----------
UNKNOWN_CELL = -1
FOG_COLOR    = (15, 15, 25)

# tints over the terrain to indicate "known by" state
TINT_AI_ONLY  = (40, 80, 160)   # additive-ish blue
TINT_FBE_ONLY = (160, 40, 60)   # additive-ish red
TINT_STRENGTH = 0.18            # 0..1 blend

# ---------- DRONES ----------
DRONE_AI_COLOR     = (80, 200, 255)
DRONE_FBE_COLOR    = (255, 70, 70)
TRAIL_AI_COLOR     = (120, 200, 255)
TRAIL_FBE_COLOR    = (255, 130, 130)
PATH_AI_COLOR      = (0, 230, 255)
PATH_FBE_COLOR     = (255, 100, 180)
FRONTIER_COLOR     = (255, 220, 60)

# ---------- UI ----------
PANEL_BG    = (22, 22, 30)
PANEL_TXT   = (235, 235, 240)
PANEL_DIM   = (160, 160, 170)
PANEL_AI    = (80, 200, 255)
PANEL_FBE   = (255, 100, 100)
BTN_BG      = (50, 55, 75)
BTN_BG_HOV  = (75, 85, 115)
BTN_TXT     = (240, 240, 245)

# ---------- TERRAIN GENERATION ----------
NOISE_OCTAVES = 4
NOISE_PERSISTENCE = 0.55
NOISE_LACUNARITY  = 2.0
NOISE_SCALE       = 0.06   # base frequency
OBSTACLE_CLUSTERS = 18     # scattered rock clusters per map
OBSTACLE_CLUSTER_R = 3     # radius of each rock cluster

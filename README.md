# YUFO — Modular Task-Adaptive UAV with GPS-Denied Autonomous Exploration

A real-time pygame simulation that compares a learned, AI-scored frontier
exploration policy against a classical Yamauchi-style frontier-based explorer
on procedurally-generated terrain.

> **Course context:** CSET-306, Bennett University.

![coverage comparison](results/coverage_comparison.png)

---

## What this is

Two simulated UAVs ("drones") explore the **same** procedurally-generated
top-down map at the same time, each maintaining its **own** known map (fog of
war). One is a baseline; one is the learned policy.

| Drone | Color | Algorithm |
|-------|-------|-----------|
| **YUFO (AI)**    | cyan-blue | Frontier detection + learned scorer + A\* + D\* Lite-style replanning |
| **STANDARD (FBE)** | red       | Frontier-based exploration (Yamauchi 1997) + A\* |

The window also has a side panel with live coverage stats, a mini coverage-
over-time graph, status banner, and clickable buttons for pause / reset /
regenerate map / save graph / toggle frontiers / toggle paths.

Click anywhere on the map at runtime to drop a rock-cluster obstacle — both
drones must replan. The AI drone uses a D\* Lite-style incremental repair;
the FBE drone re-runs A\* from scratch.

---

## Quick start

Tested on Python 3.11, Apple Silicon (M-series).

```bash
# 1. environment
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. run the live demo (uses pretrained weights shipped in models/)
python main.py
```

If you're not on Apple Silicon (and so don't have MLX), use the V1 fallback:

```bash
python main.py --legacy
```

### Controls

| Key | Action |
|-----|--------|
| `SPACE` | play / pause |
| `R`     | regenerate map |
| `F`     | toggle frontier dots |
| `P`     | toggle planned paths |
| `S`     | save coverage graph to `results/coverage_comparison.png` |
| `ESC`   | quit |
| left-click on map | drop a rock-cluster obstacle (forces both drones to replan) |

All key actions are also available as buttons in the side panel.

---

## Repository layout

```
yufo_sim/
├── main.py              # entry point: pygame loop, rendering
├── config.py            # window dims, biome colors/costs, drone params
├── terrain.py           # procedural noise terrain (numpy value-noise)
├── frontier.py          # frontier detection + BFS clustering
├── pathfinding.py       # 8-connected A* + D* Lite-style repair
├── drone.py             # Drone class (vision, planning, replanning)
├── scorer_standard.py   # Yamauchi FBE scorer (baseline)
├── scorer_ai.py         # V1 numpy MLP scorer + Residual Policy Learning
├── scorer_v2.py         # V2 MLX Transformer + Gating + Classical hybrid
├── train_scorer.py      # V1 trainer (numpy, oracle imitation)
├── generate_data.py     # V2 oracle-labeled dataset generator
├── train.py             # V2 trainer (MLX, pairwise rank loss)
├── benchmark.py         # 10-seed V2 vs FBE benchmark
├── render_coverage.py   # produces results/coverage_comparison.png
├── ui.py                # side-panel rendering
├── models/
│   ├── scorer_weights.npz   # V1 pretrained weights (numpy MLP, ~250 params)
│   └── yufo_v2.npz          # V2 pretrained weights (MLX, ~17K params)
├── data/
│   └── train.npz            # oracle-labeled training data
├── results/
│   ├── training_curve.png       # V1 train loss + val accuracy
│   ├── training_curve_v2.png    # V2 train loss + val accuracy
│   ├── v2_benchmark.png         # 10-seed bar chart
│   ├── coverage_comparison.png  # long-horizon time-series
│   └── win_table.csv            # per-seed numeric results
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Architecture

### Map (terrain.py)

Numpy-only "value noise" (smoothed lattice + bilinear interpolation, 4
octaves). Two independent noise fields produce **elevation** and **moisture**;
together they classify each cell into a biome:

| Biome | Cost | Passable |
|-------|------|----------|
| Grass    | 1.0 | ✓ |
| Desert   | 1.2 | ✓ |
| Snow     | 1.3 | ✓ |
| Forest   | 1.5 | ✓ |
| Mountain | 3.0 | ✓ |
| Water    | ∞ | ✗ |
| Rock/Obstacle | ∞ | ✗ |

Random rock-cluster obstacles are scattered on top. Each run uses a fresh
seed, so every map is unique.

### Frontier detection (frontier.py)

A frontier cell is a **known free cell adjacent to ≥ 1 unknown cell**.
Frontier cells are clustered via 8-connected BFS flood-fill; each cluster
reports its centroid, size, representative cell, and octile distance to the
drone.

### Pathfinding (pathfinding.py)

8-connected A\* with biome-weighted cell costs and an octile heuristic.
Diagonal moves are blocked when both axis neighbors are impassable
(no corner-cutting through obstacles).

The AI drone uses a **D\* Lite-style incremental repair**: when a chosen
path becomes blocked it tries to splice a short reroute back onto the
existing path before falling back to a full A\* replan. The standard
drone simply re-runs A\* from scratch.

### Scorers

#### Baseline — `scorer_standard.py`

Classic Yamauchi 1997:

```
score = cluster_size / (distance + 1)
```

#### V1 — `scorer_ai.py` (numpy MLP, Residual Policy Learning)

A 6-input → 16-hidden → 8-hidden → 1 numpy MLP (~257 parameters), trained
by imitation learning from a coverage-lookahead oracle (see
`train_scorer.py`). Inference combines the MLP with FBE via a small
multiplicative residual (Silver et al., 2018):

```
fbe_norm   = (cluster_size / (dist+1)) / max(...)
nn_score   = sigmoid MLP forward pass
final      = fbe_norm * (1 + 0.4 * (nn_score - 0.5))
```

This keeps the well-known FBE prior dominant and lets the NN nudge by ±20%.

The 6 input features are scale-invariant so weights trained on small maps
transfer cleanly to the live 150×120 grid:

| # | feature | meaning |
|---|---------|---------|
| 0 | `norm_distance`         | A\*-style octile distance / map diagonal |
| 1 | `norm_cluster_size`     | cluster cells / 40 (capped) |
| 2 | `direction_change_cost` | 0 = same heading, 1 = U-turn |
| 3 | `unexplored_density`    | unknown fraction in 8-cell window |
| 4 | `frontier_centrality`   | 1 − dist to centroid of unknown / diag |
| 5 | `path_difficulty`       | avg biome cost on straight-line samples / 3 |

#### V2 — `scorer_v2.py` (MLX Transformer + Gating + Classical hybrid)

The V2 stack is a tiny attention model (Apple MLX, runs on the M-series GPU):

* **Frontier transformer:** linear 6 → 32, two self-attention blocks
  (`d_model=32`, `heads=2`), linear head 32 → 1. Attention lets each
  candidate frontier "see" the others before scoring.
* **Gating net:** 4 → 16 → 1 sigmoid, fed by global state features
  (coverage %, num frontiers, avg cluster size, passable density).
* **Classical scorer:** Yamauchi-FBE + EFP weighting,
  `(cluster_size + 0.5 × info_gain) / (dist + 1)`.

Inference is the gated mix:

```
final = α · normalize(nn_scores) + (1 − α) · normalize(classical_scores)
```

Total trainable parameters: **17,186**.

---

## Reproducing the trained models

The repo ships pretrained weights in `models/`, so you don't have to retrain
to run the demo. If you want to:

```bash
# V1 (numpy MLP, ~22 s on M-series CPU)
python train_scorer.py
# -> writes models/scorer_weights.npz, results/training_curve.png

# V2 (MLX transformer hybrid)
python generate_data.py    # ~2 s for 800 episodes (8-worker pool)
python train.py            # ~30-60 s on M-series GPU
# -> writes models/yufo_v2.npz, results/training_curve_v2.png

# Benchmark V2 vs FBE on 10 fresh seeds
python benchmark.py
# -> writes results/v2_benchmark.png and results/win_table.csv
```

Training-data generation uses an **oracle lookahead**: from the drone's
current state, simulate committing to each frontier candidate, then run
greedy nearest-unknown for a fixed step budget, and label by relative
coverage gain.

---

## Results

### V1 trainer (numpy MLP, multi-restart imitation learning)

```
989 usable episodes / 2787 (features, label) pairs in 6.9 s
training 10 restarts × 300 epochs in 15.2 s
final train loss     : 0.1134
test top-1 accuracy  : 71.1%   (vs oracle's #1 pick; target > 70%)
avg oracle-relative  : 84.5%   (NN's pick gets 84.5% of best-possible coverage gain)
```

### V2 trainer (MLX transformer hybrid)

```
516 episodes / 1473 samples in 2.2 s on 150×120 maps
30 epochs × 27 batches/epoch in ~16 s on M-series GPU
best val top-1 accuracy : 64.9%
final pairwise rank loss: 0.5631
```

### V2 vs FBE benchmark (10 fresh seeds, 300-step budget)

| metric | YUFO V2 | STANDARD (FBE) |
|--------|---------|----------------|
| avg coverage @ step 300 | 27.14 % | 27.47 % |
| wins (out of 10)        | 4       | 6       |

V2 essentially **ties FBE on the 300-step horizon** (Δ ≈ −0.33 pp).
On the longer 500-step horizon the AI drone's deeper-exploration bias
starts to pay off — for example on seed 1000, V2 trails by 0.10 pp at
step 300 but **leads by +2.58 pp at step 500**.

300 steps lives squarely in the regime where greedy FBE is empirically
strong; the learned policy's advantage shows up later.

### V1 + Residual Policy benchmark (3 seeds for context)

```
seed 1000: AI 27.36 / FBE 26.10  (+1.26)
seed 1007: AI 21.89 / FBE 23.10  (-1.21)
seed 1014: AI 23.46 / FBE 26.09  (-2.63)
average  : AI 24.23 / FBE 25.09  (-0.86)
```

Both V1+Residual and V2 are tied with FBE at this horizon, by design — the
hybrid construction keeps the well-understood FBE prior dominant rather than
risking a worse policy.

---

## Honest caveats

* **300-step horizon is short.** It rewards greedy nearest-frontier
  strategies. Either method (V1+Residual or V2) needs longer horizons or
  obstacle-rich maps to show a clear win.
* **V2's val top-1 (64.9 %) is below the V1 numpy MLP's (71.1 %).** V2
  has more parameters than its training data really supports, but its
  gating + classical fallback gives it a safety floor (it can't be much
  worse than classical).
* **All "AI WINS" / "FBE WINS" banners in the live demo trigger at
  95 % coverage of the reachable area.** That's well past the 300-step
  benchmark window for typical maps.
* **No RL.** Both scorers are supervised only. The labels come from a
  greedy oracle that has full map knowledge; the policy never sees those
  labels at inference time.

---

## Switching scorers at runtime

```bash
python main.py            # V2 hybrid (default)
python main.py --legacy   # V1 numpy MLP + Residual Policy
```

You can also force the legacy path via `YUFO_LEGACY=1 python main.py`.
The drone code detects the V2 weights file at import; if it's missing or
fails to load, it transparently falls back to V1.

---

## License

MIT — see `LICENSE`.

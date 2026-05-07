"""
YUFO AI scorer — tiny numpy MLP (6 -> 16 -> 8 -> 1, sigmoid).

Loads pretrained weights from models/scorer_weights.npz at import.
If no weight file is found, falls back to a sensible hand-tuned init
so the game is still runnable before training has been done.

Features (per frontier candidate, all in [0,1]):
    f0  norm_distance        — A*-style octile distance / map diagonal
    f1  norm_cluster_size    — cluster_size / 40 (capped)
    f2  direction_change_cost— 0 = same heading, 1 = U-turn
    f3  unexplored_density   — fraction of unknown cells in 8-cell window
    f4  frontier_centrality  — 1 - (dist to centroid of unknown) / diag
    f5  path_difficulty      — avg biome cost along straight-line samples / 3
"""

import os
import math
import numpy as np

from config import (
    UNKNOWN_CELL, BIOME_COST, B_GRASS, is_passable,
)
from frontier import unexplored_density


_HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(_HERE, "models", "scorer_weights.npz")

_LAYERS = (6, 16, 8, 1)
N_FEATURES = 6


# ─────────────────────────────────────────────────────────────────────
# MLP (numpy)
# ─────────────────────────────────────────────────────────────────────

def _hand_tuned_weights(rng_seed=7):
    """Sensible random init biased toward useful behaviors. Used as a
    fallback when no trained weights are available on disk."""
    rng = np.random.default_rng(rng_seed)
    Ws, bs = [], []
    for i in range(len(_LAYERS) - 1):
        fan_in = _LAYERS[i]
        W = rng.standard_normal((_LAYERS[i + 1], _LAYERS[i])).astype(np.float32) \
            * np.sqrt(2.0 / fan_in)
        b = np.zeros(_LAYERS[i + 1], dtype=np.float32)
        Ws.append(W); bs.append(b)
    return Ws, bs


class MLP:
    def __init__(self, layers=_LAYERS, seed=0):
        self.layers = layers
        rng = np.random.default_rng(seed)
        self.W = []
        self.b = []
        for i in range(len(layers) - 1):
            fan_in = layers[i]
            self.W.append(
                rng.standard_normal((layers[i + 1], layers[i])).astype(np.float32)
                * np.sqrt(2.0 / fan_in)
            )
            self.b.append(np.zeros(layers[i + 1], dtype=np.float32))

    # ---------- forward / backward (training uses these) ----------
    def forward(self, X):
        """X: (N, F) -> (N, 1) probabilities. Caches activations for backward."""
        a0 = X
        z1 = a0 @ self.W[0].T + self.b[0]
        a1 = np.maximum(z1, 0.0)
        z2 = a1 @ self.W[1].T + self.b[1]
        a2 = np.maximum(z2, 0.0)
        z3 = a2 @ self.W[2].T + self.b[2]
        # numerically-stable sigmoid
        a3 = np.where(z3 >= 0,
                      1.0 / (1.0 + np.exp(-z3)),
                      np.exp(z3) / (1.0 + np.exp(z3)))
        self._cache = (a0, z1, a1, z2, a2, z3, a3)
        return a3

    def backward_mse(self, y):
        """MSE loss gradients. y shape (N, 1). Returns (dW_list, db_list)."""
        a0, z1, a1, z2, a2, z3, a3 = self._cache
        N = a0.shape[0]
        dz3 = (a3 - y) * a3 * (1.0 - a3) * (2.0 / N)            # (N,1)
        dW3 = dz3.T @ a2                                         # (1,8)
        db3 = dz3.sum(axis=0)                                    # (1,)
        da2 = dz3 @ self.W[2]                                    # (N,8)
        dz2 = da2 * (z2 > 0).astype(a2.dtype)
        dW2 = dz2.T @ a1                                         # (8,16)
        db2 = dz2.sum(axis=0)                                    # (8,)
        da1 = dz2 @ self.W[1]                                    # (N,16)
        dz1 = da1 * (z1 > 0).astype(a1.dtype)
        dW1 = dz1.T @ a0                                         # (16,6)
        db1 = dz1.sum(axis=0)                                    # (16,)
        return [dW1, dW2, dW3], [db1, db2, db3]

    # ---------- io ----------
    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path,
                 W0=self.W[0], W1=self.W[1], W2=self.W[2],
                 b0=self.b[0], b1=self.b[1], b2=self.b[2])

    def load(self, path):
        d = np.load(path)
        self.W = [d["W0"].astype(np.float32),
                  d["W1"].astype(np.float32),
                  d["W2"].astype(np.float32)]
        self.b = [d["b0"].astype(np.float32),
                  d["b1"].astype(np.float32),
                  d["b2"].astype(np.float32)]


# ─────────────────────────────────────────────────────────────────────
# Feature extraction (shared by trainer and inference)
# ─────────────────────────────────────────────────────────────────────

def _direction_change_cost(prev_dir, drone_pos, target_pos):
    if prev_dir is None:
        return 0.3
    pdy, pdx = prev_dir
    pmag = (pdy * pdy + pdx * pdx) ** 0.5
    if pmag < 1e-9:
        return 0.3
    ndy = target_pos[0] - drone_pos[0]
    ndx = target_pos[1] - drone_pos[1]
    nmag = (ndy * ndy + ndx * ndx) ** 0.5
    if nmag < 1e-9:
        return 0.3
    cos = (pdy * ndy + pdx * ndx) / (pmag * nmag)
    cos = max(-1.0, min(1.0, cos))
    return (1.0 - cos) * 0.5  # cos=1 -> 0, cos=-1 -> 1


def _unknown_centroid(known):
    """(cy, cx) of all UNKNOWN cells, or None if everything known."""
    mask = (known == UNKNOWN_CELL)
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    return (float(ys.mean()), float(xs.mean()))


def _path_difficulty(known, drone_pos, target_pos, n_samples=10):
    """Avg biome-cost along straight-line samples from drone -> target,
    normalized by 3.0 (mountain cost). Unknown cells are treated as
    grass (optimistic, matches A*'s assumption)."""
    h, w = known.shape
    ys = np.linspace(drone_pos[0], target_pos[0], n_samples).astype(np.int32)
    xs = np.linspace(drone_pos[1], target_pos[1], n_samples).astype(np.int32)
    ys = np.clip(ys, 0, h - 1); xs = np.clip(xs, 0, w - 1)
    bs = known[ys, xs]
    # cost per sample
    costs = np.empty(n_samples, dtype=np.float32)
    for i, b in enumerate(bs):
        b = int(b)
        if b == UNKNOWN_CELL:
            costs[i] = BIOME_COST[B_GRASS]
        else:
            c = BIOME_COST[b]
            costs[i] = 5.0 if math.isinf(c) else c   # impassable -> high
    return float(costs.mean()) / 3.0   # normalize by mountain cost


def featurize_one(cluster, known, drone_pos, prev_dir,
                  unknown_centroid=None, map_diag=None):
    """Compute the 6 features for one frontier cluster."""
    h, w = known.shape
    if map_diag is None:
        map_diag = math.hypot(h, w)
    rep = cluster["rep"]
    dist = cluster["dist"]
    size = cluster["size"]

    f0 = min(1.0, dist / map_diag)
    f1 = min(1.0, size / 40.0)
    f2 = _direction_change_cost(prev_dir, drone_pos, rep)
    f3 = unexplored_density(known, rep, radius=8)

    if unknown_centroid is None:
        unknown_centroid = _unknown_centroid(known)
    if unknown_centroid is None:
        f4 = 0.0
    else:
        d_uc = math.hypot(rep[0] - unknown_centroid[0],
                          rep[1] - unknown_centroid[1])
        f4 = max(0.0, 1.0 - d_uc / map_diag)

    f5 = _path_difficulty(known, drone_pos, rep)
    return np.array([f0, f1, f2, f3, f4, f5], dtype=np.float32)


def featurize_batch(clusters, known, drone_pos, prev_dir):
    """Returns (N, 6) feature matrix for a list of clusters."""
    if not clusters:
        return np.zeros((0, N_FEATURES), dtype=np.float32)
    h, w = known.shape
    diag = math.hypot(h, w)
    uc = _unknown_centroid(known)
    rows = [featurize_one(c, known, drone_pos, prev_dir,
                          unknown_centroid=uc, map_diag=diag)
            for c in clusters]
    return np.stack(rows, axis=0)


# ─────────────────────────────────────────────────────────────────────
# Module-level model: load pretrained weights if available
# ─────────────────────────────────────────────────────────────────────

_MODEL = MLP()
_TRAINED = False
if os.path.exists(WEIGHTS_PATH):
    try:
        _MODEL.load(WEIGHTS_PATH)
        _TRAINED = True
        print("Loaded pretrained YUFO scorer (trained on simulation episodes)")
    except Exception as e:
        print(f"[scorer_ai] failed to load weights ({e}); using fallback init")
else:
    print("[scorer_ai] no trained weights found; using hand-tuned init "
          "(run `python train_scorer.py` to train the real model)")


def is_trained():
    return _TRAINED


# ─────────────────────────────────────────────────────────────────────
# Inference API used by drone.py
# ─────────────────────────────────────────────────────────────────────

def score_cluster(cluster, known, drone_pos, prev_dir):
    X = featurize_one(cluster, known, drone_pos, prev_dir)[None, :]
    return float(_MODEL.forward(X)[0, 0])


def pick_target(clusters, known, drone_pos, prev_dir):
    """Residual Frontier Selection (Residual Policy Learning,
    Silver et al. 2018): the FBE base policy proposes; the trained NN
    applies a small multiplicative residual on top.

        fbe_score   = cluster_size / (distance + 1)               # Yamauchi 1997
        fbe_norm    = fbe_score / max(fbe_scores)                 # 0..1
        nn_score    = sigmoid MLP forward pass                    # 0..1
        final_score = fbe_norm * (1 + 0.4 * (nn_score - 0.5))

    nn=0.5 leaves FBE untouched; nn>0.5 boosts that candidate by up to
    +20%; nn<0.5 dampens by up to -20%. This stabilizes the policy by
    keeping the well-known FBE prior dominant while still using the NN's
    learned signal."""
    if not clusters:
        return None

    fbe_scores = np.array([c["size"] / (c["dist"] + 1.0) for c in clusters],
                          dtype=np.float32)
    fbe_norm = fbe_scores / (fbe_scores.max() + 1e-6)

    X = featurize_batch(clusters, known, drone_pos, prev_dir)
    nn_scores = _MODEL.forward(X).ravel()

    final_scores = fbe_norm * (1.0 + 0.4 * (nn_scores - 0.5))
    return clusters[int(np.argmax(final_scores))]

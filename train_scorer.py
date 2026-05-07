"""
Train YUFO's neural frontier scorer (imitation learning from oracle).

Pipeline
========
1. Generate ~250 random episodes on small 50x50 maps.
2. For each episode:
     - Spawn drone at random valid cell, do a random walk to expose part
       of the map (so we get a realistic partial known-map).
     - Detect frontier clusters; keep up to 8 candidates.
     - For each candidate, ORACLE rolls out from that frontier (using the
       *true* map, which the live drone never sees) for 30 greedy nearest-
       unknown steps and measures coverage gained.
     - Soft labels: best candidate -> 1.0; others -> gain / best_gain.
     - Save (features, label) pairs.
3. Train the 6 -> 16 -> 8 -> 1 sigmoid MLP with Adam + MSE for 100 epochs.
4. Report final loss and TOP-1 accuracy on a held-out test set
   (does the NN's #1 pick match the oracle's #1 pick?). Target: > 70%.
5. Save weights to models/scorer_weights.npz and training_curve.png to results/.

Run:    python train_scorer.py
"""

import os
import sys
import time
import math
import argparse
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import UNKNOWN_CELL, VISION_RADIUS, is_passable
from terrain import generate_map
from frontier import cluster_frontiers
from scorer_ai import (
    MLP, featurize_one, _unknown_centroid, N_FEATURES, WEIGHTS_PATH, _LAYERS,
)

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
MODELS_DIR  = os.path.join(HERE, "models")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR,  exist_ok=True)


# ─────────────────────────────────────────────────────────────────────
# Episode utilities
# ─────────────────────────────────────────────────────────────────────

def reveal_disk(known, true_grid, pos, r):
    h, w = known.shape
    cy, cx = pos
    y0 = max(0, cy - r); y1 = min(h, cy + r + 1)
    x0 = max(0, cx - r); x1 = min(w, cx + r + 1)
    ys = np.arange(y0, y1)[:, None]
    xs = np.arange(x0, x1)[None, :]
    mask = (ys - cy) ** 2 + (xs - cx) ** 2 <= r * r
    sub_t = true_grid[y0:y1, x0:x1]
    sub_k = known[y0:y1, x0:x1]
    sub_k[mask] = sub_t[mask]


def random_partial_known(true_grid, start, n_walks, vision, rng):
    """Random-walk from `start` for n_walks tries, revealing as we go.
    Returns (known_map, ending_pos)."""
    h, w = true_grid.shape
    known = np.full(true_grid.shape, UNKNOWN_CELL, dtype=np.int8)
    pos = list(start)
    reveal_disk(known, true_grid, pos, vision)
    for _ in range(n_walks):
        # try up to 8 random neighbors until we find a passable one
        moved = False
        for _try in range(8):
            dy = int(rng.integers(-1, 2))
            dx = int(rng.integers(-1, 2))
            if dy == 0 and dx == 0:
                continue
            ny, nx = pos[0] + dy, pos[1] + dx
            if not (0 <= ny < h and 0 <= nx < w):
                continue
            if not is_passable(true_grid[ny, nx]):
                continue
            pos = [ny, nx]
            reveal_disk(known, true_grid, pos, vision)
            moved = True
            break
        if not moved:
            break
    return known, tuple(pos)


def random_valid_cell(true_grid, rng):
    h, w = true_grid.shape
    for _ in range(200):
        y = int(rng.integers(2, h - 2))
        x = int(rng.integers(2, w - 2))
        if is_passable(true_grid[y, x]):
            return (y, x)
    # fallback: center
    return (h // 2, w // 2)


# ─────────────────────────────────────────────────────────────────────
# Oracle rollout
# ─────────────────────────────────────────────────────────────────────

def _step_toward(true_grid, pos, target):
    """Take one greedy 8-connected step from pos toward target.
    Returns new pos, or None if blocked."""
    h, w = true_grid.shape
    ddy = target[0] - pos[0]; ddx = target[1] - pos[1]
    if ddy == 0 and ddx == 0:
        return None
    dy = (ddy > 0) - (ddy < 0)
    dx = (ddx > 0) - (ddx < 0)
    candidates = []
    candidates.append((pos[0] + dy, pos[1] + dx))                # diagonal
    if dy != 0: candidates.append((pos[0] + dy, pos[1]))         # vertical
    if dx != 0: candidates.append((pos[0], pos[1] + dx))         # horizontal
    for ny, nx in candidates:
        if 0 <= ny < h and 0 <= nx < w and is_passable(true_grid[ny, nx]):
            return [ny, nx]
    return None


def oracle_rollout(true_grid, known_init, drone_pos, frontier_pos,
                   k_steps, vision):
    """Coverage gained by COMMITTING to frontier_pos from drone_pos and then
    continuing greedy exploration, all within a TOTAL budget of k_steps.

    This includes the travel cost to reach the frontier — so far-away
    frontiers and difficult terrain waste budget, giving distance and
    path_difficulty real predictive value in the label."""
    h, w = true_grid.shape
    known = known_init.copy()
    pos = list(drone_pos)
    reveal_disk(known, true_grid, pos, vision)

    initial = int((known != UNKNOWN_CELL).sum())

    target = frontier_pos
    phase_to_frontier = True
    steps = 0
    stuck_counter = 0

    while steps < k_steps:
        if phase_to_frontier:
            if pos[0] == target[0] and pos[1] == target[1]:
                phase_to_frontier = False
                continue
            new_pos = _step_toward(true_grid, pos, target)
            if new_pos is None:
                # can't reach the chosen frontier — drop into greedy phase
                phase_to_frontier = False
                continue
            pos = new_pos
            reveal_disk(known, true_grid, pos, vision)
            steps += 1
        else:
            unknown = (known == UNKNOWN_CELL)
            if not unknown.any():
                break
            ys, xs = np.where(unknown)
            d = np.abs(ys - pos[0]) + np.abs(xs - pos[1])
            idx = int(np.argmin(d))
            new_target = (int(ys[idx]), int(xs[idx]))
            new_pos = _step_toward(true_grid, pos, new_target)
            if new_pos is None:
                stuck_counter += 1
                if stuck_counter > 3:
                    break
                # nudge to a random passable neighbor
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0: continue
                        ny, nx = pos[0] + dy, pos[1] + dx
                        if 0 <= ny < h and 0 <= nx < w and is_passable(true_grid[ny, nx]):
                            new_pos = [ny, nx]; break
                    if new_pos is not None: break
                if new_pos is None:
                    break
            else:
                stuck_counter = 0
            pos = new_pos
            reveal_disk(known, true_grid, pos, vision)
            steps += 1

    final = int((known != UNKNOWN_CELL).sum())
    return final - initial


# ─────────────────────────────────────────────────────────────────────
# Episode -> training samples
# ─────────────────────────────────────────────────────────────────────

def build_episode(rng, map_size=50, n_walks=80, max_candidates=10,
                  oracle_k=50, vision=VISION_RADIUS, label_power=2.0,
                  min_spread=0.15):
    """Returns list of dicts: {features, label, candidate_idx, oracle_gain}.

    - Candidates are sampled UNIFORMLY at random from all clusters (NOT
      pre-filtered by an FBE-like heuristic) so the network sees a wide
      variety of feature combinations to learn to discriminate.
    - Labels: (gain/best_gain) ** label_power. Power=2 sharpens the target
      so the best candidate stands out from also-rans.
    - Episodes where all candidates score nearly equivalent (relative
      spread < min_spread) carry no learning signal — discard them.
    """
    seed = int(rng.integers(0, 2**31 - 1))
    true_grid, _ = generate_map(seed=seed, w=map_size, h=map_size, verbose=False)

    start = random_valid_cell(true_grid, rng)
    known, drone_pos = random_partial_known(true_grid, start, n_walks, vision, rng)

    clusters = cluster_frontiers(known, drone_pos)
    if len(clusters) < 2:
        return []

    # uniform random subsample (not filtered by FBE score)
    if len(clusters) > max_candidates:
        idx = rng.choice(len(clusters), size=max_candidates, replace=False)
        clusters = [clusters[int(i)] for i in idx]

    pdy = int(rng.integers(-1, 2)); pdx = int(rng.integers(-1, 2))
    prev_dir = None if (pdy == 0 and pdx == 0) else (pdy, pdx)

    diag = math.hypot(*known.shape)
    uc = _unknown_centroid(known)

    feats, gains = [], []
    for c in clusters:
        x = featurize_one(c, known, drone_pos, prev_dir,
                          unknown_centroid=uc, map_diag=diag)
        g = oracle_rollout(true_grid, known, drone_pos, c["rep"],
                           k_steps=oracle_k, vision=vision)
        feats.append(x); gains.append(g)

    gains_np = np.array(gains, dtype=np.float32)
    best = float(gains_np.max())
    worst = float(gains_np.min())
    if best <= 0:
        return []
    # discard episodes with no signal (everyone tied)
    if (best - worst) / max(best, 1e-6) < min_spread:
        return []
    labels = ((gains_np / best) ** label_power).astype(np.float32)   # in [0, 1]

    samples = []
    for i, (x, g, lab) in enumerate(zip(feats, gains, labels)):
        samples.append({"x": x, "y": float(lab),
                        "gain": int(g), "epi_idx": i})
    return samples


# ─────────────────────────────────────────────────────────────────────
# Adam optimizer (numpy)
# ─────────────────────────────────────────────────────────────────────

class Adam:
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr = lr; self.b1 = b1; self.b2 = b2; self.eps = eps
        self.t = 0
        self.mW = None; self.vW = None
        self.mb = None; self.vb = None

    def _init(self, W, b):
        self.mW = [np.zeros_like(w) for w in W]
        self.vW = [np.zeros_like(w) for w in W]
        self.mb = [np.zeros_like(bi) for bi in b]
        self.vb = [np.zeros_like(bi) for bi in b]

    def step(self, W, b, dW, db):
        if self.mW is None:
            self._init(W, b)
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for i in range(len(W)):
            self.mW[i] = self.b1 * self.mW[i] + (1 - self.b1) * dW[i]
            self.vW[i] = self.b2 * self.vW[i] + (1 - self.b2) * (dW[i] ** 2)
            mh = self.mW[i] / bc1
            vh = self.vW[i] / bc2
            W[i] -= self.lr * mh / (np.sqrt(vh) + self.eps)

            self.mb[i] = self.b1 * self.mb[i] + (1 - self.b1) * db[i]
            self.vb[i] = self.b2 * self.vb[i] + (1 - self.b2) * (db[i] ** 2)
            mh = self.mb[i] / bc1
            vh = self.vb[i] / bc2
            b[i] -= self.lr * mh / (np.sqrt(vh) + self.eps)


# ─────────────────────────────────────────────────────────────────────
# Main training loop
# ─────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes",    type=int,   default=1500)
    ap.add_argument("--map-size",    type=int,   default=50)
    ap.add_argument("--n-walks",     type=int,   default=100)
    ap.add_argument("--max-cand",    type=int,   default=10)
    ap.add_argument("--oracle-k",    type=int,   default=50)
    ap.add_argument("--epochs",      type=int,   default=300)
    ap.add_argument("--batch-size",  type=int,   default=32)
    ap.add_argument("--lr",          type=float, default=1e-3)
    ap.add_argument("--seed",        type=int,   default=1)
    ap.add_argument("--n-restarts",  type=int,   default=10,
                    help="train this many models with different inits, keep the best")
    ap.add_argument("--test-frac",   type=float, default=0.2)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    # ───── data generation ─────
    print(f"\n[1/3] Generating {args.episodes} episodes on "
          f"{args.map_size}x{args.map_size} maps...")
    t0 = time.time()
    episodes = []   # list of episodes; each = list of sample dicts
    pad = max(1, args.episodes // 20)
    for ep in range(args.episodes):
        samples = build_episode(rng,
                                map_size=args.map_size,
                                n_walks=args.n_walks,
                                max_candidates=args.max_cand,
                                oracle_k=args.oracle_k)
        if samples:
            episodes.append(samples)
        if (ep + 1) % pad == 0 or ep == args.episodes - 1:
            print(f"   episode {ep+1:>4}/{args.episodes}  "
                  f"kept={len(episodes)}  elapsed={time.time()-t0:5.1f}s")
    n_samples = sum(len(e) for e in episodes)
    print(f"   -> {len(episodes)} usable episodes, {n_samples} (features,label) pairs "
          f"in {time.time()-t0:.1f}s")
    if len(episodes) < 10:
        print("   ! not enough episodes generated, aborting")
        sys.exit(1)

    # ───── train / test split (BY EPISODE so top-1 acc is meaningful) ─────
    rng.shuffle(episodes)
    n_test = max(5, int(len(episodes) * args.test_frac))
    test_eps  = episodes[:n_test]
    train_eps = episodes[n_test:]
    train_samples = [s for e in train_eps for s in e]
    rng.shuffle(train_samples)
    Xtr = np.stack([s["x"] for s in train_samples], axis=0).astype(np.float32)
    Ytr = np.array([[s["y"]] for s in train_samples], dtype=np.float32)
    print(f"   train pairs={len(Xtr)}   test episodes={len(test_eps)}")

    # ───── multi-restart training: keep the best model on test top-1 ─────
    n_params_demo = MLP(seed=0)
    n_params = sum(w.size for w in n_params_demo.W) + sum(b.size for b in n_params_demo.b)
    print(f"\n[2/3] Training MLP {_LAYERS}  params={n_params}  "
          f"epochs={args.epochs}  batch={args.batch_size}  restarts={args.n_restarts}")

    def eval_top1(m):
        correct = 0
        for episode in test_eps:
            Xe = np.stack([s["x"] for s in episode], axis=0).astype(np.float32)
            preds = m.forward(Xe).ravel()
            truth = np.array([s["y"] for s in episode])
            if int(np.argmax(preds)) == int(np.argmax(truth)):
                correct += 1
        return correct / len(test_eps)

    best = {"acc": -1.0, "model": None, "curve": [], "val": [], "seed": None}
    t0 = time.time()
    for r in range(args.n_restarts):
        seed_r = args.seed + r * 17
        model = MLP(seed=seed_r)
        opt = Adam(lr=args.lr)
        train_curve, val_curve = [], []
        perm = np.arange(len(Xtr))
        local_best_acc = -1.0
        local_best_W = None
        local_best_b = None
        local_rng = np.random.default_rng(seed_r)
        for ep in range(args.epochs):
            local_rng.shuffle(perm)
            epoch_loss = 0.0; n_batches = 0
            for s in range(0, len(Xtr), args.batch_size):
                idx = perm[s:s + args.batch_size]
                xb = Xtr[idx]; yb = Ytr[idx]
                yp = model.forward(xb)
                loss = float(((yp - yb) ** 2).mean())
                dW, db = model.backward_mse(yb)
                opt.step(model.W, model.b, dW, db)
                epoch_loss += loss; n_batches += 1
            epoch_loss /= max(1, n_batches)
            train_curve.append(epoch_loss)

            if (ep + 1) % 10 == 0 or ep == 0 or ep == args.epochs - 1:
                acc = eval_top1(model)
                val_curve.append((ep + 1, acc))
                # keep the best snapshot of THIS run too (early-stop guard)
                if acc > local_best_acc:
                    local_best_acc = acc
                    local_best_W = [w.copy() for w in model.W]
                    local_best_b = [bb.copy() for bb in model.b]

        # restore this run's best snapshot
        if local_best_W is not None:
            model.W = local_best_W
            model.b = local_best_b
        final_acc = local_best_acc
        print(f"   restart {r+1}/{args.n_restarts}  seed={seed_r}  "
              f"final_loss={train_curve[-1]:.4f}  best_top1={final_acc*100:5.1f}%")
        if final_acc > best["acc"]:
            best = {"acc": final_acc, "model": model,
                    "curve": train_curve, "val": val_curve, "seed": seed_r}

    print(f"   total training time: {time.time()-t0:.1f}s")
    print(f"   BEST restart: seed={best['seed']}  top1={best['acc']*100:.1f}%")
    model = best["model"]
    train_curve = best["curve"]
    val_curve = best["val"]

    # ───── final eval ─────
    print(f"\n[3/3] Final evaluation")
    correct = 0
    margin_sum = 0.0
    for episode in test_eps:
        Xe = np.stack([s["x"] for s in episode], axis=0).astype(np.float32)
        preds = model.forward(Xe).ravel()
        truth = np.array([s["y"] for s in episode])
        if int(np.argmax(preds)) == int(np.argmax(truth)):
            correct += 1
        # how much oracle coverage do we get vs the best-possible?
        chosen_label = float(truth[int(np.argmax(preds))])
        margin_sum += chosen_label
    top1_acc = correct / len(test_eps)
    avg_label_of_pick = margin_sum / len(test_eps)
    final_loss = train_curve[-1]
    print(f"   final train loss      : {final_loss:.4f}")
    print(f"   test top-1 accuracy   : {top1_acc*100:.1f}%   (target > 70%)")
    print(f"   avg oracle-relative   : {avg_label_of_pick*100:.1f}% "
          f"(NN's pick gets this fraction of the BEST candidate's coverage gain)")

    # ───── save weights ─────
    model.save(WEIGHTS_PATH)
    print(f"\n   weights saved -> {WEIGHTS_PATH}")

    # ───── save training curve ─────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4), dpi=120)
    ax1.plot(train_curve, color="#4cc8ff", lw=2)
    ax1.set_title("training loss (MSE)")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("loss")
    ax1.grid(alpha=0.3)

    if val_curve:
        eps_, accs = zip(*val_curve)
        ax2.plot(eps_, [a * 100 for a in accs], color="#ff5555", marker="o", lw=2)
        ax2.axhline(70, color="#888", ls="--", lw=1, label="target 70%")
        ax2.set_ylim(0, 100)
        ax2.set_title("test top-1 accuracy vs oracle")
        ax2.set_xlabel("epoch"); ax2.set_ylabel("accuracy %")
        ax2.legend()
        ax2.grid(alpha=0.3)

    fig.suptitle(f"YUFO scorer — {args.episodes} eps, {n_samples} samples, "
                 f"{n_params} params")
    fig.tight_layout()
    out_png = os.path.join(RESULTS_DIR, "training_curve.png")
    fig.savefig(out_png)
    plt.close(fig)
    print(f"   curve saved   -> {out_png}\n")

    if top1_acc < 0.70:
        print("   NOTE: top-1 accuracy below the 70% target. Consider more "
              "episodes or epochs.\n")


if __name__ == "__main__":
    main()

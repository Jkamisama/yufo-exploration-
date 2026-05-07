"""
YUFO V2 — oracle-labeled training data on real game-size 150x120 maps.

Per-sample:  6 frontier features + 1 classical score
Per-episode: 4 global features (for the gating net) + soft labels
Saves to data/train.npz
"""
import os, sys, time, math
import numpy as np
import multiprocessing as mp

from terrain import generate_map
from frontier import cluster_frontiers
from scorer_ai import featurize_one, _unknown_centroid
from train_scorer import random_partial_known, random_valid_cell, oracle_rollout
from config import VISION_RADIUS, UNKNOWN_CELL, B_WATER, B_OBSTACLE

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def classical_score(cluster, known, radius=8):
    """Yamauchi-FBE + EFP:
        score = (cluster_size + 0.5 * info_gain) / (distance + 1)
    where info_gain = # of UNKNOWN cells in a `radius`-window around the
    cluster's representative cell."""
    rep = cluster["rep"]
    h, w = known.shape
    y0 = max(0, rep[0] - radius); y1 = min(h, rep[0] + radius + 1)
    x0 = max(0, rep[1] - radius); x1 = min(w, rep[1] + radius + 1)
    info_gain = int(np.sum(known[y0:y1, x0:x1] == UNKNOWN_CELL))
    return float((cluster["size"] + 0.5 * info_gain) / (cluster["dist"] + 1.0))


def global_features(known, clusters):
    """4-dim state for the gating net.
       [coverage_pct, num_frontiers_norm, avg_cluster_size_norm, passable_density]"""
    coverage = float((known != UNKNOWN_CELL).mean())
    nf = min(1.0, len(clusters) / 20.0)
    if clusters:
        avg_sz = float(np.mean([c["size"] for c in clusters]))
    else:
        avg_sz = 0.0
    sz_norm = min(1.0, avg_sz / 30.0)
    known_mask = (known != UNKNOWN_CELL)
    if known_mask.any():
        impass = ((known == B_WATER) | (known == B_OBSTACLE))
        density = 1.0 - float(impass.sum()) / max(1, int(known_mask.sum()))
    else:
        density = 1.0
    return np.array([coverage, nf, sz_norm, density], dtype=np.float32)


def build_one(seed):
    rng = np.random.default_rng(seed)
    map_seed = int(rng.integers(0, 2**31 - 1))
    grid, _ = generate_map(seed=map_seed, w=150, h=120, verbose=False)

    # n_walks tuned so we expose ~25-35% of map (more unknown = more frontiers)
    n_walks = int(rng.integers(60, 160))
    start = random_valid_cell(grid, rng)
    known, drone_pos = random_partial_known(
        grid, start, n_walks=n_walks, vision=VISION_RADIUS, rng=rng,
    )

    clusters = cluster_frontiers(known, drone_pos, min_size=2)
    if len(clusters) < 2:
        return None

    if len(clusters) > 10:
        idx = rng.choice(len(clusters), size=10, replace=False)
        clusters = [clusters[int(i)] for i in idx]

    pdy = int(rng.integers(-1, 2)); pdx = int(rng.integers(-1, 2))
    prev_dir = None if (pdy == 0 and pdx == 0) else (pdy, pdx)

    diag = math.hypot(*known.shape)
    uc = _unknown_centroid(known)

    feats, gains, classics = [], [], []
    for c in clusters:
        x = featurize_one(c, known, drone_pos, prev_dir,
                          unknown_centroid=uc, map_diag=diag)
        # 50-step total budget: ~10-20 to travel + ~30 of greedy exploration
        g = oracle_rollout(grid, known, drone_pos, c["rep"],
                           k_steps=50, vision=VISION_RADIUS)
        cs = classical_score(c, known)
        feats.append(x); gains.append(g); classics.append(cs)

    gains_np = np.array(gains, dtype=np.float32)
    best = float(gains_np.max())
    if best <= 0:
        return None
    spread = (best - gains_np.min()) / max(best, 1e-6)
    if spread < 0.05:
        return None
    labels = (gains_np / best).astype(np.float32)
    g_feats = global_features(known, clusters)

    return {
        "X": np.stack(feats, axis=0).astype(np.float32),
        "C": np.array(classics, dtype=np.float32),
        "G": g_feats,
        "y": labels,
    }


def main():
    t0 = time.time()
    n_eps = 800
    seeds = list(range(7000, 7000 + n_eps))
    print(f"\n[PHASE 2] Generating {n_eps} episodes (150x120 maps) with 8-worker pool...")
    sys.stdout.flush()

    eps_data = []
    try:
        with mp.Pool(8) as pool:
            done = 0
            for result in pool.imap_unordered(build_one, seeds, chunksize=4):
                done += 1
                if result is not None:
                    eps_data.append(result)
                if done % 25 == 0 or done == n_eps:
                    print(f"   {done}/{n_eps}  kept={len(eps_data)}  "
                          f"elapsed={time.time()-t0:.1f}s")
                    sys.stdout.flush()
    except Exception as e:
        print(f"   multiprocessing fell back to sequential: {e}")
        for i, s in enumerate(seeds):
            r = build_one(s)
            if r is not None: eps_data.append(r)
            if (i + 1) % 25 == 0:
                print(f"   {i+1}/{n_eps}  kept={len(eps_data)}  elapsed={time.time()-t0:.1f}s")

    if len(eps_data) < 10:
        print(f"   !! only {len(eps_data)} usable episodes, aborting")
        sys.exit(1)

    Xs, Cs, ys, Gs, eps = [], [], [], [], []
    for ep_id, d in enumerate(eps_data):
        n = d["X"].shape[0]
        Xs.append(d["X"]); Cs.append(d["C"]); ys.append(d["y"])
        Gs.append(np.tile(d["G"][None, :], (n, 1)))
        eps.extend([ep_id] * n)

    X  = np.concatenate(Xs,  axis=0)
    C  = np.concatenate(Cs,  axis=0)
    G  = np.concatenate(Gs,  axis=0)
    y  = np.concatenate(ys,  axis=0)
    ep = np.array(eps, dtype=np.int64)

    out = os.path.join(DATA_DIR, "train.npz")
    np.savez(out, X=X, C=C, G=G, y=y, ep=ep)
    print(f"\n   Saved {len(eps_data)} episodes / {len(X)} samples -> {out}")
    print(f"   PHASE 2 elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()

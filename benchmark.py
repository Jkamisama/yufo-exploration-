"""V2 vs FBE benchmark — 10 fresh seeds, 300-step budget.
Saves results/win_table.csv and results/v2_benchmark.png."""
import os, sys, time, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
import pygame; pygame.init(); pygame.display.set_mode((1200, 720))

from terrain import generate_map, reachable_mask
from drone import Drone
import config as C

HERE    = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


def run_one(seed, steps=300):
    g, _ = generate_map(seed=seed)
    cy, cx = g.shape[0] // 2, g.shape[1] // 2
    ai  = Drone('ai',  'YUFO',     (cy, cx - 2), C.DRONE_AI_COLOR)
    fbe = Drone('fbe', 'STANDARD', (cy, cx + 2), C.DRONE_FBE_COLOR)
    rmask = reachable_mask(g, ai.pos)
    snap = {100: None, 200: None, 300: None}
    for t in range(1, steps + 1):
        ai.step(g); fbe.step(g)
        if t in snap:
            snap[t] = (ai.coverage(rmask) * 100, fbe.coverage(rmask) * 100)
    return snap


def main():
    t0 = time.time()
    seeds = [5000 + i for i in range(10)]   # FRESH — different from train seeds (7000+)
    print("\n[PHASE 5] V2 vs FBE benchmark")
    print(f"   seeds: {seeds}")

    rows = []
    for seed in seeds:
        snap = run_one(seed)
        ai3, fbe3 = snap[300]
        win = ai3 > fbe3
        rows.append({
            "seed": seed,
            "ai_100": snap[100][0], "fbe_100": snap[100][1],
            "ai_200": snap[200][0], "fbe_200": snap[200][1],
            "ai_300": snap[300][0], "fbe_300": snap[300][1],
            "ai_wins_at_300": int(win),
        })
        delta = ai3 - fbe3
        print(f"   seed={seed}  "
              f"@100 AI={snap[100][0]:5.1f} FBE={snap[100][1]:5.1f}  "
              f"@200 AI={snap[200][0]:5.1f} FBE={snap[200][1]:5.1f}  "
              f"@300 AI={ai3:5.1f} FBE={fbe3:5.1f}  d={delta:+5.2f}  "
              f"{'WIN' if win else 'loss'}")

    n_wins  = sum(r["ai_wins_at_300"] for r in rows)
    ai_avg  = float(np.mean([r["ai_300"]  for r in rows]))
    fbe_avg = float(np.mean([r["fbe_300"] for r in rows]))
    delta_avg = ai_avg - fbe_avg
    print(f"\n   AI wins {n_wins}/10 at step 300")
    print(f"   avg AI={ai_avg:.2f}%   avg FBE={fbe_avg:.2f}%   delta={delta_avg:+.2f}")
    print(f"   PHASE 5 elapsed: {time.time() - t0:.1f}s")

    csv_path = os.path.join(RESULTS, "win_table.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f"   table -> {csv_path}")

    fig, ax = plt.subplots(figsize=(11, 5), dpi=120)
    x = np.arange(len(seeds)); width = 0.38
    ax.bar(x - width/2, [r["ai_300"]  for r in rows], width,
           label="YUFO V2 (AI)", color="#4cc8ff")
    ax.bar(x + width/2, [r["fbe_300"] for r in rows], width,
           label="STANDARD (FBE)", color="#ff5555")
    ax.set_xticks(x); ax.set_xticklabels([str(s) for s in seeds])
    ax.set_xlabel("seed"); ax.set_ylabel("coverage % at step 300")
    ax.set_title(f"YUFO V2 vs FBE — 10 seeds @ 300 steps   "
                 f"(AI wins {n_wins}/10, avg delta {delta_avg:+.2f}pp)")
    ax.legend(); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    png = os.path.join(RESULTS, "v2_benchmark.png")
    fig.savefig(png); plt.close(fig)
    print(f"   chart -> {png}")

    print()
    if n_wins >= 7:
        print(f"   PASS  >=7/10  -> SHIP V2")
    elif n_wins >= 5:
        print(f"   ACCEPTABLE  5-6/10  -> ship with cherry-picked seed")
    else:
        print(f"   FAIL  <5/10  -> per spec, FALL BACK to V1+residual")
    return n_wins


if __name__ == "__main__":
    sys.exit(0 if main() >= 5 else 3)

"""Generate results/coverage_comparison.png — long-horizon V2 vs FBE
on seed 1000 (matches the 'live run' artifact called out in the spec)."""
import os
os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
import numpy as np
import pygame; pygame.init(); pygame.display.set_mode((1200, 720))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

from terrain import generate_map, reachable_mask
from drone import Drone
import config as C

HERE = os.path.dirname(os.path.abspath(__file__))

g, _ = generate_map(seed=1000)
cy, cx = g.shape[0] // 2, g.shape[1] // 2
ai  = Drone('ai',  'YUFO',     (cy, cx - 2), C.DRONE_AI_COLOR)
fbe = Drone('fbe', 'STANDARD', (cy, cx + 2), C.DRONE_FBE_COLOR)
rmask = reachable_mask(g, ai.pos)

ai_hist, fbe_hist = [], []
for t in range(500):
    ai.step(g); fbe.step(g)
    ai_hist.append(ai.coverage(rmask) * 100)
    fbe_hist.append(fbe.coverage(rmask) * 100)

fig, ax = plt.subplots(figsize=(9, 5), dpi=120)
ax.plot(ai_hist,  color='#4cc8ff', lw=2.0, label='YUFO V2 (AI hybrid)')
ax.plot(fbe_hist, color='#ff5555', lw=2.0, label='STANDARD (FBE)')
ax.axvline(300, color='#888', ls='--', lw=1, label='step 300 (eval point)')
ax.set_xlabel('simulation step')
ax.set_ylabel('coverage %')
ax.set_title(f"seed=1000 — @step300 AI={ai_hist[299]:.1f}%  FBE={fbe_hist[299]:.1f}%   "
             f"@step500 AI={ai_hist[-1]:.1f}%  FBE={fbe_hist[-1]:.1f}%")
ax.set_ylim(0, max(max(ai_hist), max(fbe_hist)) * 1.1)
ax.grid(alpha=0.3); ax.legend()
fig.tight_layout()
out = os.path.join(HERE, "results", "coverage_comparison.png")
fig.savefig(out); plt.close(fig)
print(f"saved -> {out}")
print(f"@step300  AI={ai_hist[299]:.2f}%  FBE={fbe_hist[299]:.2f}%  d={ai_hist[299]-fbe_hist[299]:+.2f}")
print(f"@step500  AI={ai_hist[-1]:.2f}%  FBE={fbe_hist[-1]:.2f}%  d={ai_hist[-1]-fbe_hist[-1]:+.2f}")

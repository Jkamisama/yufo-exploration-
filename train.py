"""
YUFO V2 — MLX training of Transformer + Gating + classical hybrid.

Loss: pairwise ranking (RankNet-style log-sigmoid) within each episode.
Optim: AdamW lr=3e-3 wd=1e-4. Up to 60 epochs, early stop on val plateau.
Saves models/yufo_v2.npz and results/training_curve_v2.png.
"""
import os, sys, time
import numpy as np

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(HERE, "data", "train.npz")
MODEL_DIR   = os.path.join(HERE, "models")
RESULTS_DIR = os.path.join(HERE, "results")
os.makedirs(MODEL_DIR,   exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────
# Architecture
# ─────────────────────────────────────────────────────────────────────

class TransformerBlock(nn.Module):
    def __init__(self, d=32, heads=2):
        super().__init__()
        self.ln1  = nn.LayerNorm(d)
        self.attn = nn.MultiHeadAttention(d, heads)
        self.ln2  = nn.LayerNorm(d)
        self.ff   = nn.Sequential(
            nn.Linear(d, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d),
        )

    def __call__(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h)
        x = x + self.ff(self.ln2(x))
        return x


class HybridModel(nn.Module):
    """Transformer scores frontiers; gating net produces alpha;
       hybrid = alpha * NN + (1-alpha) * classical (passed in at scoring time)."""

    def __init__(self, d=32, n_layers=2):
        super().__init__()
        self.proj   = nn.Linear(6, d)
        self.blocks = [TransformerBlock(d, 2) for _ in range(n_layers)]
        self.head   = nn.Linear(d, 1)
        self.g_l1   = nn.Linear(4, 16)
        self.g_l2   = nn.Linear(16, 1)

    def transformer(self, X):
        # X: (N, 6) -> NN scores (N,)
        h = self.proj(X)[None, :, :]                  # (1, N, d)
        for b in self.blocks:
            h = b(h)
        return self.head(h).squeeze(-1).squeeze(0)     # (N,)

    def gate(self, G):
        # G: (4,) -> alpha in [0,1]
        h = nn.relu(self.g_l1(G[None, :]))
        return mx.sigmoid(self.g_l2(h)).squeeze()

    def score_episode(self, X, C, G):
        nn_s = self.transformer(X)
        nn_n = (nn_s - nn_s.min()) / (nn_s.max() - nn_s.min() + 1e-6)
        c_n  = (C   - C.min())   / (C.max()   - C.min()   + 1e-6)
        alpha = self.gate(G)
        return alpha * nn_n + (1.0 - alpha) * c_n


# ─────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────

def load_episodes():
    d = np.load(DATA_PATH)
    X, C, G, y, ep = d["X"], d["C"], d["G"], d["y"], d["ep"]
    eps = []
    for eid in np.unique(ep):
        m = ep == eid
        eps.append((X[m], C[m], G[m][0], y[m]))
    return eps


def to_mx(eps_list):
    return [(mx.array(X.astype(np.float32)),
             mx.array(C.astype(np.float32)),
             mx.array(G.astype(np.float32)),
             mx.array(y.astype(np.float32))) for X, C, G, y in eps_list]


# ─────────────────────────────────────────────────────────────────────
# Loss + training
# ─────────────────────────────────────────────────────────────────────

def episode_loss(model, X, C, G, y):
    s = model.score_episode(X, C, G)
    diff = s[:, None] - s[None, :]
    label_diff = y[:, None] - y[None, :]
    mask = (label_diff > 0.05)
    log_sig = mx.log(mx.sigmoid(diff) + 1e-9)
    n_pairs = mask.sum()
    return -(log_sig * mask).sum() / mx.maximum(n_pairs, mx.array(1.0))


def batch_loss(model, batch):
    losses = []
    for X, C, G, y in batch:
        losses.append(episode_loss(model, X, C, G, y))
    return mx.stack(losses).mean()


def evaluate(model, val_eps):
    correct = 0
    alphas = []
    for X, C, G, y in val_eps:
        s = model.score_episode(X, C, G)
        a = model.gate(G)
        mx.eval(s, a)
        pred  = int(mx.argmax(s).item())
        truth = int(np.argmax(np.asarray(y)))
        alphas.append(float(a.item()))
        if pred == truth:
            correct += 1
    return correct / len(val_eps), float(np.mean(alphas))


def main():
    t0 = time.time()
    print("\n[PHASE 3] Training MLX hybrid model on", mx.default_device())

    eps = load_episodes()
    rng = np.random.default_rng(42)
    rng.shuffle(eps)
    n_val = max(15, int(len(eps) * 0.15))
    val_eps = to_mx(eps[:n_val])
    tr_eps  = to_mx(eps[n_val:])
    print(f"   train eps={len(tr_eps)}   val eps={len(val_eps)}")

    model = HybridModel()
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"   model params: {n_params}")

    LR = float(os.environ.get("YUFO_LR", "3e-3"))
    print(f"   lr={LR}")
    optimizer = optim.AdamW(learning_rate=LR, weight_decay=1e-4)
    loss_and_grad = nn.value_and_grad(model, batch_loss)

    train_curve, val_curve = [], []
    best_acc, plateau = -1.0, 0
    weights_path = os.path.join(MODEL_DIR, "yufo_v2.npz")

    BS = 16
    EPOCHS = 60
    for epoch in range(EPOCHS):
        idx = rng.permutation(len(tr_eps))
        ep_loss = 0.0; nb = 0
        for s in range(0, len(tr_eps), BS):
            batch = [tr_eps[i] for i in idx[s:s + BS]]
            loss, grads = loss_and_grad(model, batch)
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss)
            ep_loss += float(loss.item()); nb += 1
        ep_loss /= max(1, nb)
        train_curve.append(ep_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch == EPOCHS - 1:
            acc, alpha = evaluate(model, val_eps)
            val_curve.append((epoch + 1, acc, alpha))
            print(f"   epoch {epoch+1:>3}  loss={ep_loss:.4f}  "
                  f"val_top1={acc*100:5.1f}%  alpha={alpha:.2f}  "
                  f"t={time.time()-t0:.1f}s")
            if acc > best_acc:
                best_acc = acc
                model.save_weights(weights_path)
                plateau = 0
            else:
                plateau += 1
            if plateau >= 4 and epoch > 20:
                print(f"   plateau hit, early stop")
                break

    print(f"\n   best val_top1: {best_acc*100:.1f}%   weights -> {weights_path}")
    print(f"   PHASE 3 elapsed: {time.time()-t0:.1f}s")

    # plot
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), dpi=120)
    a1.plot(train_curve, color="#4cc8ff", lw=2)
    a1.set_title("training loss (pairwise rank)")
    a1.set_xlabel("epoch"); a1.set_ylabel("loss"); a1.grid(alpha=0.3)
    if val_curve:
        e, ac, al = zip(*val_curve)
        a2.plot(e, [a * 100 for a in ac], color="#ff5555", marker="o", lw=2,
                label="val top-1")
        a2.axhline(72, color="#888", ls="--", label="target 72%")
        a2.set_ylim(0, 100)
        a2.set_title("val top-1 accuracy")
        a2.set_xlabel("epoch"); a2.set_ylabel("%"); a2.legend(); a2.grid(alpha=0.3)
    fig.suptitle(f"YUFO V2 hybrid — params={n_params}, "
                 f"best top-1={best_acc*100:.1f}%")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "training_curve_v2.png"))
    plt.close(fig)
    print(f"   curve -> {os.path.join(RESULTS_DIR, 'training_curve_v2.png')}")

    if best_acc < 0.65:
        print("\n   ! best top-1 < 65% — per HARD RULE 1, would now retrain at lr=1e-3 once")
        sys.exit(2)


if __name__ == "__main__":
    main()

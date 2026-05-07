"""
YUFO V2 inference scorer — Transformer + Gating + Classical hybrid.
Loads weights from models/yufo_v2.npz at import.
"""
import os
import numpy as np
import mlx.core as mx

from train import HybridModel
from scorer_ai import featurize_batch
from generate_data import classical_score, global_features


HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "models", "yufo_v2.npz")

_MODEL = HybridModel()
_LOADED = False
if os.path.exists(WEIGHTS):
    try:
        _MODEL.load_weights(WEIGHTS)
        _LOADED = True
        print("Loaded YUFO V2 (Transformer+Classical Hybrid, MLX-trained)")
    except Exception as e:
        print(f"[scorer_v2] failed to load weights: {e}")
else:
    print("[scorer_v2] no V2 weights found — run `python train.py` first")


def is_loaded():
    return _LOADED


def _hybrid_scores(clusters, known, drone_pos, prev_dir):
    """Returns (np.ndarray scores, alpha float) for a list of clusters."""
    X = featurize_batch(clusters, known, drone_pos, prev_dir)        # (N, 6)
    C = np.array([classical_score(c, known) for c in clusters],
                 dtype=np.float32)                                    # (N,)
    G = global_features(known, clusters)                              # (4,)

    Xm = mx.array(X); Cm = mx.array(C); Gm = mx.array(G)
    if X.shape[0] == 1:
        # single-cluster fallback: hybrid normalization is degenerate.
        # Return classical only and alpha=0 — well-defined behavior.
        return np.array([1.0], dtype=np.float32), 0.0
    final = _MODEL.score_episode(Xm, Cm, Gm)
    alpha = _MODEL.gate(Gm)
    mx.eval(final, alpha)
    return np.asarray(final), float(alpha.item())


def pick_target(clusters, known, drone_pos, prev_dir):
    if not clusters:
        return None
    scores, _ = _hybrid_scores(clusters, known, drone_pos, prev_dir)
    return clusters[int(np.argmax(scores))]


def score_cluster(cluster, known, drone_pos, prev_dir):
    """Single-cluster scoring used by drone.py's fallback ranking when
    the primary pick is unreachable. Falls back to classical (well-defined
    on a single cluster)."""
    return classical_score(cluster, known)


def get_alpha(clusters, known, drone_pos, prev_dir):
    """Diagnostic — current gating alpha for the given state."""
    if len(clusters) < 2:
        return 0.0
    _, a = _hybrid_scores(clusters, known, drone_pos, prev_dir)
    return a

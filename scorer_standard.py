"""
Standard FBE scorer (Yamauchi-1997 style).

score(cluster) = info_gain / (distance + 1)
info_gain     = cluster_size

Picks the highest-scoring frontier cluster.
"""

def score_clusters(clusters):
    scored = []
    for c in clusters:
        info_gain = c["size"]
        score = info_gain / (c["dist"] + 1.0)
        scored.append((score, c))
    return scored


def pick_target(clusters, drone_pos):
    if not clusters:
        return None
    scored = score_clusters(clusters)
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored[0][1]

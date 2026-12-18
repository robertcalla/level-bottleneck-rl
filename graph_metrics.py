"""Grafo de navegacao, centralidade w(v), A* e metricas"""
import numpy as np
import networkx as nx


def build_graph(grid):
    H, W = grid.shape
    G = nx.Graph()
    for i in range(H):
        for j in range(W):
            if grid[i, j] == 0:
                G.add_node((i, j))
                for di, dj in ((1, 0), (0, 1)):
                    a, b = i + di, j + dj
                    if a < H and b < W and grid[a, b] == 0:
                        G.add_edge((i, j), (a, b))
    return G


def betweenness_map(grid):
    """w(v): betweenness centrality normalizada de cada celula livre."""
    G = build_graph(grid)
    bc = nx.betweenness_centrality(G, normalized=True)
    w = np.full(grid.shape, np.nan)
    for (i, j), v in bc.items():
        w[i, j] = v
    return w


def astar_path(grid, start, exit_):
    G = build_graph(grid)
    h = lambda a, b: abs(a[0] - b[0]) + abs(a[1] - b[1])
    return nx.astar_path(G, tuple(start), tuple(exit_), heuristic=h)


def flag_zscore(score, z=2.0):
    """Marca como gargalo as celulas com score >= media + z*desvio (so livres)."""
    vals = score[~np.isnan(score)]
    thr = vals.mean() + z * vals.std()
    idx = np.argwhere(np.nan_to_num(score, nan=-np.inf) >= thr)
    return {tuple(x) for x in idx}


def prf(flagged, truth):
    tp = len(flagged & truth)
    fp = len(flagged - truth)
    fn = len(truth - flagged)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def precision_at_k(score, truth):
    k = len(truth)
    s = np.nan_to_num(score, nan=-np.inf)
    order = np.argsort(s.ravel())[::-1][:k]
    top = {tuple(np.unravel_index(o, s.shape)) for o in order}
    return len(top & truth) / k


def visitation_entropy(visits, grid):
    """entropia de Shannon da distribuicao de visitas; tambem
    devolve a versao normalizada (H / log N_livres) e a cobertura."""
    free = grid == 0
    v = visits[free].astype(float)
    if v.sum() == 0:
        return 0.0, 0.0, 0.0
    p = v / v.sum()
    p = p[p > 0]
    Hh = float(-(p * np.log(p)).sum())
    return Hh, Hh / np.log(free.sum()), float((visits[free] > 0).mean())

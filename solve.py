#!/usr/bin/env python3
"""Frame Order solver: print the frames of a shuffled video in best-guess original order.

Idea: consecutive video frames look alike, so ordering the frames is a shortest Hamiltonian
path problem over a frame-distance matrix. We build the path greedily, then improve it with
2-opt and Or-opt local search. See NOTES.md.
"""
import os
import sys
import time

import numpy as np
from PIL import Image

FEATURE_W = 32          # width of the downsampled frame used for distances
L1_MAX_FRAMES = 1200    # exact L1 is O(n^2 * d); above this fall back to (fast) L2
TIME_BUDGET_S = float(os.environ.get("FRAME_ORDER_BUDGET", "20"))


# --------------------------------------------------------------------------- features
def load_features(directory, names):
    feats = []
    for name in names:
        with Image.open(os.path.join(directory, name)) as im:
            im = im.convert("RGB")
            w, h = im.size
            fw = min(FEATURE_W, w)
            fh = max(1, round(fw * h / w))
            small = im.resize((fw, fh), Image.BOX)
            feats.append(np.asarray(small, dtype=np.float32).ravel())
    return np.stack(feats)


def distance_matrix(feats):
    """L2 via the Gram matrix (fast, used for big videos and as a building block)."""
    sq = (feats ** 2).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * feats @ feats.T
    np.maximum(d2, 0, out=d2)
    d = np.sqrt(d2)
    np.fill_diagonal(d, 0)
    return d


def frame_distances(feats):
    """sqrt(L1) distance. Measured better than L2 on real clips (see NOTES.md)."""
    n = len(feats)
    if n > L1_MAX_FRAMES:
        return distance_matrix(feats)
    D = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        D[i] = np.abs(feats - feats[i]).sum(1)
    return np.sqrt(D)


# --------------------------------------------------------------------------- path
def greedy_path(D):
    """Greedy edge matching: take the shortest edges that keep every node at degree <= 2
    and create no cycle. Ends as a single Hamiltonian path."""
    n = len(D)
    if n <= 2:
        return list(range(n))
    iu = np.triu_indices(n, 1)
    order = np.argsort(D[iu], kind="stable")
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    deg = [0] * n
    adj = [[] for _ in range(n)]
    edges = 0
    for k in order:
        a, b = int(iu[0][k]), int(iu[1][k])
        if deg[a] >= 2 or deg[b] >= 2:
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        parent[ra] = rb
        deg[a] += 1
        deg[b] += 1
        adj[a].append(b)
        adj[b].append(a)
        edges += 1
        if edges == n - 1:
            break
    start = next(i for i in range(n) if deg[i] <= 1)
    path, prev, cur = [start], -1, start
    while True:
        nxt = [x for x in adj[cur] if x != prev]
        if not nxt:
            break
        prev, cur = cur, nxt[0]
        path.append(cur)
    return path


def two_opt(tour, D, deadline):
    """2-opt on a cyclic tour (vectorised over j). Returns True if anything improved."""
    n = len(tour)
    improved_any = False
    improved = True
    while improved and time.time() < deadline:
        improved = False
        for i in range(n - 2):
            a, b = tour[i], tour[i + 1]
            js = np.arange(i + 2, n if i > 0 else n - 1)
            if js.size == 0:
                continue
            c = tour[js]
            d = tour[(js + 1) % n]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            k = int(np.argmin(delta))
            if delta[k] < -1e-9:
                j = int(js[k])
                tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1].copy()
                improved = True
                improved_any = True
            if time.time() > deadline:
                break
    return improved_any


def or_opt(tour, D, deadline, max_seg=3):
    """Move segments of 1..max_seg nodes to their best position (both orientations)."""
    n = len(tour)
    improved_any = False
    improved = True
    while improved and time.time() < deadline:
        improved = False
        for L in range(1, max_seg + 1):
            i = 0
            while i < n:
                if time.time() > deadline:
                    return improved_any
                # segment tour[i..i+L-1] (cyclic indices via rolling the array)
                idx = [(i + t) % n for t in range(L)]
                prev = tour[(i - 1) % n]
                nxt = tour[(i + L) % n]
                s0, s1 = tour[idx[0]], tour[idx[-1]]
                remove_gain = D[prev, s0] + D[s1, nxt] - D[prev, nxt]
                rest = np.array([tour[(i + L + t) % n] for t in range(n - L)])
                u, v = rest[:-1], rest[1:]
                base = D[u, v]
                fwd = D[u, s0] + D[s1, v] - base
                rev = D[u, s1] + D[s0, v] - base
                kf, kr = int(np.argmin(fwd)), int(np.argmin(rev))
                best, k, flip = (fwd[kf], kf, False) if fwd[kf] <= rev[kr] else (rev[kr], kr, True)
                if best < remove_gain - 1e-9:
                    seg = [tour[j] for j in idx]
                    if flip:
                        seg = seg[::-1]
                    new = list(rest[:k + 1]) + seg + list(rest[k + 1:])
                    tour[:] = np.array(new)
                    improved = True
                    improved_any = True
                i += 1
    return improved_any


def solve_path(D, deadline):
    n = len(D)
    if n <= 3:
        return list(range(n))
    path = greedy_path(D)
    # Open path -> cycle with a dummy node that is equally far from everyone.
    Dz = np.zeros((n + 1, n + 1), dtype=D.dtype)
    Dz[:n, :n] = D
    tour = np.array(path + [n])
    while time.time() < deadline:
        a = two_opt(tour, Dz, deadline)
        b = or_opt(tour, Dz, deadline)
        if not (a or b):
            break
    t = list(tour)
    k = t.index(n)
    t = t[k + 1:] + t[:k]
    return t


# --------------------------------------------------------------------------- direction
def orient(path, feats):
    """Choose between the path and its reverse. Placeholder heuristic: see NOTES.md."""
    return path


# --------------------------------------------------------------------------- main
def order_frames(directory, budget=None):
    t0 = time.time()
    names = sorted(f for f in os.listdir(directory) if f.lower().endswith(".png"))
    if len(names) <= 1:
        return names
    feats = load_features(directory, names)
    D = frame_distances(feats)
    deadline = t0 + (TIME_BUDGET_S if budget is None else budget)
    path = solve_path(D, deadline)
    path = orient(path, feats)
    return [names[i] for i in path]


if __name__ == "__main__":
    for name in order_frames(sys.argv[1] if len(sys.argv) > 1 else "/frames"):
        print(name)

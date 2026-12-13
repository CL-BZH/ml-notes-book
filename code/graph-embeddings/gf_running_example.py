"""Graph factorization (GF) on the six-node running example of the chapter
"Shallow Graph Embedding Methods".

Runs the stochastic gradient algorithm of the chapter,

    e_ij = A_ij - y_i . y_j
    y_i <- y_i + eta (e_ij y_j - lambda y_i)
    y_j <- y_j + eta (e_ij y_i - lambda y_j)      (both from the old values)

over the 7 edges in random order, and prints the embeddings and the inner
products on edges and non-edges after a short and a long training.  The
numbers and the coordinates of the figure "GF embedding of the running
example" are the output of this script (seed 0).

Usage:  python gf_running_example.py [--seeds 0 1 2 ...]
Requires numpy only.
"""
import argparse
import itertools

import numpy as np

EDGES = [(1, 2), (1, 3), (2, 3), (2, 4), (4, 5), (4, 6), (5, 6)]
N, D = 6, 2
ETA, LAM = 0.05, 0.01
SNAPSHOTS = (2000, 5000, 10000, 20000, 50000)   # epochs that are reported

E0 = [(i - 1, j - 1) for i, j in EDGES]
NON_EDGES = [p for p in itertools.combinations(range(N), 2) if p not in E0]


def loss(Y):
    """GF loss: edges counted once, penalty (lambda/2) sum_i ||y_i||^2."""
    fit = sum((1.0 - Y[i] @ Y[j]) ** 2 for i, j in E0)
    return 0.5 * fit + 0.5 * LAM * np.sum(Y ** 2)


def train(seed, snapshots=SNAPSHOTS):
    rng = np.random.default_rng(seed)
    Y = rng.normal(0.0, np.sqrt(1.0 / D), size=(N, D))   # N(0, 1/d) entries
    out = {}
    for epoch in range(1, max(snapshots) + 1):
        for k in rng.permutation(len(E0)):
            i, j = E0[k]
            e = 1.0 - Y[i] @ Y[j]
            yi, yj = Y[i].copy(), Y[j].copy()
            Y[i] = yi + ETA * (e * yj - LAM * yi)
            Y[j] = yj + ETA * (e * yi - LAM * yj)
        if epoch in snapshots:
            out[epoch] = Y.copy()
    return out


def describe(Y):
    G = Y @ Y.T
    on = [G[i, j] for i, j in E0]
    off = [G[i, j] for i, j in NON_EDGES]
    ang = np.degrees(np.arctan2(Y[:, 1], Y[:, 0]))
    # angular spread, robust to the +-180 degree cut
    c = np.exp(1j * np.radians(ang))
    spread = np.degrees(np.max(np.abs(np.angle(c[:, None] / c[None, :]))))
    return min(on), max(on), min(off), max(off), spread


def canonical(Y):
    """Rotate/reflect so that the mean direction is the first axis and
    node 1 has a non-negative second coordinate (the loss is invariant)."""
    m = Y.mean(axis=0)
    a = np.arctan2(m[1], m[0])
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    Z = Y @ R.T
    if Z[0, 1] < 0:
        Z[:, 1] *= -1
    return Z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    np.set_printoptions(precision=3, suppress=True)
    for seed in args.seeds:
        snaps = train(seed)
        for epoch, Y in snaps.items():
            lo, hi, nlo, nhi, spread = describe(Y)
            print(f"seed {seed}, {epoch} epochs: loss {loss(Y):.5f}, "
                  f"edges {lo:.3f}..{hi:.3f}, non-edges {nlo:.3f}..{nhi:.3f},"
                  f" angular spread {spread:.1f} deg")
            if seed == args.seeds[0] and epoch in (2000, 50000):
                print("  coordinates (rotated to the mean direction):")
                for k, row in enumerate(canonical(Y), start=1):
                    print(f"    node {k}: ({row[0]:.3f}, {row[1]:.3f})")
    # the common-vector configuration y_i = u for all i
    # minimizes 7/2 (1 - s)^2 + 3 lam s over s = ||u||^2
    s = 1.0 - 6 * LAM / 14
    print(f"collapsed configuration: ||u||^2 = {s:.4f}, "
          f"loss = {3.5 * (1 - s) ** 2 + 3 * LAM * s:.5f}")


if __name__ == "__main__":
    main()

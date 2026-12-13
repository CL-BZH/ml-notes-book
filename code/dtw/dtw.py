"""Dynamic time warping: the function of the chapter "Dynamic Time Warping",
with the checks of the chapter as assertions.

Run:  python dtw.py
"""
import numpy as np

def dtw(x, y, q=2):
    """DTW between sequences x (length n) and y (length m).

    A sequence is a list of n numbers, or an n x d array of n vectors.
    Returns (D[n, m] ** (1/q), optimal path as a list of (i, j), 0-based),
    where D is the cumulative cost with local cost ||x_i - y_j||^q."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim == 1:
        x = x[:, None]  # n scalars -> n vectors of dimension 1
    if y.ndim == 1:
        y = y[:, None]
    n, m = len(x), len(y)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = np.linalg.norm(x[i - 1] - y[j - 1]) ** q
            D[i, j] = cost + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    # backtrack from (n, m) to (1, 1); ties: diagonal first
    i, j, path = n, m, [(n - 1, m - 1)]
    while (i, j) != (1, 1):
        steps = [(i - 1, j - 1), (i - 1, j), (i, j - 1)]
        i, j = min(steps, key=lambda s: D[s])
        path.append((i - 1, j - 1))
    return float(D[n, m] ** (1.0 / q)), path[::-1]



if __name__ == "__main__":
    # the worked table of the chapter: DTW_2 = sqrt(2) and its path
    dist, path = dtw([1, 3, 4, 2], [1, 2, 4, 3, 2])
    assert abs(dist - 2 ** 0.5) < 1e-12
    assert path == [(0, 0), (1, 1), (2, 2), (2, 3), (3, 4)]
    # the same sequences given as n x 1 arrays
    assert dtw([[1], [3], [4], [2]], [[1], [2], [4], [3], [2]]) == (dist, path)
    # a repeated first sample costs nothing
    dist, path = dtw([1, 2, 3, 4], [1, 1, 2, 3, 4])
    assert dist == 0.0
    assert path == [(0, 0), (0, 1), (1, 2), (2, 3), (3, 4)]
    # DTW is not a metric (q = 1): d(u, w) > d(u, v) + d(v, w)
    u, v, w = [0, 0], [0, 1], [0, 1, 1]
    assert (dtw(u, v, 1)[0], dtw(v, w, 1)[0], dtw(u, w, 1)[0]) == (1, 0, 2)
    # vectors of dimension 2
    assert dtw([[0, 0], [1, 1]], [[0, 0], [1, 1], [1, 1]])[0] == 0.0
    print("all checks passed")

"""SDNE on Zachary's karate club graph (chapter "Graph Autoencoders").

A NumPy implementation with hand-written gradients of the experiment of the
section "Visualization example":

    encoder 34 -> 16 -> 2, decoder 2 -> 16 -> 34,
    tanh hidden units, linear code layer, sigmoid outputs,
    loss  L_2nd + alpha L_1st + lambda L_reg   (beta = 5, lambda = 1e-4),
    Adam (learning rate 0.01), 3000 full-batch steps,
    weights and biases uniform in [-1/sqrt(fan_in), 1/sqrt(fan_in)].

For each alpha it trains from several seeds and reports the fraction of
members that a least-squares linear classifier on the two coordinates (with
intercept) puts on the side of their faction, and the largest coordinate in
absolute value.  With --coords it prints the embedding of the first seed
(the coordinates plotted in the figure of the chapter) and the separator.

Usage:  python sdne_karate.py [--seeds 20] [--coords] [--check]
Requires numpy only.
"""
import argparse

import numpy as np

EDGES = [
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 10),
    (0, 11), (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31), (1, 2),
    (1, 3), (1, 7), (1, 13), (1, 17), (1, 19), (1, 21), (1, 30), (2, 3),
    (2, 7), (2, 8), (2, 9), (2, 13), (2, 27), (2, 28), (2, 32), (3, 7),
    (3, 12), (3, 13), (4, 6), (4, 10), (5, 6), (5, 10), (5, 16), (6, 16),
    (8, 30), (8, 32), (8, 33), (9, 33), (13, 33), (14, 32), (14, 33),
    (15, 32), (15, 33), (18, 32), (18, 33), (19, 33), (20, 32), (20, 33),
    (22, 32), (22, 33), (23, 25), (23, 27), (23, 29), (23, 32), (23, 33),
    (24, 25), (24, 27), (24, 31), (25, 31), (26, 29), (26, 33), (27, 33),
    (28, 31), (28, 33), (29, 32), (29, 33), (30, 32), (30, 33), (31, 32),
    (31, 33), (32, 33),
]
MR_HI = [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 16, 17, 19, 21]
N = 34
SIZES = [34, 16, 2, 16, 34]
BETA, LAM, LR, STEPS = 5.0, 1e-4, 0.01, 3000

A = np.zeros((N, N))
for i, j in EDGES:
    A[i, j] = A[j, i] = 1.0
LAP = np.diag(A.sum(axis=1)) - A           # L = D - A
B = np.where(A > 0, BETA, 1.0)             # SDNE weights
LABEL = -np.ones(N)
LABEL[MR_HI] = 1.0


def init(rng):
    params = []
    for fan_in, fan_out in zip(SIZES[:-1], SIZES[1:]):
        b = 1.0 / np.sqrt(fan_in)
        params.append(rng.uniform(-b, b, (fan_in, fan_out)))
        params.append(rng.uniform(-b, b, fan_out))
    return params


def forward(params):
    W1, b1, W2, b2, W3, b3, W4, b4 = params
    H1 = np.tanh(A @ W1 + b1)
    Y = H1 @ W2 + b2                        # codes (embeddings), n x 2
    H2 = np.tanh(Y @ W3 + b3)
    O = 1.0 / (1.0 + np.exp(-(H2 @ W4 + b4)))   # reconstructed rows
    return H1, Y, H2, O


def loss_and_grad(params, alpha):
    W1, b1, W2, b2, W3, b3, W4, b4 = params
    H1, Y, H2, O = forward(params)
    l2nd = np.sum(((O - A) * B) ** 2)
    l1st = 2.0 * np.trace(Y.T @ LAP @ Y)    # sum_ij A_ij ||y_i - y_j||^2
    lreg = sum(np.sum(W ** 2) for W in (W1, W2, W3, W4))
    total = l2nd + alpha * l1st + LAM * lreg
    dO = 2.0 * (O - A) * B * B
    dZ4 = dO * O * (1.0 - O)
    gW4, gb4 = H2.T @ dZ4 + 2 * LAM * W4, dZ4.sum(axis=0)
    dZ3 = (dZ4 @ W4.T) * (1.0 - H2 ** 2)
    gW3, gb3 = Y.T @ dZ3 + 2 * LAM * W3, dZ3.sum(axis=0)
    dY = dZ3 @ W3.T + alpha * 4.0 * LAP @ Y
    gW2, gb2 = H1.T @ dY + 2 * LAM * W2, dY.sum(axis=0)
    dZ1 = (dY @ W2.T) * (1.0 - H1 ** 2)
    gW1, gb1 = A.T @ dZ1 + 2 * LAM * W1, dZ1.sum(axis=0)
    return total, [gW1, gb1, gW2, gb2, gW3, gb3, gW4, gb4]


def train(alpha, seed):
    rng = np.random.default_rng(seed)
    params = init(rng)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, STEPS + 1):
        _, grads = loss_and_grad(params, alpha)
        for k, g in enumerate(grads):       # Adam
            m[k] = 0.9 * m[k] + 0.1 * g
            v[k] = 0.999 * v[k] + 0.001 * g ** 2
            mhat = m[k] / (1 - 0.9 ** t)
            vhat = v[k] / (1 - 0.999 ** t)
            params[k] = params[k] - LR * mhat / (np.sqrt(vhat) + 1e-8)
    _, Y, _, O = forward(params)
    return Y, O


def readout(Y):
    """Least-squares linear classifier on (y_1, y_2, 1)."""
    X = np.c_[Y, np.ones(N)]
    w = np.linalg.lstsq(X, LABEL, rcond=None)[0]
    wrong = [i for i in range(N) if np.sign(X @ w)[i] != LABEL[i]]
    return 1.0 - len(wrong) / N, wrong, w


def gradient_check(alpha=1.0, seed=0, eps=1e-6):
    rng = np.random.default_rng(seed)
    params = init(rng)
    _, grads = loss_and_grad(params, alpha)
    worst = 0.0
    for k in range(len(params)):
        for _ in range(5):
            idx = tuple(rng.integers(0, s) for s in params[k].shape)
            old = params[k][idx]
            params[k][idx] = old + eps
            up, _ = loss_and_grad(params, alpha)
            params[k][idx] = old - eps
            down, _ = loss_and_grad(params, alpha)
            params[k][idx] = old
            num = (up - down) / (2 * eps)
            worst = max(worst, abs(num - grads[k][idx]) / (1 + abs(num)))
    print(f"gradient check: largest relative error {worst:.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.0, 0.01, 0.1, 1.0])
    ap.add_argument("--coords", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        gradient_check()
    for alpha in args.alphas:
        acc, big, mse, tally = [], [], [], {}
        for seed in range(args.seeds):
            Y, O = train(alpha, seed)
            a, wrong, w = readout(Y)
            acc.append(a)
            big.append(np.abs(Y).max())
            mse.append(np.mean((O - A) ** 2))
            for i in wrong:
                tally[i] = tally.get(i, 0) + 1
            if seed == 0 and args.coords:
                print(f"alpha = {alpha:g}, seed 0: misclassified {wrong}, "
                      f"separator {w[0]:.3f} y1 + {w[1]:.3f} y2 + "
                      f"{w[2]:.3f} = 0")
                for i in range(N):
                    side = "Hi" if LABEL[i] > 0 else "Officer"
                    print(f"  {i:2d} {side:8s} ({Y[i, 0]:.3f}, {Y[i, 1]:.3f})")
        acc = 100 * np.array(acc)
        often = sorted(tally.items(), key=lambda kv: -kv[1])[:3]
        print(f"alpha = {alpha:g}: accuracy mean {acc.mean():.0f}%, "
              f"median {np.median(acc):.0f}%, "
              f"min {acc.min():.0f}%, max {acc.max():.0f}%, "
              f"{int(np.sum(acc >= 90))}/{len(acc)} runs >= 90%; "
              f"max |y| median {np.median(big):.2f}; "
              f"reconstruction MSE mean {np.mean(mse):.3f}; "
              f"most often misclassified (node, runs): {often}")

if __name__ == "__main__":
    main()

"""Scale of the pre-activations with depth for three initializations.

Reproduces the table of the example "Fifty layers" of the chapter
"Activation Functions": a network of 50 layers of width 256, fed with 1000
standard Gaussian inputs, with Gaussian weights of variance s^2 = c / n and
zero biases. Prints the standard deviation of the pre-activations at layers
1, 10, 20 and 50, for one draw of the weights (seed 0), and the range of the
layer-20 value over 20 other draws, which shows the size of the
fluctuations at this width.

Run:  python init_scale.py
"""
import numpy as np

WIDTH, DEPTH, N_INPUTS = 256, 50, 1000
LAYERS = (1, 10, 20, 50)


def scales(activation, c, seed):
    """Std of the pre-activations at the layers LAYERS, weights N(0, c/n)."""
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((N_INPUTS, WIDTH))
    out = {}
    for layer in range(1, DEPTH + 1):
        w = rng.standard_normal((WIDTH, WIDTH)) * np.sqrt(c / WIDTH)
        z = a @ w.T
        out[layer] = z.std()
        a = np.maximum(z, 0.0) if activation == "relu" else np.tanh(z)
    return [out[layer] for layer in LAYERS]


if __name__ == "__main__":
    rows = [("ReLU, s^2 = 1/n", "relu", 1.0),
            ("ReLU, s^2 = 2/n (He)", "relu", 2.0),
            ("tanh, s^2 = 1/n (LeCun)", "tanh", 1.0)]
    print(f"{'':26s}" + "".join(f"layer {k:<6d}" for k in LAYERS))
    for name, activation, c in rows:
        values = scales(activation, c, seed=0)
        print(f"{name:26s}" + "".join(f"{v:<12.3g}" for v in values))
    print("prediction 2^(-(l-1)/2):  "
          + "".join(f"{2.0 ** (-(k - 1) / 2):<12.3g}" for k in LAYERS))
    print("\nlayer 20 over seeds 1..20 (min, max):")
    for name, activation, c in rows:
        v20 = [scales(activation, c, seed)[2] for seed in range(1, 21)]
        print(f"{name:26s}{min(v20):.3g}  {max(v20):.3g}")

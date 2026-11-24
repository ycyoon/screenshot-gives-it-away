"""Cluster bootstrap CIs, user-level sign-flip permutation tests and equivalence (TOST via 90% CI).
"""
import numpy as np
import pandas as pd

MARGIN = 0.05
rng = np.random.default_rng(0)


def boot_ci(d, users, level=0.95, n=4000):
    """Cluster bootstrap CI of the mean of per-item values d grouped by users."""
    df = pd.DataFrame({"u": users, "d": d})
    g = df.groupby("u").d.agg(["sum", "count"])
    s, c = g["sum"].to_numpy(), g["count"].to_numpy()
    idx = rng.integers(0, len(g), size=(n, len(g)))
    stats = s[idx].sum(1) / c[idx].sum(1)
    a = (1 - level) / 2
    return [float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))]


def signflip_p(d, users, n=10000):
    """Two-sided user-level sign-flip permutation test of mean(d) = 0."""
    df = pd.DataFrame({"u": users, "d": d})
    g = df.groupby("u").d.agg(["sum", "count"])
    s, N = g["sum"].to_numpy(), df.shape[0]
    obs = abs(s.sum() / N)
    flips = rng.choice([-1, 1], size=(n, len(s)))
    null = np.abs((flips * s).sum(1) / N)
    return float((1 + (null >= obs - 1e-12).sum()) / (n + 1))


def summarize(d, users, equiv=True):
    d, users = np.asarray(d, float), np.asarray(users)
    out = {"n": int(len(d)), "clusters": int(len(set(users))), "mean": float(d.mean()), "CI95": boot_ci(d, users),
           "perm_p": signflip_p(d, users)}
    if equiv:
        ci90 = boot_ci(d, users, level=0.90)
        out.update(CI90=ci90, equivalent_within_0_05=bool(ci90[0] > -MARGIN and ci90[1] < MARGIN))
    return out



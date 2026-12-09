"""Plain statistics (standard library only).

Seeds are independent blocks, so every test here treats one number per seed
(a player's mean score over the seed's rotated matches) as one observation.
With thousands of seeds the normal approximation to the t distribution is
exact to well under 0.1% of the interval width.
"""
from __future__ import annotations

import math


def mean_ci(xs, z: float = 1.959963984540054) -> dict:
    n = len(xs)
    if n < 2:
        raise ValueError("need at least two observations")
    m = math.fsum(xs) / n
    var = math.fsum((x - m) ** 2 for x in xs) / (n - 1)
    se = math.sqrt(var / n)
    return {"n": n, "mean": m, "sd": math.sqrt(var), "se": se, "lo": m - z * se, "hi": m + z * se}


def norm_sf(x: float) -> float:
    """P(Z > x) for a standard normal Z."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def one_sided_p(xs) -> float:
    """p-value for H0: mean <= 0 against H1: mean > 0."""
    s = mean_ci(xs)
    if s["se"] == 0:
        return 0.0 if s["mean"] > 0 else 1.0
    return norm_sf(s["mean"] / s["se"])


def two_sided_p(xs) -> float:
    s = mean_ci(xs)
    if s["se"] == 0:
        return 0.0 if s["mean"] != 0 else 1.0
    return 2.0 * norm_sf(abs(s["mean"]) / s["se"])


def paired(a: dict, b: dict) -> list:
    """Per-seed differences a - b over the seeds both have."""
    keys = sorted(set(a) & set(b))
    return [a[k] - b[k] for k in keys]


def holm(pvals: dict, alpha: float = 0.05) -> dict:
    """Holm-Bonferroni: {name: (p, adjusted p, rejected)}."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out = {}
    running = 0.0
    still = True
    for i, (name, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)
        rejected = still and p <= alpha / (m - i)
        if not rejected:
            still = False
        out[name] = (p, running, rejected)
    return out

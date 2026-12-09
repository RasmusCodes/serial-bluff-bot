"""Small exact probability helpers shared by the players and the bot.

Everything here uses only +, -, *, / and comparisons, in a fixed order, so the
JavaScript port (js/bot.js) reproduces the same floating-point numbers bit for
bit. Keep it that way: no math.exp/log/pow, no sum() over unordered things.
"""
from __future__ import annotations

_TAIL_CACHE: dict = {}


def binom_pmf(trials: int, p: float) -> list:
    """P(Bin(trials, p) = k) for k = 0..trials, by the multiplicative recurrence."""
    q = 1.0 - p
    r = p / q
    x = 1.0
    for _ in range(trials):
        x = x * q
    pmf = [0.0] * (trials + 1)
    pmf[0] = x
    for k in range(trials):
        pmf[k + 1] = pmf[k] * (trials - k) / (k + 1) * r
    return pmf


def tail_from_pmf(pmf: list) -> list:
    """S[k] = P(X >= k) for k = 0..len(pmf); S[0] is set to exactly 1."""
    n = len(pmf) - 1
    s = [0.0] * (n + 2)
    acc = 0.0
    for k in range(n, -1, -1):
        acc = acc + pmf[k]
        s[k] = acc
    s[0] = 1.0
    return s


def binom_tail(trials: int, values: int) -> list:
    """Cached tail of Bin(trials, 1/values)."""
    key = (trials, values)
    s = _TAIL_CACHE.get(key)
    if s is None:
        s = tail_from_pmf(binom_pmf(trials, 1.0 / values))
        _TAIL_CACHE[key] = s
    return s


def tail_at(s: list, k: int) -> float:
    """P(X >= k) from a tail table, for any integer k."""
    if k <= 0:
        return 1.0
    if k >= len(s):
        return 0.0
    return s[k]


def conv(a: list, b: list) -> list:
    """Distribution of the sum of two independent counts."""
    out = [0.0] * (len(a) + len(b) - 1)
    for i in range(len(a)):
        ai = a[i]
        if ai == 0.0:
            continue
        for j in range(len(b)):
            out[i + j] = out[i + j] + ai * b[j]
    return out


def poly_mul_trunc(a: list, b: list, deg: int) -> list:
    """Product of two polynomials (coefficient lists), truncated at degree ``deg``."""
    out = [0.0] * (deg + 1)
    for i in range(min(len(a), deg + 1)):
        ai = a[i]
        if ai == 0.0:
            continue
        top = min(len(b) - 1, deg - i)
        for j in range(top + 1):
            out[i + j] = out[i + j] + ai * b[j]
    return out


def tail_of(dist: list) -> list:
    """S[k] = P(X >= k) for a distribution list (S[0] = total mass)."""
    n = len(dist)
    s = [0.0] * (n + 1)
    acc = 0.0
    for k in range(n - 1, -1, -1):
        acc = acc + dist[k]
        s[k] = acc
    return s


def inv_factorials(n: int) -> list:
    out = [1.0] * (n + 1)
    for k in range(1, n + 1):
        out[k] = out[k - 1] / k
    return out

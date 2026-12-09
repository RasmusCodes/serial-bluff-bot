"""Baseline players.

* ``RandomPlayer``: picks uniformly among calling (when allowed) and the
  cheapest legal raise in each digit. ``RandomPlayer(menu="all")`` picks
  uniformly among every legal action instead (almost always an absurd bid).
* ``ProbabilityPlayer``: binomial odds from its own hand only. Calls when the
  standing bid is less likely than not to be true (P < 0.5); otherwise makes
  the cheapest raise on the digit it holds most of.
* ``BlufferPlayer``: calls only when the standing bid looks very unlikely
  (P < 0.25); half of its raises are on a random digit instead of its best one,
  and a quarter of them jump one quantity higher than needed.
"""
from __future__ import annotations

from .probs import binom_tail, tail_at
from .rules import CALL, bid, count_digits, rules_from_state


def t_choice(counts, standing, rules) -> int | None:
    """The digit a "most-held" raiser picks: most copies in hand, counting the
    extra copy needed to rebid a digit ranked at or below the standing digit;
    ties go to the cheaper bid (same quantity first, then lower rank).
    None if no raise exists."""
    rank = rules.rank
    best, best_eff, best_o, best_rank = None, 0, 0, 0
    for d in range(rules.values):
        if rules.min_q(d, standing) > rules.max_q:
            continue
        o = 0 if standing is None or rank[d] > rank[standing["d"]] else 1
        eff = counts[d] - o
        if (best is None or eff > best_eff or (eff == best_eff and o < best_o)
                or (eff == best_eff and o == best_o and rank[d] < best_rank)):
            best, best_eff, best_o, best_rank = d, eff, o, rank[d]
    return best


def own_hand_plausibility(rules, counts, q: int, d: int) -> float:
    """P(at least q copies of d) from one player's own hand, the rest unseen."""
    s = binom_tail((rules.players - 1) * rules.digits, rules.values)
    return tail_at(s, q - counts[d])


def _pick(rng, n: int) -> int:
    i = int(rng() * n)
    return n - 1 if i >= n else i


class RandomPlayer:
    def __init__(self, menu: str = "cheapest"):
        if menu not in ("cheapest", "all"):
            raise ValueError(menu)
        self.menu = menu
        self.name = "random" if menu == "cheapest" else "random-any"

    def distribution(self, state) -> list:
        rules = rules_from_state(state)
        standing = state["standing"]
        options = [dict(CALL)] if standing is not None else []
        if self.menu == "cheapest":
            options += [bid(q, d) for q, d in rules.cheapest_raises(standing)]
        else:
            lo = -1 if standing is None else rules.key(standing["q"], standing["d"])
            lo_key = max(lo + 1, rules.key(1, rules.order[0]))
            for k in range(lo_key, rules.key(rules.max_q, rules.top_digit) + 1):
                q, r = divmod(k, rules.values)
                options.append(bid(q, rules.order[r]))
        return [(o, 1.0 / len(options)) for o in options]

    def decide(self, state, rng):
        rules = rules_from_state(state)
        standing = state["standing"]
        options = [dict(CALL)] if standing is not None else []
        if self.menu == "cheapest":
            options += [bid(q, d) for q, d in rules.cheapest_raises(standing)]
            return options[_pick(rng, len(options))]
        # uniform over all legal actions without listing them
        lo = -1 if standing is None else rules.key(standing["q"], standing["d"])
        hi = rules.key(rules.max_q, rules.top_digit)
        lo_key = max(lo + 1, rules.key(1, rules.order[0]))
        n_raises = hi - lo_key + 1 if hi >= lo_key else 0
        i = _pick(rng, len(options) + n_raises)
        if i < len(options):
            return options[i]
        k = lo_key + (i - len(options))
        q, r = divmod(k, rules.values)
        return bid(q, rules.order[r])


class ProbabilityPlayer:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.name = "probability" if threshold == 0.5 else f"probability-{threshold:g}"

    def decide(self, state, rng):
        rules = rules_from_state(state)
        counts = count_digits(state["hand"], rules.values)
        standing = state["standing"]
        if standing is not None:
            p = own_hand_plausibility(rules, counts, standing["q"], standing["d"])
            if p < self.threshold or not rules.can_raise(standing):
                return dict(CALL)
        d = t_choice(counts, standing, rules)
        return bid(rules.min_q(d, standing), d)

    def distribution(self, state) -> list:
        return [(self.decide(state, None), 1.0)]


class BlufferPlayer:
    def __init__(self, threshold: float = 0.25, bluff: float = 0.5, jump: float = 0.25):
        self.threshold, self.bluff, self.jump = threshold, bluff, jump
        self.name = "bluffer"

    def decide(self, state, rng):
        rules = rules_from_state(state)
        counts = count_digits(state["hand"], rules.values)
        standing = state["standing"]
        if standing is not None:
            p = own_hand_plausibility(rules, counts, standing["q"], standing["d"])
            if p < self.threshold or not rules.can_raise(standing):
                return dict(CALL)
        if rng() < self.bluff:
            options = rules.cheapest_raises(standing)
            q, d = options[_pick(rng, len(options))]
        else:
            d = t_choice(counts, standing, rules)
            q = rules.min_q(d, standing)
        if rng() < self.jump and q + 1 <= rules.max_q:
            q += 1
        return bid(q, d)

    def distribution(self, state) -> list:
        rules = rules_from_state(state)
        counts = count_digits(state["hand"], rules.values)
        standing = state["standing"]
        if standing is not None:
            p = own_hand_plausibility(rules, counts, standing["q"], standing["d"])
            if p < self.threshold or not rules.can_raise(standing):
                return [(dict(CALL), 1.0)]
        base = {}
        options = rules.cheapest_raises(standing)
        for q, d in options:
            base[(q, d)] = base.get((q, d), 0.0) + self.bluff / len(options)
        d = t_choice(counts, standing, rules)
        q = rules.min_q(d, standing)
        base[(q, d)] = base.get((q, d), 0.0) + (1.0 - self.bluff)
        out = {}
        for (q, d), p in base.items():
            if q + 1 <= rules.max_q:
                out[(q, d)] = out.get((q, d), 0.0) + p * (1.0 - self.jump)
                out[(q + 1, d)] = out.get((q + 1, d), 0.0) + p * self.jump
            else:
                out[(q, d)] = out.get((q, d), 0.0) + p
        return [(bid(q, d), p) for (q, d), p in sorted(out.items()) if p > 0.0]


class HeuristicPlayer:
    """A parametric family used to probe the bot for exploitable patterns.

    Calls when the standing bid's probability from its own digits is below
    ``tau``. Otherwise raises on its most-held digit (with probability
    ``bluff`` on a random digit instead) at the cheapest legal quantity, or,
    with ``level`` set, at the highest quantity it still believes with
    probability ``level`` from its own digits (an honest "trap" bid)."""

    def __init__(self, tau: float = 0.5, bluff: float = 0.0, level: float | None = None):
        self.tau, self.bluff, self.level = tau, bluff, level
        self.name = f"heuristic(tau={tau:g},bluff={bluff:g},level={level if level is None else f'{level:g}'})"

    def decide(self, state, rng):
        rules = rules_from_state(state)
        counts = count_digits(state["hand"], rules.values)
        standing = state["standing"]
        if standing is not None:
            p = own_hand_plausibility(rules, counts, standing["q"], standing["d"])
            if p < self.tau or not rules.can_raise(standing):
                return dict(CALL)
        if self.bluff > 0.0 and rng() < self.bluff:
            options = rules.cheapest_raises(standing)
            q, d = options[_pick(rng, len(options))]
        else:
            d = t_choice(counts, standing, rules)
            q = rules.min_q(d, standing)
        if self.level is not None:
            s = binom_tail((rules.players - 1) * rules.digits, rules.values)
            top = q
            while top + 1 <= rules.max_q and tail_at(s, top + 1 - counts[d]) >= self.level:
                top += 1
            q = top
        return bid(q, d)

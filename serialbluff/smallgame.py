"""Exact analysis of tiny variants of one round (default rules: single call).

The full game is far too large to solve, but small variants (2-3 players, 1-2
digits each, 3-6 digit values) can be enumerated completely. There I compute:

* an equilibrium by CFR+ (two players: exact up to the CFR+ gap; three players:
  CFR+'s average strategy, which need not be a Nash equilibrium), and
* the exact best response of one seat against fixed policies in the other seats.

``nash_conv`` = sum over seats of (best-response value - value when following
the policy), the usual NashConv. Divided by the number of seats it is the
average gain, in chips per round, of a player who knows the policy exactly and
deviates alone. For two players that is the exploitability.

A policy is a function ``state -> [(action dict, probability), ...]`` over the
same JS-shaped state the engine builds (one round, no earlier rounds).
"""
from __future__ import annotations

import itertools

from .rules import Rules


class SmallGame:
    def __init__(self, players: int, digits: int, values: int, opener: int = 0):
        self.rules = Rules(players=players, digits=digits, values=values, rounds=1)
        self.P, self.n, self.D = players, digits, values
        self.opener = opener
        r = self.rules
        self.bids = [(q, d) for q in range(1, r.max_q + 1) for d in r.order]   # increasing order
        self.hands = []
        self.hand_p = []
        fact = [1]
        for i in range(1, digits + 1):
            fact.append(fact[-1] * i)
        for combo in itertools.combinations_with_replacement(range(values), digits):
            c = [0] * values
            for x in combo:
                c[x] += 1
            ways = fact[digits]
            for k in c:
                ways //= fact[k]
            self.hands.append(tuple(c))
            self.hand_p.append(ways / values ** digits)
        self.H = len(self.hands)

    def to_act(self, hist) -> int:
        return (self.opener + len(hist)) % self.P

    def actions(self, hist) -> list:
        """-1 = call, else index into self.bids."""
        start = hist[-1] + 1 if hist else 0
        acts = [-1] if hist else []
        acts.extend(range(start, len(self.bids)))
        return acts

    def hand_list(self, h: int) -> list:
        out = []
        for d, k in enumerate(self.hands[h]):
            out.extend([d] * k)
        return out

    def state(self, seat: int, h: int, hist) -> dict:
        bids = []
        for t, b in enumerate(hist):
            q, d = self.bids[b]
            bids.append({"player": (self.opener + t) % self.P, "q": q, "d": d})
        return {"players": self.P, "digits": self.n, "me": seat, "hand": self.hand_list(h),
                "bids": bids, "standing": dict(bids[-1]) if bids else None,
                "scores": [0] * self.P, "past": [], "rules": self.rules.to_dict()}

    def action_index(self, hist, action: dict) -> int:
        if action["type"] == "call":
            return -1
        return self.bids.index((action["q"], action["d"]))

    def all_histories(self):
        stack = [()]
        while stack:
            h = stack.pop()
            yield h
            start = h[-1] + 1 if h else 0
            for b in range(start, len(self.bids)):
                stack.append(h + (b,))

    # ----------------------------------------------------------- terminals
    def _count_dist(self, reach, d: int) -> list:
        w = [0.0] * (self.n + 1)
        for h in range(self.H):
            w[self.hands[h][d]] += reach[h]
        return w

    def terminal_values(self, hist, reach, who) -> dict:
        """Counterfactual values at a call: {seat: [value per own hand]} for the
        seats in ``who`` (others' reach included, own excluded)."""
        q, d = self.bids[hist[-1]]
        bidder = (self.opener + len(hist) - 1) % self.P
        caller = self.to_act(hist)
        out = {}
        for i in who:
            if i != bidder and i != caller:
                out[i] = [0.0] * self.H
                continue
            dist = [1.0]
            for j in range(self.P):
                if j == i:
                    continue
                w = self._count_dist(reach[j], d)
                new = [0.0] * (len(dist) + self.n)
                for a, x in enumerate(dist):
                    if x:
                        for b, y in enumerate(w):
                            new[a + b] += x * y
                dist = new
            tot = sum(dist)
            vals = []
            for h in range(self.H):
                ge = sum(x for k, x in enumerate(dist) if self.hands[h][d] + k >= q)
                v = ge - (tot - ge)            # bidder: +1 if true
                vals.append(v if i == bidder else -v)
            out[i] = vals
        return out


def policy_table(game: SmallGame, policies) -> dict:
    """{(seat, hist): [[prob per action] per hand]} for every decision node."""
    table = {}
    for hist in game.all_histories():
        seat = game.to_act(hist)
        acts = game.actions(hist)
        pos = {a: i for i, a in enumerate(acts)}
        rows = []
        for h in range(game.H):
            row = [0.0] * len(acts)
            for action, p in policies[seat](game.state(seat, h, hist)):
                row[pos[game.action_index(hist, action)]] += p
            s = sum(row)
            if abs(s - 1.0) > 1e-9:
                raise ValueError(f"policy probabilities sum to {s}")
            rows.append(row)
        table[(seat, hist)] = rows
    return table


def values(game: SmallGame, table: dict, br_seat: int | None = None) -> list:
    """Expected value per seat (chips per round) when every seat follows
    ``table``; if br_seat is given, that seat best-responds instead and only its
    value is meaningful."""
    P, H = game.P, game.H

    def rec(hist, reach):
        acts = game.actions(hist)
        seat = game.to_act(hist)
        rows = table[(seat, hist)]
        child_vals = []
        for ai, a in enumerate(acts):
            new_reach = list(reach)
            if seat != br_seat:
                new_reach[seat] = [reach[seat][h] * rows[h][ai] for h in range(H)]
            if a == -1:
                child_vals.append(game.terminal_values(hist, new_reach, range(P)))
            else:
                child_vals.append(rec(hist + (a,), new_reach))
        out = {}
        for i in range(P):
            if i == seat and i == br_seat:
                out[i] = [max(cv[i][h] for cv in child_vals) for h in range(H)]
            elif i == seat:
                out[i] = [sum(rows[h][ai] * child_vals[ai][i][h] for ai in range(len(acts))) for h in range(H)]
            else:
                out[i] = [sum(cv[i][h] for cv in child_vals) for h in range(H)]
        return out

    reach0 = [list(game.hand_p) for _ in range(P)]
    root = rec((), reach0)
    return [sum(game.hand_p[h] * root[i][h] for h in range(H)) for i in range(P)]


def nash_conv(game: SmallGame, table: dict) -> dict:
    on = values(game, table)
    br = [values(game, table, br_seat=b)[b] for b in range(game.P)]
    gains = [br[b] - on[b] for b in range(game.P)]
    return {"on_policy": on, "best_response": br, "gains": gains, "nash_conv": sum(gains),
            "per_seat": sum(gains) / game.P}


def cfr_plus(game: SmallGame, iterations: int, log_every: int = 0) -> dict:
    """CFR+ with alternating updates and linear averaging. Returns the average
    strategy as a policy table."""
    P, H = game.P, game.H
    regret: dict = {}
    avg: dict = {}

    def strategy(key, n_act):
        r = regret.get(key)
        rows = []
        for h in range(H):
            if r is None:
                rows.append([1.0 / n_act] * n_act)
                continue
            pos = [x if x > 0 else 0.0 for x in r[h]]
            s = sum(pos)
            rows.append([x / s for x in pos] if s > 0 else [1.0 / n_act] * n_act)
        return rows

    def rec(hist, reach, upd, weight):
        acts = game.actions(hist)
        seat = game.to_act(hist)
        key = (seat, hist)
        rows = strategy(key, len(acts))
        child_vals = []
        for ai, a in enumerate(acts):
            new_reach = list(reach)
            new_reach[seat] = [reach[seat][h] * rows[h][ai] for h in range(H)]
            if a == -1:
                child_vals.append(game.terminal_values(hist, new_reach, [upd])[upd])
            else:
                child_vals.append(rec(hist + (a,), new_reach, upd, weight))
        if seat == upd:
            node = [sum(rows[h][ai] * child_vals[ai][h] for ai in range(len(acts))) for h in range(H)]
            r = regret.setdefault(key, [[0.0] * len(acts) for _ in range(H)])
            for h in range(H):
                for ai in range(len(acts)):
                    x = r[h][ai] + child_vals[ai][h] - node[h]
                    r[h][ai] = x if x > 0 else 0.0
            acc = avg.setdefault(key, [[0.0] * len(acts) for _ in range(H)])
            for h in range(H):
                for ai in range(len(acts)):
                    acc[h][ai] += weight * reach[seat][h] * rows[h][ai]
            return node
        return [sum(cv[h] for cv in child_vals) for h in range(H)]

    for it in range(1, iterations + 1):
        for upd in range(P):
            rec((), [list(game.hand_p) for _ in range(P)], upd, float(it))
        if log_every and it % log_every == 0:
            print(f"  CFR+ iteration {it}: {nash_conv(game, average_table(game, avg))['per_seat']:.5f}", flush=True)
    return average_table(game, avg)


def average_table(game: SmallGame, avg: dict) -> dict:
    table = {}
    for hist in game.all_histories():
        seat = game.to_act(hist)
        n_act = len(game.actions(hist))
        acc = avg.get((seat, hist))
        rows = []
        for h in range(game.H):
            if acc is None or sum(acc[h]) <= 0:
                rows.append([1.0 / n_act] * n_act)
            else:
                s = sum(acc[h])
                rows.append([x / s for x in acc[h]])
        table[(seat, hist)] = rows
    return table

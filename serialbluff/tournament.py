"""Tournaments: many matches over many seeds, in parallel, with seat rotation.

Formats
-------
* ``field``: one player of type A and ``players - 1`` players of type B. For
  each deal seed the line-up is rotated through every seat (duplicate format:
  the same digits sit in the same seats in every rotation), so each seed is one
  block of ``players`` matches.
* ``mixed``: one player of each of ``players`` types. For each seed every
  circular seating order is played in every rotation (P! matches per seed), or a
  seeded sample of ``orders`` seatings.
"""
from __future__ import annotations

import itertools
import multiprocessing as mp
import os
import random

from .bot import BayesBot
from .engine import play_match, sub_seed
from .players import BlufferPlayer, HeuristicPlayer, ProbabilityPlayer, RandomPlayer
from .rules import Rules

PLAYERS = {
    "random": lambda: RandomPlayer(),
    "random-any": lambda: RandomPlayer("all"),
    "probability": lambda: ProbabilityPlayer(),
    "bluffer": lambda: BlufferPlayer(),
    "bayes": lambda: BayesBot("bayes"),
    "bayes-nolearn": lambda: BayesBot("bayes-nolearn", learn=False),
    "bayes-noread": lambda: BayesBot("bayes-noread", read=False),
    "bayes-blind": lambda: BayesBot("bayes-blind", read=False, learn=False),
    "bayes-naive": lambda: BayesBot("bayes-naive", readers=False),
    "bayes-v": lambda: BayesBot("bayes-v", confident=True),
}


def make_player(spec):
    """``spec`` is a registered name, or (name, kwargs) for a BayesBot variant."""
    if isinstance(spec, str):
        return PLAYERS[spec]()
    name, kwargs = spec
    if name in PLAYERS and not kwargs:
        return PLAYERS[name]()
    kind = kwargs.get("kind", "bayes")
    kw = {k: v for k, v in kwargs.items() if k != "kind"}
    if kind == "bayes":
        return BayesBot(name, **kw)
    if kind == "probability":
        p = ProbabilityPlayer(**kw)
    elif kind == "bluffer":
        p = BlufferPlayer(**kw)
    elif kind == "random":
        p = RandomPlayer(**kw)
    elif kind == "heuristic":
        p = HeuristicPlayer(**kw)
    else:
        raise ValueError(kind)
    p.name = name
    return p


def spec_name(spec) -> str:
    return spec if isinstance(spec, str) else spec[0]


def _rules_kw(rules: Rules) -> dict:
    return {"players": rules.players, "digits": rules.digits, "values": rules.values,
            "order": rules.order, "rounds": rules.rounds, "stake": rules.stake, "mode": rules.mode,
            "first_opener": rules.first_opener}


def _job(args):
    """Play every seating of one seed; returns one row per (match, seat)."""
    rules_kw, seatings, seed = args
    rules = Rules(**rules_kw)
    rows = []
    for idx, (rotation, seating) in enumerate(seatings):
        players = [make_player(s) for s in seating]
        m = play_match(rules, players, seed=seed, rotation=rotation,
                       match_id=f"{seed}:{idx}")
        for seat, spec in enumerate(seating):
            rows.append((seed, idx, seat, spec_name(spec), m.scores[seat]))
    return rows


def field_seatings(a, b, n_players: int) -> list:
    """A in each seat in turn, B everywhere else."""
    out = []
    for r in range(n_players):
        seating = [b] * n_players
        seating[r] = a
        out.append((r, seating))
    return out


def mixed_seatings(types: list, seed: int, orders: int | None) -> list:
    """Every circular order of ``types`` in every rotation, or a seeded sample."""
    first, rest = types[0], types[1:]
    circ = [[first] + list(p) for p in itertools.permutations(rest)]
    if orders is not None and orders < len(circ):
        rng = random.Random(sub_seed("orders", seed))
        circ = rng.sample(circ, orders)
    out = []
    i = 0
    for c in circ:
        for r in range(len(types)):
            out.append((i, c[r:] + c[:r]))
            i += 1
    return out


def run(rules: Rules, seats_for_seed, seeds, workers: int | None = None, chunksize: int = 4) -> list:
    """Rows (seed, match index, seat, player, score) for every seed."""
    jobs = [(_rules_kw(rules), seats_for_seed(s), s) for s in seeds]
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 1)
    rows = []
    if workers <= 1:
        for j in jobs:
            rows.extend(_job(j))
        return rows
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for part in pool.imap(_job, jobs, chunksize=chunksize):
            rows.extend(part)
    return rows


def run_field(rules: Rules, a, b, seeds, workers=None) -> list:
    return run(rules, lambda s: field_seatings(a, b, rules.players), seeds, workers)


def run_mixed(rules: Rules, types, seeds, orders=None, workers=None) -> list:
    return run(rules, lambda s: mixed_seatings(list(types), s, orders), seeds, workers)


def per_seed(rows, player: str) -> dict:
    """Mean score of ``player`` per seed (averaged over its matches/seats)."""
    acc: dict = {}
    for seed, _, _, name, score in rows:
        if name == player:
            t = acc.setdefault(seed, [0.0, 0])
            t[0] += score
            t[1] += 1
    return {s: t[0] / t[1] for s, t in acc.items()}


def run_same(rules: Rules, spec, seeds, workers=None) -> list:
    """Every seat plays ``spec``; one match per seed (for seat effects)."""
    return run(rules, lambda s: [(0, [spec] * rules.players)], seeds, workers)


def per_seed_seat(rows, player: str) -> dict:
    """{seat: {seed: mean score of ``player`` in that seat}}."""
    acc: dict = {}
    for seed, _, seat, name, score in rows:
        if name == player:
            t = acc.setdefault(seat, {}).setdefault(seed, [0.0, 0])
            t[0] += score
            t[1] += 1
    return {seat: {s: t[0] / t[1] for s, t in d.items()} for seat, d in acc.items()}

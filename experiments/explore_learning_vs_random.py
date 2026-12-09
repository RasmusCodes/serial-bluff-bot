"""Exploratory (after the confirmatory results): why does learning from
showdowns cost the bot chips against random players (H3c)?

The bot, with and without learning, alone among four random players (P = 5),
on development seeds 600,000-600,399, every seat rotation. For each of the
bot's rounds: did its bid get called (and was it true), did it call (and was
the bid false), or did the round end elsewhere; by round number. Not
pre-registered; the seeds are below 1,000,000 like all development seeds.

    python experiments/explore_learning_vs_random.py
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from serialbluff.bot import BayesBot  # noqa: E402
from serialbluff.engine import play_match  # noqa: E402
from serialbluff.players import RandomPlayer  # noqa: E402
from serialbluff.rules import Rules  # noqa: E402

SEEDS = range(600_000, 600_400)
OUT = os.path.join(ROOT, "results", "exploratory", "learning_vs_random.json")
KINDS = ("bid called, true", "bid called, false", "called, bid false", "called, bid true", "not involved")


def _job(args):
    learn, seed = args
    rules = Rules(players=5)
    tally = {k: [0] * rules.rounds for k in KINDS}
    jumps = [0, 0]                      # (sum of q - cheapest q, number of the bot's raises)
    for seat in range(rules.players):
        players = [RandomPlayer() for _ in range(rules.players)]
        players[seat] = BayesBot(learn=learn)
        moves = []

        def grab(state, action, seat=seat, moves=moves):
            if state["me"] == seat and action["type"] == "bid":
                st = state["standing"]
                qmin = rules.min_q(action["d"], st)
                moves.append(action["q"] - qmin)

        m = play_match(rules, players, seed=seed, rotation=seat, match_id=f"x{learn}:{seed}:{seat}",
                       on_decision=grab)
        jumps[0] += sum(moves)
        jumps[1] += len(moves)
        for r, res in enumerate(m.rounds):
            if res.bidder == seat:
                kind = KINDS[0] if res.true else KINDS[1]
            elif res.callers[0] == seat:
                kind = KINDS[2] if not res.true else KINDS[3]
            else:
                kind = KINDS[4]
            tally[kind][r] += 1
    return learn, tally, jumps


def main():
    jobs = [(learn, s) for learn in (True, False) for s in SEEDS]
    agg = {learn: {"tally": {k: [0] * 10 for k in KINDS}, "jumps": [0, 0]} for learn in (True, False)}
    with mp.get_context("spawn").Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        for learn, tally, jumps in pool.imap_unordered(_job, jobs, chunksize=4):
            a = agg[learn]
            for k in KINDS:
                a["tally"][k] = [x + y for x, y in zip(a["tally"][k], tally[k])]
            a["jumps"][0] += jumps[0]
            a["jumps"][1] += jumps[1]
    n_matches = len(SEEDS) * 5
    out = {"seeds": [SEEDS.start, SEEDS.stop - 1], "matches_per_condition": n_matches, "by_learning": {}}
    for learn in (True, False):
        a = agg[learn]
        tot = {k: sum(v) for k, v in a["tally"].items()}
        chips = tot[KINDS[0]] - tot[KINDS[1]] + tot[KINDS[2]] - tot[KINDS[3]]
        early = sum(a["tally"][KINDS[0]][r] - a["tally"][KINDS[1]][r] + a["tally"][KINDS[2]][r]
                    - a["tally"][KINDS[3]][r] for r in range(3))
        out["by_learning"][str(learn)] = {
            "per_match": {k: v / n_matches for k, v in tot.items()},
            "chips_per_match": chips / n_matches,
            "chips_per_match_rounds_1_3": early / n_matches,
            "chips_per_match_rounds_4_10": (chips - early) / n_matches,
            "mean_jump": a["jumps"][0] / a["jumps"][1],
            "by_round": a["tally"],
        }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    for learn in (True, False):
        r = out["by_learning"][str(learn)]
        print(f"learn={learn}: {r['chips_per_match']:+.3f} chips/match "
              f"(rounds 1-3 {r['chips_per_match_rounds_1_3']:+.3f}, rounds 4-10 {r['chips_per_match_rounds_4_10']:+.3f}), "
              f"mean jump {r['mean_jump']:.3f}")
        for k in KINDS:
            print(f"    {k:<20} {r['per_match'][k]:.3f} per match")


if __name__ == "__main__":
    main()

"""Where the bot's chips come from, and whether its probabilities are calibrated.

    python experiments/dev_diagnose.py --field bluffer --seeds 200
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from serialbluff import bot as B  # noqa: E402
from serialbluff.engine import play_match  # noqa: E402
from serialbluff.rules import Rules  # noqa: E402
from serialbluff.tournament import make_player  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--start", type=int, default=500_000)
    ap.add_argument("--field", default="bluffer")
    ap.add_argument("--bot", default="bayes")
    args = ap.parse_args()
    rules = Rules(players=args.players)
    P = rules.players
    tally = defaultdict(int)
    calib_call = defaultdict(lambda: [0, 0.0, 0])      # bin -> [n, sum p, true count]
    calib_resp = defaultdict(lambda: [0, 0.0, 0])      # bin -> [n, sum p_call, called count]
    chips = defaultdict(float)
    n_dec = defaultdict(int)
    for seed in range(args.start, args.start + args.seeds):
        for seat in range(P):
            players = [make_player(args.field) for _ in range(P)]
            players[seat] = make_player(args.bot)
            log = []

            def hook(state, action, seat=seat, log=log):
                if state["me"] != seat:
                    return
                ev = B.evaluate(state, players[seat].params)
                pick = None
                for c in ev["cands"]:
                    if c["type"] == action["type"] and (c["type"] == "call" or (c["q"] == action["q"] and c["d"] == action["d"])):
                        pick = c
                log.append((len(state["past"]), len(state["bids"]), action, pick))

            m = play_match(rules, players, seed=seed, rotation=seat, on_decision=hook)
            for r_i, res in enumerate(m.rounds):
                mine = [x for x in log if x[0] == r_i]
                for (_, nb, action, pick) in mine:
                    n_dec[action["type"]] += 1
                    if action["type"] == "call":
                        b = min(int(pick["p_true"] * 10), 9)
                        c = calib_call[b]
                        c[0] += 1
                        c[1] += pick["p_true"]
                        c[2] += int(res.true)
                    else:
                        # was this bid called by the next player?
                        called = (res.bidder == seat and len(res.bids) == nb + 1)
                        b = min(int(pick["p_call"] * 10), 9)
                        c = calib_resp[b]
                        c[0] += 1
                        c[1] += pick["p_call"]
                        c[2] += int(called)
                t = res.transfers[seat]
                if res.bidder == seat:
                    key = "bid,called," + ("won" if t > 0 else "lost")
                elif seat in res.callers:
                    key = "called," + ("won" if t > 0 else "lost")
                else:
                    key = "uninvolved"
                tally[key] += 1
                chips[key] += t
    total_rounds = sum(tally.values())
    print(f"bot={args.bot} field={args.field} P={P}: {total_rounds} rounds, "
          f"{sum(chips.values()) / (total_rounds / rules.rounds):+.3f} chips/match")
    for k in sorted(tally):
        print(f"  {k:<22} {tally[k] / total_rounds:6.1%} of rounds, chips/match {chips[k] / (total_rounds / rules.rounds):+.3f}")
    print(f"  decisions: {dict(n_dec)}")
    print("  calls: predicted P(bid true) vs realised")
    for b in sorted(calib_call):
        n, s, t = calib_call[b]
        print(f"    {b / 10:.1f}-{(b + 1) / 10:.1f}: n={n:6d} predicted {s / n:.3f} realised {t / n:.3f}")
    print("  raises: predicted P(next player calls) vs realised")
    for b in sorted(calib_resp):
        n, s, t = calib_resp[b]
        print(f"    {b / 10:.1f}-{(b + 1) / 10:.1f}: n={n:6d} predicted {s / n:.3f} realised {t / n:.3f}")


if __name__ == "__main__":
    main()

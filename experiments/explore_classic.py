"""Exploratory (not pre-registered): the bot in the classic variant.

Classic liar's poker rules (everyone else must challenge before a showdown,
the bidder settles with each of them, digits ranked 2 < ... < 9 < 0 < 1), P = 5,
the bot alone in a field of each baseline, development seeds 700,000-700,199,
every seat rotation (duplicate format).

    python experiments/explore_classic.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from serialbluff.rules import Rules  # noqa: E402
from serialbluff.stats import mean_ci  # noqa: E402
from serialbluff.tournament import per_seed, run_field  # noqa: E402

SEEDS = range(700_000, 700_200)
OUT = os.path.join(ROOT, "results", "exploratory", "classic.json")


def main():
    rules = Rules.classic(players=5)
    out = {"rules": "classic, P = 5", "seeds": [SEEDS.start, SEEDS.stop - 1], "bot_alone_in_field_of": {}}
    for field in ("probability", "bluffer", "random"):
        rows = run_field(rules, "bayes", field, SEEDS)
        s = mean_ci(list(per_seed(rows, "bayes").values()))
        out["bot_alone_in_field_of"][field] = {k: s[k] for k in ("n", "mean", "lo", "hi")}
        print(f"bot alone among four {field}: {s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] chips/match")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()

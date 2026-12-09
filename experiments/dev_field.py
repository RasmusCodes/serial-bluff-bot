"""Development runs (exploratory, dev seeds 0..999_999 only).

    python experiments/dev_field.py --players 5 --seeds 400 --a bayes --b probability bluffer random
    python experiments/dev_field.py --a '{"name": "v1", "v_back": 0.1}' --b probability
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from serialbluff.rules import Rules  # noqa: E402
from serialbluff.stats import mean_ci  # noqa: E402
from serialbluff.tournament import per_seed, run_field, spec_name  # noqa: E402


def parse_spec(s: str):
    if s.startswith("{"):
        d = json.loads(s)
        name = d.pop("name")
        return (name, d)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--players", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=400)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--a", nargs="+", default=["bayes"])
    ap.add_argument("--b", nargs="+", default=["probability", "bluffer", "random"])
    ap.add_argument("--classic", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    if args.start + args.seeds > 1_000_000:
        raise SystemExit("dev seeds must stay below 1,000,000")
    rules = Rules.classic(players=args.players) if args.classic else Rules(players=args.players)
    seeds = range(args.start, args.start + args.seeds)
    for a in map(parse_spec, args.a):
        for b in map(parse_spec, args.b):
            t0 = time.time()
            rows = run_field(rules, a, b, seeds, workers=args.workers)
            s = mean_ci(list(per_seed(rows, spec_name(a)).values()))
            print(f"P={args.players} {spec_name(a):>16} vs field {spec_name(b):<14} "
                  f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] chips/match  "
                  f"(n={s['n']}, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()

"""Parity: js/bot.js makes exactly the decisions serialbluff.bot makes.

The states come from seeded matches (the site's 5-player game, other table
sizes, one digit per player, and a smaller digit range with a shuffled ranking),
with line-ups that mix every player type, plus a few hand-made edge states. Each
state is run with the default parameters or with one of several variants;
mixing variants get a fixed list of random draws that both sides use. Both
sides must return the same action, use the same number of draws, and report
bit-for-bit the same expected values and hand marginals.

The JavaScript runs in Node when ``node`` is on PATH, otherwise in V8 through
the optional ``py_mini_racer`` package (``pip install mini-racer``); the test
is skipped when neither is available, or fails if SERIALBLUFF_REQUIRE_JS is set
(as in CI).
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import tempfile
import unittest

from serialbluff import bot as B
from serialbluff.engine import play_match
from serialbluff.rules import Rules
from serialbluff.tournament import make_player

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
BOT_JS = os.path.join(ROOT, "js", "bot.js")
RUNNER_JS = os.path.join(ROOT, "js", "parity_runner.js")

# (rules, line-up, seeds of the matches to sample); the first is the site's game
VARIANTS = [
    (Rules(players=5), ["bayes", "probability", "bluffer", "random", "random-any"], (101, 102)),
    (Rules(players=4), ["bayes", "bluffer", "bayes-naive", "probability"], (103,)),
    (Rules(players=3), ["bayes", "random", "bluffer"], (104,)),
    (Rules(players=2), ["bayes", "probability"], (105,)),
    (Rules(players=6), ["bayes", "bluffer", "probability", "random", "bayes", "bluffer"], (106,)),
    (Rules(players=2, digits=1, values=6), ["bayes", "bluffer"], (107, 108)),
    (Rules(players=3, digits=5, values=6, order=(5, 0, 3, 1, 4, 2)), ["bayes", "bluffer", "probability"], (109,)),
]
STATES_PER_VARIANT = 30
PARAMS = [None, None, {"mix": 0.3}, {"learn": False}, {"read": False}, {"readers": False},
          {"confident": True}, {"v_back": 0.1, "extra_q": 1}, {"mix": 0.05, "readers": False}]
SITE_KEYS = ("players", "digits", "me", "hand", "bids", "standing", "scores", "past")


def _default_rules(rules: Rules) -> bool:
    return rules.values == 10 and rules.order == tuple(range(10)) and rules.mode == "single"


def site_state(state: dict, rules: Rules) -> dict:
    """The state as the web page builds it: only the documented keys (and
    ``rules`` when they are not the defaults)."""
    s = {k: state[k] for k in SITE_KEYS}
    s["past"] = [{k: rec[k] for k in ("hands", "bids", "caller", "winner")} for rec in state["past"]]
    if not _default_rules(rules):
        s["rules"] = {"values": rules.values, "order": list(rules.order), "mode": rules.mode}
    return s


def capture(rules: Rules, lineup, seed: int, tag: str) -> list:
    """(state, action) for every decision of one match. The states are copied
    when they are made: the engine shares one growing ``past`` list."""
    players = [make_player(s) for s in lineup]
    out = []
    play_match(rules, players, seed=seed, match_id=f"parity:{tag}:{seed}",
               on_decision=lambda st, a: out.append((json.loads(json.dumps(st)), dict(a))))
    return out


def evenly(items: list, k: int) -> list:
    if len(items) <= k:
        return list(items)
    idx = sorted({round(i * (len(items) - 1) / (k - 1)) for i in range(k)})
    return [items[i] for i in idx]


def edge_states() -> list:
    r = Rules()
    top = {"player": 4, "q": r.max_q, "d": 9}
    huge = {"player": 1, "q": 31, "d": 2}
    opening = {"players": 5, "digits": 8, "me": 0, "hand": [7, 7, 7, 7, 7, 1, 2, 3], "bids": [],
               "standing": None, "scores": [0] * 5, "past": []}
    return [
        opening,
        dict(opening, me=0, bids=[top], standing=top),          # nothing to raise to: must call
        dict(opening, me=2, bids=[huge], standing=huge),
        dict(opening, hand=[0] * 8),
    ]


def build_cases() -> list:
    cases = []
    for v, (rules, lineup, seeds) in enumerate(VARIANTS):
        decisions = []
        for seed in seeds:
            decisions += capture(rules, lineup, seed, str(v))
        for st, _ in evenly(decisions, STATES_PER_VARIANT):
            i = len(cases)
            if i % 2 == 0 or not _default_rules(rules):
                state = site_state(st, rules)
            else:
                state = {k: val for k, val in st.items() if k != "match_id"}   # the engine's own form
            cases.append({"state": state, "variant": v})
    for st in edge_states():
        cases.append({"state": st, "variant": "edge"})
    for i, c in enumerate(cases):
        params = PARAMS[i % len(PARAMS)]
        c["params"] = params
        rng = random.Random(1000 + i)
        c["draws"] = [rng.random() for _ in range(3)] if params and params.get("mix") else []
    return cases


def python_side(case: dict) -> dict:
    params = case["params"] or {}
    draws = case["draws"]
    used = [0]

    def rng():
        if used[0] >= len(draws):
            raise RuntimeError("ran out of random draws")
        used[0] += 1
        return draws[used[0] - 1]

    action = B.BayesBot(**params).decide(case["state"], rng)
    ev = B.evaluate(case["state"], params)
    return {"action": action, "used": used[0], "cands": ev["cands"], "marg": ev["marg"]}


def js_engine():
    """(name, run) where run(cases_json) -> results_json, or None."""
    node = shutil.which("node")
    if node:
        def run_node(cases_json: str) -> str:
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "cases.json")
                with open(path, "w", encoding="utf-8") as f:
                    f.write(cases_json)
                out = subprocess.run([node, RUNNER_JS, path], capture_output=True, check=True)
                return out.stdout.decode("utf-8")
        return "node", run_node
    try:
        from py_mini_racer import MiniRacer
    except ImportError:
        return None
    ctx = MiniRacer()
    for path in (BOT_JS, RUNNER_JS):
        with open(path, encoding="utf-8") as f:
            ctx.eval(f.read())

    def run_v8(cases_json: str) -> str:
        return ctx.eval("SerialBluffParity.run(" + json.dumps(cases_json) + ")")
    return "py_mini_racer", run_v8


def _norm(x):
    return json.loads(json.dumps(x))


def _diff(py: dict, js: dict) -> str:
    for key in ("action", "used"):
        if py[key] != js.get(key):
            return f"{key}: python {py[key]!r}, js {js.get(key)!r}"
    if len(py["cands"]) != len(js["cands"]):
        return f"{len(py['cands'])} python candidates, {len(js['cands'])} js"
    for a, b in zip(py["cands"], js["cands"]):
        if a != b:
            ev_a, ev_b = float(a.get("ev", 0.0)), float(b.get("ev", 0.0))
            return f"candidate {a!r} vs {b!r} (ev {ev_a.hex()} vs {ev_b.hex()})"
    if py["marg"] != js["marg"]:
        return "hand marginals differ"
    return ""


class TestParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = js_engine()

    def _run_js(self, cases):
        if self.engine is None:
            if os.environ.get("SERIALBLUFF_REQUIRE_JS"):
                self.fail("SERIALBLUFF_REQUIRE_JS is set but there is no JavaScript engine")
            self.skipTest("no JavaScript engine (install Node, or pip install mini-racer)")
        name, run = self.engine
        return json.loads(run(json.dumps(cases))), name

    def test_same_decisions_and_numbers(self):
        cases = build_cases()
        js_rows, name = self._run_js([{k: c[k] for k in ("state", "params", "draws")} for c in cases])
        self.assertEqual(len(js_rows), len(cases))
        problems = []
        n_mix = n_call = 0
        for i, (case, js) in enumerate(zip(cases, js_rows)):
            if "error" in js:
                problems.append(f"case {i} (variant {case['variant']}): JS error {js['error']}")
                continue
            py = _norm(python_side(case))
            why = _diff(py, js)
            if why:
                problems.append(f"case {i} (variant {case['variant']}, params {case['params']}): {why}")
            n_mix += py["used"]
            n_call += py["action"]["type"] == "call"
        self.assertEqual(problems, [], f"{len(problems)} of {len(cases)} cases differ ({name}):\n" +
                         "\n".join(problems[:10]))
        self.assertGreater(len(cases), 200)
        self.assertGreater(n_mix, 20)       # the mixing cases did draw random numbers
        self.assertGreater(n_call, 10)      # and the cases include calls as well as bids

    def test_js_rejects_classic_rules(self):
        st = dict(edge_states()[2], rules={"mode": "classic", "values": 10,
                                           "order": [2, 3, 4, 5, 6, 7, 8, 9, 0, 1]})
        rows, _ = self._run_js([{"state": st, "params": None, "draws": []}])
        self.assertIn("single", rows[0].get("error", ""))

    def test_js_rejects_unknown_parameter(self):
        rows, _ = self._run_js([{"state": edge_states()[0], "params": {"bogus": 1}, "draws": []}])
        self.assertIn("unknown parameter", rows[0].get("error", ""))


class TestPythonCaches(unittest.TestCase):
    def test_cached_and_uncached_decisions_agree(self):
        """The Python bot's tournament caches (keyed by match id) change nothing:
        the action a default bot took during a match equals its decision on the
        same state recomputed from scratch."""
        checked = 0
        for v, (rules, lineup, seeds) in enumerate(VARIANTS):
            for seed in seeds:
                for st, action in capture(rules, lineup, seed, f"cache{v}"):
                    if lineup[st["me"]] != "bayes":
                        continue
                    fresh = {k: val for k, val in st.items() if k != "match_id"}
                    self.assertEqual(B.BayesBot().decide(fresh, None), action)
                    checked += 1
        self.assertGreater(checked, 100)


if __name__ == "__main__":
    unittest.main()

"""Confirmatory runs, exactly as pre-registered in docs/PREREGISTRATION.md.

    python experiments/run_preregistered.py fields    # H1-H5 cells and the round robin
    python experiments/run_preregistered.py seats     # S1 seat effects
    python experiments/run_preregistered.py mixed     # mixed tables (descriptive)
    python experiments/run_preregistered.py exploit   # E2 full-game restricted best response
    python experiments/run_preregistered.py summary   # tests, Holm -> results/confirmatory/SUMMARY.md

Each cell is written to results/confirmatory/<part>/ as soon as it finishes,
with the git commit it ran on; a cell already on disk is not run again.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, ROOT)

from serialbluff.rules import Rules  # noqa: E402
from serialbluff.stats import holm, mean_ci, norm_sf, one_sided_p, two_sided_p  # noqa: E402
from serialbluff.tournament import (per_seed, per_seed_seat, run_field, run_mixed, run_same,  # noqa: E402
                                    spec_name)

OUT = os.path.join(ROOT, "results", "confirmatory")
CONF_SEED, N_SEEDS = 10_000_000, 2000          # field, seat and mixed-table experiments
SEL_SEED, N_SEL = 30_000_000, 200              # E2 selection stage
EXP_SEED, N_EXP = 20_000_000, 2000             # E2 confirmation stage
N_MIX = {5: 200, 4: 500}
TYPES = ["bayes", "probability", "bluffer", "random"]
BASELINES = ["probability", "bluffer", "random"]
MIXED = {5: ["bayes", "probability", "bluffer", "random", "random-any"],
         4: ["bayes", "probability", "bluffer", "random"]}


def family():
    """E2 candidates: the heuristic grid, bot variants and the other baselines."""
    out = []
    for tau in (0.2, 0.35, 0.5, 0.65):
        for bluff in (0.0, 0.3):
            for level in (None, 0.5, 0.8):
                name = f"heuristic tau={tau:g} bluff={bluff:g} level={level}"
                out.append((name, {"kind": "heuristic", "tau": tau, "bluff": bluff, "level": level}))
    out += ["bluffer", "random", "bayes-naive", "bayes-nolearn", "bayes-noread", "bayes-v",
            ("bayes mix=0.1", {"mix": 0.1}), ("bayes v_back=+0.1", {"v_back": 0.1}),
            ("bayes v_back=-0.1", {"v_back": -0.1})]
    return out


def git_state() -> dict:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "serialbluff", "experiments"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip() != ""
    except OSError:
        head, dirty = "unknown", True
    return {"commit": head, "dirty": dirty}


def _path(part, name):
    d = os.path.join(OUT, part)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name + ".json")


def _save(path, obj):
    obj = dict(obj, git=git_state(), finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f)


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def field_cell(P, a, b, seeds, part="fields"):
    name = f"P{P}__{spec_name(a)}__vs__{spec_name(b)}".replace(" ", "_").replace("=", "")
    path = _path(part, name)
    if os.path.exists(path):
        return _load(path)
    t0 = time.time()
    rows = run_field(Rules(players=P), a, b, seeds)
    ps = per_seed(rows, spec_name(a))
    seats = per_seed_seat(rows, spec_name(a))
    res = {"players": P, "a": spec_name(a), "b": spec_name(b), "seeds": [min(seeds), max(seeds)],
           "per_seed": [ps[s] for s in sorted(ps)],
           "by_seat": {str(k): [v[s] for s in sorted(v)] for k, v in sorted(seats.items())},
           "seconds": round(time.time() - t0, 1)}
    _save(path, res)
    s = mean_ci(res["per_seed"])
    print(f"  {name}: {s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}] ({res['seconds']:.0f}s)", flush=True)
    return res


def part_fields():
    seeds = range(CONF_SEED, CONF_SEED + N_SEEDS)
    for P in (5, 4):
        for a in TYPES:
            for b in TYPES:
                if a != b:
                    field_cell(P, a, b, seeds)
    for a in ("bayes-nolearn", "bayes-noread"):
        for b in BASELINES:
            field_cell(5, a, b, seeds)
    field_cell(5, "bayes", "bayes-naive", seeds)
    field_cell(5, "bayes-naive", "bayes", seeds)


def part_seats():
    seeds = range(CONF_SEED, CONF_SEED + N_SEEDS)
    for P in (5, 4):
        for spec in ("bayes", "probability"):
            path = _path("seats", f"P{P}__{spec}")
            if os.path.exists(path):
                continue
            t0 = time.time()
            rows = run_same(Rules(players=P), spec, seeds)
            by = per_seed_seat(rows, spec)
            _save(path, {"players": P, "player": spec,
                         "by_seat": {str(k): [v[s] for s in sorted(v)] for k, v in sorted(by.items())},
                         "seconds": round(time.time() - t0, 1)})
            print(f"  seats P{P} {spec} done ({time.time() - t0:.0f}s)", flush=True)


def part_mixed():
    for P, types in MIXED.items():
        path = _path("mixed", f"P{P}")
        if os.path.exists(path):
            continue
        t0 = time.time()
        seeds = range(CONF_SEED, CONF_SEED + N_MIX[P])
        rows = run_mixed(Rules(players=P), types, seeds)
        _save(path, {"players": P, "types": types,
                     "per_seed": {t: [v for _, v in sorted(per_seed(rows, t).items())] for t in types},
                     "seconds": round(time.time() - t0, 1)})
        print(f"  mixed P{P} done ({time.time() - t0:.0f}s)", flush=True)


def part_exploit():
    sel = range(SEL_SEED, SEL_SEED + N_SEL)
    conf = range(EXP_SEED, EXP_SEED + N_EXP)
    for field_type in ("bayes", "probability"):
        stage1 = {}
        for cand in family():
            r = field_cell(5, cand, field_type, sel, part=f"exploit_select_{field_type}")
            stage1[spec_name(cand)] = mean_ci(r["per_seed"])["mean"]
        ranked = sorted(stage1, key=lambda k: -stage1[k])
        top = ranked[:3] if field_type == "bayes" else ranked[:1]
        specs = {spec_name(c): c for c in family()}
        for name in top:
            field_cell(5, specs[name], field_type, conf, part=f"exploit_confirm_{field_type}")
        _save(_path("exploit", f"ranking_{field_type}"), {"selection_means": stage1, "ranked": ranked, "confirmed": top})


# ------------------------------------------------------------------ summary
def _cell(P, a, b, part="fields"):
    name = f"P{P}__{a}__vs__{b}".replace(" ", "_").replace("=", "")
    path = _path(part, name)
    return _load(path) if os.path.exists(path) else None


def _fmt(s):
    return f"{s['mean']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"


def part_summary():
    lines = ["# Confirmatory results", "",
             "Generated by `python experiments/run_preregistered.py summary` from the cell files in this",
             "folder. Chips per 10-round match, mean over seeds with a 95% confidence interval",
             "(each seed = one deal sequence played in every seat rotation).", ""]
    commits = set()

    def note(cell):
        if cell:
            commits.add((cell["git"]["commit"][:7], cell["git"]["dirty"]))

    # primary: H1 (P=5), H2 (P=4)
    prim, sec, seat_p = {}, {}, {}
    lines += ["## Primary: the bot against a field of each baseline (H1 at P=5, H2 at P=4)", "",
              "| test | players | field | bot's chips/match | one-sided p |", "|---|---|---|---|---|"]
    for P, h in ((5, "H1"), (4, "H2")):
        for i, b in enumerate(BASELINES):
            c = _cell(P, "bayes", b)
            if c is None:
                continue
            note(c)
            key = f"{h}{'abc'[i]}"
            prim[key] = one_sided_p(c["per_seed"])
            lines.append(f"| {key} | {P} | {b} | {_fmt(mean_ci(c['per_seed']))} | {prim[key]:.2g} |")
    lines += [""]
    # secondary: H3 learning, H4 reading, H5 readers vs naive
    lines += ["## Secondary: ablations at P=5 (paired by seed)", "",
              "| test | comparison | field | difference (chips/match) | one-sided p |", "|---|---|---|---|---|"]
    for h, abl in (("H3", "bayes-nolearn"), ("H4", "bayes-noread")):
        for i, b in enumerate(BASELINES):
            full, part = _cell(5, "bayes", b), _cell(5, abl, b)
            if full is None or part is None:
                continue
            note(part)
            diff = [x - y for x, y in zip(full["per_seed"], part["per_seed"])]
            key = f"{h}{'abc'[i]}"
            sec[key] = one_sided_p(diff)
            what = "learning from showdowns" if h == "H3" else "reading this round's bids"
            lines.append(f"| {key} | bot - bot without {what} | {b} | {_fmt(mean_ci(diff))} | {sec[key]:.2g} |")
    c = _cell(5, "bayes", "bayes-naive")
    if c:
        note(c)
        sec["H5"] = one_sided_p(c["per_seed"])
        lines.append(f"| H5 | bot alone among bots without reader callers | bayes-naive | "
                     f"{_fmt(mean_ci(c['per_seed']))} | {sec['H5']:.2g} |")
    c = _cell(5, "bayes-naive", "bayes")
    if c:
        lines.append(f"| (reverse, not a test) | bot without reader callers alone among bots | bayes | "
                     f"{_fmt(mean_ci(c['per_seed']))} | |")
    lines += [""]
    for title, fam in (("Primary family (H1-H2)", prim), ("Secondary family (H3-H5)", sec)):
        if fam:
            lines += [f"### Holm correction, {title}, alpha = 0.05", "", "| test | p | Holm-adjusted p | rejected |",
                      "|---|---|---|---|"]
            for k, (p, adj, rej) in sorted(holm(fam).items()):
                lines.append(f"| {k} | {p:.2g} | {adj:.2g} | {'yes' if rej else 'no'} |")
            lines.append("")
    # seat effects
    lines += ["## Seat effects (S1): every seat the same player, seat 0 opens round 1", "",
              "| players | player | seat means (chips/match) | seat 0 two-sided p |", "|---|---|---|---|"]
    for P in (5, 4):
        for spec in ("bayes", "probability"):
            path = _path("seats", f"P{P}__{spec}")
            if not os.path.exists(path):
                continue
            r = _load(path)
            note(r)
            means = [mean_ci(r["by_seat"][str(s)])["mean"] for s in range(P)]
            key = f"S1 P{P} {spec}"
            seat_p[key] = two_sided_p(r["by_seat"]["0"])
            lines.append(f"| {P} | {spec} | {' / '.join(f'{m:+.3f}' for m in means)} | {seat_p[key]:.2g} |")
    if seat_p:
        lines += ["", "Holm over the four seat-0 tests:", ""]
        for k, (p, adj, rej) in sorted(holm(seat_p).items()):
            lines.append(f"* {k}: p = {p:.2g}, Holm-adjusted {adj:.2g}, {'rejected' if rej else 'not rejected'}")
    lines += [""]
    # bot by seat in its field games
    lines += ["### The bot's chips/match by its seat (field games, P=5)", "", "| field | seat 0 | 1 | 2 | 3 | 4 |",
              "|---|---|---|---|---|---|"]
    for b in BASELINES:
        c = _cell(5, "bayes", b)
        if c:
            lines.append(f"| {b} | " + " | ".join(f"{mean_ci(c['by_seat'][str(s)])['mean']:+.3f}" for s in range(5)) + " |")
    lines += [""]
    # round robin
    for P in (5, 4):
        lines += [f"## Round robin, P={P}: row player alone in a field of the column player", "",
                  "| | " + " | ".join(TYPES) + " |", "|---" * (len(TYPES) + 1) + "|"]
        for a in TYPES:
            cells = []
            for b in TYPES:
                if a == b:
                    cells.append("0 (by symmetry)")
                    continue
                c = _cell(P, a, b)
                cells.append(_fmt(mean_ci(c["per_seed"])) if c else "")
            lines.append(f"| {a} | " + " | ".join(cells) + " |")
        lines += [""]
    # mixed
    for P in (5, 4):
        path = _path("mixed", f"P{P}")
        if not os.path.exists(path):
            continue
        r = _load(path)
        note(r)
        lines += [f"## Mixed table, P={P}: one of each, every seating order and rotation", "",
                  "| player | chips/match |", "|---|---|"]
        for t in r["types"]:
            lines.append(f"| {t} | {_fmt(mean_ci(r['per_seed'][t]))} |")
        lines += [""]
    # exploit
    for field_type in ("bayes", "probability"):
        path = _path("exploit", f"ranking_{field_type}")
        if not os.path.exists(path):
            continue
        r = _load(path)
        lines += [f"## E2: best of the exploiter family alone among four `{field_type}` players (P=5)", "",
                  f"Selection stage ({N_SEL} seeds), top 5 of {len(r['ranked'])}:", ""]
        for name in r["ranked"][:5]:
            lines.append(f"* {name}: {r['selection_means'][name]:+.3f}")
        lines += ["", f"Confirmation stage ({N_EXP} fresh seeds):", ""]
        for name in r["confirmed"]:
            c = _cell(5, name, field_type, part=f"exploit_confirm_{field_type}")
            if c:
                note(c)
                s = mean_ci(c["per_seed"])
                tag = " (E2 test)" if (field_type == "bayes" and name == r["confirmed"][0]) else ""
                lines.append(f"* {name}{tag}: {_fmt(s)}, one-sided p = {one_sided_p(c['per_seed']):.2g}")
        lines += [""]
    lines += ["## Provenance", "", "Commits the cells ran on (short hash, dirty working tree):", ""]
    for h, d in sorted(commits):
        lines.append(f"* {h}{' (dirty)' if d else ''}")
    with open(os.path.join(OUT, "SUMMARY.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parts = {"fields": part_fields, "seats": part_seats, "mixed": part_mixed, "exploit": part_exploit,
             "summary": part_summary}
    if len(sys.argv) != 2 or sys.argv[1] not in parts:
        raise SystemExit(__doc__)
    parts[sys.argv[1]]()

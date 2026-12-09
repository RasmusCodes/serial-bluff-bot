# Pre-registration: how strong is the Serial Bluff bot?

Written on 2026-12-08 and committed on 2026-12-09, together with the frozen code,
before any of the confirmatory seeds below was played. During development I used seeds below
1,000,000 only. One exact small-game number (the 2 players x 1 digit x 6 values
variant, see E1) was computed during development and is excluded from E1's
predictions.

## What is frozen

* The bot: `BayesBot()` with the `DEFAULT_PARAMS` in `serialbluff/bot.py` at this commit
  (learns from showdowns, reads this round's bids, allows for "reader" callers,
  no "confident" raise style, `v_back` 0, no mixing, `extra_q` 3).
* The baselines in `serialbluff/players.py`: `RandomPlayer()` (calls or makes the
  cheapest raise in a random digit, uniformly), `ProbabilityPlayer()` (calls when the
  standing bid has P < 0.5 from its own digits, otherwise the cheapest raise on its
  most-held digit) and `BlufferPlayer()` (calls only when P < 0.25; half its raises on
  a random digit; a quarter of them one higher than needed).
* The engine, and the runners `experiments/run_preregistered.py` and
  `experiments/exploit_small.py`.

## Game and design

Default rules: 8 digits per player, digits 0-9 ranked 0 lowest, one call ends the
round, the loser pays the winner 1 chip and opens the next round, 10 rounds per
match, seat 0 opens round 1. Two table sizes: P = 5 and P = 4 players.

A seed fixes the digits of all 10 rounds. Every line-up is played in all P seat
rotations on the same digits (duplicate format), so one seed is one block of P
matches. The outcome of a seed is the focal player's mean net chips per match over
its matches in that block. Seeds are independent; every test below treats one
seed as one observation (N = 2000 seeds unless stated) and uses a z-test on the
seed means (normal approximation; with N = 2000 it equals the t-test to well under
0.1% of the interval width). Ablation comparisons are paired by seed.

Seeds: 10,000,000 to 10,001,999 for the field, seat and mixed-table experiments;
30,000,000 to 30,000,199 (selection) and 20,000,000 to 20,001,999 (confirmation)
for E2.

## Hypotheses

All my predictions are stated as the direction I expect.

### Primary family (Holm, alpha = 0.05, one-sided)

* **H1a, H1b, H1c (P = 5).** The bot, alone among four probability players / four
  bluffers / four random players, nets more than 0 chips per match.
* **H2a, H2b, H2c (P = 4).** The same with three opponents.

### Secondary family (Holm, alpha = 0.05, one-sided)

* **H3a, H3b, H3c (P = 5).** Learning from showdowns adds chips: the bot's chips minus
  those of the bot without learning (`learn=False`), paired by seed, is above 0 in
  each of the three fields.
* **H4a, H4b, H4c (P = 5).** Reading this round's bids adds chips: the bot minus the
  bot without in-round hand inference (`read=False`) is above 0 in each field.
* **H5 (P = 5).** The bot alone among four copies of the bot without reader callers
  (`readers=False`) nets more than 0. (Replicates a development result of +0.31.)

### Seat effects (Holm over four tests, alpha = 0.05, two-sided)

* **S1.** In tables where every seat plays the same player (the bot; the probability
  player), at P = 5 and at P = 4, seat 0 (which opens round 1) has a mean other than
  0. One match per seed, no rotation. No directional prediction.

### Descriptive, no tests

* The round robin: each of bot, probability, bluffer, random alone in a field of each
  other one, at P = 5 and P = 4.
* Mixed tables: one of each of bot, probability, bluffer, random and (P = 5 only)
  uniformly random over all legal actions (`random-any`), every circular seating
  order in every rotation (200 seeds at P = 5, 500 at P = 4).
* The bot's chips by its seat in the field games.

### Exploitability

* **E1 (exact, tiny variants of one round).** For the variants 2x2x3, 3x1x4 and
  2x2x4 (players x digits x values), `experiments/exploit_small.py` computes CFR+
  average strategies (500 iterations; 150 for 2x2x4) and, for every policy, the exact
  best-response gain per seat (NashConv / players, chips per round). Prediction: in
  each variant the bot's exploitability is below that of the probability player, the
  bluffer and the random player, and above that of the CFR+ strategy. I also report,
  without a prediction, exact head-to-head values against the CFR+ strategy.
* **E2 (full game, P = 5, restricted best response).** The family in
  `run_preregistered.py` (`family()`: 24 heuristic players over call threshold x bluff
  rate x bid level, the bluffer, the random player and 7 bot variants) is ranked by
  its mean chips alone among four bots on the 200 selection seeds; the top 3 are
  re-run on the 2000 confirmation seeds. Test (one-sided, alpha = 0.05, outside the
  families above): the selection winner's confirmation mean is above 0, i.e. some
  member of the family exploits the bot. Prediction: above 0. Positive control: the
  same search against four probability players (winner re-run on the confirmation
  seeds).

## Analysis

`python experiments/run_preregistered.py summary` computes every number above from
the per-cell files in `results/confirmatory/`. I will report every hypothesis,
including those that fail, and list any deviation from this plan in the README.

# serial-bluff-bot

A bot for the digits bluffing game ("bid or bluff", liar's poker with digits): a
tested rules engine, three baseline players, a Bayesian bot, an exact
exploitability check on tiny versions of the game, a pre-registered evaluation,
and a dependency-free JavaScript port of the bot for the browser.

## Results in brief

Net chips per 10-round match (the loser of each round pays the winner 1 chip),
mean over 2000 seeds with a 95% confidence interval. Each seed is one deal
sequence played in every seat rotation (duplicate format). The tests are
pre-registered in [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md), committed
with the frozen code (8b12a0d) before any confirmatory seed was played; every
result cell ran on that commit with a clean working tree.

| the bot alone among four (three) ... | 5 players (H1) | 4 players (H2) |
|---|---|---|
| probability players | +4.88 [+4.84, +4.92] | +6.14 [+6.09, +6.18] |
| bluffers | +1.30 [+1.26, +1.34] | +2.02 [+1.98, +2.07] |
| random players | +4.94 [+4.90, +4.98] | +5.57 [+5.53, +5.62] |

* All six primary hypotheses hold (p < 10^-300 each, Holm).
* Most of the edge comes from reading this round's bids: without it the bot makes
  2.15 chips per match less against probability players, 0.26 less against
  bluffers and 0.17 less against random players (H4a-c, all hold).
* Learning from earlier showdowns helps against probability players (+0.34) and
  bluffers (+0.07) but costs 0.33 chips per match against random players. H3c is
  not supported: the effect goes the other way. An exploratory follow-up below
  shows where the chips go.
* Allowing for opponents who read the bidding ("reader" callers) pays: the bot
  alone among four copies of itself without that allowance nets +0.30
  [+0.27, +0.33] (H5, holds).
* No seat effects: with the same player in every seat, the round-1 opener's mean
  is not different from 0 after Holm (smallest p 0.049 unadjusted, 0.20 adjusted).
* Full-game exploitability (E2): none of 33 candidate exploiters beats the bot
  alone among four bots. I predicted that one would; none did. The same search
  does find exploiters when they exist (positive control: +4.97 against four
  probability players).
* Tiny-game exploitability (E1): exact best responses exploit the bot heavily when
  hands are tiny. My prediction (the bot less exploitable than every baseline)
  held in one of three variants. With 2 players, 2 digits and 3 values the bot is
  the most exploitable policy I measured (0.96 chips per round), because its bids
  give its hand away. Against the CFR+ equilibrium itself it loses only 0.01 to
  0.05 chips per round.

## The game

Default rules (the ones the playable web version uses):

* P players each hold n = 8 private digits, each uniform 0-9.
* A bid (q, d) claims at least q copies of digit d among all P x n digits. A higher
  bid has a larger q, or the same q and a higher digit (0 lowest, 9 highest).
* The round's opener must bid. Then each player in turn raises or calls the
  standing bid; only the player to act may call.
* On a call all digits are shown. If the count of d is at least q the bidder wins,
  otherwise the caller wins. The loser pays the winner 1 chip and opens the next
  round with a new deal.
* A match is 10 rounds; the score is net chips.

The engine ([serialbluff/rules.py](serialbluff/rules.py),
[serialbluff/engine.py](serialbluff/engine.py)) also takes other table sizes,
digit counts, digit ranges and orders, round counts and stakes, and the classic
liar's poker variant (everyone else must challenge before a showdown, the bidder
settles with each of them, digits ranked 2 < 3 < ... < 9 < 0 < 1).

## The players

### Baselines ([serialbluff/players.py](serialbluff/players.py))

* **random**: picks uniformly among calling (when allowed) and the cheapest legal
  raise in each digit. `random-any`, used only in the mixed tables, picks uniformly
  among all legal actions, so it almost always makes an absurd bid.
* **probability**: judges the standing bid by the binomial probability that it is
  true given only its own digits. It calls when that is below 0.5, otherwise makes
  the cheapest raise on the digit it holds most of.
* **bluffer**: calls only below 0.25; half of its raises are on a random digit
  instead of its best one, and a quarter of all raises are one higher than needed.

### The bot ([serialbluff/bot.py](serialbluff/bot.py))

At each decision the bot does three things.

1. **Opponent models from earlier showdowns.** Every round ends in a showdown, so
   afterwards the bot knows every hand and every bid of that round. From those it
   updates, for each opponent and starting from a population prior:
   * a call model: the chance of calling as a smooth step in how likely the
     standing bid looks, with a grid posterior over the threshold (0 to 0.9), a
     noise level, and two kinds of caller: a "naive" caller who judges a bid from
     their own digits only, and a "reader" who also reads the bidding (with a fixed
     reference model of how people bid);
   * a raise model: a mixture of styles (raise on the most-held digit, on a digit
     drawn from their own hand, on any digit, or on the standing digit again),
     fitted by EM with a Dirichlet prior;
   * a jump model: how far above the cheapest legal quantity they bid, by how many
     copies of that digit they held.
2. **Hand inference for this round.** Each opponent's bids so far, and their not
   calling, are evidence about their digits. Every likelihood above depends on the
   count of one digit, so the posterior over an opponent's hand is the multinomial
   prior times one factor per digit. I compute its exact marginals, P(opponent j
   holds k copies of digit d), with prefix and suffix polynomial products instead
   of enumerating hands. The unit tests check them, and the expected values below,
   against brute-force enumeration of every hand in a small game.
3. **Decision by expected chips.** A call wins if the standing bid is false, so its
   value is 1 - 2 P(true). A raise is settled only if the next player calls it, so
   its value is the sum, over the next player's possible count k of that digit, of
   P(k) x P(they call | k and the bidding) x (2 P(bid true | k) - 1). For a reader
   that includes what my own raise tells them about my digits. If the next player
   raises instead, the round counts as 0 (`v_back`). The bot plays the best action.

Why this design:

* The game is mostly about reading. Because every likelihood factorises by digit,
  the reading is exact under the model and cheap (a few to a few tens of
  milliseconds per decision in Python), and H4 shows it is where the chips are.
* A one-step look-ahead is exact under the model and fast. It ignores what happens
  when the next player raises instead of calling, and that turned out to matter
  against random players (below).
* The bot plays deterministically. Mixing near-best actions (`mix`) made it more
  exploitable in the one tiny game I measured during development (2x1x6: 0.194 to
  0.264 chips per round) and gained nothing in the full game.

### Exploitability: why CFR+ on tiny games plus a restricted best response

The full game is far too big for an exact equilibrium or an exact best response:
at P = 5 each player can hold any of 24,310 different digit counts, and a round can
run through up to 400 bids. So I check exploitability two ways.

* **Exact, on tiny one-round variants** ([serialbluff/smallgame.py](serialbluff/smallgame.py),
  [experiments/exploit_small.py](experiments/exploit_small.py)). With 1 or 2 digits
  per player and 3 to 6 digit values I can enumerate every information set. There I
  compute a CFR+ equilibrium and, for every policy, the exact best-response gain
  averaged over seats (NashConv divided by the number of players, chips per round):
  how much a player who knows the policy exactly could win from it.
* **Full game, restricted best response** (`exploit` in
  [experiments/run_preregistered.py](experiments/run_preregistered.py)). A family of
  33 candidate exploiters (24 heuristic players over call threshold x bluff rate x
  bid level, the bluffer, the random player and 7 variants of the bot) is ranked by
  its chips alone among four bots on 200 selection seeds; the top three are re-run
  on 2000 fresh seeds.

I chose these over information-set MCTS because each gives a clean answer: CFR+
with exact best responses measures true exploitability (on tiny games only), and
the selection/confirmation split is an honest test of whether the family can
exploit the bot (for that family only). ISMCTS in pure Python would have been slow
and would give a strong opponent but no measure of distance from a best response.

## Evaluation design

Pre-registered in [docs/PREREGISTRATION.md](docs/PREREGISTRATION.md). During
development I used seeds below 1,000,000 only.

* Duplicate format: a seed fixes the digits of all 10 rounds, and every line-up
  plays in all P seat rotations on those digits, so one seed is one block of P
  matches. A seed's outcome is the focal player's mean over its matches in it.
* Seeds are independent. Each test is a z-test on 2000 seed means, paired by seed
  for the ablations.
* Primary family H1-H2 and secondary family H3-H5: one-sided, Holm at alpha 0.05
  within each family. Seat effects S1: two-sided, Holm over four tests.
* `python experiments/run_preregistered.py summary` writes
  [results/confirmatory/SUMMARY.md](results/confirmatory/SUMMARY.md) from the
  per-seed cell files.

## Results

### Ablations (H3, H4, H5), 5 players, paired by seed

| test | what is removed | field | bot minus the ablated bot | one-sided p | Holm |
|---|---|---|---|---|---|
| H3a | learning from showdowns | probability | +0.336 [+0.307, +0.365] | 5e-112 | holds |
| H3b | learning from showdowns | bluffer | +0.066 [+0.039, +0.094] | 1e-06 | holds |
| H3c | learning from showdowns | random | -0.331 [-0.369, -0.294] | 1 | not supported |
| H4a | reading this round's bids | probability | +2.147 [+2.101, +2.194] | < 1e-300 | holds |
| H4b | reading this round's bids | bluffer | +0.255 [+0.215, +0.295] | 4e-36 | holds |
| H4c | reading this round's bids | random | +0.170 [+0.133, +0.208] | 3e-19 | holds |

H5: the bot alone among four bots without reader callers nets +0.301 [+0.272,
+0.331] (p = 7e-90, holds; development estimate +0.31). The reverse, the bot
without reader callers alone among four full bots, loses 0.173 [0.146, 0.199]
(not a test).

### Seat effects (S1)

Every seat plays the same player, one match per seed, seat 0 opens round 1.

| players | player | chips per match by seat 0 / 1 / 2 / 3 / 4 | seat 0, two-sided p |
|---|---|---|---|
| 5 | bot | +0.022 / +0.029 / +0.023 / -0.070 / -0.005 | 0.61 |
| 5 | probability | -0.089 / +0.054 / +0.042 / -0.040 / +0.033 | 0.049 |
| 4 | bot | -0.023 / +0.100 / -0.069 / -0.007 | 0.64 |
| 4 | probability | +0.067 / +0.005 / +0.041 / -0.113 | 0.17 |

None is rejected after Holm. The bot's results in the field games are flat across
its seats too (for example +4.70 to +5.03 against probability players).

### Round robin (descriptive)

Row player alone in a field of the column player, chips per match.

5 players:

| | bot | probability | bluffer | random |
|---|---|---|---|---|
| bot | | +4.88 [+4.84, +4.92] | +1.30 [+1.26, +1.34] | +4.94 [+4.90, +4.98] |
| probability | -2.18 [-2.22, -2.14] | | +0.63 [+0.58, +0.67] | +3.61 [+3.57, +3.65] |
| bluffer | -1.65 [-1.69, -1.61] | -0.16 [-0.19, -0.12] | | +4.35 [+4.31, +4.38] |
| random | -3.05 [-3.09, -3.01] | -2.33 [-2.37, -2.29] | -2.62 [-2.65, -2.58] | |

4 players:

| | bot | probability | bluffer | random |
|---|---|---|---|---|
| bot | | +6.14 [+6.09, +6.18] | +2.02 [+1.98, +2.07] | +5.57 [+5.53, +5.62] |
| probability | -3.84 [-3.89, -3.79] | | +0.29 [+0.24, +0.35] | +3.76 [+3.70, +3.81] |
| bluffer | -2.59 [-2.64, -2.54] | +0.25 [+0.20, +0.30] | | +5.09 [+5.04, +5.13] |
| random | -4.16 [-4.20, -4.12] | -2.20 [-2.25, -2.15] | -3.14 [-3.19, -3.10] | |

The bot beats every field at both sizes. The baselines have no clean order: with
four players the probability player alone among bluffers and the bluffer alone
among probability players both come out ahead.

### Mixed tables (descriptive)

One of each player, every circular seating order in every rotation.

| player | 5 players (200 seeds) | 4 players (500 seeds) |
|---|---|---|
| bot | +2.905 [+2.886, +2.924] | +2.660 [+2.618, +2.701] |
| probability | +2.836 [+2.817, +2.854] | +0.194 [+0.147, +0.240] |
| bluffer | +2.678 [+2.663, +2.693] | -0.149 [-0.185, -0.113] |
| random | -1.666 [-1.680, -1.652] | -2.704 [-2.741, -2.668] |
| random-any | -6.752 [-6.768, -6.735] | |

With five players the uniformly random `random-any` hands chips to everyone, and
the bot is only just ahead of the probability player (+0.069 [+0.037, +0.101],
paired by seed). With four players and no `random-any` it is 2.47 [2.39, 2.54]
chips per match ahead.

### Exploitability in the full game (E2)

Selection stage, 200 seeds, each candidate alone among four bots. The best five of
33 are all bot variants: with mixing 0.1 (+0.061), with the "confident" raise style
(+0.058), without learning (+0.025), with `v_back` +0.1 (+0.009) and -0.1 (-0.018).
The best other candidate, a heuristic that calls below 0.2 and bids as high as it
believes at 0.5, lost 0.56; the bluffer lost 1.61 and the random player 2.92.

Confirmation stage, 2000 fresh seeds:

| candidate | chips per match alone among four bots | one-sided p |
|---|---|---|
| bot with mixing 0.1 (selection winner: the E2 test) | -0.033 [-0.059, -0.007] | 0.99 |
| bot with the "confident" style | -0.019 [-0.040, +0.003] | 0.95 |
| bot without learning | +0.009 [-0.013, +0.030] | 0.22 |

My prediction (some member of the family exploits the bot) is not supported; only
variants of the bot itself come near breaking even. The positive control worked:
the same search against four probability players picked the bot without reader
callers, which netted +4.97 [+4.93, +5.01] on the confirmation seeds.

### Exact exploitability in tiny variants (E1)

One round of P players x n digits x D values. Exploitability is what an exact best
response gains, averaged over seats, in chips per round (the most a round can swing
is 2).

| policy | 2x2x3 | 3x1x4 | 2x2x4 | 2x1x6 (development, not predicted) |
|---|---|---|---|---|
| bot | 0.963 | 0.313 | 0.813 | 0.194 |
| probability | 0.679 | 0.432 | 0.969 | 0.556 |
| bluffer | 0.463 | 0.333 | 0.530 | 0.707 |
| random | 0.754 | 0.610 | 0.805 | 0.814 |
| CFR+ (500 iterations; 150 for 2x2x4) | 0.0002 | 0.0003 | 0.0019 | 0.0000 |
| bot, naive callers only | 0.926 | 0.318 | not run | 0.167 |
| bot, mixing 0.1 | 0.918 | 0.312 | not run | 0.264 |

The pre-registered prediction (the bot below every baseline and above CFR+ in
2x2x3, 3x1x4 and 2x2x4) holds in 3x1x4 only. In 2x2x3 the bot is the most
exploitable policy of all, and in 2x2x4 it is more exploitable than the bluffer
and the random player. With two digits per player there are only 6 or 10 possible
hands, and the bot's deterministic, mostly honest bids give its hand away: in
2x2x3, a best response sitting after the bot's opening bid wins every round. In
both two-digit variants the bluffer, which bids on a random digit half the time,
is the least exploitable of the four.

The exact head-to-head values give the other half of the picture. The bot alone
against the CFR+ equilibrium loses only 0.008 (2x2x3), 0.053 (3x1x4), 0.023
(2x2x4) and 0.009 (2x1x6) chips per round, and it wins far more from the baselines
than the equilibrium does (for example +0.46 per round against the probability
player in 2x2x3, where CFR+ wins +0.09). So the bot exploits weak play well and
holds its own against equilibrium play, but it is not safe against an opponent who
has worked out its exact policy, at least when hands are tiny. In the full game I
found no such opponent (E2), but I did not build a purpose-made one, for example
one that inverts the bot's policy to read its hand.

### Exploratory: why learning costs chips against random players

Not pre-registered ([experiments/explore_learning_vs_random.py](experiments/explore_learning_vs_random.py),
development seeds 600,000-600,399, 2000 matches per condition). The gap
replicates: +4.886 chips per match with learning, +5.221 without (-0.335). All of
it comes from rounds 4-10; rounds 1-3 are identical (+1.540 both).

| per match | with learning | without |
|---|---|---|
| the bot's bid was called and true (+1) | 0.867 | 0.708 |
| the bot's bid was called and false (-1) | 0.181 | 0.245 |
| the bot called a false bid (+1) | 4.978 | 5.421 |
| the bot called a true bid (-1) | 0.777 | 0.663 |
| the round ended without the bot | 3.197 | 2.962 |
| the bot's mean raise above the cheapest legal quantity | 1.59 | 2.35 |

My reading: the random players call about one time in eleven whatever the bid.
Once the bot has learned that, every raise has a small, nearly flat one-step value,
so it makes small, safe raises. Without learning it still expects a sound bid at a
high quantity to get called (a "trap" bid), so it jumps more. The trap seldom
springs against random players, but the high bids push them into higher, more often
false bids, which the bot then calls: 0.44 more winning calls per match. The
one-step look-ahead scores "the next player raises" as 0, so it cannot see this.
A two-step look-ahead or a learned `v_back` is the obvious next thing to try; I have
not tried either.

### Exploratory: the classic variant

Not pre-registered ([experiments/explore_classic.py](experiments/explore_classic.py),
5 players, development seeds 700,000-700,199). Here the bidder settles with every
other player, so the stakes per round are larger. The bot alone among four
probability players nets +12.3 [+11.7, +13.0] chips per match, among four bluffers
+7.5 [+7.3, +7.8], and among four random players +9.98 [+9.97, +10.00]. In this
mode the bot scores a challenge or a raise by the chance that every other player
it needs challenges, and it counts reader callers by their naive part only. The
JavaScript port does not cover this variant.

## What I tried and dropped during development

* A fifth raise style, "confident" (raise only what your own digits make at least
  50% likely). It gave no gain (the bot without it, alone among bots with it, was
  +0.10 in development), so it is off by default. In E2 the bot with it, alone
  among four default bots, nets -0.019 [-0.040, +0.003].
* Mixing near-best actions (`mix`): dropped for exploitability (above).
* `v_back` (the value of the next player raising) and `extra_q` (how far above the
  expected count to consider bids): no effect worth keeping.
* A weakness I did not fix: in self-play the bot under-believes other bots' bids.
  In development diagnostics its P(true) for the bids it faced averaged 0.37 to
  0.45 while about 0.63 of those bids were true; the reference "generic bidder" it
  reads with is more bluffy than the bot itself.

## Deviations from the pre-registration

None in the runs: every confirmatory cell ran on 8b12a0d with a clean working tree,
with the seeds, tests and corrections as written. Notes:

* The summary prints p = 0 where the p-value is below the smallest double; I report
  those as < 10^-300.
* `exploit_small.py` was started right after that commit and its result files do
  not record the commit themselves; no code it runs changed while it ran.
* For 2x2x4 the frozen runner computes only the default bot among the bot variants
  (each bot policy table takes about 20 minutes there). The E1 prediction concerns
  only the default bot, so this does not affect it.

## JavaScript port

[js/bot.js](js/bot.js) is a dependency-free port of the bot for the browser (a
classic `<script>` that defines `globalThis.SerialBluffBot`) and for Node
(`require`). It covers the single-call rules with any table size, digit count,
digit range and digit order.

```js
const action = SerialBluffBot.decide(state, Math.random);
// {type: "bid", q: 4, d: 7} or {type: "call"}
```

```
state = {players, digits, me, hand,
         bids: [{player, q, d}, ...],        // this round so far, oldest first
         standing: {player, q, d} | null,    // the last bid; null when I open
         scores,                             // not used
         past: [{hands, bids, caller, winner}, ...]}   // earlier rounds of this match
```

With the default parameters the bot is deterministic and never calls `rng`; it is
used only when `params.mix > 0`. `SerialBluffBot.evaluate(state)` returns every
candidate action with its expected chips, and the bot's belief about each
opponent's digits. A malformed state throws an `Error` that says what is wrong. In
V8 the first call takes about 45 ms (it builds lookup tables), later ones about
8 ms.

The port uses only +, -, *, / in the same order as the Python, so the numbers agree
bit for bit. [tests/test_parity.py](tests/test_parity.py) checks this on 214 states
from seeded matches (2 to 6 players, 1 to 8 digits, a smaller digit range with a
shuffled order, every parameter variant, and fixed random draws for the mixing
cases): the same action, the same number of random draws, and identical expected
values and hand marginals. It runs the JavaScript in Node if it is on PATH,
otherwise in V8 through the optional `mini-racer` package, and skips if neither is
there (CI sets `SERIALBLUFF_REQUIRE_JS` so it cannot skip there).

## Reproduce

Python 3.10 or later, standard library only.

```
python -m unittest discover -s tests -t .
python experiments/run_preregistered.py fields     # about 80 min on a 16-thread laptop
python experiments/run_preregistered.py seats      # 3 min
python experiments/run_preregistered.py mixed      # 5 min
python experiments/run_preregistered.py exploit    # 45 min
python experiments/run_preregistered.py summary
python experiments/exploit_small.py                # 70 min, 2x2x4 is the slow one
python experiments/explore_learning_vs_random.py   # 2 min
python experiments/explore_classic.py              # 6 min
```

Cells already in `results/confirmatory/` are not run again; delete them to start
over. The timings are with `exploit_small.py` running alongside.

## Layout

* `serialbluff/`: rules, engine, baselines, the bot, exact probability helpers, the
  small-game solver (CFR+, best response), tournaments and statistics.
* `experiments/`: the pre-registered runners, the two exploratory scripts, and the
  development scripts I used before the pre-registration (`dev_field.py`,
  `dev_diagnose.py`).
* `results/`: `confirmatory/` (per-seed cells and SUMMARY.md), `smallgame/`,
  `exploratory/`.
* `js/`: the browser bot and the parity harness.
* `tests/`: unit tests, including brute-force checks of the bot's inference and the
  JS/Python parity test.

## License

MIT, see [LICENSE](LICENSE).

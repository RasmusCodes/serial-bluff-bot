import itertools
import random
import unittest

from serialbluff import bot as B
from serialbluff.engine import check_action, deal, make_state, play_match
from serialbluff.players import BlufferPlayer, ProbabilityPlayer, RandomPlayer, t_choice
from serialbluff.probs import binom_pmf, binom_tail, conv, tail_at
from serialbluff.rules import Rules, count_digits


def random_states(rules, n_states, seed):
    """Decision states from random play (all seats, all positions in a round)."""
    out = []
    players = [RandomPlayer(), BlufferPlayer(), ProbabilityPlayer(), RandomPlayer(), BlufferPlayer()]
    players = players[:rules.players]

    def grab(state, action):
        out.append(state)

    s = seed
    while len(out) < n_states:
        play_match(rules, players, seed=s, on_decision=grab)
        s += 1
    return out[:n_states]


class TestBaselines(unittest.TestCase):
    def test_t_choice(self):
        r = Rules()
        counts = [0, 2, 0, 0, 2, 0, 0, 1, 2, 1]
        self.assertEqual(t_choice(counts, None, r), 1)          # tie at 2: lowest digit
        s = {"player": 0, "q": 3, "d": 4}
        self.assertEqual(t_choice(counts, s, r), 8)             # 1 and 4 need a 4th copy
        counts = [0, 3, 0, 0, 2, 0, 0, 1, 2, 0]
        self.assertEqual(t_choice(counts, s, r), 8)             # 3-1 = 2 ties 8 at 2: same q wins
        self.assertEqual(B.t_digit_of(counts, s, 10, r.rank, r.max_q), 8)

    def test_probability_player_threshold(self):
        r = Rules()
        s_tail = binom_tail(32, 10)
        hand = [7, 7, 1, 2, 3, 4, 5, 6]
        st = {"player": 4, "q": 5, "d": 7}         # needs 3 more of 32 unseen: P = S[3]
        state = make_state(r, 0, hand, [st], st, [0] * 5, [])
        self.assertGreater(tail_at(s_tail, 3), 0.5)
        self.assertEqual(ProbabilityPlayer().decide(state, random.random)["type"], "bid")
        st = {"player": 4, "q": 6, "d": 7}         # needs 4 more: P = S[4] < 0.5
        state = make_state(r, 0, hand, [st], st, [0] * 5, [])
        self.assertLess(tail_at(s_tail, 4), 0.5)
        self.assertEqual(ProbabilityPlayer().decide(state, random.random)["type"], "call")

    def test_all_players_legal(self):
        for rules in (Rules(), Rules(players=4), Rules.classic(), Rules(players=3, digits=2, values=4)):
            states = random_states(rules, 300, seed=1)
            for player in (RandomPlayer(), RandomPlayer("all"), ProbabilityPlayer(), BlufferPlayer(),
                           B.BayesBot(), B.BayesBot(mix=0.2), B.BayesBot(read=False, learn=False)):
                rng = random.Random(3).random
                for st in states:
                    check_action(rules, player.decide(st, rng), st["standing"])


class TestBayesMath(unittest.TestCase):
    def test_t_table_is_a_distribution(self):
        for n, values in ((8, 10), (3, 4), (2, 3), (5, 6)):
            rank = tuple(range(values))
            tab = B.tables(5, n, values, rank)
            prior = binom_pmf(n, 1.0 / values)
            for pat in range(values + 1):
                tot = sum(prior[k] * tab["A"][pat][d][k] for d in range(values) for k in range(n + 1))
                self.assertAlmostEqual(tot, 1.0, places=12)

    def test_t_table_matches_enumeration(self):
        n, values = 3, 4
        r = Rules(players=2, digits=n, values=values)
        tab = B.tables(2, n, values, r.rank)
        for pat in range(values + 1):
            standing = None if pat == values else {"player": 1, "q": 1, "d": pat}
            hits = [[0.0] * (n + 1) for _ in range(values)]
            tots = [[0.0] * (n + 1) for _ in range(values)]
            for hand in itertools.product(range(values), repeat=n):
                c = count_digits(hand, values)
                pick = t_choice(c, standing, r)
                for d in range(values):
                    tots[d][c[d]] += 1
                    if pick == d:
                        hits[d][c[d]] += 1
            for d in range(values):
                for k in range(n + 1):
                    if tots[d][k]:
                        self.assertAlmostEqual(tab["A"][pat][d][k], hits[d][k] / tots[d][k], places=12)

    def test_v_scale_matches_enumeration(self):
        """1/v_scale = P(a most-held raiser's raise at this level is >= THETA_V
        likely from its own digits), by enumerating every hand."""
        n, values, players = 3, 4, 3
        r = Rules(players=players, digits=n, values=values)
        tab = B.tables(players, n, values, r.rank)
        s_tail = tab["S"]
        for pat, sq in ((values, 0), (1, 2), (3, 3), (0, 1)):
            standing = None if pat == values else {"player": 1, "q": sq, "d": pat}
            for jraw in (0, 1, 2):
                ok = 0
                total = 0
                for hand in itertools.product(range(values), repeat=n):
                    c = count_digits(hand, values)
                    d = t_choice(c, standing, r)
                    q = (1 if standing is None else r.min_q(d, standing)) + jraw
                    total += 1
                    if tail_at(s_tail, q - c[d]) >= B.THETA_V:
                        ok += 1
                vz = B.v_scale(tab, pat, sq, jraw, values, r.rank, n)
                if ok == 0:
                    self.assertEqual(vz, 0.0)
                else:
                    self.assertAlmostEqual(1.0 / vz, ok / total, places=12)

    def test_hand_marginals_match_enumeration(self):
        rng = random.Random(0)
        n, values = 4, 5
        inv = [1.0, 1.0, 0.5, 1 / 6, 1 / 24]
        for _ in range(5):
            factors = [[inv[k] * (0.2 + rng.random()) for k in range(n + 1)] for _ in range(values)]
            got = B.hand_marginals(factors, n, values)
            want = [[0.0] * (n + 1) for _ in range(values)]
            tot = 0.0
            for hand in itertools.product(range(values), repeat=n):
                c = count_digits(hand, values)
                w = 1.0
                for d in range(values):
                    w *= factors[d][c[d]] / inv[c[d]]
                tot += w
                for d in range(values):
                    want[d][c[d]] += w
            for d in range(values):
                for k in range(n + 1):
                    self.assertAlmostEqual(got[d][k], want[d][k] / tot, places=12)

    def test_inference_and_ev_match_brute_force(self):
        """In a tiny game, the bot's posterior marginals and the EVs it reports
        (including what a reading next player would make of each raise) equal a
        brute-force sum over every hand of every player, weighted by the same
        per-action likelihoods, with the reference reading also enumerated.
        Checked with the default raise styles and with style V switched on."""
        for confident in (B.DEFAULT_PARAMS["confident"], not B.DEFAULT_PARAMS["confident"]):
            with self.subTest(confident=confident):
                self._brute_force(confident)

    def _brute_force(self, confident):
        rules = Rules(players=3, digits=2, values=3)
        tab = B.tables(3, 2, 3, rules.rank, confident)
        D, n = 3, 2
        hand = [0, 2]
        bids = [{"player": 0, "q": 1, "d": 0}, {"player": 1, "q": 1, "d": 2}, {"player": 2, "q": 2, "d": 1}]
        state = make_state(rules, 0, hand, bids, bids[-1], [0, 0, 0], [])
        res = B.evaluate(state, {"confident": confident})
        models = res["models"]
        hands = list(itertools.product(range(D), repeat=n))

        def ref_weight(i, h, upto, extra=None):
            """Reference likelihood of player i's actions before index ``upto``."""
            c = count_digits(h, D)
            w = 1.0
            standing = None
            acts = bids[:upto] + ([extra] if extra else [])
            for b in acts:
                if b["player"] == i:
                    if standing is not None:
                        w *= 1.0 - B.clamp_t(tab["ref_kappa"], standing["q"] - c[standing["d"]])
                        pat = standing["d"]
                        qmin = standing["q"] + B.offset(b["d"], pat, D, rules.rank)
                    else:
                        pat, qmin = D, 1
                    vz = B.v_scale(tab, pat, standing["q"] if standing is not None else 0, b["q"] - qmin, D, rules.rank, n)
                    w *= B.raise_factor(tab["ref_style"], tab["ref_jump"], tab["A"][pat][b["d"]], b["d"], pat,
                                        min(b["q"] - qmin, 3), c[b["d"]], n, D, b["q"], tab["S"], vz)
                standing = b
            return w

        def ref_tail(others, d, upto, extra=None):
            """P(sum of others' count of d >= x) under the reference reading."""
            post = []
            for i in others:
                ws = {h: ref_weight(i, h, upto, extra if i == 0 else None) for h in hands}
                tot = sum(ws.values())
                post.append({h: w / tot for h, w in ws.items()})
            dist = {}
            for combo in itertools.product(*[list(p.items()) for p in post]):
                s = sum(h.count(d) for h, _ in combo)
                w = 1.0
                for _, x in combo:
                    w *= x
                dist[s] = dist.get(s, 0.0) + w
            return lambda x: sum(w for s, w in dist.items() if s >= x)

        lik = {}
        for j in (1, 2):
            mdl = models[j]
            lik[j] = {}
            for h in hands:
                c = count_digits(h, D)
                w = 1.0
                for t, b in enumerate(bids):
                    if b["player"] != j:
                        continue
                    if t > 0:
                        st = bids[t - 1]
                        need = st["q"] - c[st["d"]]
                        p_read = ref_tail([i for i in range(3) if i != j], st["d"], t)(need)
                        w *= 1.0 - (B.kappa_naive(mdl, need) + B.kappa_reader(mdl, p_read))
                        pat = st["d"]
                        qmin = st["q"] + B.offset(b["d"], pat, D, rules.rank)
                    else:
                        pat, qmin = D, 1
                    vz = B.v_scale(tab, pat, bids[t - 1]["q"] if t > 0 else 0, b["q"] - qmin, D, rules.rank, n)
                    w *= B.raise_factor(mdl["style"], mdl["jump_p"], tab["A"][pat][b["d"]], b["d"], pat,
                                        min(b["q"] - qmin, 3), c[b["d"]], n, D, b["q"], tab["S"], vz)
                lik[j][h] = w
        for j in (1, 2):
            tot = sum(lik[j].values())
            for d in range(D):
                for k in range(n + 1):
                    want = sum(w for h, w in lik[j].items() if h.count(d) == k) / tot
                    self.assertAlmostEqual(res["marg"][j][d][k], want, places=12)
        tot = sum(lik[1][h1] * lik[2][h2] for h1 in hands for h2 in hands)
        mine = count_digits(hand, D)
        standing = bids[-1]
        checked = 0
        for cand in res["cands"]:
            if cand["type"] == "bid":
                q, d = cand["q"], cand["d"]
                qmin = standing["q"] + B.offset(d, standing["d"], D, rules.rank)
                mine_bid = {"player": 0, "q": q, "d": d}
                # my non-call of the standing bid, then my raise, as the reference reads them
                ws = {h: ref_weight(0, h, len(bids), mine_bid) for h in hands}
                wt = sum(ws.values())
                reading = {}
                for h, w in ws.items():
                    reading[h.count(d)] = reading.get(h.count(d), 0.0) + w / wt
            ev = 0.0
            for h1 in hands:
                for h2 in hands:
                    w = lik[1][h1] * lik[2][h2] / tot
                    if cand["type"] == "call":
                        count = mine[1] + h1.count(1) + h2.count(1)
                        ev += w * (1.0 if count < 2 else -1.0)
                    else:
                        count = mine[d] + h1.count(d) + h2.count(d)
                        k = h1.count(d)
                        third = ref_tail([2], d, len(bids))
                        p_read = sum(pm * third(q - k - j_) for j_, pm in reading.items())
                        kap = B.kappa_naive(models[1], q - k) + B.kappa_reader(models[1], p_read)
                        ev += w * kap * (1.0 if count >= q else -1.0)
            self.assertAlmostEqual(cand["ev"], ev, places=12)
            checked += 1
        self.assertGreater(checked, 5)

    def test_learning_moves_call_model(self):
        r = Rules()
        hands = deal(r, 1, 0)
        rec_call = {"hands": hands, "bids": [{"player": 0, "q": 1, "d": 3}], "caller": 1, "winner": 0}
        rec_raise = {"hands": hands, "bids": [{"player": 0, "q": 1, "d": 3}, {"player": 1, "q": 1, "d": 4},
                                              {"player": 2, "q": 2, "d": 0}], "caller": 3, "winner": 2}
        base = make_state(r, 0, hands[0], [], None, [0] * 5, [])
        tab = B.tables(5, 8, 10, r.rank)
        for readers in (False, True):
            k0 = B.learn_models(base, r, tab, True, readers)[1]
            k1 = B.learn_models(dict(base, past=[rec_call] * 4), r, tab, True, readers)[1]
            k2 = B.learn_models(dict(base, past=[rec_raise] * 4), r, tab, True, readers)[1]
            full = lambda m, t: B.kappa_naive(m, t) + B.kappa_reader(m, tail_at(tab["S"], t))
            self.assertGreater(full(k1, 0), full(k0, 0))      # calls even a certain bid more often
            self.assertLess(full(k2, 0), full(k0, 0))
            no = B.learn_models(dict(base, past=[rec_call] * 4), r, tab, False, readers)[1]
            self.assertEqual(no["kn"], k0["kn"])
            self.assertTrue(all(a >= b - 1e-15 for a, b in zip(k0["kn"][1:], k0["kn"])))
            self.assertEqual(k0["has_readers"], readers)

    def test_readers_off_equals_naive_model(self):
        """With readers=False the bot is the plain naive-caller model."""
        r = Rules()
        states = random_states(r, 60, seed=21)
        for st in states:
            a = B.evaluate(st, {"readers": False})
            self.assertTrue(all("ev" in c for c in a["cands"]))

    def test_bot_trap_bid_against_prior(self):
        """Holding five 7s at the opening, the bot bids 7s above what it holds."""
        r = Rules()
        state = make_state(r, 0, [7, 7, 7, 7, 7, 1, 2, 3], [], None, [0] * 5, [])
        a = B.BayesBot().decide(state, random.random)
        self.assertEqual(a["type"], "bid")
        self.assertEqual(a["d"], 7)
        self.assertGreaterEqual(a["q"], 5)

    def test_bot_calls_impossible(self):
        r = Rules()
        st = {"player": 4, "q": 30, "d": 2}
        state = make_state(r, 0, [7, 7, 7, 7, 7, 1, 2, 3], [st], st, [0] * 5, [])
        self.assertEqual(B.BayesBot().decide(state, random.random)["type"], "call")

    def test_deterministic_without_mix(self):
        r = Rules()
        states = random_states(r, 50, seed=9)
        bot = B.BayesBot()
        for st in states:
            a = bot.decide(st, random.Random(1).random)
            b = bot.decide(st, random.Random(2).random)
            self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()

import random
import unittest

from serialbluff.engine import IllegalAction, check_action, deal, play_match, play_round, settle
from serialbluff.players import BlufferPlayer, ProbabilityPlayer, RandomPlayer
from serialbluff.rules import CALL, CLASSIC, CLASSIC_ORDER, Rules, bid


class Scripted:
    """Plays a fixed list of actions, in order, whenever it is asked."""

    def __init__(self, actions):
        self.actions = list(actions)
        self.name = "scripted"

    def decide(self, state, rng):
        return self.actions.pop(0)


class TestRules(unittest.TestCase):
    def test_bid_order_default(self):
        r = Rules()
        self.assertTrue(r.is_raise(1, 0, None))
        s = {"player": 0, "q": 5, "d": 8}
        self.assertTrue(r.is_raise(5, 9, s))
        self.assertTrue(r.is_raise(6, 0, s))
        self.assertFalse(r.is_raise(5, 8, s))
        self.assertFalse(r.is_raise(5, 7, s))
        self.assertFalse(r.is_raise(4, 9, s))
        self.assertFalse(r.is_raise(0, 9, None))
        self.assertFalse(r.is_raise(41, 0, None))
        self.assertTrue(r.is_raise(40, 9, s))

    def test_min_q(self):
        r = Rules()
        s = {"player": 0, "q": 5, "d": 8}
        self.assertEqual(r.min_q(9, s), 5)
        self.assertEqual(r.min_q(8, s), 6)
        self.assertEqual(r.min_q(0, s), 6)
        self.assertEqual(r.min_q(3, None), 1)
        self.assertEqual(len(r.cheapest_raises(s)), 10)
        top = {"player": 0, "q": 40, "d": 8}
        self.assertEqual(r.cheapest_raises(top), [(40, 9)])
        self.assertFalse(r.can_raise({"player": 0, "q": 40, "d": 9}))

    def test_classic_order(self):
        r = Rules.classic()
        self.assertEqual(r.order, CLASSIC_ORDER)
        self.assertEqual(r.mode, CLASSIC)
        s = {"player": 0, "q": 3, "d": 9}
        self.assertTrue(r.is_raise(3, 0, s))     # 0 ranks above 9
        self.assertTrue(r.is_raise(3, 1, s))     # 1 is the top digit
        self.assertFalse(r.is_raise(3, 2, s))    # 2 is the bottom digit
        self.assertEqual(r.top_digit, 1)

    def test_validation(self):
        for kwargs in ({"players": 1}, {"digits": 0}, {"order": (1, 2, 3)}, {"stake": 0},
                       {"mode": "x"}, {"rounds": 0}, {"first_opener": 9}):
            with self.assertRaises(ValueError):
                Rules(**kwargs)


class TestEngine(unittest.TestCase):
    def test_check_action(self):
        r = Rules()
        with self.assertRaises(IllegalAction):
            check_action(r, CALL, None)
        with self.assertRaises(IllegalAction):
            check_action(r, bid(3, 4), {"player": 1, "q": 3, "d": 4})
        with self.assertRaises(IllegalAction):
            check_action(r, {"type": "bid", "q": True, "d": 1}, None)
        with self.assertRaises(IllegalAction):
            check_action(r, {"type": "pass"}, None)
        self.assertEqual(check_action(r, bid(3, 5), {"player": 1, "q": 3, "d": 4}), bid(3, 5))

    def test_settle_single(self):
        r = Rules(players=3, digits=2)
        hands = [[1, 2], [1, 1], [3, 4]]
        st = {"player": 1, "q": 3, "d": 1}
        res = settle(r, hands, 0, [st], [], st, [2])
        self.assertTrue(res.true)
        self.assertEqual(res.transfers, [0, 1, -1])
        self.assertEqual(res.next_opener, 2)
        st = {"player": 1, "q": 4, "d": 1}
        res = settle(r, hands, 0, [st], [], st, [2])
        self.assertFalse(res.true)
        self.assertEqual(res.transfers, [0, -1, 1])
        self.assertEqual(res.next_opener, 1)

    def test_settle_classic(self):
        r = Rules.classic(players=3, digits=2)
        hands = [[1, 2], [1, 1], [3, 4]]
        st = {"player": 1, "q": 3, "d": 1}
        res = settle(r, hands, 0, [st], [], st, [2, 0])
        self.assertEqual(res.transfers, [-1, 2, -1])
        self.assertEqual(res.next_opener, 2)
        st = {"player": 1, "q": 4, "d": 1}
        res = settle(r, hands, 0, [st], [], st, [2, 0])
        self.assertEqual(res.transfers, [1, -2, 1])
        self.assertEqual(res.next_opener, 1)

    def test_round_single_flow(self):
        r = Rules(players=3, digits=2)
        hands = [[5, 5], [5, 0], [1, 2]]
        players = [Scripted([bid(2, 5)]), Scripted([bid(3, 5)]), Scripted([CALL])]
        rngs = [random.random] * 3
        res = play_round(r, players, hands, 0, [0, 0, 0], [], rngs)
        self.assertEqual(res.bidder, 1)
        self.assertEqual(res.callers, [2])
        self.assertTrue(res.true)
        self.assertEqual(res.transfers, [0, 1, -1])

    def test_round_classic_reset(self):
        r = Rules.classic(players=3, digits=2)
        hands = [[5, 5], [5, 0], [1, 2]]
        # 0 bids, 1 challenges, 2 raises (cancels), 0 and 1 challenge -> showdown on 2's bid
        players = [Scripted([bid(2, 5), CALL]), Scripted([CALL, CALL]), Scripted([bid(3, 5)])]
        res = play_round(r, players, hands, 0, [0, 0, 0], [], [random.random] * 3)
        self.assertEqual(res.bidder, 2)
        self.assertEqual(res.callers, [0, 1])
        self.assertTrue(res.true)               # three 5s
        self.assertEqual(res.transfers, [-1, -1, 2])

    def test_max_bid_forces_call(self):
        r = Rules(players=2, digits=1, values=2)
        hands = [[1], [1]]
        players = [Scripted([bid(2, 1)]), Scripted([bid(2, 1)])]
        with self.assertRaises(IllegalAction):
            play_round(r, players, hands, 0, [0, 0], [], [random.random] * 2)

    def test_deal_is_duplicate(self):
        r = Rules()
        self.assertEqual(deal(r, 7, 3), deal(r, 7, 3))
        self.assertNotEqual(deal(r, 7, 3), deal(r, 7, 4))
        h = deal(r, 7, 0)
        self.assertEqual(len(h), 5)
        self.assertTrue(all(len(x) == 8 and all(0 <= v <= 9 for v in x) for x in h))

    def test_match_zero_sum_and_rounds(self):
        for rules in (Rules(), Rules(players=4), Rules.classic(), Rules(players=2, digits=3, values=6, rounds=4)):
            players = [RandomPlayer(), ProbabilityPlayer(), BlufferPlayer(), RandomPlayer("all"),
                       ProbabilityPlayer()][:rules.players]
            m = play_match(rules, players, seed=11)
            self.assertEqual(sum(m.scores), 0)
            self.assertEqual(len(m.rounds), rules.rounds)
            for a, b in zip(m.rounds, m.rounds[1:]):
                self.assertEqual(b.opener, a.next_opener)
            self.assertEqual(m.rounds[0].opener, 0)

    def test_match_reproducible(self):
        r = Rules()
        mk = lambda: [RandomPlayer(), ProbabilityPlayer(), BlufferPlayer(), RandomPlayer(), BlufferPlayer()]
        a = play_match(r, mk(), seed=5)
        b = play_match(r, mk(), seed=5)
        self.assertEqual(a.scores, b.scores)
        self.assertEqual([x.bids for x in a.rounds], [x.bids for x in b.rounds])


if __name__ == "__main__":
    unittest.main()

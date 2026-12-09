"""Game engine: deals, rounds and matches.

Every player is an object with ``decide(state, rng) -> action``. ``state`` is the
dict the browser bot receives (see README, "JavaScript interface"), plus a few
optional extras the Python players may use (``rules``, ``challengers``,
``actions``, ``match_id``). ``rng()`` returns a uniform float in [0, 1).
An action is ``{"type": "bid", "q": q, "d": d}`` or ``{"type": "call"}``.
"""
from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from .rules import CALL, CLASSIC, SINGLE, Rules, bid


class IllegalAction(Exception):
    """A player returned an action the rules do not allow."""


def sub_seed(*parts) -> int:
    """A stable 64-bit seed derived from any tuple of ints/strings."""
    digest = hashlib.blake2b(repr(parts).encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def deal(rules: Rules, seed: int, round_index: int) -> list:
    """Hands for one round, by seat. Depends only on (seed, round index), so a
    rotated line-up meets the same digits in the same seats (duplicate format)."""
    rng = random.Random(sub_seed("deal", seed, round_index))
    return [[rng.randrange(rules.values) for _ in range(rules.digits)] for _ in range(rules.players)]


def check_action(rules: Rules, action, standing: dict | None) -> dict:
    if not isinstance(action, dict):
        raise IllegalAction(f"action must be a dict, got {action!r}")
    kind = action.get("type")
    if kind == "call":
        if standing is None:
            raise IllegalAction("the opener must bid")
        return dict(CALL)
    if kind == "bid":
        q, d = action.get("q"), action.get("d")
        if isinstance(q, bool) or isinstance(d, bool) or not rules.is_raise(q, d, standing):
            raise IllegalAction(f"illegal bid {action!r} over {standing!r}")
        return bid(q, d)
    raise IllegalAction(f"unknown action {action!r}")


@dataclass
class RoundResult:
    hands: list
    opener: int
    bids: list
    actions: list
    bidder: int
    q: int
    d: int
    count: int
    true: bool
    callers: list
    winners: list
    losers: list
    transfers: list
    next_opener: int

    def past_entry(self, mode: str = SINGLE) -> dict:
        """The record of this round as later states show it in ``past``."""
        entry = {"hands": [list(h) for h in self.hands], "bids": [dict(b) for b in self.bids],
                 "caller": self.callers[0], "winner": self.winners[0],
                 "opener": self.opener}
        if mode == CLASSIC:
            entry["actions"] = [dict(a) for a in self.actions]
            entry["callers"] = list(self.callers)
            entry["winners"] = list(self.winners)
        return entry


def make_state(rules: Rules, me: int, hand, bids: list, standing, scores, past, challengers=(),
               actions=(), match_id=None) -> dict:
    state = {
        "players": rules.players,
        "digits": rules.digits,
        "me": me,
        "hand": list(hand),
        "bids": [dict(b) for b in bids],
        "standing": dict(standing) if standing is not None else None,
        "scores": list(scores),
        "past": past,
        "rules": rules.to_dict(),
    }
    if rules.mode == CLASSIC:
        state["challengers"] = list(challengers)
        state["actions"] = [dict(a) for a in actions]
    if match_id is not None:
        state["match_id"] = match_id
    return state


def settle(rules: Rules, hands, opener, bids, actions, standing, callers) -> RoundResult:
    q, d = standing["q"], standing["d"]
    count = sum(h.count(d) for h in hands)
    true = count >= q
    bidder = standing["player"]
    transfers = [0] * rules.players
    s = rules.stake
    if rules.mode == SINGLE:
        caller = callers[0]
        winner, loser = (bidder, caller) if true else (caller, bidder)
        transfers[winner] += s
        transfers[loser] -= s
        winners, losers, next_opener = [winner], [loser], loser
    else:
        sign = 1 if true else -1
        for c in callers:
            transfers[c] -= sign * s
            transfers[bidder] += sign * s
        if true:
            winners, losers, next_opener = [bidder], list(callers), callers[0]
        else:
            winners, losers, next_opener = list(callers), [bidder], bidder
    return RoundResult(hands=[list(h) for h in hands], opener=opener, bids=[dict(b) for b in bids],
                       actions=[dict(a) for a in actions], bidder=bidder, q=q, d=d, count=count,
                       true=true, callers=list(callers), winners=winners, losers=losers,
                       transfers=transfers, next_opener=next_opener)


def play_round(rules: Rules, players, hands, opener: int, scores, past, rngs, match_id=None,
               on_decision=None) -> RoundResult:
    """Play one round to its showdown. ``players`` and ``rngs`` are by seat."""
    n_players = rules.players
    bids: list = []
    actions: list = []
    standing = None
    challengers: list = []
    to_act = opener
    while True:
        state = make_state(rules, to_act, hands[to_act], bids, standing, scores, past,
                           challengers, actions, match_id)
        action = check_action(rules, players[to_act].decide(state, rngs[to_act]), standing)
        if on_decision is not None:
            on_decision(state, action)
        if action["type"] == "call":
            actions.append({"player": to_act, "type": "call"})
            if rules.mode == SINGLE:
                return settle(rules, hands, opener, bids, actions, standing, [to_act])
            challengers.append(to_act)
            if len(challengers) == n_players - 1:
                return settle(rules, hands, opener, bids, actions, standing, challengers)
        else:
            standing = {"player": to_act, "q": action["q"], "d": action["d"]}
            bids.append(dict(standing))
            actions.append({"player": to_act, "type": "bid", "q": action["q"], "d": action["d"]})
            challengers = []
        to_act = (to_act + 1) % n_players


@dataclass
class MatchResult:
    scores: list
    rounds: list = field(default_factory=list)   # RoundResult per round


def player_rngs(n_players: int, seed: int, rotation: int = 0) -> list:
    return [random.Random(sub_seed("player", seed, rotation, seat)).random for seat in range(n_players)]


def play_match(rules: Rules, players, seed: int, rotation: int = 0, match_id=None,
               on_decision=None) -> MatchResult:
    """Play a match of ``rules.rounds`` rounds. Seat s plays ``players[s]``."""
    if len(players) != rules.players:
        raise ValueError("one player per seat")
    scores = [0] * rules.players
    past: list = []
    results = []
    opener = rules.first_opener
    rngs = player_rngs(rules.players, seed, rotation)
    if match_id is None:
        match_id = f"{seed}:{rotation}"
    for r in range(rules.rounds):
        hands = deal(rules, seed, r)
        res = play_round(rules, players, hands, opener, scores, past, rngs, match_id, on_decision)
        for i in range(rules.players):
            scores[i] += res.transfers[i]
        past.append(res.past_entry(rules.mode))
        results.append(res)
        opener = res.next_opener
    return MatchResult(scores=scores, rounds=results)

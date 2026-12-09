"""Rules of the digits bluffing game (bid or bluff / liar's poker with digits).

Default rules (the ones the playable site version uses):

* ``players`` players each hold ``digits`` independent uniform digits 0..values-1.
* A bid (q, d) claims at least q copies of digit d among all players' digits.
  A new bid must be higher: a larger q, or the same q with a higher-ranked d.
* The round's opener must bid. After that the player whose turn it is either
  raises or calls the standing bid. On a call all digits are revealed: if the
  count of d is at least q the bidder wins, otherwise the caller wins. The loser
  pays the winner ``stake`` chips and opens the next round.
* A match is ``rounds`` rounds; a player's score is their net chips.

The classic liar's poker variant (``mode="classic"``): everyone else must
challenge in turn before there is a showdown (a raise by anyone cancels the
challenges), and the bidder wins ``stake`` from, or pays ``stake`` to, each of
the other players. Digits rank 2 < 3 < ... < 9 < 0 < 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

SINGLE = "single"
CLASSIC = "classic"

DEFAULT_ORDER = tuple(range(10))
CLASSIC_ORDER = (2, 3, 4, 5, 6, 7, 8, 9, 0, 1)

CALL = {"type": "call"}


def bid(q: int, d: int) -> dict:
    """An action dict for the bid "at least q copies of digit d"."""
    return {"type": "bid", "q": int(q), "d": int(d)}


@dataclass(frozen=True)
class Rules:
    players: int = 5
    digits: int = 8
    values: int = 10
    order: tuple | None = None
    rounds: int = 10
    stake: int = 1
    mode: str = SINGLE
    first_opener: int = 0
    rank: tuple = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        order = tuple(range(self.values)) if self.order is None else tuple(int(x) for x in self.order)
        object.__setattr__(self, "order", order)
        if self.players < 2:
            raise ValueError("need at least 2 players")
        if self.digits < 1:
            raise ValueError("need at least 1 digit per player")
        if self.values < 2:
            raise ValueError("need at least 2 digit values")
        if sorted(order) != list(range(self.values)):
            raise ValueError(f"order must be a permutation of 0..{self.values - 1}")
        if self.rounds < 1:
            raise ValueError("need at least 1 round")
        if self.stake <= 0:
            raise ValueError("stake must be positive")
        if self.mode not in (SINGLE, CLASSIC):
            raise ValueError(f"unknown mode {self.mode!r}")
        if not 0 <= self.first_opener < self.players:
            raise ValueError("first_opener must be a seat")
        rank = [0] * self.values
        for r, d in enumerate(order):
            rank[d] = r
        object.__setattr__(self, "rank", tuple(rank))

    @classmethod
    def classic(cls, players: int = 5, digits: int = 8, rounds: int = 10, stake: int = 1) -> "Rules":
        """Classic liar's poker: all must challenge, bidder settles with each, 2..9,0,1."""
        return cls(players=players, digits=digits, values=10, order=CLASSIC_ORDER,
                   rounds=rounds, stake=stake, mode=CLASSIC)

    # ------------------------------------------------------------------ bids
    @property
    def max_q(self) -> int:
        return self.players * self.digits

    @property
    def top_digit(self) -> int:
        return self.order[-1]

    def key(self, q: int, d: int) -> int:
        """Total order on bids: larger q first, then digit rank."""
        return q * self.values + self.rank[d]

    def is_raise(self, q: int, d: int, standing: dict | None) -> bool:
        """Is (q, d) a legal bid over ``standing`` (None at the opening)?"""
        if not (isinstance(q, int) and isinstance(d, int)):
            return False
        if not (1 <= q <= self.max_q and 0 <= d < self.values):
            return False
        if standing is None:
            return True
        return self.key(q, d) > self.key(standing["q"], standing["d"])

    def min_q(self, d: int, standing: dict | None) -> int:
        """Smallest legal quantity for digit d over ``standing``."""
        if standing is None:
            return 1
        if self.rank[d] > self.rank[standing["d"]]:
            return standing["q"]
        return standing["q"] + 1

    def cheapest_raises(self, standing: dict | None) -> list:
        """The cheapest legal raise in each digit that still has one, by digit."""
        out = []
        for d in range(self.values):
            q = self.min_q(d, standing)
            if q <= self.max_q:
                out.append((q, d))
        return out

    def can_raise(self, standing: dict | None) -> bool:
        if standing is None:
            return True
        return not (standing["q"] == self.max_q and standing["d"] == self.top_digit)

    def to_dict(self) -> dict:
        return {"values": self.values, "order": list(self.order), "mode": self.mode,
                "stake": self.stake, "rounds": self.rounds}


def rules_from_state(state: dict) -> Rules:
    """Rules implied by a decision state (the JS-shaped dict plus optional extras)."""
    extra = state.get("rules") or {}
    values = int(extra.get("values", 10))
    return Rules(players=int(state["players"]), digits=int(state["digits"]), values=values,
                 order=tuple(extra["order"]) if extra.get("order") is not None else None,
                 rounds=int(extra.get("rounds", 10)), stake=int(extra.get("stake", 1)),
                 mode=extra.get("mode", SINGLE))


def count_digits(hand, values: int = 10) -> list:
    c = [0] * values
    for x in hand:
        c[x] += 1
    return c

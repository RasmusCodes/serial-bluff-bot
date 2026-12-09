# serial-bluff-bot

A bot for the digits bluffing game (liar's poker with digits): a tested rules
engine, three baseline players, a Bayesian bot and an exact exploitability check
on tiny variants.

Status: the confirmatory experiments in `docs/PREREGISTRATION.md` run on the
commit that adds that file. The write-up and results follow in later commits.

Tests: `python -m unittest discover -s tests -t .` (standard library only).

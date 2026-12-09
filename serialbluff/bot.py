"""The Bayesian bot ("BayesBot").

What it does at each decision (details and justification in the README):

1. Opponent models from earlier rounds. Every round ends in a showdown, so the
   bot sees every hand and every bid of the earlier rounds of the match. For each
   opponent it updates, from a population prior:
     * a call model: P(call | p). Two kinds of caller: a "naive" caller judges the
       standing bid by p = its probability from their own digits only; a
       "reader" also reads the bidding (p from their own digits plus what everyone
       else's bids say, read with a fixed reference model). Grid posterior over
       (kind, threshold tau, noise eps).
     * a raise model: which digit the opponent raises on, as a mixture of four
       styles: T "most-held digit", H "a random digit from their own hand",
       R "any digit", F "the standing digit again". Dirichlet prior, EM.
     * a jump model: how far above the cheapest legal quantity they bid, given
       how many of that digit they hold.
2. Hand inference for this round. Each opponent's digit counts get a posterior
   from their bids so far (and from not having called). Every bid's likelihood is
   a function of one or two digit counts, so the posterior is the multinomial
   prior times one factor per digit, and the exact marginals come from a few
   polynomial products (``hand_marginals``).
3. Decision by expected chips. Calling wins if the standing bid is false. A raise
   is settled only if the next player calls it: the bot sums, over the next
   player's possible count of that digit, P(count) * P(next player calls | count,
   the bidding with this raise) * (2 * P(bid true | count) - 1). Rounds where the
   next player raises again are scored ``v_back`` (0). It plays the best action,
   or mixes near-best ones when ``mix`` > 0.

Only +, -, *, / and comparisons, in a fixed order, so js/bot.js matches it bit
for bit. The only use of ``rng`` is one draw when ``mix`` > 0.
"""
from __future__ import annotations

from .probs import binom_pmf, binom_tail, conv, inv_factorials, poly_mul_trunc, tail_at, tail_of
from .rules import CALL, CLASSIC, bid, count_digits, rules_from_state

TAU_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
TAU_PRIOR = (1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0)
EPS_GRID = (0.02, 0.1, 0.3)
EPS_PRIOR = (3.0, 2.0, 1.0)
KIND_PRIOR = (1.0, 1.0)                     # naive caller, reader
RAISE_PRIOR = (3.0, 1.0, 1.0, 1.0, 1.0)     # T, H, R, F, V
N_STYLES = len(RAISE_PRIOR)
THETA_V = 0.5                               # a confident raiser bids only what its own digits make >= 50% likely
JUMP_PRIOR = (3.0, 1.0, 0.5, 0.5)           # jump 0, 1, 2, 3+ (same for each held-count bucket)
EM_ITERS = 3
N_TAU = len(TAU_GRID)
N_EPS = len(EPS_GRID)

DEFAULT_PARAMS = {
    "learn": True,      # update opponent models from earlier rounds' showdowns
    "read": True,       # infer opponents' hands from this round's bids
    "readers": True,    # allow for callers who read the bidding (False: naive callers only)
    "confident": False, # allow for a fifth raise style V, "confident" (tried; did not help)
    "v_back": 0.0,      # value given to "the next player raises instead of calling"
    "mix": 0.0,         # 0: best action; >0: mix actions within this many chips of the best
    "extra_q": 3,       # consider quantities up to my count + E[others' count] + extra_q
}

_TABLES: dict = {}


# ---------------------------------------------------------------- precompute
def offset(d: int, pat: int, values: int, rank) -> int:
    """1 if raising digit d over a standing digit ``pat`` needs one more copy."""
    if pat == values:          # opening
        return 0
    return 0 if rank[d] > rank[pat] else 1


def t_table(n: int, values: int, rank) -> list:
    """A[pat][d][k] = P(a most-held raiser picks d | it holds k of d), with the
    rest of its hand from the prior. pat = standing digit, or ``values`` at the
    opening."""
    inv = inv_factorials(n)
    table = []
    for pat in range(values + 1):
        rows = []
        for d in range(values):
            od = offset(d, pat, values, rank)
            row = [0.0] * (n + 1)
            for k in range(n + 1):
                m = n - k
                poly = [0.0] * (m + 1)
                poly[0] = 1.0
                ok = True
                for d2 in range(values):
                    if d2 == d:
                        continue
                    o2 = offset(d2, pat, values, rank)
                    wins = 1 if (od < o2 or (od == o2 and rank[d] < rank[d2])) else 0
                    cap = k - od + o2 - 1 + wins
                    if cap < 0:
                        ok = False
                        break
                    top = cap if cap < m else m
                    poly = poly_mul_trunc(poly, inv[0:top + 1], m)
                if not ok:
                    continue
                scale = 1.0
                for i in range(1, m + 1):
                    scale = scale * i / (values - 1)
                row[k] = poly[m] * scale
            rows.append(row)
        table.append(rows)
    return table


def tables(players: int, n: int, values: int, rank, confident: bool = True) -> dict:
    key = (players, n, values, tuple(rank), confident)
    t = _TABLES.get(key)
    if t is None:
        unknown = (players - 1) * n
        S = binom_tail(unknown, values)
        alpha = list(RAISE_PRIOR)
        if not confident:
            alpha[4] = 0.0
        a_sum = 0.0
        for a in alpha:
            a_sum = a_sum + a
        ref_style = [a / a_sum for a in alpha]
        j_sum = JUMP_PRIOR[0] + JUMP_PRIOR[1] + JUMP_PRIOR[2] + JUMP_PRIOR[3]
        ref_jump = []
        for _ in range(4):
            ref_jump.append([JUMP_PRIOR[0] / j_sum, JUMP_PRIOR[1] / j_sum,
                             JUMP_PRIOR[2] / j_sum, JUMP_PRIOR[3] / j_sum])
        # reference callers: naive, prior thresholds
        w = []
        tot = 0.0
        for a in TAU_PRIOR:
            for b in EPS_PRIOR:
                w.append(a * b)
                tot = tot + a * b
        for g in range(len(w)):
            w[g] = w[g] / tot
        ref_kappa = [0.0] * (unknown + 2)
        for t_ in range(unknown + 2):
            p = tail_at(S, t_)
            s = 0.0
            g = 0
            for tau in TAU_GRID:
                for eps in EPS_GRID:
                    s = s + w[g] * call_prob(p, tau, eps)
                    g += 1
            ref_kappa[t_] = s
        t = {"S": S, "unknown": unknown, "inv": inv_factorials(n), "A": t_table(n, values, rank),
             "prior": binom_pmf(n, 1.0 / values), "ref_style": ref_style, "ref_jump": ref_jump,
             "ref_kappa": ref_kappa, "alpha": alpha, "confident": confident}
        _TABLES[key] = t
    return t


# ------------------------------------------------------------------ models
def call_link(p: float, tau: float) -> float:
    """Smooth step: ~1 when p is well below tau, ~0 well above (slope 4 in log-odds)."""
    if tau <= 0.0:
        return 0.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    r = (p * (1.0 - tau)) / ((1.0 - p) * tau)
    r2 = r * r
    return 1.0 / (1.0 + r2 * r2)


def call_prob(p: float, tau: float, eps: float) -> float:
    return eps * 0.5 + (1.0 - eps) * call_link(p, tau)


def new_model(readers: bool) -> dict:
    w = []
    tot = 0.0
    for kind in range(2):
        kp = KIND_PRIOR[kind] if (readers or kind == 0) else 0.0
        for a in TAU_PRIOR:
            for b in EPS_PRIOR:
                x = kp * a * b
                w.append(x)
                tot = tot + x
    for g in range(len(w)):
        w[g] = w[g] / tot
    jump = []
    for _ in range(4):
        jump.append(list(JUMP_PRIOR))
    return {"w": w, "raise_obs": [], "jump": jump, "readers": readers}


def add_call_obs(model: dict, p_own: float, p_read: float, called: bool) -> None:
    w = model["w"]
    tot = 0.0
    g = 0
    for kind in range(2):
        p = p_own if kind == 0 else p_read
        for tau in TAU_GRID:
            for eps in EPS_GRID:
                if w[g] != 0.0:
                    lik = call_prob(p, tau, eps)
                    if not called:
                        lik = 1.0 - lik
                    w[g] = w[g] * lik
                    tot = tot + w[g]
                g += 1
    for g in range(len(w)):
        w[g] = w[g] / tot


def style_probs(counts, d: int, q: int, pat: int, n: int, values: int, t_digit, S, vz: float) -> list:
    """P(raise on digit d) under each style T, H, R, F, V, given the full hand."""
    p_t = 1.0 if t_digit == d else 0.0
    p_h = counts[d] / n
    p_r = 1.0 / values
    if pat == values:
        p_f = 1.0 / values
    else:
        p_f = 1.0 if d == pat else 0.0
    p_v = vz if (t_digit == d and vz > 0.0 and tail_at(S, q - counts[d]) >= THETA_V) else 0.0
    return [p_t, p_h, p_r, p_f, p_v]


def v_scale(tab: dict, pat: int, sq: int, jb: int, values: int, rank, n: int) -> float:
    """1 / P(a confident raiser has a raise at this level at all), or 0 if none
    could: the V style's likelihood is conditional on a raise happening."""
    S = tab["S"]
    prior = tab["prior"]
    A = tab["A"][pat]
    z = 0.0
    for d2 in range(values):
        if pat == values:
            q2 = 1 + jb
        else:
            q2 = sq + offset(d2, pat, values, rank) + jb
        row = A[d2]
        for k in range(n + 1):
            if tail_at(S, q2 - k) >= THETA_V:
                z = z + prior[k] * row[k]
    if z < 1e-12:
        return 0.0
    return 1.0 / z


def t_digit_of(counts, standing, values: int, rank, max_q: int):
    """Same rule as players.t_choice, written for the port."""
    best = -1
    best_eff = 0
    best_o = 0
    for d in range(values):
        if standing is None:
            o = 0
            qmin = 1
        else:
            o = 0 if rank[d] > rank[standing["d"]] else 1
            qmin = standing["q"] + o
        if qmin > max_q:
            continue
        eff = counts[d] - o
        if best < 0 or eff > best_eff or (eff == best_eff and o < best_o) or \
                (eff == best_eff and o == best_o and rank[d] < rank[best]):
            best = d
            best_eff = eff
            best_o = o
    return best


def finish_model(model: dict, tab: dict) -> None:
    S = tab["S"]
    unknown = tab["unknown"]
    alpha = tab["alpha"]
    obs = model["raise_obs"]
    a_sum = 0.0
    for a in alpha:
        a_sum = a_sum + a
    w = [a / a_sum for a in alpha]
    for _ in range(EM_ITERS):
        soft = [0.0] * N_STYLES
        for probs in obs:
            num = [w[i] * probs[i] for i in range(N_STYLES)]
            tot = 0.0
            for i in range(N_STYLES):
                tot = tot + num[i]
            if tot > 0.0:
                for i in range(N_STYLES):
                    soft[i] = soft[i] + num[i] / tot
        w = [(alpha[i] + soft[i]) / (a_sum + len(obs)) for i in range(N_STYLES)]
    model["style"] = w
    jt = []
    for row in model["jump"]:
        tot = row[0] + row[1] + row[2] + row[3]
        jt.append([row[0] / tot, row[1] / tot, row[2] / tot, row[3] / tot])
    model["jump_p"] = jt
    # naive callers: table over t = copies still needed; readers: collapsed weights
    cw = model["w"]
    kn = [0.0] * (unknown + 2)
    for t in range(unknown + 2):
        p = tail_at(S, t)
        s = 0.0
        g = 0
        for tau in TAU_GRID:
            for eps in EPS_GRID:
                s = s + cw[g] * call_prob(p, tau, eps)
                g += 1
        kn[t] = s
    model["kn"] = kn
    rc = 0.0
    rw = [0.0] * N_TAU
    g = N_TAU * N_EPS
    for ti in range(N_TAU):
        for ei in range(N_EPS):
            rc = rc + cw[g] * (EPS_GRID[ei] * 0.5)
            rw[ti] = rw[ti] + cw[g] * (1.0 - EPS_GRID[ei])
            g += 1
    model["rc"] = rc
    model["rw"] = rw
    model["has_readers"] = rc > 0.0


def kappa_naive(model: dict, t: int) -> float:
    kn = model["kn"]
    if t < 0:
        t = 0
    if t >= len(kn):
        t = len(kn) - 1
    return kn[t]


def kappa_reader(model: dict, p: float) -> float:
    if not model["has_readers"]:
        return 0.0
    s = model["rc"]
    rw = model["rw"]
    for ti in range(N_TAU):
        s = s + rw[ti] * call_link(p, TAU_GRID[ti])
    return s


def clamp_t(table, t: int) -> float:
    if t < 0:
        t = 0
    if t >= len(table):
        t = len(table) - 1
    return table[t]


# ------------------------------------------------------- reference reading
def round_actions(rec_or_state: dict, include_call: bool) -> list:
    actions = rec_or_state.get("actions")
    if actions is not None:
        return actions
    out = [{"player": b["player"], "type": "bid", "q": b["q"], "d": b["d"]} for b in rec_or_state["bids"]]
    if include_call:
        out.append({"player": rec_or_state["caller"], "type": "call"})
    return out


def raise_factor(style, jump_p, arow, d: int, pat: int, jb: int, k: int, n: int, values: int,
                 q: int, S, vz: float) -> float:
    """Likelihood of a raise to (q, d) as a function of the raiser's count k of d."""
    if pat == values:
        fterm = 1.0 / values
    else:
        fterm = 1.0 if d == pat else 0.0
    vterm = arow[k] * vz if (vz > 0.0 and tail_at(S, q - k) >= THETA_V) else 0.0
    cb = k if k < 3 else 3
    comp = style[0] * arow[k] + style[1] * (k / n) + style[2] / values + style[3] * fterm + style[4] * vterm
    return comp * jump_p[cb][jb]


class RefWalk:
    """Everyone's hands as a generic reader would see them from the bidding: the
    same factorised posterior, with the reference (prior) model for every player.
    ``tails[t]`` = tail of the sum of everyone-but-the-actor's count of the
    standing digit, just before action t (None at the opening)."""

    def __init__(self, rules, tab):
        self.P, self.n, self.D, self.rank = rules.players, rules.digits, rules.values, rules.rank
        self.tab = tab
        self.factors = [None] * self.P
        self.margs = [None] * self.P
        self.standing = None
        self.tails = []
        self.count = 0

    def marg_row(self, i: int, d: int):
        m = self.margs[i]
        return self.tab["prior"] if m is None else m[d]

    def extend(self, actions) -> None:
        tab = self.tab
        n, D, rank = self.n, self.D, self.rank
        for idx in range(self.count, len(actions)):
            a = actions[idx]
            j = a["player"]
            st = self.standing
            if st is not None:
                dist = [1.0]
                for i in range(self.P):
                    if i != j:
                        dist = conv(dist, self.marg_row(i, st["d"]))
                self.tails.append(tail_of(dist))
            else:
                self.tails.append(None)
            if self.factors[j] is None:
                self.factors[j] = [list(tab["inv"]) for _ in range(D)]
            F = self.factors[j]
            kap = tab["ref_kappa"]
            if a["type"] == "call":
                if st is not None:
                    sd = st["d"]
                    for k in range(n + 1):
                        F[sd][k] = F[sd][k] * clamp_t(kap, st["q"] - k)
            else:
                if st is not None:
                    sd = st["d"]
                    for k in range(n + 1):
                        F[sd][k] = F[sd][k] * (1.0 - clamp_t(kap, st["q"] - k))
                    pat = sd
                    qmin = st["q"] + offset(a["d"], pat, D, rank)
                else:
                    pat = D
                    qmin = 1
                d = a["d"]
                jraw = a["q"] - qmin
                jb = jraw if jraw < 3 else 3
                vz = v_scale(tab, pat, st["q"] if st is not None else 0, jraw, D, rank, n)
                arow = tab["A"][pat][d]
                for k in range(n + 1):
                    F[d][k] = F[d][k] * raise_factor(tab["ref_style"], tab["ref_jump"], arow, d, pat, jb, k, n, D,
                                                     a["q"], tab["S"], vz)
                self.standing = {"player": j, "q": a["q"], "d": a["d"]}
            self.margs[j] = hand_marginals(F, n, D)
        self.count = len(actions)


# --------------------------------------------------------------- learning
def learn_models(state: dict, rules, tab: dict, learn: bool, readers: bool) -> list:
    """Opponent models from the showdowns of earlier rounds of this match."""
    P, n, D, rank = rules.players, rules.digits, rules.values, rules.rank
    me = state["me"]
    S = tab["S"]
    models = [None] * P
    for j in range(P):
        if j != me:
            models[j] = new_model(readers)
    if learn:
        past = state.get("past") or []
        for r_i in range(len(past)):
            rec = past[r_i]
            counts = [count_digits(h, D) for h in rec["hands"]]
            actions = round_actions(rec, True)
            tails = _past_tails(state, r_i, rec, actions, rules, tab) if readers else None
            standing = None
            for t in range(len(actions)):
                a = actions[t]
                j = a["player"]
                if j != me and standing is not None:
                    c_sd = counts[j][standing["d"]]
                    p_own = tail_at(S, standing["q"] - c_sd)
                    p_read = tail_at(tails[t], standing["q"] - c_sd) if readers else p_own
                    add_call_obs(models[j], p_own, p_read, a["type"] == "call")
                if a["type"] == "call":
                    continue
                if j != me:
                    c = counts[j]
                    if standing is not None:
                        pat = standing["d"]
                        qmin = standing["q"] + offset(a["d"], pat, D, rank)
                    else:
                        pat = D
                        qmin = 1
                    td = t_digit_of(c, standing, D, rank, rules.max_q)
                    jraw = a["q"] - qmin
                    vz = v_scale(tab, pat, standing["q"] if standing is not None else 0, jraw, D, rank, n)
                    models[j]["raise_obs"].append(style_probs(c, a["d"], a["q"], pat, n, D, td, S, vz))
                    jb = jraw if jraw < 3 else 3
                    cb = c[a["d"]]
                    if cb > 3:
                        cb = 3
                    models[j]["jump"][cb][jb] = models[j]["jump"][cb][jb] + 1.0
                standing = {"player": j, "q": a["q"], "d": a["d"]}
    for j in range(P):
        if j != me:
            finish_model(models[j], tab)
    return models


# --------------------------------------------------------------- inference
def hand_marginals(factors, n: int, values: int) -> list:
    """Marginals of each digit count under prior x per-digit factors, with the
    counts summing to n (factors already include the 1/k! multinomial weights)."""
    unit = [0.0] * (n + 1)
    unit[0] = 1.0
    pre = [unit]
    for d in range(values):
        pre.append(poly_mul_trunc(pre[d], factors[d], n))
    suf = [None] * (values + 1)
    suf[values] = unit
    for d in range(values - 1, -1, -1):
        suf[d] = poly_mul_trunc(factors[d], suf[d + 1], n)
    out = []
    for d in range(values):
        left = pre[d]
        right = suf[d + 1]
        row = [0.0] * (n + 1)
        tot = 0.0
        for k in range(n + 1):
            need = n - k
            s = 0.0
            for i in range(need + 1):
                s = s + left[i] * right[need - i]
            v = factors[d][k] * s
            row[k] = v
            tot = tot + v
        for k in range(n + 1):
            row[k] = row[k] / tot
        out.append(row)
    return out


def loo_coefs(factors, n: int, values: int) -> list:
    """coef[d][k] = [x^(n-k)] of the product of every digit's polynomial but d's."""
    unit = [0.0] * (n + 1)
    unit[0] = 1.0
    pre = [unit]
    for d in range(values):
        pre.append(poly_mul_trunc(pre[d], factors[d], n))
    suf = [None] * (values + 1)
    suf[values] = unit
    for d in range(values - 1, -1, -1):
        suf[d] = poly_mul_trunc(factors[d], suf[d + 1], n)
    out = []
    for d in range(values):
        left = pre[d]
        right = suf[d + 1]
        row = [0.0] * (n + 1)
        for k in range(n + 1):
            need = n - k
            s = 0.0
            for i in range(need + 1):
                s = s + left[i] * right[need - i]
            row[k] = s
        out.append(row)
    return out


def round_marginals(state: dict, rules, tab: dict, models: list, read: bool, walk) -> list:
    """Posterior marginals marg[j][d][k] = P(opponent j holds k of digit d)."""
    P, n, D, rank = rules.players, rules.digits, rules.values, rules.rank
    me = state["me"]
    inv = tab["inv"]
    factors = [None] * P
    touched = [False] * P
    if read:
        actions = round_actions(state, False)
        standing = None
        for t in range(len(actions)):
            a = actions[t]
            j = a["player"]
            if j != me:
                if factors[j] is None:
                    factors[j] = [list(inv) for _ in range(D)]
                F = factors[j]
                mdl = models[j]
                if standing is not None:
                    sd = standing["d"]
                    tl = walk.tails[t] if mdl["has_readers"] else None
                    for k in range(n + 1):
                        kap = kappa_naive(mdl, standing["q"] - k)
                        if mdl["has_readers"]:
                            kap = kap + kappa_reader(mdl, tail_at(tl, standing["q"] - k))
                        if a["type"] == "call":
                            F[sd][k] = F[sd][k] * kap
                        else:
                            F[sd][k] = F[sd][k] * (1.0 - kap)
                    touched[j] = True
                if a["type"] != "call":
                    if standing is not None:
                        pat = standing["d"]
                        qmin = standing["q"] + offset(a["d"], pat, D, rank)
                    else:
                        pat = D
                        qmin = 1
                    d = a["d"]
                    jraw = a["q"] - qmin
                    jb = jraw if jraw < 3 else 3
                    vz = v_scale(tab, pat, standing["q"] if standing is not None else 0, jraw, D, rank, n)
                    arow = tab["A"][pat][d]
                    for k in range(n + 1):
                        F[d][k] = F[d][k] * raise_factor(mdl["style"], mdl["jump_p"], arow, d, pat, jb, k, n, D,
                                                         a["q"], tab["S"], vz)
                    touched[j] = True
            if a["type"] != "call":
                standing = {"player": j, "q": a["q"], "d": a["d"]}
    prior = tab["prior"]
    marg = [None] * P
    for j in range(P):
        if j == me:
            continue
        if touched[j]:
            marg[j] = hand_marginals(factors[j], n, D)
        else:
            marg[j] = [prior for _ in range(D)]
    return marg


# ----------------------------------------------------------------- decision
def evaluate(state: dict, params: dict | None = None) -> dict:
    """All candidate actions with their estimated expected chips (per unit stake)."""
    prm = dict(DEFAULT_PARAMS)
    if params:
        prm.update(params)
    rules = rules_from_state(state)
    P, n, D, rank = rules.players, rules.digits, rules.values, rules.rank
    tab = tables(P, n, D, rank, prm["confident"])
    me = state["me"]
    mine = count_digits(state["hand"], D)
    readers = prm["readers"]
    models = _models_cached(state, rules, tab, prm["learn"], readers)
    walk = _walk_cached(state, rules, tab) if readers else None
    marg = round_marginals(state, rules, tab, models, prm["read"], walk)
    if rules.mode == CLASSIC:
        return _evaluate_classic(state, rules, tab, models, marg, mine, prm, walk)
    nxt = (me + 1) % P
    # distribution of the others' total of each digit, without the next player
    tails_x = []
    dists_x = []
    for d in range(D):
        dist = [1.0]
        for j in range(P):
            if j == me or j == nxt:
                continue
            dist = conv(dist, marg[j][d])
        dists_x.append(dist)
        tails_x.append(tail_of(dist))
    standing = state["standing"]
    cands = []
    if standing is not None:
        sd = standing["d"]
        full = conv(dists_x[sd], marg[nxt][sd])
        p_true = tail_at(tail_of(full), standing["q"] - mine[sd])
        cands.append({"type": "call", "ev": 1.0 - 2.0 * p_true, "p_true": p_true})
    mdl = models[nxt]
    use_read = mdl["has_readers"]
    if use_read:
        my_f, coefs, tails_z = _reader_setup(walk, me, nxt, standing, rules, tab)
    m_n = marg[nxt]
    v_back = prm["v_back"]
    unknown = tab["unknown"]
    expect = (unknown + D - 1) // D
    pread = [0.0] * (n + 1)
    myref = [0.0] * (n + 1)
    vz_by_jump = {}
    sq = standing["q"] if standing is not None else 0
    for d in range(D):
        if standing is None:
            pat = D
            qmin = 1
        else:
            pat = standing["d"]
            qmin = standing["q"] + offset(d, pat, D, rank)
        if qmin > rules.max_q:
            continue
        qhi = mine[d] + expect + prm["extra_q"]
        if qhi < qmin:
            qhi = qmin
        if qhi > rules.max_q:
            qhi = rules.max_q
        row = m_n[d]
        tx = tails_x[d]
        arow = tab["A"][pat][d]
        for q in range(qmin, qhi + 1):
            if use_read:
                # how this bid makes my digits look to a reader, then what the
                # next player reads for every count k they might hold
                jraw = q - qmin
                jb = jraw if jraw < 3 else 3
                vz = vz_by_jump.get(jraw)
                if vz is None:
                    vz = v_scale(tab, pat, sq, jraw, D, rank, n)
                    vz_by_jump[jraw] = vz
                tot = 0.0
                for j in range(n + 1):
                    v = my_f[d][j] * raise_factor(tab["ref_style"], tab["ref_jump"], arow, d, pat, jb, j, n, D,
                                                  q, tab["S"], vz) * coefs[d][j]
                    myref[j] = v
                    tot = tot + v
                for j in range(n + 1):
                    myref[j] = myref[j] / tot
                tz = tails_z[d]
                for k in range(n + 1):
                    s = 0.0
                    for j in range(n + 1):
                        s = s + myref[j] * tail_at(tz, q - k - j)
                    pread[k] = s
            ev = 0.0
            pc = 0.0
            pt_all = 0.0
            for k in range(n + 1):
                mk = row[k]
                if mk == 0.0:
                    continue
                pt = tail_at(tx, q - k - mine[d])
                c = kappa_naive(mdl, q - k)
                if use_read:
                    c = c + kappa_reader(mdl, pread[k])
                ev = ev + mk * c * (2.0 * pt - 1.0)
                pc = pc + mk * c
                pt_all = pt_all + mk * pt
            ev = ev + (1.0 - pc) * v_back
            cands.append({"type": "bid", "q": q, "d": d, "ev": ev, "p_call": pc, "p_true": pt_all})
    return {"cands": cands, "marg": marg, "models": models}


def _reader_setup(walk, me: int, nxt: int, standing, rules, tab):
    """My digits as the reference reader sees them (with my not calling the
    standing bid), their leave-one-digit-out coefficients, and the tail of the
    third parties' reference counts per digit (everyone but me and nxt)."""
    P, n, D = rules.players, rules.digits, rules.values
    base = walk.factors[me]
    my_f = []
    for d in range(D):
        my_f.append(list(tab["inv"]) if base is None else list(base[d]))
    if standing is not None:
        sd = standing["d"]
        kap = tab["ref_kappa"]
        for k in range(n + 1):
            my_f[sd][k] = my_f[sd][k] * (1.0 - clamp_t(kap, standing["q"] - k))
    coefs = loo_coefs(my_f, n, D)
    tails_z = []
    for d in range(D):
        dist = [1.0]
        for i in range(P):
            if i == me or i == nxt:
                continue
            dist = conv(dist, walk.marg_row(i, d))
        tails_z.append(tail_of(dist))
    return my_f, coefs, tails_z


def choose(cands: list, mix: float, rng) -> dict:
    best = 0
    for i in range(1, len(cands)):
        if cands[i]["ev"] > cands[best]["ev"]:
            best = i
    if mix <= 0.0:
        return cands[best]
    floor = cands[best]["ev"] - mix
    weights = []
    tot = 0.0
    for c in cands:
        x = c["ev"] - floor
        if x < 0.0:
            x = 0.0
        x = x * x
        weights.append(x)
        tot = tot + x
    u = rng() * tot
    acc = 0.0
    for i in range(len(cands)):
        acc = acc + weights[i]
        if u < acc:
            return cands[i]
    return cands[best]


def choice_probs(cands: list, mix: float) -> list:
    """The probabilities ``choose`` plays each candidate with."""
    best = 0
    for i in range(1, len(cands)):
        if cands[i]["ev"] > cands[best]["ev"]:
            best = i
    if mix <= 0.0:
        return [1.0 if i == best else 0.0 for i in range(len(cands))]
    floor = cands[best]["ev"] - mix
    weights = []
    tot = 0.0
    for c in cands:
        x = c["ev"] - floor
        if x < 0.0:
            x = 0.0
        x = x * x
        weights.append(x)
        tot = tot + x
    return [w / tot for w in weights]


def _as_action(c: dict) -> dict:
    return dict(CALL) if c["type"] == "call" else bid(c["q"], c["d"])


class BayesBot:
    """The strong bot. ``params`` override DEFAULT_PARAMS (see there)."""

    def __init__(self, name: str = "bayes", **params):
        unknown = set(params) - set(DEFAULT_PARAMS)
        if unknown:
            raise ValueError(f"unknown parameters {sorted(unknown)}")
        self.name = name
        self.params = dict(DEFAULT_PARAMS)
        self.params.update(params)

    def decide(self, state, rng):
        ev = evaluate(state, self.params)
        return _as_action(choose(ev["cands"], self.params["mix"], rng))

    def distribution(self, state) -> list:
        ev = evaluate(state, self.params)
        probs = choice_probs(ev["cands"], self.params["mix"])
        return [(_as_action(c), p) for c, p in zip(ev["cands"], probs) if p > 0.0]


# ------------------------------------------------------------------ caching
# Pure speed-ups for the Python tournaments: results are identical with or
# without them (the JS port recomputes everything on every call).
_MODEL_CACHE: dict = {}
_PAST_CACHE: dict = {}
_WALK_CACHE: dict = {}


def _rules_key(rules, tab):
    return (rules.players, rules.digits, rules.values, rules.order, rules.mode, tab["confident"])


def _models_cached(state, rules, tab, learn: bool, readers: bool):
    mid = state.get("match_id")
    if mid is None:
        return learn_models(state, rules, tab, learn, readers)
    key = (mid, state["me"], len(state.get("past") or []), learn, readers, _rules_key(rules, tab))
    m = _MODEL_CACHE.get(key)
    if m is None:
        if len(_MODEL_CACHE) > 4096:
            _MODEL_CACHE.clear()
        m = learn_models(state, rules, tab, learn, readers)
        _MODEL_CACHE[key] = m
    return m


def _past_tails(state, r_i, rec, actions, rules, tab):
    mid = state.get("match_id")
    key = None if mid is None else (mid, r_i, _rules_key(rules, tab))
    if key is not None and key in _PAST_CACHE:
        return _PAST_CACHE[key]
    w = RefWalk(rules, tab)
    w.extend(actions)
    if key is not None:
        if len(_PAST_CACHE) > 8192:
            _PAST_CACHE.clear()
        _PAST_CACHE[key] = w.tails
    return w.tails


def _walk_cached(state, rules, tab):
    actions = round_actions(state, False)
    mid = state.get("match_id")
    if mid is None:
        w = RefWalk(rules, tab)
        w.extend(actions)
        return w
    key = (mid, len(state.get("past") or []), _rules_key(rules, tab))
    w = _WALK_CACHE.get(key)
    if w is None or w.count > len(actions):
        if len(_WALK_CACHE) > 4096:
            _WALK_CACHE.clear()
        w = RefWalk(rules, tab)
        _WALK_CACHE[key] = w
    w.extend(actions)
    return w


# ------------------------------------------------------------ classic mode
def _evaluate_classic(state, rules, tab, models, marg, mine, prm, walk):
    """Classic liar's poker: a showdown needs every other player to challenge,
    and the bidder settles with each of them. Same inference; the bot scores a
    challenge or a raise by the chance that all the others it needs challenge.
    (Readers are scored with their naive part only here.)"""
    P, n, D, rank = rules.players, rules.digits, rules.values, rules.rank
    me = state["me"]
    standing = state["standing"]
    challengers = state.get("challengers") or []
    opps = [j for j in range(P) if j != me]
    cands = []

    def joint(d, q, need_call, offset_mine):
        """(P(all in need_call challenge and count>=q), P(all challenge and count<q))."""
        dist = [1.0]
        for j in opps:
            row = marg[j][d]
            if j in need_call:
                mdl = models[j]
                row = [row[k] * kappa_naive(mdl, q - k) for k in range(n + 1)]
            dist = conv(dist, row)
        tail = tail_of(dist)
        mass = tail[0]
        p_true = tail_at(tail, q - offset_mine)
        return p_true, mass - p_true

    if standing is not None:
        sd, sq = standing["d"], standing["q"]
        rest = [j for j in opps if j != standing["player"] and j not in challengers]
        a, b = joint(sd, sq, set(rest), mine[sd])
        cands.append({"type": "call", "ev": b - a})
    for d in range(D):
        qmin = 1 if standing is None else standing["q"] + offset(d, standing["d"], D, rank)
        if qmin > rules.max_q:
            continue
        qhi = min(rules.max_q, max(qmin, mine[d] + (tab["unknown"] + D - 1) // D + prm["extra_q"]))
        for q in range(qmin, qhi + 1):
            a, b = joint(d, q, set(opps), mine[d])
            cands.append({"type": "bid", "q": q, "d": d, "ev": (P - 1) * (a - b)})
    return {"cands": cands, "marg": marg, "models": models}

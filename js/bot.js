/*
 * Serial Bluff bot: a JavaScript port of serialbluff/bot.py (BayesBot).
 *
 * Browser (classic script):   <script src="bot.js"></script>
 *                             SerialBluffBot.decide(state, rng)
 * Node:                       const SerialBluffBot = require("./bot.js");
 *
 * decide(state, rng, params) -> {type: "bid", q, d} or {type: "call"}
 *
 *   state = {
 *     players: 5, digits: 8,            // table size and digits per player
 *     me: 2,                            // my seat
 *     hand: [3, 7, 7, 0, 1, 9, 4, 7],   // my digits
 *     bids: [{player, q, d}, ...],      // this round's bids so far, oldest first
 *     standing: {player, q, d} | null,  // the last bid (null: I open the round)
 *     scores: [...],                    // net chips by seat (not used by the bot)
 *     past: [{hands, bids, caller, winner}, ...]   // earlier rounds of this match
 *   }
 *   rng: a function returning a uniform number in [0, 1). The default bot never
 *        calls it (it plays its best action); it is used only when params.mix > 0.
 *   params (optional): overrides of DEFAULT_PARAMS, as in Python.
 *
 * Rules: the default single-call rules (digits 0-9, 0 lowest, one call ends the
 * round). state.rules = {values, order} may change the number of digit values
 * and their ranking; state.rules.mode must be "single" (the classic variant is
 * Python-only).
 *
 * evaluate(state, params) -> {cands, marg}: every candidate action with its
 * expected chips ("ev"), and the bot's belief marg[j][d][k] = P(player j holds
 * k copies of digit d) (null for my own seat).
 *
 * Every number is computed with +, -, *, / in the same order as the Python code,
 * so the results are bit-for-bit the same (tests/test_parity.py checks this).
 * No dependencies; no DOM; no global state except two pure lookup-table caches.
 */
(function (root) {
  "use strict";

  var VERSION = "1.0.0";

  var TAU_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9];
  var TAU_PRIOR = [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0];
  var EPS_GRID = [0.02, 0.1, 0.3];
  var EPS_PRIOR = [3.0, 2.0, 1.0];
  var KIND_PRIOR = [1.0, 1.0];                 // naive caller, reader
  var RAISE_PRIOR = [3.0, 1.0, 1.0, 1.0, 1.0]; // T, H, R, F, V
  var N_STYLES = RAISE_PRIOR.length;
  var THETA_V = 0.5;
  var JUMP_PRIOR = [3.0, 1.0, 0.5, 0.5];
  var EM_ITERS = 3;
  var N_TAU = TAU_GRID.length;
  var N_EPS = EPS_GRID.length;

  var DEFAULT_PARAMS = {
    learn: true,      // update opponent models from earlier rounds' showdowns
    read: true,       // infer opponents' hands from this round's bids
    readers: true,    // allow for callers who read the bidding
    confident: false, // a fifth raise style V (tried in development; did not help)
    v_back: 0.0,      // value of "the next player raises instead of calling"
    mix: 0.0,         // 0: best action; > 0: mix actions within this many chips of the best
    extra_q: 3        // consider quantities up to my count + E[others' count] + extra_q
  };

  // ------------------------------------------------------------- probability
  function zeros(n) {
    var a = new Array(n);
    for (var i = 0; i < n; i++) a[i] = 0.0;
    return a;
  }

  function binomPmf(trials, p) {
    var q = 1.0 - p;
    var r = p / q;
    var x = 1.0;
    var k;
    for (k = 0; k < trials; k++) x = x * q;
    var pmf = zeros(trials + 1);
    pmf[0] = x;
    for (k = 0; k < trials; k++) pmf[k + 1] = pmf[k] * (trials - k) / (k + 1) * r;
    return pmf;
  }

  function tailFromPmf(pmf) {
    var n = pmf.length - 1;
    var s = zeros(n + 2);
    var acc = 0.0;
    for (var k = n; k >= 0; k--) {
      acc = acc + pmf[k];
      s[k] = acc;
    }
    s[0] = 1.0;
    return s;
  }

  var tailCache = {};

  function binomTail(trials, values) {
    var key = trials + "," + values;
    var s = tailCache[key];
    if (s === undefined) {
      s = tailFromPmf(binomPmf(trials, 1.0 / values));
      tailCache[key] = s;
    }
    return s;
  }

  function tailAt(s, k) {
    if (k <= 0) return 1.0;
    if (k >= s.length) return 0.0;
    return s[k];
  }

  function conv(a, b) {
    var out = zeros(a.length + b.length - 1);
    for (var i = 0; i < a.length; i++) {
      var ai = a[i];
      if (ai === 0.0) continue;
      for (var j = 0; j < b.length; j++) out[i + j] = out[i + j] + ai * b[j];
    }
    return out;
  }

  function polyMulTrunc(a, b, deg) {
    var out = zeros(deg + 1);
    var na = Math.min(a.length, deg + 1);
    for (var i = 0; i < na; i++) {
      var ai = a[i];
      if (ai === 0.0) continue;
      var top = Math.min(b.length - 1, deg - i);
      for (var j = 0; j <= top; j++) out[i + j] = out[i + j] + ai * b[j];
    }
    return out;
  }

  function tailOf(dist) {
    var n = dist.length;
    var s = zeros(n + 1);
    var acc = 0.0;
    for (var k = n - 1; k >= 0; k--) {
      acc = acc + dist[k];
      s[k] = acc;
    }
    return s;
  }

  function invFactorials(n) {
    var out = new Array(n + 1);
    out[0] = 1.0;
    for (var k = 1; k <= n; k++) out[k] = out[k - 1] / k;
    return out;
  }

  function countDigits(hand, values) {
    var c = new Array(values);
    for (var i = 0; i < values; i++) c[i] = 0;
    for (var h = 0; h < hand.length; h++) c[hand[h]] += 1;
    return c;
  }

  // ------------------------------------------------------------------ rules
  function isInt(x) {
    return typeof x === "number" && Math.floor(x) === x && isFinite(x);
  }

  function fail(msg) {
    throw new Error("SerialBluffBot: " + msg);
  }

  function rulesOf(state) {
    if (!state || typeof state !== "object") fail("state must be an object");
    var players = state.players;
    var digits = state.digits;
    if (!isInt(players) || players < 2) fail("state.players must be an integer >= 2");
    if (!isInt(digits) || digits < 1) fail("state.digits must be an integer >= 1");
    var extra = state.rules || {};
    var mode = extra.mode === undefined || extra.mode === null ? "single" : extra.mode;
    if (mode !== "single") fail("only the single-call rules are supported (state.rules.mode = \"single\")");
    var values = extra.values === undefined || extra.values === null ? 10 : extra.values;
    if (!isInt(values) || values < 2) fail("state.rules.values must be an integer >= 2");
    var order = extra.order;
    if (order === undefined || order === null) {
      order = [];
      for (var v = 0; v < values; v++) order.push(v);
    }
    if (!Array.isArray(order) || order.length !== values) fail("state.rules.order must list every digit once");
    var rank = new Array(values);
    for (var r = 0; r < values; r++) {
      var d = order[r];
      if (!isInt(d) || d < 0 || d >= values || rank[d] !== undefined) fail("state.rules.order must be a permutation of 0.." + (values - 1));
      rank[d] = r;
    }
    return {players: players, digits: digits, values: values, rank: rank, maxQ: players * digits};
  }

  function checkBid(b, rules, what) {
    if (!b || !isInt(b.player) || b.player < 0 || b.player >= rules.players ||
        !isInt(b.q) || b.q < 1 || b.q > rules.maxQ || !isInt(b.d) || b.d < 0 || b.d >= rules.values) {
      fail(what + " must be {player, q, d} with a valid seat, quantity and digit");
    }
  }

  function checkHand(hand, rules, what) {
    if (!Array.isArray(hand) || hand.length !== rules.digits) fail(what + " must hold " + rules.digits + " digits");
    for (var i = 0; i < hand.length; i++) {
      if (!isInt(hand[i]) || hand[i] < 0 || hand[i] >= rules.values) fail(what + " has a digit out of range");
    }
  }

  function checkState(state, rules) {
    if (!isInt(state.me) || state.me < 0 || state.me >= rules.players) fail("state.me must be a seat");
    checkHand(state.hand, rules, "state.hand");
    if (!Array.isArray(state.bids)) fail("state.bids must be an array");
    for (var i = 0; i < state.bids.length; i++) checkBid(state.bids[i], rules, "each bid");
    var st = state.standing;
    if (st === undefined) fail("state.standing must be the last bid or null");
    if (st !== null) checkBid(st, rules, "state.standing");
    if ((st === null) !== (state.bids.length === 0)) fail("state.standing must be the last of state.bids (null when there are none)");
    var past = state.past || [];
    if (!Array.isArray(past)) fail("state.past must be an array");
    for (var r = 0; r < past.length; r++) {
      var rec = past[r];
      if (!rec || !Array.isArray(rec.hands) || rec.hands.length !== rules.players) fail("each past round needs every player's hand");
      for (var h = 0; h < rec.hands.length; h++) checkHand(rec.hands[h], rules, "a past hand");
      if (!Array.isArray(rec.bids)) fail("each past round needs its bids");
      for (var b = 0; b < rec.bids.length; b++) checkBid(rec.bids[b], rules, "each past bid");
      if (!isInt(rec.caller) || rec.caller < 0 || rec.caller >= rules.players) fail("each past round needs its caller");
    }
  }

  // ------------------------------------------------------------- precompute
  function offset(d, pat, values, rank) {
    if (pat === values) return 0;   // opening
    return rank[d] > rank[pat] ? 0 : 1;
  }

  // A[pat][d][k] = P(a most-held raiser picks d | it holds k of d)
  function tTable(n, values, rank) {
    var inv = invFactorials(n);
    var table = [];
    for (var pat = 0; pat <= values; pat++) {
      var rows = [];
      for (var d = 0; d < values; d++) {
        var od = offset(d, pat, values, rank);
        var row = zeros(n + 1);
        for (var k = 0; k <= n; k++) {
          var m = n - k;
          var poly = zeros(m + 1);
          poly[0] = 1.0;
          var ok = true;
          for (var d2 = 0; d2 < values; d2++) {
            if (d2 === d) continue;
            var o2 = offset(d2, pat, values, rank);
            var wins = (od < o2 || (od === o2 && rank[d] < rank[d2])) ? 1 : 0;
            var cap = k - od + o2 - 1 + wins;
            if (cap < 0) {
              ok = false;
              break;
            }
            var top = cap < m ? cap : m;
            poly = polyMulTrunc(poly, inv.slice(0, top + 1), m);
          }
          if (!ok) continue;
          var scale = 1.0;
          for (var i = 1; i <= m; i++) scale = scale * i / (values - 1);
          row[k] = poly[m] * scale;
        }
        rows.push(row);
      }
      table.push(rows);
    }
    return table;
  }

  var tableCache = {};

  function tables(players, n, values, rank, confident) {
    var key = [players, n, values, rank.join("."), confident ? 1 : 0].join(",");
    var t = tableCache[key];
    if (t !== undefined) return t;
    var unknown = (players - 1) * n;
    var S = binomTail(unknown, values);
    var alpha = RAISE_PRIOR.slice();
    if (!confident) alpha[4] = 0.0;
    var aSum = 0.0;
    var i, g;
    for (i = 0; i < alpha.length; i++) aSum = aSum + alpha[i];
    var refStyle = [];
    for (i = 0; i < alpha.length; i++) refStyle.push(alpha[i] / aSum);
    var jSum = JUMP_PRIOR[0] + JUMP_PRIOR[1] + JUMP_PRIOR[2] + JUMP_PRIOR[3];
    var refJump = [];
    for (i = 0; i < 4; i++) {
      refJump.push([JUMP_PRIOR[0] / jSum, JUMP_PRIOR[1] / jSum, JUMP_PRIOR[2] / jSum, JUMP_PRIOR[3] / jSum]);
    }
    // reference callers: naive, prior thresholds
    var w = [];
    var tot = 0.0;
    for (var a = 0; a < TAU_PRIOR.length; a++) {
      for (var b = 0; b < EPS_PRIOR.length; b++) {
        w.push(TAU_PRIOR[a] * EPS_PRIOR[b]);
        tot = tot + TAU_PRIOR[a] * EPS_PRIOR[b];
      }
    }
    for (g = 0; g < w.length; g++) w[g] = w[g] / tot;
    var refKappa = zeros(unknown + 2);
    for (var tt = 0; tt < unknown + 2; tt++) {
      var p = tailAt(S, tt);
      var s = 0.0;
      g = 0;
      for (var ti = 0; ti < N_TAU; ti++) {
        for (var ei = 0; ei < N_EPS; ei++) {
          s = s + w[g] * callProb(p, TAU_GRID[ti], EPS_GRID[ei]);
          g += 1;
        }
      }
      refKappa[tt] = s;
    }
    t = {S: S, unknown: unknown, inv: invFactorials(n), A: tTable(n, values, rank),
         prior: binomPmf(n, 1.0 / values), refStyle: refStyle, refJump: refJump,
         refKappa: refKappa, alpha: alpha, confident: confident};
    tableCache[key] = t;
    return t;
  }

  // ----------------------------------------------------------------- models
  function callLink(p, tau) {
    if (tau <= 0.0) return 0.0;
    if (p <= 0.0) return 1.0;
    if (p >= 1.0) return 0.0;
    var r = (p * (1.0 - tau)) / ((1.0 - p) * tau);
    var r2 = r * r;
    return 1.0 / (1.0 + r2 * r2);
  }

  function callProb(p, tau, eps) {
    return eps * 0.5 + (1.0 - eps) * callLink(p, tau);
  }

  function newModel(readers) {
    var w = [];
    var tot = 0.0;
    for (var kind = 0; kind < 2; kind++) {
      var kp = (readers || kind === 0) ? KIND_PRIOR[kind] : 0.0;
      for (var a = 0; a < TAU_PRIOR.length; a++) {
        for (var b = 0; b < EPS_PRIOR.length; b++) {
          var x = kp * TAU_PRIOR[a] * EPS_PRIOR[b];
          w.push(x);
          tot = tot + x;
        }
      }
    }
    for (var g = 0; g < w.length; g++) w[g] = w[g] / tot;
    var jump = [];
    for (var i = 0; i < 4; i++) jump.push(JUMP_PRIOR.slice());
    return {w: w, raiseObs: [], jump: jump, readers: readers};
  }

  function addCallObs(model, pOwn, pRead, called) {
    var w = model.w;
    var tot = 0.0;
    var g = 0;
    for (var kind = 0; kind < 2; kind++) {
      var p = kind === 0 ? pOwn : pRead;
      for (var ti = 0; ti < N_TAU; ti++) {
        for (var ei = 0; ei < N_EPS; ei++) {
          if (w[g] !== 0.0) {
            var lik = callProb(p, TAU_GRID[ti], EPS_GRID[ei]);
            if (!called) lik = 1.0 - lik;
            w[g] = w[g] * lik;
            tot = tot + w[g];
          }
          g += 1;
        }
      }
    }
    for (g = 0; g < w.length; g++) w[g] = w[g] / tot;
  }

  function styleProbs(counts, d, q, pat, n, values, tDigit, S, vz) {
    var pT = tDigit === d ? 1.0 : 0.0;
    var pH = counts[d] / n;
    var pR = 1.0 / values;
    var pF;
    if (pat === values) pF = 1.0 / values;
    else pF = d === pat ? 1.0 : 0.0;
    var pV = (tDigit === d && vz > 0.0 && tailAt(S, q - counts[d]) >= THETA_V) ? vz : 0.0;
    return [pT, pH, pR, pF, pV];
  }

  function vScale(tab, pat, sq, jb, values, rank, n) {
    var S = tab.S;
    var prior = tab.prior;
    var A = tab.A[pat];
    var z = 0.0;
    for (var d2 = 0; d2 < values; d2++) {
      var q2 = pat === values ? 1 + jb : sq + offset(d2, pat, values, rank) + jb;
      var row = A[d2];
      for (var k = 0; k <= n; k++) {
        if (tailAt(S, q2 - k) >= THETA_V) z = z + prior[k] * row[k];
      }
    }
    if (z < 1e-12) return 0.0;
    return 1.0 / z;
  }

  function tDigitOf(counts, standing, values, rank, maxQ) {
    var best = -1;
    var bestEff = 0;
    var bestO = 0;
    for (var d = 0; d < values; d++) {
      var o, qmin;
      if (standing === null) {
        o = 0;
        qmin = 1;
      } else {
        o = rank[d] > rank[standing.d] ? 0 : 1;
        qmin = standing.q + o;
      }
      if (qmin > maxQ) continue;
      var eff = counts[d] - o;
      if (best < 0 || eff > bestEff || (eff === bestEff && o < bestO) ||
          (eff === bestEff && o === bestO && rank[d] < rank[best])) {
        best = d;
        bestEff = eff;
        bestO = o;
      }
    }
    return best;
  }

  function finishModel(model, tab) {
    var S = tab.S;
    var unknown = tab.unknown;
    var alpha = tab.alpha;
    var obs = model.raiseObs;
    var aSum = 0.0;
    var i;
    for (i = 0; i < alpha.length; i++) aSum = aSum + alpha[i];
    var w = [];
    for (i = 0; i < alpha.length; i++) w.push(alpha[i] / aSum);
    for (var it = 0; it < EM_ITERS; it++) {
      var soft = zeros(N_STYLES);
      for (var o = 0; o < obs.length; o++) {
        var probs = obs[o];
        var num = [];
        for (i = 0; i < N_STYLES; i++) num.push(w[i] * probs[i]);
        var tot = 0.0;
        for (i = 0; i < N_STYLES; i++) tot = tot + num[i];
        if (tot > 0.0) {
          for (i = 0; i < N_STYLES; i++) soft[i] = soft[i] + num[i] / tot;
        }
      }
      var nw = [];
      for (i = 0; i < N_STYLES; i++) nw.push((alpha[i] + soft[i]) / (aSum + obs.length));
      w = nw;
    }
    model.style = w;
    var jt = [];
    for (var r = 0; r < model.jump.length; r++) {
      var row = model.jump[r];
      var jtot = row[0] + row[1] + row[2] + row[3];
      jt.push([row[0] / jtot, row[1] / jtot, row[2] / jtot, row[3] / jtot]);
    }
    model.jumpP = jt;
    // naive callers: table over t = copies still needed; readers: collapsed weights
    var cw = model.w;
    var kn = zeros(unknown + 2);
    var g;
    for (var t = 0; t < unknown + 2; t++) {
      var p = tailAt(S, t);
      var s = 0.0;
      g = 0;
      for (var ti = 0; ti < N_TAU; ti++) {
        for (var ei = 0; ei < N_EPS; ei++) {
          s = s + cw[g] * callProb(p, TAU_GRID[ti], EPS_GRID[ei]);
          g += 1;
        }
      }
      kn[t] = s;
    }
    model.kn = kn;
    var rc = 0.0;
    var rw = zeros(N_TAU);
    g = N_TAU * N_EPS;
    for (var ti2 = 0; ti2 < N_TAU; ti2++) {
      for (var ei2 = 0; ei2 < N_EPS; ei2++) {
        rc = rc + cw[g] * (EPS_GRID[ei2] * 0.5);
        rw[ti2] = rw[ti2] + cw[g] * (1.0 - EPS_GRID[ei2]);
        g += 1;
      }
    }
    model.rc = rc;
    model.rw = rw;
    model.hasReaders = rc > 0.0;
  }

  function kappaNaive(model, t) {
    var kn = model.kn;
    if (t < 0) t = 0;
    if (t >= kn.length) t = kn.length - 1;
    return kn[t];
  }

  function kappaReader(model, p) {
    if (!model.hasReaders) return 0.0;
    var s = model.rc;
    var rw = model.rw;
    for (var ti = 0; ti < N_TAU; ti++) s = s + rw[ti] * callLink(p, TAU_GRID[ti]);
    return s;
  }

  function clampT(table, t) {
    if (t < 0) t = 0;
    if (t >= table.length) t = table.length - 1;
    return table[t];
  }

  // ------------------------------------------------------ reference reading
  function roundActions(rec, includeCall) {
    if (rec.actions !== undefined && rec.actions !== null) return rec.actions;
    var out = [];
    for (var i = 0; i < rec.bids.length; i++) {
      var b = rec.bids[i];
      out.push({player: b.player, type: "bid", q: b.q, d: b.d});
    }
    if (includeCall) out.push({player: rec.caller, type: "call"});
    return out;
  }

  function raiseFactor(style, jumpP, arow, d, pat, jb, k, n, values, q, S, vz) {
    var fterm;
    if (pat === values) fterm = 1.0 / values;
    else fterm = d === pat ? 1.0 : 0.0;
    var vterm = (vz > 0.0 && tailAt(S, q - k) >= THETA_V) ? arow[k] * vz : 0.0;
    var cb = k < 3 ? k : 3;
    var comp = style[0] * arow[k] + style[1] * (k / n) + style[2] / values + style[3] * fterm + style[4] * vterm;
    return comp * jumpP[cb][jb];
  }

  // Everyone's hands as a generic reader would see them from the bidding.
  function RefWalk(rules, tab) {
    this.P = rules.players;
    this.n = rules.digits;
    this.D = rules.values;
    this.rank = rules.rank;
    this.tab = tab;
    this.factors = new Array(this.P);
    this.margs = new Array(this.P);
    for (var i = 0; i < this.P; i++) {
      this.factors[i] = null;
      this.margs[i] = null;
    }
    this.standing = null;
    this.tails = [];
    this.count = 0;
  }

  RefWalk.prototype.margRow = function (i, d) {
    var m = this.margs[i];
    return m === null ? this.tab.prior : m[d];
  };

  RefWalk.prototype.extend = function (actions) {
    var tab = this.tab;
    var n = this.n, D = this.D, rank = this.rank;
    for (var idx = this.count; idx < actions.length; idx++) {
      var a = actions[idx];
      var j = a.player;
      var st = this.standing;
      var k;
      if (st !== null) {
        var dist = [1.0];
        for (var i = 0; i < this.P; i++) {
          if (i !== j) dist = conv(dist, this.margRow(i, st.d));
        }
        this.tails.push(tailOf(dist));
      } else {
        this.tails.push(null);
      }
      if (this.factors[j] === null) {
        var fresh = [];
        for (var dd = 0; dd < D; dd++) fresh.push(tab.inv.slice());
        this.factors[j] = fresh;
      }
      var F = this.factors[j];
      var kap = tab.refKappa;
      if (a.type === "call") {
        if (st !== null) {
          for (k = 0; k <= n; k++) F[st.d][k] = F[st.d][k] * clampT(kap, st.q - k);
        }
      } else {
        var pat, qmin;
        if (st !== null) {
          for (k = 0; k <= n; k++) F[st.d][k] = F[st.d][k] * (1.0 - clampT(kap, st.q - k));
          pat = st.d;
          qmin = st.q + offset(a.d, pat, D, rank);
        } else {
          pat = D;
          qmin = 1;
        }
        var d = a.d;
        var jraw = a.q - qmin;
        var jb = jraw < 3 ? jraw : 3;
        var vz = vScale(tab, pat, st !== null ? st.q : 0, jraw, D, rank, n);
        var arow = tab.A[pat][d];
        for (k = 0; k <= n; k++) {
          F[d][k] = F[d][k] * raiseFactor(tab.refStyle, tab.refJump, arow, d, pat, jb, k, n, D, a.q, tab.S, vz);
        }
        this.standing = {player: j, q: a.q, d: a.d};
      }
      this.margs[j] = handMarginals(F, n, D);
    }
    this.count = actions.length;
  };

  // ---------------------------------------------------------------- learning
  function learnModels(state, rules, tab, learn, readers) {
    var P = rules.players, n = rules.digits, D = rules.values, rank = rules.rank;
    var me = state.me;
    var S = tab.S;
    var models = new Array(P);
    var j;
    for (j = 0; j < P; j++) models[j] = j !== me ? newModel(readers) : null;
    if (learn) {
      var past = state.past || [];
      for (var ri = 0; ri < past.length; ri++) {
        var rec = past[ri];
        var counts = [];
        for (var h = 0; h < rec.hands.length; h++) counts.push(countDigits(rec.hands[h], D));
        var actions = roundActions(rec, true);
        var tails = null;
        if (readers) {
          var w = new RefWalk(rules, tab);
          w.extend(actions);
          tails = w.tails;
        }
        var standing = null;
        for (var t = 0; t < actions.length; t++) {
          var a = actions[t];
          j = a.player;
          if (j !== me && standing !== null) {
            var cSd = counts[j][standing.d];
            var pOwn = tailAt(S, standing.q - cSd);
            var pRead = readers ? tailAt(tails[t], standing.q - cSd) : pOwn;
            addCallObs(models[j], pOwn, pRead, a.type === "call");
          }
          if (a.type === "call") continue;
          if (j !== me) {
            var c = counts[j];
            var pat, qmin;
            if (standing !== null) {
              pat = standing.d;
              qmin = standing.q + offset(a.d, pat, D, rank);
            } else {
              pat = D;
              qmin = 1;
            }
            var td = tDigitOf(c, standing, D, rank, rules.maxQ);
            var jraw = a.q - qmin;
            var vz = vScale(tab, pat, standing !== null ? standing.q : 0, jraw, D, rank, n);
            models[j].raiseObs.push(styleProbs(c, a.d, a.q, pat, n, D, td, S, vz));
            var jb = jraw < 3 ? jraw : 3;
            var cb = c[a.d];
            if (cb > 3) cb = 3;
            models[j].jump[cb][jb] = models[j].jump[cb][jb] + 1.0;
          }
          standing = {player: j, q: a.q, d: a.d};
        }
      }
    }
    for (j = 0; j < P; j++) {
      if (j !== me) finishModel(models[j], tab);
    }
    return models;
  }

  // --------------------------------------------------------------- inference
  function prefixSuffix(factors, n, values) {
    var unit = zeros(n + 1);
    unit[0] = 1.0;
    var pre = [unit];
    var d;
    for (d = 0; d < values; d++) pre.push(polyMulTrunc(pre[d], factors[d], n));
    var suf = new Array(values + 1);
    suf[values] = unit;
    for (d = values - 1; d >= 0; d--) suf[d] = polyMulTrunc(factors[d], suf[d + 1], n);
    return [pre, suf];
  }

  function handMarginals(factors, n, values) {
    var ps = prefixSuffix(factors, n, values);
    var pre = ps[0], suf = ps[1];
    var out = [];
    for (var d = 0; d < values; d++) {
      var left = pre[d];
      var right = suf[d + 1];
      var row = zeros(n + 1);
      var tot = 0.0;
      var k;
      for (k = 0; k <= n; k++) {
        var need = n - k;
        var s = 0.0;
        for (var i = 0; i <= need; i++) s = s + left[i] * right[need - i];
        var v = factors[d][k] * s;
        row[k] = v;
        tot = tot + v;
      }
      for (k = 0; k <= n; k++) row[k] = row[k] / tot;
      out.push(row);
    }
    return out;
  }

  function looCoefs(factors, n, values) {
    var ps = prefixSuffix(factors, n, values);
    var pre = ps[0], suf = ps[1];
    var out = [];
    for (var d = 0; d < values; d++) {
      var left = pre[d];
      var right = suf[d + 1];
      var row = zeros(n + 1);
      for (var k = 0; k <= n; k++) {
        var need = n - k;
        var s = 0.0;
        for (var i = 0; i <= need; i++) s = s + left[i] * right[need - i];
        row[k] = s;
      }
      out.push(row);
    }
    return out;
  }

  function roundMarginals(state, rules, tab, models, read, walk) {
    var P = rules.players, n = rules.digits, D = rules.values, rank = rules.rank;
    var me = state.me;
    var inv = tab.inv;
    var factors = new Array(P);
    var touched = new Array(P);
    var j, k;
    for (j = 0; j < P; j++) {
      factors[j] = null;
      touched[j] = false;
    }
    if (read) {
      var actions = roundActions(state, false);
      var standing = null;
      for (var t = 0; t < actions.length; t++) {
        var a = actions[t];
        j = a.player;
        if (j !== me) {
          if (factors[j] === null) {
            var fresh = [];
            for (var dd = 0; dd < D; dd++) fresh.push(inv.slice());
            factors[j] = fresh;
          }
          var F = factors[j];
          var mdl = models[j];
          if (standing !== null) {
            var sd = standing.d;
            var tl = mdl.hasReaders ? walk.tails[t] : null;
            for (k = 0; k <= n; k++) {
              var kap = kappaNaive(mdl, standing.q - k);
              if (mdl.hasReaders) kap = kap + kappaReader(mdl, tailAt(tl, standing.q - k));
              if (a.type === "call") F[sd][k] = F[sd][k] * kap;
              else F[sd][k] = F[sd][k] * (1.0 - kap);
            }
            touched[j] = true;
          }
          if (a.type !== "call") {
            var pat, qmin;
            if (standing !== null) {
              pat = standing.d;
              qmin = standing.q + offset(a.d, pat, D, rank);
            } else {
              pat = D;
              qmin = 1;
            }
            var d = a.d;
            var jraw = a.q - qmin;
            var jb = jraw < 3 ? jraw : 3;
            var vz = vScale(tab, pat, standing !== null ? standing.q : 0, jraw, D, rank, n);
            var arow = tab.A[pat][d];
            for (k = 0; k <= n; k++) {
              F[d][k] = F[d][k] * raiseFactor(mdl.style, mdl.jumpP, arow, d, pat, jb, k, n, D, a.q, tab.S, vz);
            }
            touched[j] = true;
          }
        }
        if (a.type !== "call") standing = {player: j, q: a.q, d: a.d};
      }
    }
    var prior = tab.prior;
    var marg = new Array(P);
    for (j = 0; j < P; j++) {
      if (j === me) {
        marg[j] = null;
      } else if (touched[j]) {
        marg[j] = handMarginals(factors[j], n, D);
      } else {
        var rows = [];
        for (var d2 = 0; d2 < D; d2++) rows.push(prior);
        marg[j] = rows;
      }
    }
    return marg;
  }

  // ---------------------------------------------------------------- decision
  function mergeParams(params) {
    var prm = {};
    var key;
    for (key in DEFAULT_PARAMS) {
      if (Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, key)) prm[key] = DEFAULT_PARAMS[key];
    }
    if (params) {
      for (key in params) {
        if (!Object.prototype.hasOwnProperty.call(params, key)) continue;
        if (!Object.prototype.hasOwnProperty.call(DEFAULT_PARAMS, key)) fail("unknown parameter " + key);
        prm[key] = params[key];
      }
    }
    return prm;
  }

  function readerSetup(walk, me, nxt, standing, rules, tab) {
    var P = rules.players, n = rules.digits, D = rules.values;
    var base = walk.factors[me];
    var myF = [];
    var d;
    for (d = 0; d < D; d++) myF.push(base === null ? tab.inv.slice() : base[d].slice());
    if (standing !== null) {
      var sd = standing.d;
      var kap = tab.refKappa;
      for (var k = 0; k <= n; k++) myF[sd][k] = myF[sd][k] * (1.0 - clampT(kap, standing.q - k));
    }
    var coefs = looCoefs(myF, n, D);
    var tailsZ = [];
    for (d = 0; d < D; d++) {
      var dist = [1.0];
      for (var i = 0; i < P; i++) {
        if (i === me || i === nxt) continue;
        dist = conv(dist, walk.margRow(i, d));
      }
      tailsZ.push(tailOf(dist));
    }
    return [myF, coefs, tailsZ];
  }

  function evaluateWith(state, prm) {
    var rules = rulesOf(state);
    checkState(state, rules);
    var P = rules.players, n = rules.digits, D = rules.values, rank = rules.rank;
    var tab = tables(P, n, D, rank, prm.confident);
    var me = state.me;
    var mine = countDigits(state.hand, D);
    var readers = prm.readers;
    var models = learnModels(state, rules, tab, prm.learn, readers);
    var walk = null;
    if (readers) {
      walk = new RefWalk(rules, tab);
      walk.extend(roundActions(state, false));
    }
    var marg = roundMarginals(state, rules, tab, models, prm.read, walk);
    var nxt = (me + 1) % P;
    // distribution of the others' total of each digit, without the next player
    var tailsX = [];
    var distsX = [];
    var d, j, k;
    for (d = 0; d < D; d++) {
      var dist = [1.0];
      for (j = 0; j < P; j++) {
        if (j === me || j === nxt) continue;
        dist = conv(dist, marg[j][d]);
      }
      distsX.push(dist);
      tailsX.push(tailOf(dist));
    }
    var standing = state.standing;
    var cands = [];
    if (standing !== null) {
      var sd = standing.d;
      var full = conv(distsX[sd], marg[nxt][sd]);
      var pTrue = tailAt(tailOf(full), standing.q - mine[sd]);
      cands.push({type: "call", ev: 1.0 - 2.0 * pTrue, p_true: pTrue});
    }
    var mdl = models[nxt];
    var useRead = mdl.hasReaders;
    var myF = null, coefs = null, tailsZ = null;
    if (useRead) {
      var rs = readerSetup(walk, me, nxt, standing, rules, tab);
      myF = rs[0];
      coefs = rs[1];
      tailsZ = rs[2];
    }
    var mN = marg[nxt];
    var vBack = prm.v_back;
    var unknown = tab.unknown;
    var expect = Math.floor((unknown + D - 1) / D);
    var pread = zeros(n + 1);
    var myref = zeros(n + 1);
    var sq = standing !== null ? standing.q : 0;
    for (d = 0; d < D; d++) {
      var pat, qmin;
      if (standing === null) {
        pat = D;
        qmin = 1;
      } else {
        pat = standing.d;
        qmin = standing.q + offset(d, pat, D, rank);
      }
      if (qmin > rules.maxQ) continue;
      var qhi = mine[d] + expect + prm.extra_q;
      if (qhi < qmin) qhi = qmin;
      if (qhi > rules.maxQ) qhi = rules.maxQ;
      var row = mN[d];
      var tx = tailsX[d];
      var arow = tab.A[pat][d];
      for (var q = qmin; q <= qhi; q++) {
        if (useRead) {
          // how this bid makes my digits look to a reader, then what the next
          // player reads for every count k they might hold
          var jraw = q - qmin;
          var jb = jraw < 3 ? jraw : 3;
          var vz = vScale(tab, pat, sq, jraw, D, rank, n);
          var tot = 0.0;
          for (j = 0; j <= n; j++) {
            var v = myF[d][j] * raiseFactor(tab.refStyle, tab.refJump, arow, d, pat, jb, j, n, D, q, tab.S, vz) * coefs[d][j];
            myref[j] = v;
            tot = tot + v;
          }
          for (j = 0; j <= n; j++) myref[j] = myref[j] / tot;
          var tz = tailsZ[d];
          for (k = 0; k <= n; k++) {
            var s = 0.0;
            for (j = 0; j <= n; j++) s = s + myref[j] * tailAt(tz, q - k - j);
            pread[k] = s;
          }
        }
        var ev = 0.0;
        var pc = 0.0;
        var ptAll = 0.0;
        for (k = 0; k <= n; k++) {
          var mk = row[k];
          if (mk === 0.0) continue;
          var pt = tailAt(tx, q - k - mine[d]);
          var c = kappaNaive(mdl, q - k);
          if (useRead) c = c + kappaReader(mdl, pread[k]);
          ev = ev + mk * c * (2.0 * pt - 1.0);
          pc = pc + mk * c;
          ptAll = ptAll + mk * pt;
        }
        ev = ev + (1.0 - pc) * vBack;
        cands.push({type: "bid", q: q, d: d, ev: ev, p_call: pc, p_true: ptAll});
      }
    }
    return {cands: cands, marg: marg};
  }

  function choose(cands, mix, rng) {
    var best = 0;
    var i;
    for (i = 1; i < cands.length; i++) {
      if (cands[i].ev > cands[best].ev) best = i;
    }
    if (mix <= 0.0) return cands[best];
    var floor = cands[best].ev - mix;
    var weights = [];
    var tot = 0.0;
    for (i = 0; i < cands.length; i++) {
      var x = cands[i].ev - floor;
      if (x < 0.0) x = 0.0;
      x = x * x;
      weights.push(x);
      tot = tot + x;
    }
    var u = rng() * tot;
    var acc = 0.0;
    for (i = 0; i < cands.length; i++) {
      acc = acc + weights[i];
      if (u < acc) return cands[i];
    }
    return cands[best];
  }

  function evaluate(state, params) {
    return evaluateWith(state, mergeParams(params));
  }

  function decide(state, rng, params) {
    var prm = mergeParams(params);
    var res = evaluateWith(state, prm);
    var c = choose(res.cands, prm.mix, typeof rng === "function" ? rng : Math.random);
    if (c.type === "call") return {type: "call"};
    return {type: "bid", q: c.q, d: c.d};
  }

  var api = {
    version: VERSION,
    DEFAULT_PARAMS: DEFAULT_PARAMS,
    decide: decide,
    evaluate: evaluate
  };
  root.SerialBluffBot = api;
  if (typeof module === "object" && module && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

/*
 * Parity harness for tests/test_parity.py: runs bot.js on a list of cases.
 *
 *   node js/parity_runner.js cases.json      -> prints the results as JSON
 *   V8 (py_mini_racer): evaluate bot.js and this file, then
 *                       SerialBluffParity.run(casesJson)
 *
 * A case is {state, params, draws}: the bot's random draws come from the fixed
 * list ``draws``, the same numbers the Python side uses.
 */
(function (root) {
  "use strict";

  function fixedRng(draws) {
    var used = 0;
    return {
      rng: function () {
        if (used >= draws.length) throw new Error("ran out of random draws");
        used += 1;
        return draws[used - 1];
      },
      used: function () { return used; }
    };
  }

  function run(casesJson, bot) {
    bot = bot || root.SerialBluffBot;
    var cases = JSON.parse(casesJson);
    var out = [];
    for (var i = 0; i < cases.length; i++) {
      var c = cases[i];
      var row = {};
      try {
        var r = fixedRng(c.draws || []);
        row.action = bot.decide(c.state, r.rng, c.params);
        row.used = r.used();
        var ev = bot.evaluate(c.state, c.params);
        row.cands = ev.cands;
        row.marg = ev.marg;
      } catch (e) {
        row.error = String(e && e.message ? e.message : e);
      }
      out.push(row);
    }
    return JSON.stringify(out);
  }

  root.SerialBluffParity = {run: run};

  if (typeof require === "function" && typeof module === "object" && require.main === module) {
    var fs = require("fs");
    var path = require("path");
    var bot = require(path.join(__dirname, "bot.js"));
    process.stdout.write(run(fs.readFileSync(process.argv[2], "utf8"), bot));
  }
})(typeof globalThis !== "undefined" ? globalThis : this);

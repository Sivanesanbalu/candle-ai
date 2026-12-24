#!/usr/bin/env python3
"""MCP server: lets Claude make candle calls, paper-trade them and review the record.

Paper trading only. Nothing here can place a real order. Standard library only.
"""
import contextlib
import io
import json
import math
import os
import re
import sys
import time

import candle_ai as ai

LEDGER = os.environ.get("CANDLE_AI_LEDGER", os.path.expanduser("~/.candle-ai/calls.jsonl"))
MIN_CALLS = 200  # settled calls needed before a record says anything
LATE = 0.2       # a call made this far into its candle is not counted


def load():
    if not os.path.exists(LEDGER):
        return []
    with open(LEDGER) as f:
        return [json.loads(line) for line in f if line.strip()]


def save(calls):
    os.makedirs(os.path.dirname(LEDGER) or ".", exist_ok=True)
    with open(LEDGER + ".tmp", "w") as f:
        f.writelines(json.dumps(c) + "\n" for c in calls)
    os.replace(LEDGER + ".tmp", LEDGER)


def check(symbol, interval):
    symbol = str(symbol).upper()
    if not re.fullmatch(r"[A-Z0-9.\-^=]{1,20}", symbol):
        raise ValueError("Bad symbol")
    if interval not in ai.SECONDS:
        raise ValueError("interval must be one of " + ", ".join(ai.SECONDS))
    return symbol


def predict(symbol, interval):
    symbol = check(symbol, interval)
    candles = ai.fetch(symbol, interval, 2000)  # small enough to answer in seconds
    p = ai.probability(ai.train(ai.dataset(candles)), ai.features(candles, len(candles) - 1))
    last = candles[-1][0]
    calls = load()
    for c in calls:  # first call for a candle is the one that counts
        if (c["symbol"], c["interval"], c["after"]) == (symbol, interval, last):
            break
    else:
        c = {"symbol": symbol, "interval": interval, "after": last, "made": time.time(),
             "call": "GREEN" if p > 0.5 else "RED", "confidence": round(max(p, 1 - p), 4)}
        calls.append(c)
        save(calls)
    step = ai.SECONDS[interval]
    into = time.time() - (last + step)  # seconds since the predicted candle could have opened
    crypto = symbol.endswith("USDT")  # stocks may be shut, so only settlement can tell
    note = ("Too late into this candle to count." if crypto and into > LATE * step
            else "Logged as a paper trade.")
    return ("%s %s: next candle after %s UTC is %s (%.0f%% model confidence). %s" % (
        symbol, interval,
                              time.strftime("%Y-%m-%d %H:%M", time.gmtime(c["after"])),
                              c["call"], 100 * c["confidence"], note))


def settle(calls, fetch=ai.fetch):
    """Fill in the outcome of every call whose candle has closed."""
    cache = {}
    for c in calls:
        if "outcome" in c:
            continue
        key = c["symbol"], c["interval"]
        if key not in cache:
            cache[key] = fetch(*key)
        candles = cache[key]
        nxt = next((x for x in candles if x[0] > c["after"]), None)
        if nxt is None:
            continue
        if candles[0][0] > c["after"]:
            c["outcome"] = "expired"  # history no longer reaches back far enough
        elif c["made"] > nxt[0] + LATE * ai.SECONDS[c["interval"]]:
            c["outcome"] = "late"  # too far into the candle to have traded its open
        elif nxt[4] == nxt[1]:
            c["outcome"] = "flat"
        else:
            move = 100 * (nxt[4] / nxt[1] - 1)
            c["gross"] = move if c["call"] == "GREEN" else -move
            c["outcome"] = "right" if (move > 0) == (c["call"] == "GREEN") else "wrong"
    return calls


def summary(rows, fee):
    n = len(rows)
    if not n:
        return "no settled calls"
    net = [r["gross"] - fee for r in rows]
    mean = sum(net) / n
    text = "%d calls, %.1f%% right, %+.3f%% per trade after fees" % (
        n, 100 * sum(r["outcome"] == "right" for r in rows) / n, mean)
    if n > 1:
        sd = math.sqrt(sum((x - mean) ** 2 for x in net) / (n - 1))
        text += " (+/- %.3f)" % (1.96 * sd / math.sqrt(n))
    return text


def verdict(rows, fee):
    if len(rows) < MIN_CALLS:
        return "NOT PROVEN: %d of %d settled calls needed." % (len(rows), MIN_CALLS)
    net = [r["gross"] - fee for r in rows]
    mean = sum(net) / len(net)
    sd = math.sqrt(sum((x - mean) ** 2 for x in net) / (len(net) - 1))
    if mean - 1.96 * sd / math.sqrt(len(net)) > 0:
        return ("POSITIVE SO FAR: profit after fees is above zero with the error margin. "
                "This is past performance, not a promise.")
    return "NOT PROVEN: no reliable profit after fees."


def scoreboard(fee=0.2):
    calls = settle(load())
    save(calls)
    rows = [c for c in calls if "gross" in c]
    out = ["Paper record, fee %.2f%% per round trip" % fee, "All: " + summary(rows, fee)]
    for label, key in (("symbol", lambda c: "%s %s" % (c["symbol"], c["interval"])),
                       ("side", lambda c: c["call"]),
                       ("confidence", lambda c: "%d%%+" % (int(c["confidence"] * 20) * 5))):
        out.append("By %s:" % label)
        for group in sorted({key(c) for c in rows}):
            out.append("  %s: %s" % (group, summary([c for c in rows if key(c) == group], fee)))
    out.append("Waiting: %d. Not counted (late, flat, expired): %d." % (
        sum("outcome" not in c for c in calls),
        sum("outcome" in c and "gross" not in c for c in calls)))
    out.append(verdict(rows, fee))
    return "\n".join(out)


FEATURES = ["body", "upper_wick", "lower_wick", "previous_body", "momentum_3",
            "momentum_10", "from_average", "range_position", "relative_volume",
            "volume_body"]  # same order as candle_ai.features()


def rule_trades(candles, conditions, side):
    """Return in percent of every trade the rule would have made, oldest first."""
    if side not in ("buy", "sell"):
        raise ValueError("side must be buy or sell")
    if not conditions:
        raise ValueError("Give at least one condition")
    for c in conditions:
        if c["feature"] not in FEATURES or c["op"] not in (">", "<"):
            raise ValueError("feature must be one of %s and op > or <" % ", ".join(FEATURES))
    out = []
    for i in range(19, len(candles) - 1):
        x = dict(zip(FEATURES, ai.features(candles, i)))
        if all(x[c["feature"]] > float(c["value"]) if c["op"] == ">"
               else x[c["feature"]] < float(c["value"]) for c in conditions):
            nxt = candles[i + 1]
            move = 100 * (nxt[4] / nxt[1] - 1)
            out.append((i, move if side == "buy" else -move))
    return out


def test_rule(symbol, interval, conditions, side="buy", fee=0.2):
    symbol = check(symbol, interval)
    candles = ai.fetch(symbol, interval, 20000)
    trades = rule_trades(candles, conditions, side)
    cut = int(len(candles) * 0.8)
    out = ["%s %s, %s when: %s. Fee %.2f%% per round trip." % (
        symbol, interval, side,
        " and ".join("%s %s %s" % (c["feature"], c["op"], c["value"]) for c in conditions), fee)]
    for label, part in (("Older 80%", [r for i, r in trades if i < cut]),
                        ("Newest 20%", [r for i, r in trades if i >= cut])):
        rows = [{"gross": r, "outcome": "right" if r > 0 else "wrong"} for r in part]
        out.append("%s: %s" % (label, summary(rows, fee)))
    out.append("Adjust a rule using only the older part. Each time you change it after "
               "seeing the newest part, that part stops being a fair check.")
    return "\n".join(out)


def backtest(symbol, interval, fee=0.2):
    symbol = check(symbol, interval)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        ai.report(ai.backtest(ai.fetch(symbol, interval, 20000)), fee)
    return "%s %s walk-forward test\n%s" % (symbol, interval, out.getvalue())


MARKET = {"symbol": {"type": "string", "description": "BTCUSDT, AAPL, RELIANCE.NS"},
          "interval": {"type": "string", "enum": list(ai.SECONDS)}}
FEE = {"fee": {"type": "number", "description": "Round-trip cost in percent, default 0.2"}}
TOOLS = {
    "predict": (predict, "Predict the next candle's colour and log it as a paper trade.",
                MARKET, ["symbol", "interval"]),
    "scoreboard": (scoreboard, "Settle logged calls and show the record, broken down to find "
                   "where the model is weak.", FEE, []),
    "backtest": (backtest, "Score the model on past candles, with fees. Slow for large "
                 "histories.", {**MARKET, **FEE}, ["symbol", "interval"]),
    "test_rule": (test_rule, "Test the user's own entry rule on past candles with fees. Each "
                  "trade buys (or sells short) at the next candle's open and closes at its "
                  "close. Feature values are in units of the average candle range, except "
                  "range_position (-0.5 bottom to 0.5 top) and relative_volume (0 is average).",
                  {**MARKET, **FEE, "side": {"type": "string", "enum": ["buy", "sell"]},
                   "conditions": {"type": "array", "description": "All must be true", "items": {
                       "type": "object", "required": ["feature", "op", "value"], "properties": {
                           "feature": {"type": "string", "enum": FEATURES},
                           "op": {"type": "string", "enum": [">", "<"]},
                           "value": {"type": "number"}}}}},
                  ["symbol", "interval", "conditions"]),
}


def handle(msg):
    method, params = msg.get("method"), msg.get("params") or {}
    if method == "initialize":
        return {"protocolVersion": params.get("protocolVersion", "2025-06-18"),
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "candle-ai", "version": "0.1.0"}}
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": [{"name": n, "description": d, "inputSchema":
                           {"type": "object", "properties": p, "required": r}}
                          for n, (_, d, p, r) in TOOLS.items()]}
    if method == "tools/call":
        try:
            text, failed = TOOLS[params["name"]][0](**params.get("arguments", {})), False
        except (Exception, SystemExit) as e:
            text, failed = "%s: %s" % (type(e).__name__, e), True
        return {"content": [{"type": "text", "text": text}], "isError": failed}
    raise LookupError(method)


def main():
    for raw in sys.stdin:
        try:
            msg = json.loads(raw)
        except ValueError:
            continue
        if "id" not in msg:
            continue  # notification
        reply = {"jsonrpc": "2.0", "id": msg["id"]}
        try:
            reply["result"] = handle(msg)
        except LookupError:
            reply["error"] = {"code": -32601, "message": "Method not found"}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    main()

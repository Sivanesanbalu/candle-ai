#!/usr/bin/env python3
"""Predict whether the next candle closes green or red, and score it honestly.

  python3 candle_ai.py backtest BTCUSDT 1m
  python3 candle_ai.py live BTCUSDT 1m --count 5
  python3 candle_ai.py backtest AAPL 5m

Symbols ending in USDT come from Binance; anything else from Yahoo Finance
(use RELIANCE.NS for NSE stocks). Standard library only.
"""
import argparse
import json
import math
import os
import ssl
import time
import urllib.parse
import urllib.request

SECONDS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "1d": 86400}


TLS = ssl.create_default_context()
if os.path.exists("/etc/ssl/cert.pem"):  # python.org builds on macOS ship without CA certs
    TLS.load_verify_locations("/etc/ssl/cert.pem")


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20, context=TLS) as r:
        return json.load(r)


def fetch(symbol, interval, limit=6000):
    """Closed candles only, oldest first: (open_time, open, high, low, close, volume)."""
    step, now = SECONDS[interval], time.time()
    if symbol.endswith("USDT"):
        rows, end = [], int(now * 1000)
        while len(rows) < limit:
            q = urllib.parse.urlencode(
                {"symbol": symbol, "interval": interval, "limit": 1000, "endTime": end})
            page = get_json("https://data-api.binance.vision/api/v3/klines?" + q)
            if not page:
                break
            rows = page + rows
            end = page[0][0] - 1
        candles = [(k[0] // 1000, *map(float, k[1:6])) for k in rows]
    else:
        span = {"1m": "7d", "5m": "60d", "15m": "60d", "1h": "730d", "1d": "10y"}[interval]
        url = ("https://query1.finance.yahoo.com/v8/finance/chart/%s?interval=%s&range=%s"
               % (urllib.parse.quote(symbol), interval, span))
        res = get_json(url)["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        candles = [c for c in zip(res["timestamp"], q["open"], q["high"], q["low"],
                                  q["close"], q["volume"]) if None not in c]
    return [c for c in candles if c[0] + step <= now][-limit:]


def features(c, i):
    """Describe candle i using only candles up to and including i."""
    window = c[i - 19:i + 1]
    size = sum(x[2] - x[3] for x in window) / 20 or 1e-9
    vol = sum(x[5] for x in window) / 20 or 1e-9
    closes = [x[4] for x in window]
    _, o, h, l, close, v = c[i]
    top, bottom = max(x[2] for x in window), min(x[3] for x in window)
    prev = c[i - 1]
    raw = [
        (close - o) / size,                       # body
        (h - max(o, close)) / size,               # upper wick
        (min(o, close) - l) / size,               # lower wick
        (prev[4] - prev[1]) / size,               # previous body
        (close - c[i - 3][4]) / size,             # 3-candle momentum
        (close - c[i - 10][4]) / size,            # 10-candle momentum
        (close - sum(closes) / 20) / size,        # distance from 20-candle average
        (close - bottom) / (top - bottom or 1e-9) - 0.5,  # position in range
        v / vol - 1,                              # relative volume
        (close - o) / size * (v / vol),           # body weighted by volume
    ]
    return [max(-5.0, min(5.0, x)) for x in raw]


def dataset(c):
    """(features, green?, open-to-close return) per candle; flat next candles are skipped."""
    out = []
    for i in range(19, len(c) - 1):
        nxt = c[i + 1]
        if nxt[4] != nxt[1]:
            out.append((features(c, i), 1 if nxt[4] > nxt[1] else 0, nxt[4] / nxt[1] - 1))
    return out


def probability(w, x):
    z = w[0] + sum(a * b for a, b in zip(w[1:], x))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def train(data, epochs=150, rate=0.3, decay=0.01):
    """Logistic regression by gradient descent."""
    w = [0.0] * (len(data[0][0]) + 1)
    for _ in range(epochs):
        g = [0.0] * len(w)
        for x, y, _ in data:
            err = probability(w, x) - y
            g[0] += err
            for j, xj in enumerate(x, 1):
                g[j] += err * xj
        w = [wj - rate * (gj / len(data) + (decay * wj if j else 0))
             for j, (wj, gj) in enumerate(zip(w, g))]
    return w


def backtest(candles, folds=5):
    """Walk forward: always train on the past, test on the block that follows."""
    data = dataset(candles)
    block = len(data) // (folds + 1)
    if block < 50:
        raise SystemExit("Not enough candles to test (%d usable)." % len(data))
    results = []  # (p_green, actual, previous_candle_was_green, next_return)
    for k in range(1, folds + 1):
        w = train(data[:k * block])
        for x, y, r in data[k * block:(k + 1) * block]:
            results.append((probability(w, x), y, x[0] > 0, r))
    return results


def line(name, hits, n):
    if not n:
        return "  %-32s no cases" % name
    p = hits / n
    return "  %-32s %5.1f%%  (+/- %.1f, %d candles)" % (
        name, 100 * p, 196 * math.sqrt(p * (1 - p) / n), n)


def money(name, returns, fee):
    """Average result per trade in percent: before fees, and after with its error margin."""
    n = len(returns)
    if n < 2:
        return "  %-32s too few trades" % name
    mean = sum(returns) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in returns) / (n - 1))
    return "  %-32s before %+.3f%%  after %+.3f%% (+/- %.3f, %d trades)" % (
        name, 100 * mean, 100 * mean - fee, 196 * sd / math.sqrt(n), n)


def report(results, fee):
    n = len(results)
    print(line("Model", sum((p > 0.5) == y for p, y, _, _ in results), n))
    for edge in (0.05, 0.10):
        sure = [(p, y) for p, y, _, _ in results if abs(p - 0.5) >= edge]
        print(line("Model, confidence >= %d%%" % round(50 + edge * 100),
                   sum((p > 0.5) == y for p, y in sure), len(sure)))
    greens = sum(y for _, y, _, _ in results)
    print(line("Guess: always the commoner colour", max(greens, n - greens), n))
    print(line("Guess: same as last candle", sum(g == y for _, y, g, _ in results), n))
    print(line("Guess: opposite of last candle", sum(g != y for _, y, g, _ in results), n))
    print("Money per trade, one candle each, fee %.2f%% per round trip:" % fee)
    for edge in (0.0, 0.05, 0.10):
        tag = "%d%%+" % round(50 + edge * 100)
        sure = [(p, r) for p, _, _, r in results if abs(p - 0.5) >= edge]
        print(money("Buy green, short red, " + tag, [r if p > 0.5 else -r for p, r in sure], fee))
        print(money("Buy green only, " + tag, [r for p, r in sure if p > 0.5], fee))
    print(money("Just buy every candle", [r for _, _, _, r in results], fee))


def stamp(t):
    return time.strftime("%H:%M", time.gmtime(t))


def live(symbol, interval, count):
    candles = fetch(symbol, interval)
    w = train(dataset(candles))
    step, hits, done = SECONDS[interval], 0, 0
    while done < count:
        last = candles[-1][0]
        p = probability(w, features(candles, len(candles) - 1))
        call = "GREEN" if p > 0.5 else "RED"
        print("candle after %s UTC: %s (%.0f%%)" % (stamp(last), call, 100 * max(p, 1 - p)),
              flush=True)
        deadline = time.time() + 3 * step + 30
        while candles[-1][0] == last:
            if time.time() > deadline:
                raise SystemExit("No new candle arrived. Is the market closed?")
            time.sleep(max(2, min(step, last + 2 * step - time.time() + 2)))
            candles = fetch(symbol, interval, 100)
        nxt = next(x for x in candles if x[0] > last)
        candles = [x for x in candles if x[0] <= nxt[0]]
        if nxt[4] == nxt[1]:
            print("  %s closed flat, not counted" % stamp(nxt[0]))
        else:
            actual = "GREEN" if nxt[4] > nxt[1] else "RED"
            hits += actual == call
            print("  %s closed %s: %s" % (stamp(nxt[0]), actual,
                  "right" if actual == call else "wrong"), flush=True)
        done += 1
    print("Live score: %d right out of %d calls" % (hits, count))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mode", choices=["backtest", "live"])
    ap.add_argument("symbol")
    ap.add_argument("interval", choices=list(SECONDS))
    ap.add_argument("--count", type=int, default=5, help="live calls to make")
    ap.add_argument("--fee", type=float, default=0.2,
                    help="round-trip trading cost in percent (default 0.2)")
    a = ap.parse_args()
    symbol = a.symbol.upper()
    if a.mode == "live":
        live(symbol, a.interval, a.count)
    else:
        candles = fetch(symbol, a.interval, 20000)
        print("%s %s: %d closed candles" % (symbol, a.interval, len(candles)))
        report(backtest(candles), a.fee)


if __name__ == "__main__":
    main()

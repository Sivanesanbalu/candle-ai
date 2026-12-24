#!/usr/bin/env python3
"""Try changes to the model without fooling yourself.

Candidates are compared only on the older 80% of a few markets. The single best
one is then checked, once, on the newest 20% and on markets never used to choose.

  python3 improve.py
"""
import math
import multiprocessing
import time

import candle_ai as ai

CHOOSE = [("BTCUSDT", "5m"), ("BTCUSDT", "1h"), ("AAPL", "5m"), ("RELIANCE.NS", "1d")]
UNSEEN = [("ETHUSDT", "5m"), ("SOLUSDT", "1h"), ("MSFT", "5m"), ("TCS.NS", "1d")]


def clip(xs):
    return [max(-5.0, min(5.0, x)) for x in xs]


def scale(c, i):
    return sum(x[2] - x[3] for x in c[i - 19:i + 1]) / 20 or 1e-9


def lags(c, i):
    s = scale(c, i)
    return clip([(c[i - k][4] - c[i - k][1]) / s for k in range(2, 7)])


def trend(c, i):
    s = scale(c, i)
    recent = c[max(0, i - 99):i + 1]
    long_avg = sum(x[4] for x in recent) / len(recent)
    moves = [c[j][4] - c[j - 1][4] for j in range(i - 13, i + 1)]
    up, down = sum(m for m in moves if m > 0), -sum(m for m in moves if m < 0)
    long_size = sum(x[2] - x[3] for x in recent) / len(recent) or 1e-9
    return clip([(c[i][4] - long_avg) / s / 3,
                 up / (up + down or 1e-9) - 0.5,  # RSI
                 s / long_size - 1])              # volatility now against usual


def clock(c, i):
    day = 2 * math.pi * (c[i][0] % 86400) / 86400
    week = 2 * math.pi * ((c[i][0] // 86400 + 4) % 7) / 7
    return [math.sin(day), math.cos(day), math.sin(week), math.cos(week)]


# name: (extra feature groups, model)
CANDIDATES = {
    "current": ([], "linear"),
    "older candles": ([lags], "linear"),
    "trend and RSI": ([trend], "linear"),
    "time of day": ([clock], "linear"),
    "all features": ([lags, trend, clock], "linear"),
    "decision stumps": ([], "stumps"),
    "stumps, all features": ([lags, trend, clock], "stumps"),
}


def train_stumps(data, rounds=80, rate=0.1, bins=16):
    """Gradient boosting with one-split trees, so it can learn non-straight patterns."""
    xs, ys = [x for x, _, _ in data], [y for _, y, _ in data]
    columns = []
    for col in zip(*xs):
        ordered = sorted(col)
        cuts = sorted({ordered[len(ordered) * k // bins] for k in range(1, bins)})
        where = [sum(v > t for t in cuts) for v in col]
        columns.append((cuts, where))
    score, stumps = [0.0] * len(ys), []
    for _ in range(rounds):
        p = [1 / (1 + math.exp(-z)) for z in score]
        grad = [y - q for y, q in zip(ys, p)]
        hess = [q * (1 - q) for q in p]
        total_g, total_h, best = sum(grad), sum(hess), None
        for j, (cuts, where) in enumerate(columns):
            g, h = [0.0] * (len(cuts) + 1), [0.0] * (len(cuts) + 1)
            for b, gi, hi in zip(where, grad, hess):
                g[b] += gi
                h[b] += hi
            left_g = left_h = 0.0
            for k in range(len(cuts)):
                left_g += g[k]
                left_h += h[k]
                right_g, right_h = total_g - left_g, total_h - left_h
                gain = left_g ** 2 / (left_h + 10) + right_g ** 2 / (right_h + 10)
                if best is None or gain > best[0]:
                    best = (gain, j, k, left_g / (left_h + 10), right_g / (right_h + 10))
        if best is None:
            break
        _, j, k, low, high = best
        cuts, where = columns[j]
        score = [z + rate * (low if b <= k else high) for z, b in zip(score, where)]
        stumps.append((j, cuts[k], rate * low, rate * high))
    return lambda x: 1 / (1 + math.exp(-sum(a if x[j] <= t else b for j, t, a, b in stumps)))


def fit(model, data):
    if model == "stumps":
        return train_stumps(data)
    w = ai.train(data)
    return lambda x: ai.probability(w, x)


def evaluate(job):
    """Walk forward over rows[start:end]; return (probability, was_green) per candle."""
    candles, name, start, end = job
    groups, model = CANDIDATES[name]
    rows = []
    for i in range(19, len(candles) - 1):
        nxt = candles[i + 1]
        if nxt[4] != nxt[1]:
            x = ai.features(candles, i)
            for group in groups:
                x = x + group(candles, i)
            rows.append((x, int(nxt[4] > nxt[1]), 0.0))  # return unused here
    first, last = int(len(rows) * start), int(len(rows) * end)
    step = (last - first) // 5
    out = []
    for k in range(5):
        cut = first + k * step
        predict = fit(model, rows[:cut])
        out += [(predict(x), y) for x, y, _ in rows[cut:cut + step]]
    return out


def accuracy(results):
    return 100 * sum((p > 0.5) == y for p, y in results) / len(results)


def loss(results):
    """How wrong the probabilities were; lower is better, 0.6931 is a coin toss."""
    return -sum(math.log(max(p if y else 1 - p, 1e-9)) for p, y in results) / len(results)


def main():
    markets = CHOOSE + UNSEEN
    data = {m: ai.fetch(*m, limit=12000) for m in markets}
    with multiprocessing.Pool() as pool:
        print("Choosing on the older 80%% of %d markets" % len(CHOOSE))
        table = {}
        for name in CANDIDATES:
            runs = pool.map(evaluate, [(data[m], name, 0.3, 0.8) for m in CHOOSE])
            table[name] = (sum(map(loss, runs)) / len(runs), sum(map(accuracy, runs)) / len(runs))
            print("  %-22s accuracy %.2f%%  loss %.5f" % (name, table[name][1], table[name][0]),
                  flush=True)
        best = min(table, key=lambda n: table[n][0])
        print("Chosen: %s\n" % best)
        if best == "current":
            return
        print("Checking once on data not used to choose")
        jobs = [(m, 0.8, 1.0) for m in CHOOSE] + [(m, 0.4, 1.0) for m in UNSEEN]
        old = pool.map(evaluate, [(data[m], "current", a, b) for m, a, b in jobs])
        new = pool.map(evaluate, [(data[m], best, a, b) for m, a, b in jobs])
    for (m, a, _), o, n in zip(jobs, old, new):
        print("  %-16s %-10s current %.2f%%  new %.2f%%  (%d candles)" % (
            " ".join(m), "newest 20%" if a == 0.8 else "new market",
            accuracy(o), accuracy(n), len(n)))
    pairs = [(o, n) for a, b in zip(old, new) for o, n in zip(a, b)]
    diff = [((n[0] > 0.5) == n[1]) - ((o[0] > 0.5) == o[1]) for o, n in pairs]
    mean = sum(diff) / len(diff)
    margin = 1.96 * math.sqrt(sum((d - mean) ** 2 for d in diff) / len(diff) ** 2)
    print("Overall change in accuracy: %+.2f points (+/- %.2f, %d candles)"
          % (100 * mean, 100 * margin, len(diff)))


if __name__ == "__main__":
    started = time.time()
    main()
    print("took %.0f s" % (time.time() - started))

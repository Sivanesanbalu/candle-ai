# candle-ai: an honest candle strategy tester

Think you have a candlestick strategy? Ask Claude to test it, with trading fees
counted and recent data held back, before you believe it.

Python 3.9+, no packages. **Paper trading only:** it cannot place orders.
It is for learning and research, not financial advice.

## Connect to Claude

Download this repository, then in Claude Code:

    claude mcp add candle-ai -- python3 /full/path/to/server.py

Or in the Claude desktop app, in `claude_desktop_config.json`:

    {"mcpServers": {"candle-ai": {"command": "python3", "args": ["/full/path/to/server.py"]}}}

## Ask things like

- "Test buying BTCUSDT 1h after a long lower wick with high volume."
- "Backtest the model on AAPL 1d with a 0.1% fee."
- "Predict the next BTCUSDT 5m candle, and later show my scoreboard."

| Tool | What it does |
|---|---|
| `test_rule` | Tests your own entry rule, older 80% and newest 20% shown apart |
| `backtest` | Walk-forward test of the built-in model against simple guesses |
| `predict` | Logs a next-candle call before the outcome is known |
| `scoreboard` | Settles logged calls and shows where they were right or wrong |

A rule is a list of conditions on one candle: `body`, `upper_wick`, `lower_wick`,
`previous_body`, `momentum_3`, `momentum_10`, `from_average`, `range_position`,
`relative_volume`, `volume_body`. A trade opens at the next candle's open and
closes at its close. Multi-candle holds, stop losses and slippage are not modelled.

## What we found (December 2026)

The built-in model (logistic regression) **does not make money**.

- About 51-52% of calls were right on BTCUSDT, AAPL and RELIANCE.NS.
- After a 0.2% round-trip fee, average results were negative in nearly every
  case. The exceptions were too small a sample to tell apart from luck.
- Trend and RSI, older candles, time of day and decision stumps did not improve
  it (`python3 improve.py`).
- Its probabilities were no better than a coin toss, so do not rely on the
  confidence figure.

The scoreboard says `NOT PROVEN` until there are 200 settled calls and profit
after fees stays above zero with its error margin. Even then it is only past
performance.

## Live paper record

A GitHub Actions workflow paper-trades BTCUSDT 1h and publishes every call on the
[`paper-results` branch](../../tree/paper-results), wins and losses alike, until
200 trades have settled. Each run lasts about 5.5 hours and starts the next one.
Hours missed or called too late are not counted.

## Command line

    python3 candle_ai.py backtest BTCUSDT 1h
    python3 candle_ai.py live BTCUSDT 1m --count 5

## Data and privacy

Crypto (symbols ending `USDT`) comes from Binance's public market data. Other
symbols come from Yahoo Finance's unofficial endpoint, which can change or stop
working. Check each provider's terms before relying on or redistributing data.

Logged calls stay on your computer in `~/.candle-ai/calls.jsonl`.

## Contributing

Run `python3 -m unittest`. A change to the model is welcome only if it helps on
markets and periods it was not tuned on; include the `improve.py` output.

MIT license.

#!/usr/bin/env python3
"""One round of paper trading: settle earlier calls, make the next one, write a summary.

Meant to be run on a schedule. Stops making calls after TARGET settled trades.
"""
import os

import server

SYMBOL, INTERVAL, TARGET = "BTCUSDT", "1h", 200


def main():
    report = server.scoreboard()  # settles earlier calls
    settled = sum("gross" in c for c in server.load())
    if settled < TARGET:
        print(server.predict(SYMBOL, INTERVAL))
        report = server.scoreboard()
    print(report)
    with open(os.path.join(os.path.dirname(server.LEDGER), "SUMMARY.md"), "w") as f:
        f.write("# Paper trading %s %s\n\nPretend money only. Not financial advice.\n\n```\n%s\n```\n"
                % (SYMBOL, INTERVAL, report))


if __name__ == "__main__":
    main()

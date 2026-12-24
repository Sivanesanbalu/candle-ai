"""Offline tests: settlement rules, the trading verdict and the MCP handshake."""
import unittest

import server

CANDLES = [(0, 10, 11, 9, 10, 1), (60, 10, 12, 10, 11, 1), (120, 11, 11, 11, 11, 1)]


def call(after, made, side="GREEN"):
    return {"symbol": "X", "interval": "1m", "after": after, "made": made,
            "call": side, "confidence": 0.6}


def settle(c):
    return server.settle([c], fetch=lambda *_: CANDLES)[0]


class SettleTest(unittest.TestCase):
    def test_right_and_wrong(self):
        self.assertEqual(settle(call(0, 61))["outcome"], "right")
        self.assertAlmostEqual(settle(call(0, 61, "RED"))["gross"], -10)

    def test_late_call_is_not_counted(self):
        self.assertEqual(settle(call(0, 100))["outcome"], "late")

    def test_flat_waiting_and_expired(self):
        self.assertEqual(settle(call(60, 121))["outcome"], "flat")
        self.assertNotIn("outcome", settle(call(120, 181)))
        self.assertEqual(settle(call(-120, -59))["outcome"], "expired")


class VerdictTest(unittest.TestCase):
    def test_needs_enough_calls_and_profit_after_fees(self):
        win = [{"gross": 1.0}, {"gross": 0.5}] * 100
        self.assertTrue(server.verdict(win, 0.2).startswith("POSITIVE"))
        self.assertTrue(server.verdict(win[:10], 0.2).startswith("NOT PROVEN"))
        self.assertTrue(server.verdict([{"gross": 0.1}] * 200, 0.2).startswith("NOT PROVEN"))


class RuleTest(unittest.TestCase):
    candles = [(i * 60, 10, 11, 9, 10.5, 1) for i in range(25)]

    def test_buy_and_sell_are_opposites(self):
        rule = [{"feature": "body", "op": ">", "value": 0}]
        buy = server.rule_trades(self.candles, rule, "buy")
        sell = server.rule_trades(self.candles, rule, "sell")
        self.assertEqual(len(buy), 5)
        self.assertAlmostEqual(buy[0][1], 5)
        self.assertAlmostEqual(sell[0][1], -5)

    def test_unknown_feature_is_refused(self):
        with self.assertRaises(ValueError):
            server.rule_trades(self.candles, [{"feature": "x", "op": ">", "value": 0}], "buy")


class ProtocolTest(unittest.TestCase):
    def test_lists_tools(self):
        names = [t["name"] for t in server.handle({"method": "tools/list"})["tools"]]
        self.assertEqual(names, ["predict", "scoreboard", "backtest", "test_rule"])

    def test_bad_input_is_an_error_result(self):
        reply = server.handle({"method": "tools/call", "params": {
            "name": "predict", "arguments": {"symbol": "a/b", "interval": "1m"}}})
        self.assertTrue(reply["isError"])


if __name__ == "__main__":
    unittest.main()

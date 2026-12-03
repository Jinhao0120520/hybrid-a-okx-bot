#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""單元測試：驗證合體版 A 實盤機器人的硬止損、開機對帳、以及 1,500 U 超額自動鎖利。"""
import os
import sys
import unittest
from unittest.mock import MagicMock
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybrid_a_bot as bot


def make_mock_ex(positions=None, pending_algos=None, free_usdt=1500.0):
    ex = MagicMock()
    ex.market.side_effect = lambda sym: {
        "BTC/USDT:USDT": {"id": "BTC-USDT-SWAP", "contractSize": 0.01, "limits": {"amount": {"min": 0.01}}},
        "SOL/USDT:USDT": {"id": "SOL-USDT-SWAP", "contractSize": 1.0, "limits": {"amount": {"min": 0.01}}},
        "DOGE/USDT:USDT": {"id": "DOGE-USDT-SWAP", "contractSize": 1000.0, "limits": {"amount": {"min": 0.01}}},
        "PEPE/USDT:USDT": {"id": "PEPE-USDT-SWAP", "contractSize": 10000000.0, "limits": {"amount": {"min": 0.1}}},
    }[sym]
    ex.amount_to_precision.side_effect = lambda sym, amt: round(float(amt), 2)
    ex.price_to_precision.side_effect = lambda sym, px: round(float(px), 4)
    ex.fetch_positions.return_value = positions or []
    ex.private_get_trade_orders_algo_pending.return_value = {"data": pending_algos or []}
    ex.private_post_trade_order_algo.return_value = {"data": [{"sCode": "0", "algoId": "algo_123"}]}
    ex.fetch_balance.return_value = {"USDT": {"free": free_usdt, "total": free_usdt}}
    return ex


class TestHybridABot(unittest.TestCase):
    def setUp(self):
        self.dfs = {
            s: pd.DataFrame({"close": [100.0], "atr": [2.0]})
            for s in bot.COINS
        }
        # Patch save_state so tests don't touch real state file
        self._orig_save = bot.save_state
        bot.save_state = MagicMock()

    def tearDown(self):
        bot.save_state = self._orig_save

    def test_place_exchange_sl_sends_conditional_reduce_only(self):
        ex = make_mock_ex()
        sl_id, tp_id = bot.place_exchange_sl(ex, "BTC/USDT:USDT", "sell", 1.5, 95000.0, tp_price=105000.0)
        self.assertEqual(sl_id, "algo_123")
        self.assertEqual(tp_id, "algo_123")
        calls = ex.private_post_trade_order_algo.call_args_list
        self.assertEqual(len(calls), 2)
        sl_payload = calls[0].args[0]
        self.assertEqual(sl_payload["ordType"], "conditional")
        self.assertEqual(sl_payload["tdMode"], "isolated")
        self.assertTrue(sl_payload["reduceOnly"])
        self.assertEqual(sl_payload["slTriggerPx"], "95000.0")

    def test_reconcile_recovers_missing_local_position_and_places_sl(self):
        ex = make_mock_ex(
            positions=[{
                "symbol": "BTC/USDT:USDT",
                "side": "long",
                "contracts": 2.0,
                "entryPrice": 90000.0,
                "initialMargin": 360.0,
                "notional": 1800.0,
            }],
            pending_algos=[],
        )
        state = {"positions": {s: None for s in bot.COINS}, "last_bar_ts": 0, "total_swept_u": 0.0}
        new_state = bot.reconcile_with_exchange(ex, state, self.dfs)
        btc_p = new_state["positions"]["BTC"]
        self.assertIsNotNone(btc_p)
        self.assertEqual(btc_p["side"], "LONG")
        self.assertEqual(btc_p["contracts"], 2.0)
        self.assertEqual(btc_p["sl_algo_id"], "algo_123")
        ex.private_post_trade_order_algo.assert_called_once()

    def test_reconcile_clears_closed_position_when_okx_flat(self):
        ex = make_mock_ex(positions=[], pending_algos=[{"algoId": "orphan_1"}])
        state = {
            "positions": {
                "BTC": {"side": "LONG", "contracts": 1.0, "entry": 90000.0, "sl": 88000.0},
                "SOL": None, "DOGE": None, "PEPE": None,
            },
            "last_bar_ts": 0, "total_swept_u": 0.0,
        }
        new_state = bot.reconcile_with_exchange(ex, state, self.dfs)
        self.assertIsNone(new_state["positions"]["BTC"])
        ex.private_post_trade_cancel_algos.assert_called_once()

    def test_reconcile_restores_missing_sl_for_existing_position(self):
        ex = make_mock_ex(
            positions=[{"symbol": "SOL/USDT:USDT", "side": "short", "contracts": 5.0, "entryPrice": 200.0}],
            pending_algos=[],
        )
        state = {
            "positions": {
                "BTC": None,
                "SOL": {"side": "SHORT", "contracts": 5.0, "entry": 200.0, "sl": 210.0, "tp": None, "sl_algo_id": "old"},
                "DOGE": None, "PEPE": None,
            },
            "last_bar_ts": 0, "total_swept_u": 0.0,
        }
        new_state = bot.reconcile_with_exchange(ex, state, self.dfs)
        self.assertEqual(new_state["positions"]["SOL"]["sl_algo_id"], "algo_123")
        ex.private_post_trade_order_algo.assert_called_once()

    def test_sweep_excess_profit_when_flat(self):
        ex = make_mock_ex(free_usdt=1642.35)
        state = {"positions": {s: None for s in bot.COINS}, "total_swept_u": 0.0}
        bot.sweep_excess_profit(ex, state, pool_cap_u=1500.0, auto_earn=True, is_demo=False)
        ex.transfer.assert_called_once_with("USDT", 142.35, "trading", "funding")
        ex.private_post_finance_savings_purchase_redempt.assert_called_once()
        self.assertAlmostEqual(state["total_swept_u"], 142.35)

    def test_no_sweep_when_position_open_if_flat_only(self):
        ex = make_mock_ex(free_usdt=1800.0)
        state = {"positions": {"BTC": {"side": "LONG", "margin": 200.0}, "SOL": None, "DOGE": None, "PEPE": None}, "total_swept_u": 0.0}
        bot.sweep_excess_profit(ex, state, pool_cap_u=1500.0, auto_earn=True, is_demo=False, sweep_only_when_flat=True)
        ex.transfer.assert_not_called()

    def test_sweep_idle_excess_when_position_open_default(self):
        # 200 locked + 1450 free = 1650 total > 1500 cap -> should sweep 150.00 U idle excess
        ex = make_mock_ex(free_usdt=1450.0)
        state = {"positions": {"BTC": {"side": "LONG", "margin": 200.0}, "SOL": None, "DOGE": None, "PEPE": None}, "total_swept_u": 0.0}
        bot.sweep_excess_profit(ex, state, pool_cap_u=1500.0, auto_earn=True, is_demo=False, sweep_only_when_flat=False)
        ex.transfer.assert_called_once_with("USDT", 150.0, "trading", "funding")

    def test_reconcile_promotes_pending_to_open(self):
        ex = make_mock_ex(
            positions=[{"symbol": "BTC/USDT:USDT", "side": "long", "contracts": 1.0, "entryPrice": 91000.0}],
            pending_algos=[{"algoId": "algo_ok", "slTriggerPx": "89000"}],
        )
        state = {
            "positions": {
                "BTC": {"status": "PENDING", "side": "LONG", "kind": "TREND", "contracts": 1.0, "entry": 90950.0, "sl": 89000.0, "tm": bot.TRAILING_ATR_MULT},
                "SOL": None, "DOGE": None, "PEPE": None,
            },
            "last_bar_ts": 0, "total_swept_u": 0.0,
        }
        new_state = bot.reconcile_with_exchange(ex, state, self.dfs)
        self.assertEqual(new_state["positions"]["BTC"]["status"], "OPEN")
        self.assertEqual(new_state["positions"]["BTC"]["entry"], 91000.0)

    def test_sanitize_msg_redacts_secrets(self):
        os.environ["OKX_SECRET"] = "super_secret_token_999"
        try:
            cleaned = bot._sanitize_msg("Error with key super_secret_token_999 failed")
            self.assertNotIn("super_secret_token_999", cleaned)
            self.assertIn("***REDACTED***", cleaned)
        finally:
            os.environ.pop("OKX_SECRET", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)

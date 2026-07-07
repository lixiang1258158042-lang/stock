import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from hot_track import HotTrackSelector
from market_gate import MarketGate
from utils import calculate_indicators, calculate_position_size
from value_track import ValueTrackSelector
from evaluation import audit_stock_signal, evaluate_signal_accuracy
from quick_backtest import evaluate_one_stock, to_tencent_symbol


def make_hot_frame(end="2026-07-06", industry="TECH"):
    dates = pd.bdate_range(end=end, periods=140)
    rows = []
    price = 10.0
    for i, date in enumerate(dates):
        price += 0.04
        volume = 1_000_000
        if i == len(dates) - 1:
            price *= 1.04
            volume = 2_000_000
        rows.append(
            {
                "date": date,
                "open": price * 0.98,
                "high": price * 1.01,
                "low": price * 0.97,
                "close": price,
                "volume": volume,
                "amount": price * volume * 100,
                "industry": industry,
            }
        )
    return calculate_indicators(pd.DataFrame(rows))


def make_value_frame(end="2026-07-01"):
    dates = pd.bdate_range(end=end, periods=260)
    rows = []
    for i, date in enumerate(dates):
        if i < 190:
            price = 34 - i * 0.04
        else:
            price = 18 + (i - 190) * 0.04
        rows.append(
            {
                "date": date,
                "open": price * 0.99,
                "high": price * 1.01,
                "low": price * 0.98,
                "close": price,
                "volume": 2_000_000,
                "amount": 60_000_000,
            }
        )
    return calculate_indicators(pd.DataFrame(rows))


class DualTrackSystemTest(unittest.TestCase):
    def test_market_gate_uses_ma20_width(self):
        hot = make_hot_frame()
        cold = hot.copy()
        cold.loc[cold.index[-1], "close"] = cold.loc[cold.index[-1], "ma20"] * 0.9
        gate = MarketGate({"sh.600000": hot, "sh.600001": cold}, threshold_hot=0.6, threshold_cold=0.3)
        self.assertEqual(gate.get_environment(hot.index[-1]), "WARM")

    def test_hot_track_generates_top_signal(self):
        df = make_hot_frame()
        selector = HotTrackSelector({"sh.600000": df}, {"hot_fund": 45000, "total_capital": 50000})
        signals = selector.generate_signals(df.index[-1], "HOT")
        self.assertEqual(len(signals), 1)
        self.assertEqual(signals[0]["track"], "hot")
        self.assertTrue(signals[0]["is_top"])
        self.assertGreaterEqual(signals[0]["signal_score"], 85)

    def test_value_track_scans_monthly_only(self):
        df = make_value_frame()
        selector = ValueTrackSelector({"sh.600000": df}, {"total_capital": 50000, "fund": 5000})
        self.assertEqual(selector.generate_signals(pd.Timestamp("2026-07-02"), "HOT"), [])
        signals = selector.generate_signals(pd.Timestamp("2026-07-01"), "HOT")
        self.assertLessEqual(len(signals), 2)
        if signals:
            self.assertEqual(signals[0]["track"], "value")

    def test_position_size_is_lot_aligned(self):
        size = calculate_position_size(price=10, atr=0.5, total_capital=50000, max_amount=8100)
        self.assertEqual(size.shares % 100, 0)
        self.assertLessEqual(size.amount, 8100)

    def test_evaluation_reports_bad_signal_metrics(self):
        df = make_hot_frame()
        data = {"sz.002709": df}
        config = {
            "funds": {"total": 50000, "hot_track": 45000, "value_track": 5000},
            "market_gate": {"hot_threshold": 0.6, "cold_threshold": 0.3},
            "hot_track": {},
            "value_track": {},
            "cost": {"lot_size": 100},
        }
        report = evaluate_signal_accuracy(data, str(df.index[-5].date()), str(df.index[-1].date()), config, horizon=3)
        self.assertIn("signals", report)

    def test_audit_stock_signal_resolves_suffix_code(self):
        df = make_hot_frame()
        data = {"sz.002709": df}
        config = {
            "funds": {"total": 50000, "hot_track": 45000, "value_track": 5000},
            "market_gate": {"hot_threshold": 0.6, "cold_threshold": 0.3},
            "hot_track": {},
            "value_track": {},
            "cost": {"lot_size": 100},
        }
        audit = audit_stock_signal(data, "002709", str(df.index[-1].date()), config, horizon=3)
        self.assertTrue(audit["found"])
        self.assertEqual(audit["code"], "sz.002709")

    def test_quick_backtest_symbol_normalization(self):
        self.assertEqual(to_tencent_symbol("sz.000977"), "sz000977")
        self.assertEqual(to_tencent_symbol("600276"), "sh600276")
        self.assertEqual(to_tencent_symbol("002156"), "sz002156")

    def test_quick_backtest_evaluates_hot_signal(self):
        df = make_hot_frame()
        frame = df.reset_index().rename(columns={"index": "date"})
        frame["pct_chg"] = frame["close"].pct_change().fillna(0) * 100
        frame["turnover"] = 8
        signals = evaluate_one_stock(frame, "sz.002709", "test", horizon=3)
        self.assertTrue(signals)
        self.assertEqual(signals[-1].code, "sz.002709")


if __name__ == "__main__":
    unittest.main()

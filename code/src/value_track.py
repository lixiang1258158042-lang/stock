from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

try:
    from .utils import calculate_position_size, code_market_allowed_for_value, row_at, safe_ratio
except ImportError:  # pragma: no cover - script execution fallback
    from utils import calculate_position_size, code_market_allowed_for_value, row_at, safe_ratio


class ValueTrackSelector:
    def __init__(self, data: dict[str, pd.DataFrame], config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.data = data
        self.total_capital = float(cfg.get("total_capital", 50000))
        self.fund = float(cfg.get("fund", 5000))
        self.min_bars = int(cfg.get("min_bars", 120))
        self.price_min = float(cfg.get("price_min", 3))
        self.price_max = float(cfg.get("price_max", 80))
        self.min_amount_20d = float(cfg.get("min_amount_20d", 25_000_000))
        self.min_ret_60d = float(cfg.get("min_ret_60d", -18))
        self.ma60_distance = float(cfg.get("ma60_distance", 0.86))
        self.amount_stability = float(cfg.get("amount_stability", 0.65))
        self.min_score = float(cfg.get("min_score", 65))
        self.max_stocks = int(cfg.get("max_holdings", cfg.get("max_stocks", 2)))
        self.max_position_amount = float(cfg.get("max_position_amount", 2500))
        self.lot_size = int(cfg.get("lot_size", 100))
        self.first_trade_days = self._first_trade_days_by_month()

    def generate_signals(self, date: Any, env: str) -> list[dict[str, Any]]:
        ts = pd.Timestamp(date)
        if ts not in self.first_trade_days or env == "COLD":
            return []

        candidates = []
        for code, df in self.data.items():
            stock = self._get_snapshot(code, df, ts)
            if stock is None or not self._pass_filter(stock):
                continue
            result = self._calc_total_score(stock)
            if not result["passed"]:
                continue
            amount = min(self.max_position_amount, self._calc_atr_amount(stock))
            if amount < stock["close"] * self.lot_size:
                continue
            candidates.append(
                {
                    "code": code,
                    "track": "value",
                    "total_score": round(result["total_score"], 2),
                    "legacy_rank": round(result["legacy_rank"], 2),
                    "price": float(stock["close"]),
                    "atr": float(stock["atr"]),
                    "allocated_amount": round(amount, 2),
                    "reason": "LEGACY_REPAIR_SIGNAL",
                }
            )

        candidates.sort(key=lambda item: -item["legacy_rank"])
        return candidates[: self.max_stocks]

    def _get_snapshot(self, code: str, df: pd.DataFrame, date: Any) -> dict[str, Any] | None:
        if not code_market_allowed_for_value(code):
            return None
        row = row_at(df, date)
        if row is None:
            return None
        bars = int((df.index <= pd.Timestamp(date)).sum())
        return {
            "code": code,
            "bars": bars,
            "close": float(row["close"]),
            "atr": float(row.get("atr", 0.0)),
            "ma20": float(row.get("ma20", np.nan)),
            "ma60": float(row.get("ma60", np.nan)),
            "avg_amount_20d": float(row.get("avg_amount_20d", 0.0)),
            "avg_amount_60d": float(row.get("avg_amount_60d", 0.0)),
            "ret_60d": float(row.get("ret_60d", 0.0)),
            "price_pct_250d": float(row.get("price_pct_250d", 1.0)),
            "low_20d": float(row.get("low_20d", row["low"])),
            "low_60d": float(row.get("low_60d", row["low"])),
            "volume": float(row["volume"]),
            "avg_volume_20d": float(row.get("avg_volume_20d", 0.0)),
        }

    def _pass_filter(self, stock: dict[str, Any]) -> bool:
        if stock["bars"] < self.min_bars:
            return False
        if not (self.price_min <= stock["close"] <= self.price_max):
            return False
        if stock["avg_amount_20d"] < self.min_amount_20d:
            return False
        if stock["ret_60d"] < self.min_ret_60d:
            return False
        if safe_ratio(stock["close"], stock["ma60"], default=0.0) < self.ma60_distance:
            return False
        if safe_ratio(stock["avg_amount_20d"], stock["avg_amount_60d"], default=0.0) < self.amount_stability:
            return False
        return True

    def _calc_total_score(self, stock: dict[str, Any]) -> dict[str, float | bool]:
        low_price_score = (1 - min(max(stock["price_pct_250d"], 0.0), 1.0)) * 30
        liquidity_score = min(safe_ratio(stock["avg_amount_20d"], self.min_amount_20d, default=0.0), 2.0) / 2.0 * 20
        stability_score = min(safe_ratio(stock["avg_amount_20d"], stock["avg_amount_60d"], default=0.0), 1.2) / 1.2 * 15
        repair_score = 0.0
        if stock["close"] > stock["ma20"]:
            repair_score += 15
        if stock["close"] > stock["ma60"] * self.ma60_distance:
            repair_score += 10
        if stock["close"] > stock["low_60d"] * 1.05:
            repair_score += 10

        total = low_price_score + liquidity_score + stability_score + repair_score
        legacy_rank = total + max(stock["ret_60d"], -30) * 0.2
        return {"passed": total >= self.min_score, "total_score": total, "legacy_rank": legacy_rank}

    def _calc_atr_amount(self, stock: dict[str, Any]) -> float:
        size = calculate_position_size(
            stock["close"],
            stock["atr"],
            self.total_capital,
            self.max_position_amount,
            self.lot_size,
        )
        return size.amount

    def _first_trade_days_by_month(self) -> set[pd.Timestamp]:
        dates = sorted(set().union(*(set(df.index) for df in self.data.values())))
        first_by_month: dict[pd.Period, pd.Timestamp] = {}
        for ts in dates:
            period = pd.Timestamp(ts).to_period("M")
            first_by_month.setdefault(period, pd.Timestamp(ts))
        return set(first_by_month.values())

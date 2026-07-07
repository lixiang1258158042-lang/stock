from __future__ import annotations

from typing import Any

import pandas as pd

try:
    from .utils import row_at
except ImportError:  # pragma: no cover - script execution fallback
    from utils import row_at


class ExitManager:
    def __init__(self, broker: Any, data: dict[str, pd.DataFrame], config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.broker = broker
        self.data = data
        self.hot_cfg = cfg.get("hot", {})
        self.value_cfg = cfg.get("value", {})
        self.account_drawdown = float(cfg.get("account_drawdown", 0.06))

    def check_exits(self, date: Any) -> list[dict[str, Any]]:
        sell_orders = []
        holdings = list(self.broker.get_positions())
        account_value = float(self.broker.get_value())
        peak_value = float(self.broker.get_peak_value())

        if peak_value > 0 and (peak_value - account_value) / peak_value >= self.account_drawdown:
            sell_orders.extend(self._handle_drawdown(holdings))

        for holding in holdings:
            df = self.data.get(holding["code"])
            if df is None:
                continue
            row = row_at(df, date)
            if row is None:
                continue
            price = float(row["close"])
            if holding.get("track") == "hot":
                reason = self._check_hot_exit(holding, price, df, date)
            elif holding.get("track") == "value":
                reason = self._check_value_exit(holding, price, df, date)
            else:
                reason = None
            if reason:
                sell_orders.append({"code": holding["code"], "reason": reason, "size": holding.get("size", 0)})
        return sell_orders

    def _check_hot_exit(self, holding: dict[str, Any], price: float, data: pd.DataFrame, date: Any) -> str | None:
        hard_stop = float(self.hot_cfg.get("hard_stop", 0.08))
        chandelier_atr = float(self.hot_cfg.get("chandelier_atr", 3))
        if price <= holding["entry_price"] * (1 - hard_stop):
            return "TREND_HARD_STOP_8%"
        peak_price = max(float(holding.get("peak_price", holding["entry_price"])), price)
        if price <= peak_price - chandelier_atr * float(holding.get("atr", 0.0)):
            return "TREND_CHANDELIER_3ATR"
        if self._below_ma_for_days(data, date, "ma10", int(self.hot_cfg.get("ma10_days", 3))):
            row = row_at(data, date)
            atr = max(float(row.get("atr", holding.get("atr", 0.0))), 1e-9)
            exit_ref = float(holding.get("exit_ma10_price", row.get("ma10", price)))
            if (exit_ref - price) / atr > float(self.hot_cfg.get("ma10_atr", 0.5)):
                return "TREND_MA10_3D_0.5ATR_EXIT"
        return None

    def _check_value_exit(self, holding: dict[str, Any], price: float, data: pd.DataFrame, date: Any) -> str | None:
        if self._below_ma_for_days(data, date, "ma60", int(self.value_cfg.get("ma60_days", 3))):
            return "VALUE_LOGIC_BREAK_MA60_3D"
        if float(holding.get("max_pnl", 0.0)) >= float(self.value_cfg.get("repair_pnl", 0.12)) and self._below_ma_for_days(data, date, "ma10", 1):
            return "VALUE_REPAIR_EXIT_MA10_DIVERGENCE"
        return None

    def _below_ma_for_days(self, data: pd.DataFrame, date: Any, ma_col: str, days: int) -> bool:
        ts = pd.Timestamp(date)
        frame = data.loc[data.index <= ts].tail(days)
        if len(frame) < days or ma_col not in frame:
            return False
        return bool((frame["close"] < frame[ma_col]).all())

    def _handle_drawdown(self, holdings: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sorted_holdings = sorted(
            holdings,
            key=lambda h: (
                bool(h.get("is_top", False)),
                h.get("signal_score", 0),
                h.get("pnl", 0),
            ),
        )
        return [
            {"code": holding["code"], "reason": "ACCOUNT_DD_REDUCE_LOW_SCORE_FIRST", "size": holding.get("size", 0)}
            for holding in sorted_holdings[:1]
        ]

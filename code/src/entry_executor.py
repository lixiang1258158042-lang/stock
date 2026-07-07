from __future__ import annotations

from typing import Any

try:
    from .utils import calculate_position_size
except ImportError:  # pragma: no cover - script execution fallback
    from utils import calculate_position_size


class EntryExecutor:
    def __init__(self, broker: Any, total_capital: float = 50000, lot_size: int = 100) -> None:
        self.broker = broker
        self.total_capital = total_capital
        self.lot_size = lot_size

    def execute_signals(self, hot_signals: list[dict[str, Any]], value_signals: list[dict[str, Any]], date: str) -> list[dict[str, Any]]:
        orders = []
        current_holdings = list(self.broker.get_positions())

        for signal in hot_signals:
            if len([h for h in current_holdings if h.get("track") == "hot"]) >= 2:
                break
            if self._can_enter(signal, current_holdings):
                order = self._buy(signal, date)
                if order:
                    orders.append(order)
                    current_holdings.append({**signal, "size": order["size"], "entry_price": signal["price"]})

        for signal in value_signals:
            if len([h for h in current_holdings if h.get("track") == "value"]) >= 2:
                break
            if self._can_enter(signal, current_holdings):
                order = self._buy(signal, date)
                if order:
                    orders.append(order)
                    current_holdings.append({**signal, "size": order["size"], "entry_price": signal["price"]})
        return orders

    def _buy(self, signal: dict[str, Any], date: str) -> dict[str, Any] | None:
        size = calculate_position_size(
            signal["price"],
            signal.get("atr", signal["price"] * 0.03),
            self.total_capital,
            signal["allocated_amount"],
            self.lot_size,
        )
        if size.shares <= 0:
            return None
        self.broker.buy(signal["code"], size=size.shares)
        return {"date": date, "code": signal["code"], "track": signal.get("track"), "size": size.shares, "amount": size.amount}

    def _can_enter(self, signal: dict[str, Any], holdings: list[dict[str, Any]]) -> bool:
        if any(h.get("code") == signal.get("code") for h in holdings):
            return False
        hot_holdings = [h for h in holdings if h.get("track") == "hot"]
        if signal.get("track") == "hot" and len(hot_holdings) == 1:
            return check_second_position(signal, hot_holdings[0])
        return True


def check_second_position(stock: dict[str, Any], primary_holding: dict[str, Any]) -> bool:
    entry_price = primary_holding.get("entry_price", primary_holding.get("price", 0))
    current_price = primary_holding.get("current_price", primary_holding.get("price", entry_price))
    pnl = (current_price - entry_price) / entry_price if entry_price else 0.0
    if pnl < 0.05 and primary_holding.get("bars_held", 0) < 20:
        return False
    if stock.get("industry") == primary_holding.get("industry"):
        return False

    confirm_count = 0
    if stock.get("ma20_slope", 0) > 0 and stock.get("price", stock.get("close", 0)) > stock.get("ma20", 0):
        confirm_count += 1
    if stock.get("ret_5d", 0) > 3 and stock.get("volume", 0) > stock.get("avg_volume_20d", 0):
        confirm_count += 1
    if stock.get("industry_rank_5d", 1) <= 0.2:
        confirm_count += 1
    if stock.get("amount_rank", 9999) <= 200:
        confirm_count += 1
    if confirm_count < 2:
        return False
    return bool(stock.get("is_top") or stock.get("signal_score", 0) >= 80)

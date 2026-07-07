from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

try:
    from .hot_track import HotTrackSelector
    from .market_gate import MarketGate
    from .value_track import ValueTrackSelector
except ImportError:  # pragma: no cover - script execution fallback
    from hot_track import HotTrackSelector
    from market_gate import MarketGate
    from value_track import ValueTrackSelector


def setup_cerebro(data: dict[str, pd.DataFrame], hot_fund: float, value_fund: float):
    try:
        import backtrader as bt
    except ImportError as exc:
        raise RuntimeError("backtrader is not installed. Install requirements.txt first.") from exc

    cerebro = bt.Cerebro()
    cerebro.broker.setcash(hot_fund + value_fund)
    cerebro.broker.setcommission(commission=0.0003)
    cerebro.broker.set_slippage_perc(perc=0.001)
    for code, df in data.items():
        feed = bt.feeds.PandasData(dataname=df)
        cerebro.adddata(feed, name=code)
    return cerebro


@dataclass
class SimplePosition:
    code: str
    track: str
    entry_date: pd.Timestamp
    entry_price: float
    shares: int
    signal_score: float = 0.0
    is_top: bool = False
    peak_price: float = 0.0


@dataclass
class SimpleBacktestBroker:
    cash: float
    commission: float = 0.0003
    stamp_duty: float = 0.0005
    slippage: float = 0.001
    positions: dict[str, SimplePosition] = field(default_factory=dict)
    trade_log: list[dict[str, Any]] = field(default_factory=list)

    def buy(self, signal: dict[str, Any], date: pd.Timestamp) -> None:
        code = signal["code"]
        if code in self.positions:
            return
        price = float(signal["price"]) * (1 + self.slippage)
        shares = int(signal["allocated_amount"] / price / 100) * 100
        cost = shares * price * (1 + self.commission)
        if shares <= 0 or cost > self.cash:
            return
        self.cash -= cost
        self.positions[code] = SimplePosition(
            code=code,
            track=signal.get("track", "hot"),
            entry_date=date,
            entry_price=price,
            shares=shares,
            signal_score=float(signal.get("signal_score", signal.get("total_score", 0.0))),
            is_top=bool(signal.get("is_top", False)),
            peak_price=price,
        )

    def sell(self, code: str, price: float, date: pd.Timestamp, reason: str) -> None:
        position = self.positions.pop(code, None)
        if position is None:
            return
        exec_price = float(price) * (1 - self.slippage)
        proceeds = position.shares * exec_price * (1 - self.commission - self.stamp_duty)
        self.cash += proceeds
        pnl = proceeds - position.shares * position.entry_price
        self.trade_log.append(
            {
                "code": code,
                "track": position.track,
                "entry_date": position.entry_date.strftime("%Y-%m-%d"),
                "exit_date": date.strftime("%Y-%m-%d"),
                "entry_price": round(position.entry_price, 4),
                "exit_price": round(exec_price, 4),
                "shares": position.shares,
                "pnl": round(pnl, 2),
                "pnl_pct": round(pnl / (position.shares * position.entry_price) * 100, 2),
                "exit_reason": reason,
                "signal_score": position.signal_score,
                "is_top": position.is_top,
            }
        )

    def value(self, data: dict[str, pd.DataFrame], date: pd.Timestamp) -> float:
        total = self.cash
        for position in self.positions.values():
            df = data[position.code]
            price = float(df.loc[date, "close"]) if date in df.index else position.entry_price
            position.peak_price = max(position.peak_price, price)
            total += position.shares * price
        return total


def run_backtest(
    data: dict[str, pd.DataFrame],
    start: str,
    end: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    funds = config.get("funds", {})
    costs = config.get("cost", {})
    total = float(funds.get("total", 50000))
    broker = SimpleBacktestBroker(
        cash=total,
        commission=float(costs.get("commission", 0.0003)),
        stamp_duty=float(costs.get("stamp_duty", 0.0005)),
        slippage=float(costs.get("slippage", 0.001)),
    )

    hot_cfg = dict(config.get("hot_track", {}), hot_fund=funds.get("hot_track", 45000), total_capital=total, lot_size=costs.get("lot_size", 100))
    value_cfg = dict(config.get("value_track", {}), fund=funds.get("value_track", 5000), total_capital=total, lot_size=costs.get("lot_size", 100))
    gate_cfg = config.get("market_gate", {})
    gate = MarketGate(data, gate_cfg.get("hot_threshold", 0.60), gate_cfg.get("cold_threshold", 0.30))
    hot_selector = HotTrackSelector(data, hot_cfg)
    value_selector = ValueTrackSelector(data, value_cfg)

    dates = _common_dates(data, start, end)
    peak = total
    values = []
    for date in dates:
        env = gate.get_environment(date)
        _simple_exit_positions(broker, data, date, config)
        for signal in hot_selector.generate_signals(date, env):
            if len([p for p in broker.positions.values() if p.track == "hot"]) < 2:
                broker.buy(signal, date)
        for signal in value_selector.generate_signals(date, env):
            if len([p for p in broker.positions.values() if p.track == "value"]) < 2:
                broker.buy(signal, date)
        value = broker.value(data, date)
        peak = max(peak, value)
        values.append(value)
        if peak > 0 and (peak - value) / peak >= float(config.get("exit_rules", {}).get("account_drawdown", 0.06)):
            weakest = sorted(broker.positions.values(), key=lambda p: (p.is_top, p.signal_score))[0:1]
            for pos in weakest:
                broker.sell(pos.code, data[pos.code].loc[date, "close"], date, "ACCOUNT_DD_REDUCE_LOW_SCORE_FIRST")

    final_value = values[-1] if values else total
    max_dd = _max_drawdown(values)
    return {
        "window": "custom",
        "start_date": start,
        "end_date": end,
        "initial_capital": total,
        "final_value": round(final_value, 2),
        "total_return": round((final_value / total - 1) * 100, 2),
        "max_drawdown": round(max_dd * 100, 2),
        "trade_log": broker.trade_log,
    }


def _common_dates(data: dict[str, pd.DataFrame], start: str, end: str) -> list[pd.Timestamp]:
    all_dates = sorted(set().union(*(set(df.index) for df in data.values())))
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    return [d for d in all_dates if start_ts <= d <= end_ts]


def _simple_exit_positions(broker: SimpleBacktestBroker, data: dict[str, pd.DataFrame], date: pd.Timestamp, config: dict[str, Any]) -> None:
    hot_exit = config.get("exit_rules", {}).get("hot", {})
    value_exit = config.get("exit_rules", {}).get("value", {})
    for pos in list(broker.positions.values()):
        df = data[pos.code]
        if date not in df.index:
            continue
        row = df.loc[date]
        price = float(row["close"])
        pos.peak_price = max(pos.peak_price, price)
        if pos.track == "hot":
            if price <= pos.entry_price * (1 - float(hot_exit.get("hard_stop", 0.08))):
                broker.sell(pos.code, price, date, "TREND_HARD_STOP_8%")
            elif price <= pos.peak_price - float(hot_exit.get("chandelier_atr", 3)) * float(row.get("atr", 0.0)):
                broker.sell(pos.code, price, date, "TREND_CHANDELIER_3ATR")
        elif pos.track == "value":
            recent = df.loc[df.index <= date].tail(int(value_exit.get("ma60_days", 3)))
            if len(recent) == int(value_exit.get("ma60_days", 3)) and (recent["close"] < recent["ma60"]).all():
                broker.sell(pos.code, price, date, "VALUE_LOGIC_BREAK_MA60_3D")


def _max_drawdown(values: list[float]) -> float:
    peak = 0.0
    max_dd = 0.0
    for value in values:
        peak = max(peak, value)
        if peak:
            max_dd = max(max_dd, (peak - value) / peak)
    return max_dd

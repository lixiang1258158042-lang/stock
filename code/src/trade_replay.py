from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .data_loader import load_all_stocks
    from .hot_track import HotTrackSelector
    from .main import load_config
    from .market_gate import MarketGate
    from .utils import calculate_position_size
    from .value_track import ValueTrackSelector
except ImportError:  # pragma: no cover - script execution fallback
    from data_loader import load_all_stocks
    from hot_track import HotTrackSelector
    from main import load_config
    from market_gate import MarketGate
    from utils import calculate_position_size
    from value_track import ValueTrackSelector


@dataclass
class SimulatedTrade:
    code: str
    track: str
    signal_date: str
    entry_date: str
    exit_date: str
    signal_price: float
    entry_price: float
    exit_price: float
    shares: int
    pnl: float
    pnl_pct: float
    max_drawdown_pct: float
    max_runup_pct: float
    holding_days: int
    exit_reason: str
    signal_score: float
    is_top: bool


def run_trade_replay(
    data: dict[str, pd.DataFrame],
    start: str,
    end: str,
    config: dict[str, Any],
    horizon: int = 20,
    entry_wait_days: int = 3,
) -> dict[str, Any]:
    selectors = build_selectors(data, config)
    dates = common_dates(data, start, end)
    trades: list[SimulatedTrade] = []
    missed_entries = 0
    raw_signals = 0

    for signal_date in dates:
        env = selectors["gate"].get_environment(signal_date)
        signals = selectors["hot"].generate_signals(signal_date, env)
        signals.extend(selectors["value"].generate_signals(signal_date, env))
        for signal in signals:
            raw_signals += 1
            trade = simulate_one_signal(data, signal, signal_date, config, horizon, entry_wait_days)
            if trade is None:
                missed_entries += 1
            else:
                trades.append(trade)

    return summarize_trades(trades, raw_signals, missed_entries, start, end, horizon, entry_wait_days)


def simulate_one_signal(
    data: dict[str, pd.DataFrame],
    signal: dict[str, Any],
    signal_date: pd.Timestamp,
    config: dict[str, Any],
    horizon: int,
    entry_wait_days: int,
) -> SimulatedTrade | None:
    code = signal["code"]
    df = data.get(code)
    if df is None or signal_date not in df.index:
        return None

    loc = int(df.index.get_loc(signal_date))
    signal_price = float(signal.get("price", df.iloc[loc]["close"]))
    atr = float(signal.get("atr", df.iloc[loc].get("atr", 0.0)))
    plan = build_trade_plan(signal, signal_price, atr, config)
    entry = find_entry(df, loc, plan["buy_low"], plan["buy_high"], entry_wait_days, config)
    if entry is None:
        return None

    entry_idx, entry_price = entry
    shares = calc_shares(signal, entry_price, atr, config)
    if shares <= 0:
        return None

    exit_idx, exit_price, exit_reason = find_exit(df, entry_idx, entry_price, plan, signal.get("track", "hot"), horizon, config)
    trade_window = df.iloc[entry_idx : exit_idx + 1]
    lows = trade_window["low"].astype(float)
    highs = trade_window["high"].astype(float)
    max_drawdown = float((lows.min() / entry_price - 1) * 100)
    max_runup = float((highs.max() / entry_price - 1) * 100)
    net_entry = entry_price * (1 + float(config.get("cost", {}).get("slippage", 0.001)))
    net_exit = exit_price * (1 - float(config.get("cost", {}).get("slippage", 0.001)))
    sell_cost = float(config.get("cost", {}).get("commission", 0.0003)) + float(config.get("cost", {}).get("stamp_duty", 0.0005))
    buy_cost = float(config.get("cost", {}).get("commission", 0.0003))
    total_cost = shares * net_entry * (1 + buy_cost)
    proceeds = shares * net_exit * (1 - sell_cost)
    pnl = proceeds - total_cost
    pnl_pct = pnl / total_cost * 100 if total_cost else 0.0

    return SimulatedTrade(
        code=code,
        track=signal.get("track", "hot"),
        signal_date=signal_date.strftime("%Y-%m-%d"),
        entry_date=df.index[entry_idx].strftime("%Y-%m-%d"),
        exit_date=df.index[exit_idx].strftime("%Y-%m-%d"),
        signal_price=round(signal_price, 4),
        entry_price=round(entry_price, 4),
        exit_price=round(exit_price, 4),
        shares=shares,
        pnl=round(pnl, 2),
        pnl_pct=round(pnl_pct, 2),
        max_drawdown_pct=round(max_drawdown, 2),
        max_runup_pct=round(max_runup, 2),
        holding_days=exit_idx - entry_idx + 1,
        exit_reason=exit_reason,
        signal_score=float(signal.get("signal_score", signal.get("total_score", 0.0)) or 0.0),
        is_top=bool(signal.get("is_top", False)),
    )


def build_trade_plan(signal: dict[str, Any], price: float, atr: float, config: dict[str, Any]) -> dict[str, float]:
    track = signal.get("track", "hot")
    if track == "value":
        buy_low = price * 0.98
        buy_high = price * 1.01
        stop = max(price * 0.90, price - 3 * atr) if atr > 0 else price * 0.90
        target_1 = price * 1.10
        target_2 = price * 1.18
    else:
        buy_low = price * 0.99
        buy_high = price * 1.02
        stop = max(price * 0.92, price - 3 * atr) if atr > 0 else price * 0.92
        target_1 = price * 1.12
        target_2 = price * 1.20
    return {"buy_low": buy_low, "buy_high": buy_high, "stop": stop, "target_1": target_1, "target_2": target_2}


def find_entry(
    df: pd.DataFrame,
    signal_idx: int,
    buy_low: float,
    buy_high: float,
    entry_wait_days: int,
    config: dict[str, Any],
) -> tuple[int, float] | None:
    for idx in range(signal_idx + 1, min(signal_idx + 1 + entry_wait_days, len(df))):
        row = df.iloc[idx]
        open_price = float(row["open"])
        low = float(row["low"])
        high = float(row["high"])
        if open_price < buy_low:
            return idx, buy_low
        if buy_low <= open_price <= buy_high:
            return idx, open_price
        if low <= buy_high and high >= buy_low:
            return idx, buy_high
    return None


def find_exit(
    df: pd.DataFrame,
    entry_idx: int,
    entry_price: float,
    plan: dict[str, float],
    track: str,
    horizon: int,
    config: dict[str, Any],
) -> tuple[int, float, str]:
    moved_stop = plan["stop"]
    hit_target_1 = False
    end_idx = min(entry_idx + horizon, len(df) - 1)
    for idx in range(entry_idx, end_idx + 1):
        row = df.iloc[idx]
        low = float(row["low"])
        high = float(row["high"])
        close = float(row["close"])
        if low <= moved_stop:
            return idx, moved_stop, "STOP_LOSS"
        if high >= plan["target_2"]:
            return idx, plan["target_2"], "TAKE_PROFIT_2"
        if high >= plan["target_1"]:
            hit_target_1 = True
            moved_stop = max(moved_stop, entry_price)
        ma_exit = ma_exit_triggered(df, idx, track)
        if ma_exit and not hit_target_1:
            return idx, close, ma_exit
        if ma_exit and hit_target_1:
            return idx, max(close, plan["target_1"]), f"{ma_exit}_AFTER_TARGET_1"
    return end_idx, float(df.iloc[end_idx]["close"]), "TIME_EXIT"


def ma_exit_triggered(df: pd.DataFrame, idx: int, track: str) -> str | None:
    if track == "hot":
        if idx < 2 or "ma10" not in df:
            return None
        recent = df.iloc[idx - 2 : idx + 1]
        if bool((recent["close"] < recent["ma10"]).all()):
            return "MA10_3D_EXIT"
    if track == "value":
        if idx < 2 or "ma60" not in df:
            return None
        recent = df.iloc[idx - 2 : idx + 1]
        if bool((recent["close"] < recent["ma60"]).all()):
            return "MA60_3D_EXIT"
    return None


def calc_shares(signal: dict[str, Any], entry_price: float, atr: float, config: dict[str, Any]) -> int:
    amount = float(signal.get("allocated_amount", 0.0) or 0.0)
    total = float(config.get("funds", {}).get("total", 50_000))
    lot_size = int(config.get("cost", {}).get("lot_size", 100))
    size = calculate_position_size(entry_price, atr, total, amount, lot_size)
    return size.shares


def summarize_trades(
    trades: list[SimulatedTrade],
    raw_signals: int,
    missed_entries: int,
    start: str,
    end: str,
    horizon: int,
    entry_wait_days: int,
) -> dict[str, Any]:
    rows = [trade.__dict__ for trade in trades]
    if not rows:
        return {
            "status": "no_trades",
            "start_date": start,
            "end_date": end,
            "horizon_days": horizon,
            "entry_wait_days": entry_wait_days,
            "raw_signals": raw_signals,
            "missed_entries": missed_entries,
            "trades": 0,
        }
    frame = pd.DataFrame(rows)
    result = {
        "status": "ok",
        "method": "trade_replay_buy_zone_stop_take_profit",
        "start_date": start,
        "end_date": end,
        "horizon_days": horizon,
        "entry_wait_days": entry_wait_days,
        "raw_signals": raw_signals,
        "missed_entries": missed_entries,
        "entry_fill_rate_pct": round(len(frame) / raw_signals * 100, 2) if raw_signals else 0.0,
        "trades": int(len(frame)),
        "win_rate_pct": round(float((frame["pnl"] > 0).mean() * 100), 2),
        "bad_trade_rate_pct": round(float(((frame["pnl_pct"] <= -5) | (frame["max_drawdown_pct"] <= -8)).mean() * 100), 2),
        "avg_pnl_pct": round(float(frame["pnl_pct"].mean()), 2),
        "median_pnl_pct": round(float(frame["pnl_pct"].median()), 2),
        "total_pnl": round(float(frame["pnl"].sum()), 2),
        "avg_max_drawdown_pct": round(float(frame["max_drawdown_pct"].mean()), 2),
        "by_track": {},
        "by_exit_reason": frame.groupby("exit_reason").size().sort_values(ascending=False).to_dict(),
        "worst_trades": frame.sort_values("pnl_pct").head(10).to_dict(orient="records"),
        "best_trades": frame.sort_values("pnl_pct", ascending=False).head(10).to_dict(orient="records"),
    }
    for track, group in frame.groupby("track"):
        result["by_track"][track] = {
            "trades": int(len(group)),
            "win_rate_pct": round(float((group["pnl"] > 0).mean() * 100), 2),
            "bad_trade_rate_pct": round(float(((group["pnl_pct"] <= -5) | (group["max_drawdown_pct"] <= -8)).mean() * 100), 2),
            "avg_pnl_pct": round(float(group["pnl_pct"].mean()), 2),
            "median_pnl_pct": round(float(group["pnl_pct"].median()), 2),
            "total_pnl": round(float(group["pnl"].sum()), 2),
            "avg_max_drawdown_pct": round(float(group["max_drawdown_pct"].mean()), 2),
        }
    return result


def build_selectors(data: dict[str, pd.DataFrame], config: dict[str, Any]) -> dict[str, Any]:
    funds = config.get("funds", {})
    costs = config.get("cost", {})
    gate_cfg = config.get("market_gate", {})
    hot_cfg = dict(
        config.get("hot_track", {}),
        hot_fund=funds.get("hot_track", 45000),
        total_capital=funds.get("total", 50000),
        lot_size=costs.get("lot_size", 100),
    )
    value_cfg = dict(
        config.get("value_track", {}),
        fund=funds.get("value_track", 5000),
        total_capital=funds.get("total", 50000),
        lot_size=costs.get("lot_size", 100),
    )
    return {
        "gate": MarketGate(data, gate_cfg.get("hot_threshold", 0.60), gate_cfg.get("cold_threshold", 0.30)),
        "hot": HotTrackSelector(data, hot_cfg),
        "value": ValueTrackSelector(data, value_cfg),
    }


def common_dates(data: dict[str, pd.DataFrame], start: str, end: str) -> list[pd.Timestamp]:
    all_dates = sorted(set().union(*(set(df.index) for df in data.values())))
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    return [d for d in all_dates if start_ts <= d <= end_ts]


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay system recommendations as buy-zone trades")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "config.yaml"))
    parser.add_argument("--start", default="2025-06-29")
    parser.add_argument("--end", default="2026-06-29")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--entry-wait-days", type=int, default=3)
    args = parser.parse_args()
    config = load_config(args.config)
    data = load_all_stocks(config["system"]["data_dir"])
    result = run_trade_replay(data, args.start, args.end, config, args.horizon, args.entry_wait_days)
    out = Path(config["system"]["output_dir"]) / "trade_replay_report.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

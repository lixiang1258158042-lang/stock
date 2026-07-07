from __future__ import annotations

from typing import Any

import pandas as pd

try:
    from .hot_track import HotTrackSelector
    from .market_gate import MarketGate
    from .utils import row_at
    from .value_track import ValueTrackSelector
except ImportError:  # pragma: no cover - script execution fallback
    from hot_track import HotTrackSelector
    from market_gate import MarketGate
    from utils import row_at
    from value_track import ValueTrackSelector


def evaluate_signal_accuracy(
    data: dict[str, pd.DataFrame],
    start: str,
    end: str,
    config: dict[str, Any],
    horizon: int = 20,
) -> dict[str, Any]:
    selectors = _build_selectors(data, config)
    dates = _common_dates(data, start, end)
    records: list[dict[str, Any]] = []

    for date in dates:
        env = selectors["gate"].get_environment(date)
        signals = selectors["hot"].generate_signals(date, env)
        signals.extend(selectors["value"].generate_signals(date, env))
        for signal in signals:
            perf = forward_performance(data, signal["code"], date, horizon)
            if perf:
                records.append({**_signal_summary(signal), **perf})

    return summarize_accuracy(records, start, end, horizon)


def audit_stock_signal(
    data: dict[str, pd.DataFrame],
    code: str,
    date: str,
    config: dict[str, Any],
    horizon: int = 20,
) -> dict[str, Any]:
    canonical_code = resolve_code(data, code)
    if canonical_code is None:
        return {"code": code, "found": False, "error": "code not found in local data"}

    selectors = _build_selectors(data, config)
    ts = pd.Timestamp(date)
    env = selectors["gate"].get_environment(ts)
    hot_signals = selectors["hot"].generate_signals(ts, env)
    value_signals = selectors["value"].generate_signals(ts, env)
    signals = hot_signals + value_signals
    matched = [s for s in signals if s["code"] == canonical_code]

    return {
        "code": canonical_code,
        "found": True,
        "date": ts.strftime("%Y-%m-%d"),
        "environment": env,
        "recommended": bool(matched),
        "matched_signals": matched,
        "all_signal_count": len(signals),
        "forward_performance": forward_performance(data, canonical_code, ts, horizon),
        "snapshot": snapshot_diagnostics(data[canonical_code], ts),
    }


def forward_performance(
    data: dict[str, pd.DataFrame],
    code: str,
    date: Any,
    horizon: int = 20,
) -> dict[str, Any] | None:
    df = data.get(code)
    if df is None:
        return None
    ts = pd.Timestamp(date)
    if ts not in df.index:
        return None

    loc = df.index.get_loc(ts)
    if isinstance(loc, slice):
        loc = loc.stop - 1
    future = df.iloc[int(loc) + 1 : int(loc) + 1 + horizon]
    if future.empty:
        return None

    entry = float(df.iloc[int(loc)]["close"])
    future_closes = future["close"].astype(float)
    returns = future_closes / entry - 1
    min_idx = returns.idxmin()
    max_idx = returns.idxmax()
    hard_stop = future[future["close"] <= entry * 0.92]
    ma10_exit = _first_ma_exit(future, "ma10", 3)

    return {
        "entry_close": round(entry, 4),
        "horizon_days": int(len(future)),
        "final_date": future.index[-1].strftime("%Y-%m-%d"),
        "final_return_pct": round(float(returns.iloc[-1] * 100), 2),
        "max_drawdown_pct": round(float(returns.min() * 100), 2),
        "max_drawdown_date": min_idx.strftime("%Y-%m-%d"),
        "max_runup_pct": round(float(returns.max() * 100), 2),
        "max_runup_date": max_idx.strftime("%Y-%m-%d"),
        "hard_stop_8pct_date": None if hard_stop.empty else hard_stop.index[0].strftime("%Y-%m-%d"),
        "ma10_3d_exit_date": None if ma10_exit is None else ma10_exit.strftime("%Y-%m-%d"),
        "win": bool(returns.iloc[-1] > 0),
        "bad_signal": bool(returns.min() <= -0.08 or returns.iloc[-1] <= -0.05),
    }


def summarize_accuracy(records: list[dict[str, Any]], start: str, end: str, horizon: int) -> dict[str, Any]:
    if not records:
        return {
            "start_date": start,
            "end_date": end,
            "horizon_days": horizon,
            "signals": 0,
            "message": "No evaluable signals in this window.",
        }

    frame = pd.DataFrame(records)
    summary = {
        "start_date": start,
        "end_date": end,
        "horizon_days": horizon,
        "signals": int(len(frame)),
        "win_rate_pct": round(float(frame["win"].mean() * 100), 2),
        "bad_signal_rate_pct": round(float(frame["bad_signal"].mean() * 100), 2),
        "avg_forward_return_pct": round(float(frame["final_return_pct"].mean()), 2),
        "median_forward_return_pct": round(float(frame["final_return_pct"].median()), 2),
        "avg_max_drawdown_pct": round(float(frame["max_drawdown_pct"].mean()), 2),
        "hard_stop_rate_pct": round(float(frame["hard_stop_8pct_date"].notna().mean() * 100), 2),
        "by_track": {},
        "worst_signals": frame.sort_values("max_drawdown_pct").head(10).to_dict(orient="records"),
    }
    for track, group in frame.groupby("track"):
        summary["by_track"][track] = {
            "signals": int(len(group)),
            "win_rate_pct": round(float(group["win"].mean() * 100), 2),
            "bad_signal_rate_pct": round(float(group["bad_signal"].mean() * 100), 2),
            "avg_forward_return_pct": round(float(group["final_return_pct"].mean()), 2),
            "avg_max_drawdown_pct": round(float(group["max_drawdown_pct"].mean()), 2),
        }
    return summary


def snapshot_diagnostics(df: pd.DataFrame, date: Any) -> dict[str, Any] | None:
    row = row_at(df, date)
    if row is None:
        return None
    fields = [
        "open",
        "high",
        "low",
        "close",
        "amount",
        "ma10",
        "ma20",
        "ma60",
        "atr",
        "ret_1d",
        "ret_5d",
        "ret_20d",
        "ret_60d",
        "price_pct_250d",
    ]
    result = {}
    for field in fields:
        if field in row:
            value = row[field]
            result[field] = None if pd.isna(value) else round(float(value), 4)
    if "industry" in row and not pd.isna(row["industry"]):
        result["industry"] = str(row["industry"])
    return result


def resolve_code(data: dict[str, pd.DataFrame], code: str) -> str | None:
    if code in data:
        return code
    normalized = code.lower().replace(" ", "")
    suffix = normalized.split(".")[-1]
    for candidate in data:
        c = candidate.lower()
        if c == normalized or c.endswith(suffix):
            return candidate
    return None


def _build_selectors(data: dict[str, pd.DataFrame], config: dict[str, Any]) -> dict[str, Any]:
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


def _signal_summary(signal: dict[str, Any]) -> dict[str, Any]:
    return {
        "code": signal.get("code"),
        "track": signal.get("track"),
        "signal_score": signal.get("signal_score", signal.get("total_score")),
        "is_top": signal.get("is_top", False),
        "industry": signal.get("industry"),
        "allocated_amount": signal.get("allocated_amount"),
    }


def _common_dates(data: dict[str, pd.DataFrame], start: str, end: str) -> list[pd.Timestamp]:
    all_dates = sorted(set().union(*(set(df.index) for df in data.values())))
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    return [d for d in all_dates if start_ts <= d <= end_ts]


def _first_ma_exit(frame: pd.DataFrame, ma_col: str, days: int) -> pd.Timestamp | None:
    if ma_col not in frame or len(frame) < days:
        return None
    below = frame["close"] < frame[ma_col]
    for idx in range(days - 1, len(frame)):
        if bool(below.iloc[idx - days + 1 : idx + 1].all()):
            return frame.index[idx]
    return None

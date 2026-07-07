from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

try:
    from .live_market import fetch_json_with_retries, fetch_live_a_share_quotes, score_live_quote
except ImportError:  # pragma: no cover - script execution fallback
    from live_market import fetch_json_with_retries, fetch_live_a_share_quotes, score_live_quote


TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"


@dataclass
class SignalResult:
    date: str
    code: str
    name: str
    score: int
    entry_close: float
    exit_close: float
    return_pct: float
    max_drawdown_pct: float
    bad_signal: bool


def run_quick_hot_backtest(
    start: str,
    end: str,
    horizon: int = 10,
    universe_limit: int = 80,
    daily_top_n: int = 10,
    codes: list[str] | None = None,
) -> dict[str, Any]:
    if codes:
        universe = [{"code": code, "name": code} for code in codes]
        universe_source = "manual code list"
    else:
        universe = fetch_live_a_share_quotes(limit=universe_limit)
        universe_source = "current Eastmoney top amount universe"
    all_signals: list[SignalResult] = []
    failures: list[dict[str, str]] = []

    for quote in universe:
        try:
            frame = fetch_daily_kline(quote["code"], start, end)
        except Exception as exc:
            failures.append({"code": quote["code"], "error": str(exc)})
            continue
        all_signals.extend(evaluate_one_stock(frame, quote["code"], quote["name"], horizon))

    if not all_signals:
        return {
            "status": "unavailable",
            "message": "没有生成任何可评估信号。",
            "failures": failures[:10],
        }

    by_day: dict[str, list[SignalResult]] = {}
    for signal in all_signals:
        by_day.setdefault(signal.date, []).append(signal)

    selected: list[SignalResult] = []
    for signals in by_day.values():
        selected.extend(sorted(signals, key=lambda item: item.score, reverse=True)[:daily_top_n])

    returns = [s.return_pct for s in selected]
    drawdowns = [s.max_drawdown_pct for s in selected]
    bad_count = sum(1 for s in selected if s.bad_signal)
    win_count = sum(1 for s in selected if s.return_pct > 0)
    worst = sorted(selected, key=lambda item: item.max_drawdown_pct)[:10]
    best = sorted(selected, key=lambda item: item.return_pct, reverse=True)[:10]

    return {
        "status": "ok",
        "method": "quick_remote_hot_track_backtest",
        "start": start,
        "end": end,
        "horizon_days": horizon,
        "universe_source": universe_source,
        "universe_size": len(universe),
        "evaluated_signals": len(selected),
        "win_rate_pct": round(win_count / len(selected) * 100, 2),
        "bad_signal_rate_pct": round(bad_count / len(selected) * 100, 2),
        "avg_return_pct": round(float(pd.Series(returns).mean()), 2),
        "median_return_pct": round(float(pd.Series(returns).median()), 2),
        "avg_max_drawdown_pct": round(float(pd.Series(drawdowns).mean()), 2),
        "worst_signals": [s.__dict__ for s in worst],
        "best_signals": [s.__dict__ for s in best],
        "failures": failures[:10],
        "limitations": [
            "这是快速远程回测，不是开发文档要求的全市场本地K线严格回测。",
            "样本池使用当前候选股票或当前成交额靠前股票，存在幸存者偏差。",
            "腾讯日K接口不提供历史换手率，本回测按0处理，热点分数会比实盘少一项。",
            "只评估实时热点评分规则，不代表价值轨或完整robust_v1版本。",
        ],
    }


def fetch_daily_kline(code: str, start: str, end: str) -> pd.DataFrame:
    symbol = to_tencent_symbol(code)
    url = f"{TENCENT_KLINE_URL}?param={symbol},day,{start},{end},640,qfq"
    payload = fetch_json_with_retries(url, timeout=8)
    data = payload.get("data", {}).get(symbol, {}) or {}
    klines = data.get("qfqday") or data.get("day") or []
    rows = []
    previous_close = 0.0

    for item in klines:
        if len(item) < 6:
            continue
        close = to_float(item[2])
        volume = to_float(item[5])
        pct_chg = ((close - previous_close) / previous_close * 100) if previous_close > 0 else 0.0
        rows.append(
            {
                "date": pd.Timestamp(item[0]),
                "open": to_float(item[1]),
                "close": close,
                "high": to_float(item[3]),
                "low": to_float(item[4]),
                "volume": volume,
                "amount": close * volume * 100,
                "pct_chg": pct_chg,
                "turnover": 0.0,
            }
        )
        if close > 0:
            previous_close = close

    if not rows:
        raise RuntimeError("empty kline")
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def evaluate_one_stock(frame: pd.DataFrame, code: str, name: str, horizon: int) -> list[SignalResult]:
    results: list[SignalResult] = []
    for idx in range(20, len(frame) - horizon):
        row = frame.iloc[idx]
        high = float(row["high"])
        low = float(row["low"])
        close = float(row["close"])
        quote = {
            "code": code,
            "name": name,
            "price": close,
            "pct_chg": float(row["pct_chg"]),
            "amount": float(row["amount"]),
            "turnover": float(row["turnover"]),
            "high": high,
            "low": low,
            "intraday_position": ((close - low) / (high - low)) if high > low else 0.5,
        }
        scored = score_live_quote(quote)
        if scored["score"] < 60:
            continue
        future = frame.iloc[idx + 1 : idx + 1 + horizon]
        entry = close
        closes = future["close"].astype(float)
        returns = closes / entry - 1
        final_return = float(returns.iloc[-1] * 100)
        max_drawdown = float(returns.min() * 100)
        results.append(
            SignalResult(
                date=row["date"].strftime("%Y-%m-%d"),
                code=code,
                name=name,
                score=int(scored["score"]),
                entry_close=round(entry, 3),
                exit_close=round(float(closes.iloc[-1]), 3),
                return_pct=round(final_return, 2),
                max_drawdown_pct=round(max_drawdown, 2),
                bad_signal=bool(max_drawdown <= -8 or final_return <= -5),
            )
        )
    return results


def to_tencent_symbol(code: str) -> str:
    normalized = code.lower().replace(".", "")
    if normalized.startswith(("sh", "sz")):
        return normalized
    market = "sh" if normalized.startswith(("6", "9")) else "sz"
    return f"{market}{normalized}"


def to_float(value: Any) -> float:
    try:
        if value in (None, "-", ""):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Quick remote hot track backtest")
    parser.add_argument("--start", default="2025-06-29")
    parser.add_argument("--end", default="2026-06-29")
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--universe-limit", type=int, default=80)
    parser.add_argument("--daily-top-n", type=int, default=10)
    parser.add_argument("--codes", default="", help="Comma-separated stock codes, e.g. sz.000977,sh.600276")
    args = parser.parse_args()
    codes = [item.strip() for item in args.codes.split(",") if item.strip()]
    result = run_quick_hot_backtest(args.start, args.end, args.horizon, args.universe_limit, args.daily_top_n, codes or None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

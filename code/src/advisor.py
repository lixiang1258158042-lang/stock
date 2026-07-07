from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from .data_loader import load_all_stocks
    from .evaluation import evaluate_signal_accuracy
    from .hot_track import HotTrackSelector
    from .live_market import build_live_recommendations, check_live_source
    from .market_gate import MarketGate
    from .utils import row_at
    from .value_track import ValueTrackSelector
except ImportError:  # pragma: no cover - script execution fallback
    from data_loader import load_all_stocks
    from evaluation import evaluate_signal_accuracy
    from hot_track import HotTrackSelector
    from live_market import build_live_recommendations, check_live_source
    from market_gate import MarketGate
    from utils import row_at
    from value_track import ValueTrackSelector


def load_backtest_data(config: dict[str, Any]) -> tuple[dict[str, pd.DataFrame] | None, str | None]:
    try:
        return load_all_stocks(config["system"]["data_dir"]), None
    except FileNotFoundError as exc:
        return None, str(exc)


def get_system_status(config: dict[str, Any]) -> dict[str, Any]:
    backtest_dir = Path(config["system"]["data_dir"])
    csv_files = list(backtest_dir.glob("*.csv")) if backtest_dir.exists() else []
    accuracy = load_latest_accuracy_report(config)
    live = check_live_source()
    live_ready = bool(live["ready"])
    return {
        "status": "ok" if live_ready else "degraded",
        "service": "dual-track-stock",
        "recommendation_source": live["source"],
        "recommendation_source_ready": live_ready,
        "recommendation_source_error": live["error"],
        "recommendation_ready": live_ready,
        "win_rate": accuracy.get("win_rate_pct") if accuracy else None,
        "win_rate_status": "evaluated" if accuracy else "not_evaluated",
        "win_rate_note": "实时推荐源尚未完成历史信号回放评估；不能声称有固定胜率。",
        "holding_advice_ready": True,
        "backtest_data_dir": str(backtest_dir),
        "backtest_data_dir_exists": backtest_dir.exists(),
        "backtest_csv_count": len(csv_files),
        "message": (
            "服务和实时推荐源均可用"
            if live_ready
            else "服务已启动，但实时推荐行情源暂不可用"
        ),
        "note": "D:\\stock\\data 仅作为历史K线/回测/审计数据目录，不是实时推荐的前置条件。",
        "routes": ["/", "/status", "/health", "/recommend", "/holding-advice"],
    }


def load_latest_accuracy_report(config: dict[str, Any]) -> dict[str, Any] | None:
    report_path = Path(config["system"]["output_dir"]) / "accuracy_report.json"
    if not report_path.exists():
        return None
    try:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def generate_recommendations(config: dict[str, Any], date: str | None = None) -> dict[str, Any]:
    source = config.get("recommendation", {}).get("source", "eastmoney_live")
    if source == "eastmoney_live":
        hot_track = generate_hot_track_recommendations(config, date)
        value_track = generate_value_track_recommendations(config, date)
        backtest = get_backtest_status(config)
        recommendations = hot_track.get("recommendations", []) + value_track.get("recommendations", [])
        return {
            "source": "dual_track",
            "mode": "separated_recommendation",
            "hot_track": hot_track,
            "value_track": value_track,
            "backtest": backtest,
            "recommendations": recommendations,
            "count": len(recommendations),
            "note": "热点轨和价值轨已分开展示；实时热点为观察池，价值轨需要历史K线数据，胜率需回测后才可声明。",
        }

    return generate_local_history_recommendations(config, date)


def generate_hot_track_recommendations(config: dict[str, Any], date: str | None = None) -> dict[str, Any]:
    try:
        result = build_live_recommendations(config)
        result["track"] = "hot"
        result["track_label"] = "热点轨-实时动量"
        result["status"] = "ok"
        if date:
            result["requested_date"] = date
            result["date_note"] = "实时热点推荐不使用回测日期；日期仅作为界面输入保留。"
        return result
    except Exception as exc:
        return {
            "track": "hot",
            "track_label": "热点轨-实时动量",
            "status": "unavailable",
            "error": f"实时行情源不可用: {exc}",
            "hint": "请检查网络或稍后重试。",
            "recommendations": [],
            "count": 0,
        }


def generate_value_track_recommendations(config: dict[str, Any], date: str | None = None) -> dict[str, Any]:
    data, error = load_backtest_data(config)
    if error or not data:
        return {
            "track": "value",
            "track_label": "价值轨-低位修复",
            "status": "unavailable",
            "reason": "价值轨需要120~250日历史K线计算价格分位、MA60和修复条件；当前没有可用历史数据。",
            "data_dir": config["system"]["data_dir"],
            "recommendations": [],
            "count": 0,
        }

    signal_date = pd.Timestamp(date) if date else latest_trade_date(data)
    funds = config.get("funds", {})
    costs = config.get("cost", {})
    gate_cfg = config.get("market_gate", {})
    gate = MarketGate(data, gate_cfg.get("hot_threshold", 0.60), gate_cfg.get("cold_threshold", 0.30))
    env = gate.get_environment(signal_date)
    value_cfg = dict(
        config.get("value_track", {}),
        fund=funds.get("value_track", 5000),
        total_capital=funds.get("total", 50000),
        lot_size=costs.get("lot_size", 100),
    )
    signals = ValueTrackSelector(data, value_cfg).generate_signals(signal_date, env)
    recommendations = [build_historical_recommendation(signal) for signal in signals]
    return {
        "track": "value",
        "track_label": "价值轨-低位修复",
        "status": "ok",
        "date": signal_date.strftime("%Y-%m-%d"),
        "environment": env,
        "recommendations": recommendations,
        "count": len(recommendations),
        "note": "价值轨为月度扫描，且当前文档版本仅作为10%观察轨。",
    }


def get_backtest_status(config: dict[str, Any]) -> dict[str, Any]:
    data, error = load_backtest_data(config)
    if error or not data:
        return {
            "status": "unavailable",
            "reason": "没有历史K线数据，无法回测胜率、最大回撤和坏信号率。",
            "data_dir": config["system"]["data_dir"],
            "win_rate": None,
            "message": "把历史CSV放入回测目录后，才能计算真实胜率。",
        }
    return {
        "status": "available",
        "data_dir": config["system"]["data_dir"],
        "stock_count": len(data),
        "message": "历史数据可用，可以运行回测评估。",
    }


def generate_backtest_report(
    config: dict[str, Any],
    start: str,
    end: str,
    horizon: int = 20,
) -> dict[str, Any]:
    data, error = load_backtest_data(config)
    if error or not data:
        return {
            "status": "unavailable",
            "error": error or "No historical data loaded.",
            "data_dir": config["system"]["data_dir"],
            "message": "无法回测：缺少历史K线CSV。",
        }
    report = evaluate_signal_accuracy(data, start, end, config, horizon)
    report["status"] = "ok"
    return report


def generate_local_history_recommendations(config: dict[str, Any], date: str | None = None) -> dict[str, Any]:
    source = config.get("recommendation", {}).get("source", "eastmoney_live")
    if source == "eastmoney_live":
        try:
            result = build_live_recommendations(config)
            if date:
                result["requested_date"] = date
                result["date_note"] = "实时推荐不使用回测日期；日期仅作为界面输入保留。"
            return result
        except Exception as exc:
            return {
                "error": f"实时行情源不可用: {exc}",
                "hint": "请检查网络或稍后重试；D:\\stock\\data 是回测/历史数据目录，不影响实时推荐设计。",
                "recommendations": [],
            }

    data, error = load_backtest_data(config)
    if error or not data:
        return {
            "error": error or "No local historical data loaded.",
            "hint": "本地历史数据模式需要 D:\\stock\\data；实时推荐请使用 eastmoney_live 数据源。",
            "recommendations": [],
        }

    signal_date = pd.Timestamp(date) if date else latest_trade_date(data)
    funds = config.get("funds", {})
    costs = config.get("cost", {})
    gate_cfg = config.get("market_gate", {})
    gate = MarketGate(data, gate_cfg.get("hot_threshold", 0.60), gate_cfg.get("cold_threshold", 0.30))
    env = gate.get_environment(signal_date)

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
    signals = HotTrackSelector(data, hot_cfg).generate_signals(signal_date, env)
    signals.extend(ValueTrackSelector(data, value_cfg).generate_signals(signal_date, env))
    recommendations = [build_historical_recommendation(signal) for signal in signals]

    return {
        "source": "local_history",
        "date": signal_date.strftime("%Y-%m-%d"),
        "environment": env,
        "recommendations": recommendations,
        "count": len(recommendations),
        "note": "本地历史数据模式主要用于复盘、审计和回测，不建议作为实时推荐默认数据源。",
    }


def build_historical_recommendation(signal: dict[str, Any]) -> dict[str, Any]:
    price = float(signal.get("price", 0.0))
    atr = float(signal.get("atr", 0.0))
    stop_loss = max(price * 0.92, price - 3 * atr) if atr > 0 else price * 0.92
    buy_low = price * 0.99
    buy_high = price * 1.02
    target_1 = price * 1.12
    target_2 = price * 1.20
    track = signal.get("track", "hot")
    strength = "强信号" if signal.get("is_top") else "普通信号"
    if track == "value":
        strength = "价值修复信号"

    return {
        "code": signal.get("code"),
        "track": track,
        "strength": strength,
        "score": signal.get("signal_score", signal.get("total_score")),
        "industry": signal.get("industry", ""),
        "reference_price": round(price, 2),
        "buy_point": f"{buy_low:.2f} - {buy_high:.2f}",
        "stop_loss": round(stop_loss, 2),
        "take_profit": f"{target_1:.2f} / {target_2:.2f}",
        "position_amount": signal.get("allocated_amount", 0),
        "sell_rule": "跌破止损价退出；盈利后跌破MA10或触发吊灯止损减仓/离场。",
        "advice": historical_recommendation_text(signal, stop_loss),
    }


def historical_recommendation_text(signal: dict[str, Any], stop_loss: float) -> str:
    if signal.get("track") == "value":
        return f"小仓观察；若连续跌破MA60或跌到 {stop_loss:.2f} 附近应退出。"
    if signal.get("is_top"):
        return f"可列入优先观察，次日不追高超过买点上沿；跌破 {stop_loss:.2f} 严格止损。"
    return f"只适合轻仓试错，买入价必须接近买点区间；跌破 {stop_loss:.2f} 退出。"


def generate_holding_advice(config: dict[str, Any], holdings: list[dict[str, Any]]) -> dict[str, Any]:
    data, _ = load_backtest_data(config)
    results = [advise_one_holding(holding, data or {}) for holding in holdings]
    return {"count": len(results), "holdings": results}


def advise_one_holding(holding: dict[str, Any], data: dict[str, pd.DataFrame]) -> dict[str, Any]:
    code = str(holding.get("code", "")).strip()
    cost = to_float(holding.get("cost_price"))
    current = to_float(holding.get("current_price"))
    shares = to_float(holding.get("shares"))
    track = str(holding.get("track", "hot"))
    canonical = resolve_code(data, code) if data else None

    row = None
    signal_date = None
    if canonical:
        df = data[canonical]
        signal_date = df.index.max()
        row = row_at(df, signal_date)
        if current <= 0 and row is not None:
            current = float(row["close"])

    pnl_pct = ((current - cost) / cost * 100) if cost > 0 and current > 0 else 0.0
    market_value = current * shares if current > 0 and shares > 0 else 0.0
    hard_stop = cost * 0.92 if cost > 0 else 0.0
    take_profit_1 = cost * 1.12 if cost > 0 else 0.0
    take_profit_2 = cost * 1.20 if cost > 0 else 0.0

    diagnostics = indicator_diagnostics(row, current) if row is not None else {}
    action, advice = decide_holding_action(pnl_pct, current, hard_stop, diagnostics, track)

    return {
        "code": canonical or code,
        "data_date": None if signal_date is None else signal_date.strftime("%Y-%m-%d"),
        "track": track,
        "cost_price": round(cost, 3),
        "current_price": round(current, 3),
        "shares": int(shares) if shares else 0,
        "market_value": round(market_value, 2),
        "pnl_pct": round(pnl_pct, 2),
        "action": action,
        "stop_loss": round(hard_stop, 2),
        "take_profit": f"{take_profit_1:.2f} / {take_profit_2:.2f}" if cost > 0 else "-",
        "advice": advice,
        "diagnostics": diagnostics,
    }


def decide_holding_action(
    pnl_pct: float,
    current: float,
    hard_stop: float,
    diagnostics: dict[str, Any],
    track: str,
) -> tuple[str, str]:
    below_ma20 = diagnostics.get("below_ma20", False)
    below_ma60 = diagnostics.get("below_ma60", False)
    below_ma10 = diagnostics.get("below_ma10", False)

    if current > 0 and hard_stop > 0 and current <= hard_stop:
        return "止损/退出", "已触及8%硬止损线，不建议继续扛单；优先降低回撤。"
    if track == "value" and below_ma60:
        return "减仓观察", "价值修复逻辑被MA60破坏，先降仓位，等待重新站回MA60。"
    if below_ma20 and pnl_pct < 0:
        return "减仓", "亏损且跌破MA20，趋势不友好，建议减仓或等待重新站回MA20再考虑。"
    if pnl_pct >= 12 and below_ma10:
        return "止盈/减仓", "浮盈超过12%后跌破MA10，符合修复退出/趋势转弱条件。"
    if pnl_pct >= 20:
        return "分批止盈", "收益已到第二目标区，建议至少锁定部分利润。"
    if pnl_pct >= 8:
        return "持有但上移止损", "已有浮盈，止损可上移到成本价或MA10附近，避免盈利回吐。"
    if below_ma20:
        return "谨慎持有", "价格低于MA20，暂不加仓；等重新站上MA20再提高仓位。"
    return "继续持有", "未触发硬止损，趋势条件尚可；按计划仓位持有，避免追涨加仓。"


def indicator_diagnostics(row: pd.Series, current: float) -> dict[str, Any]:
    ma10 = to_float(row.get("ma10"))
    ma20 = to_float(row.get("ma20"))
    ma60 = to_float(row.get("ma60"))
    atr = to_float(row.get("atr"))
    return {
        "ma10": round(ma10, 3),
        "ma20": round(ma20, 3),
        "ma60": round(ma60, 3),
        "atr": round(atr, 3),
        "ret_5d": round(to_float(row.get("ret_5d")), 2),
        "ret_20d": round(to_float(row.get("ret_20d")), 2),
        "below_ma10": bool(current > 0 and ma10 > 0 and current < ma10),
        "below_ma20": bool(current > 0 and ma20 > 0 and current < ma20),
        "below_ma60": bool(current > 0 and ma60 > 0 and current < ma60),
    }


def latest_trade_date(data: dict[str, pd.DataFrame]) -> pd.Timestamp:
    return max(df.index.max() for df in data.values() if len(df.index) > 0)


def resolve_code(data: dict[str, pd.DataFrame], code: str) -> str | None:
    if code in data:
        return code
    suffix = code.lower().split(".")[-1]
    for candidate in data:
        if candidate.lower().endswith(suffix):
            return candidate
    return None


def to_float(value: Any) -> float:
    try:
        if value is None or value == "":
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0

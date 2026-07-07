from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from backtest_engine import run_backtest
from data_loader import load_all_stocks, update_daily
from evaluation import audit_stock_signal, evaluate_signal_accuracy
from hot_track import HotTrackSelector
from market_gate import MarketGate
from utils import ensure_dir
from value_track import ValueTrackSelector


DEFAULT_CONFIG: dict[str, Any] = {
    "system": {"data_dir": "D:/stock/data", "output_dir": "D:/stock/output", "log_dir": "D:/stock/logs"},
    "funds": {"total": 50000, "hot_track": 45000, "value_track": 5000},
    "market_gate": {"hot_threshold": 0.60, "cold_threshold": 0.30},
    "hot_track": {},
    "value_track": {},
    "exit_rules": {},
    "cost": {"commission": 0.0003, "stamp_duty": 0.0005, "slippage": 0.001, "lot_size": 100},
}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    system = config["system"]
    ensure_dir(system["output_dir"])
    ensure_dir(system["log_dir"])

    if args.mode == "daily":
        run_daily(args.date, config)
    elif args.mode == "backtest":
        if not args.start or not args.end:
            raise SystemExit("--start and --end are required for backtest mode")
        result = run_backtest_command(args.start, args.end, config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.mode == "evaluate":
        if not args.start or not args.end:
            raise SystemExit("--start and --end are required for evaluate mode")
        result = run_evaluate_command(args.start, args.end, args.horizon, config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.mode == "audit":
        if not args.code or not args.date:
            raise SystemExit("--code and --date are required for audit mode")
        result = run_audit_command(args.code, args.date, args.horizon, config)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        raise SystemExit(f"Unknown mode: {args.mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual track stock selection system")
    parser.add_argument("--mode", choices=["daily", "backtest", "evaluate", "audit"], default="daily")
    parser.add_argument("--date", default=None)
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--code", default=None)
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "config.yaml"))
    return parser.parse_args()


def load_config(path: str) -> dict[str, Any]:
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    p = Path(path)
    if not p.exists():
        return config
    try:
        import yaml
    except ImportError:
        return config
    with p.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    return deep_merge(config, loaded)


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def run_daily(date: str | None, config: dict[str, Any]) -> list[dict[str, Any]]:
    if not date:
        raise SystemExit("--date is required for daily mode")
    system = config["system"]
    update_daily(system["data_dir"], date)
    data = load_all_stocks(system["data_dir"])
    funds = config["funds"]
    costs = config["cost"]

    gate_cfg = config["market_gate"]
    env = MarketGate(data, gate_cfg["hot_threshold"], gate_cfg["cold_threshold"]).get_environment(date)
    hot_cfg = dict(config["hot_track"], hot_fund=funds["hot_track"], total_capital=funds["total"], lot_size=costs["lot_size"])
    value_cfg = dict(config["value_track"], fund=funds["value_track"], total_capital=funds["total"], lot_size=costs["lot_size"])
    signals = HotTrackSelector(data, hot_cfg).generate_signals(date, env)
    signals.extend(ValueTrackSelector(data, value_cfg).generate_signals(date, env))
    write_daily_signals(system["output_dir"], date, env, signals)
    print(f"date={date} env={env} signals={len(signals)}")
    return signals


def run_backtest_command(start: str, end: str, config: dict[str, Any]) -> dict[str, Any]:
    data = load_all_stocks(config["system"]["data_dir"])
    result = run_backtest(data, start, end, config)
    out = Path(config["system"]["output_dir"]) / "backtest_result.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run_evaluate_command(start: str, end: str, horizon: int, config: dict[str, Any]) -> dict[str, Any]:
    try:
        data = load_all_stocks(config["system"]["data_dir"])
    except FileNotFoundError as exc:
        return {"error": str(exc), "hint": "Put stock CSV files under system.data_dir before evaluating accuracy."}
    result = evaluate_signal_accuracy(data, start, end, config, horizon)
    out = Path(config["system"]["output_dir"]) / "accuracy_report.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run_audit_command(code: str, date: str, horizon: int, config: dict[str, Any]) -> dict[str, Any]:
    try:
        data = load_all_stocks(config["system"]["data_dir"])
    except FileNotFoundError as exc:
        return {"code": code, "date": date, "error": str(exc), "hint": "Put stock CSV files under system.data_dir before auditing a signal."}
    result = audit_stock_signal(data, code, date, config, horizon)
    out = Path(config["system"]["output_dir"]) / f"audit_{code.replace('.', '_')}_{date}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def write_daily_signals(output_dir: str, date: str, env: str, signals: list[dict[str, Any]]) -> None:
    out = Path(output_dir) / "daily_signals.csv"
    fields = [
        "date",
        "env",
        "code",
        "track",
        "signal_score",
        "total_score",
        "is_top",
        "industry",
        "price",
        "atr",
        "allocated_amount",
        "reason",
    ]
    exists = out.exists()
    with out.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if not exists:
            writer.writeheader()
        for signal in signals:
            row = {field: signal.get(field, "") for field in fields}
            row["date"] = date
            row["env"] = env
            writer.writerow(row)


if __name__ == "__main__":
    main()

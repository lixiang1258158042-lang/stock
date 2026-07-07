from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from data_loader import load_all_stocks
from main import load_config
from trade_replay import run_trade_replay


def build_presets(base: dict[str, Any]) -> dict[str, dict[str, Any]]:
    presets = {"baseline": copy.deepcopy(base)}

    value_only = copy.deepcopy(base)
    value_only["hot_track"].update({"max_holdings": 0})
    value_only["value_track"].update(
        {
            "min_score": 58,
            "price_max": 120,
            "min_amount_20d": 35_000_000,
            "min_ret_60d": -25,
            "ma60_distance": 0.82,
            "amount_stability": 0.50,
            "max_holdings": 4,
            "max_position_amount": 2500,
        }
    )
    presets["value_only_relaxed"] = value_only

    hot_conservative = copy.deepcopy(base)
    hot_conservative["hot_track"].update(
        {
            "top_signal_threshold": 90,
            "min_amount": 100_000_000,
            "robust_max_accel_ratio": 1.6,
            "max_atr_ratio": 0.045,
            "max_ret_1d": 7.5,
            "max_ret_5d": 28,
            "max_ret_20d": 65,
            "min_ret_20d": 3,
            "min_ret_60d": -10,
            "max_ma20_distance": 1.16,
            "min_ma20_slope": 0,
            "require_above_ma60": True,
            "max_holdings": 1,
            "normal_position_pct": 0.08,
            "top_position_pct": 0.12,
        }
    )
    presets["hot_conservative"] = hot_conservative

    mixed = copy.deepcopy(hot_conservative)
    mixed["value_track"].update(value_only["value_track"])
    presets["mixed_conservative"] = mixed

    return presets


def compact(report: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "raw_signals",
        "missed_entries",
        "entry_fill_rate_pct",
        "trades",
        "win_rate_pct",
        "bad_trade_rate_pct",
        "avg_pnl_pct",
        "median_pnl_pct",
        "total_pnl",
        "avg_max_drawdown_pct",
        "by_track",
        "by_exit_reason",
    ]
    return {key: report.get(key) for key in keys if key in report}


def score(report: dict[str, Any]) -> float:
    trades = float(report.get("trades", 0) or 0)
    if trades < 8:
        return -999 + trades
    win = float(report.get("win_rate_pct", 0) or 0)
    bad = float(report.get("bad_trade_rate_pct", 100) or 100)
    avg = float(report.get("avg_pnl_pct", 0) or 0)
    dd = abs(float(report.get("avg_max_drawdown_pct", 0) or 0))
    return win - bad * 1.5 + avg * 5 - dd


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit strategy presets using buy-zone trade replay")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "config.yaml"))
    parser.add_argument("--start", default="2025-06-29")
    parser.add_argument("--end", default="2026-06-29")
    parser.add_argument("--horizon", type=int, default=20)
    parser.add_argument("--entry-wait-days", type=int, default=3)
    args = parser.parse_args()

    base = load_config(args.config)
    data = load_all_stocks(base["system"]["data_dir"])
    results: dict[str, Any] = {}
    for name, cfg in build_presets(base).items():
        print(f"trade replay preset={name}", flush=True)
        report = run_trade_replay(data, args.start, args.end, cfg, args.horizon, args.entry_wait_days)
        results[name] = {
            "score": round(score(report), 2),
            "report": compact(report),
            "hot_track": cfg.get("hot_track", {}),
            "value_track": cfg.get("value_track", {}),
        }

    ranking = sorted(results.items(), key=lambda item: item[1]["score"], reverse=True)
    output = {
        "start": args.start,
        "end": args.end,
        "horizon": args.horizon,
        "entry_wait_days": args.entry_wait_days,
        "ranking": [{"name": name, "score": value["score"], "report": value["report"]} for name, value in ranking],
        "results": results,
    }
    out = Path(base["system"]["output_dir"]) / "trade_fit_report.json"
    out.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(output["ranking"], ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

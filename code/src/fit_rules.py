from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any

from data_loader import load_all_stocks
from evaluation import evaluate_signal_accuracy
from main import load_config


def preset_configs(base: dict[str, Any]) -> dict[str, dict[str, Any]]:
    presets: dict[str, dict[str, Any]] = {}

    presets["baseline"] = copy.deepcopy(base)

    conservative = copy.deepcopy(base)
    conservative["hot_track"].update(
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
    presets["hot_conservative"] = conservative

    strict = copy.deepcopy(base)
    strict["hot_track"].update(
        {
            "top_signal_threshold": 92,
            "min_amount": 200_000_000,
            "robust_max_accel_ratio": 1.25,
            "max_atr_ratio": 0.038,
            "max_ret_1d": 6.5,
            "max_ret_5d": 20,
            "max_ret_20d": 45,
            "min_ret_20d": 5,
            "min_ret_60d": 0,
            "max_ma20_distance": 1.12,
            "min_ma20_slope": 0,
            "require_above_ma60": True,
            "max_holdings": 1,
            "normal_position_pct": 0.06,
            "top_position_pct": 0.10,
        }
    )
    presets["hot_strict"] = strict

    value_relaxed = copy.deepcopy(base)
    value_relaxed["hot_track"].update({"max_holdings": 0})
    value_relaxed["value_track"].update(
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
    presets["value_relaxed"] = value_relaxed

    mixed = copy.deepcopy(conservative)
    mixed["value_track"].update(
        {
            "min_score": 60,
            "price_max": 120,
            "min_amount_20d": 35_000_000,
            "min_ret_60d": -25,
            "ma60_distance": 0.82,
            "amount_stability": 0.50,
            "max_holdings": 3,
            "max_position_amount": 2500,
        }
    )
    presets["mixed_conservative"] = mixed

    return presets


def compact(report: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "signals",
        "win_rate_pct",
        "bad_signal_rate_pct",
        "avg_forward_return_pct",
        "median_forward_return_pct",
        "avg_max_drawdown_pct",
        "hard_stop_rate_pct",
        "by_track",
    ]
    return {key: report.get(key) for key in keys if key in report}


def score(report: dict[str, Any]) -> float:
    signals = float(report.get("signals", 0) or 0)
    if signals < 10:
        return -999.0 + signals
    win = float(report.get("win_rate_pct", 0) or 0)
    bad = float(report.get("bad_signal_rate_pct", 100) or 100)
    avg_return = float(report.get("avg_forward_return_pct", 0) or 0)
    drawdown = abs(float(report.get("avg_max_drawdown_pct", 0) or 0))
    return win - bad * 1.2 + avg_return * 2 - drawdown * 0.8 + min(signals, 80) * 0.05


def run_fit(config_path: str, start: str, split: str, end: str, horizon: int) -> dict[str, Any]:
    base = load_config(config_path)
    data = load_all_stocks(base["system"]["data_dir"])
    results: dict[str, Any] = {}
    for name, cfg in preset_configs(base).items():
        print(f"fitting {name}", flush=True)
        train = evaluate_signal_accuracy(data, start, split, cfg, horizon)
        validation = evaluate_signal_accuracy(data, split, end, cfg, horizon)
        full = evaluate_signal_accuracy(data, start, end, cfg, horizon)
        results[name] = {
            "score": round(score(validation), 2),
            "train": compact(train),
            "validation": compact(validation),
            "full": compact(full),
            "config_delta": {
                "hot_track": cfg.get("hot_track", {}),
                "value_track": cfg.get("value_track", {}),
            },
        }
    ranked = sorted(results.items(), key=lambda item: item[1]["score"], reverse=True)
    return {
        "start": start,
        "split": split,
        "end": end,
        "horizon": horizon,
        "ranking": [{"name": name, "score": value["score"], "validation": value["validation"]} for name, value in ranked],
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit conservative hot/value rule presets")
    parser.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "config" / "config.yaml"))
    parser.add_argument("--start", default="2025-06-29")
    parser.add_argument("--split", default="2026-03-01")
    parser.add_argument("--end", default="2026-06-29")
    parser.add_argument("--horizon", type=int, default=20)
    args = parser.parse_args()
    result = run_fit(args.config, args.start, args.split, args.end, args.horizon)
    out = Path(load_config(args.config)["system"]["output_dir"]) / "fit_report.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["ranking"], ensure_ascii=False, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

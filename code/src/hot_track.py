from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd

try:
    from .utils import calculate_position_size, row_at, safe_ratio
except ImportError:  # pragma: no cover - script execution fallback
    from utils import calculate_position_size, row_at, safe_ratio


class HotTrackSelector:
    def __init__(self, data: dict[str, pd.DataFrame], config: dict[str, Any] | None = None) -> None:
        cfg = config or {}
        self.data = data
        self.hot_fund = float(cfg.get("hot_fund", cfg.get("fund", 45000)))
        self.total_capital = float(cfg.get("total_capital", 50000))
        self.top_industries = int(cfg.get("top_industries", 3))
        self.min_score_items = int(cfg.get("min_score_items", 4))
        self.top_signal_threshold = int(cfg.get("top_signal_threshold", 85))
        self.min_amount = float(cfg.get("min_amount", 50_000_000))
        self.max_accel_ratio = float(cfg.get("max_accel_ratio", 3.5))
        self.robust_max_accel_ratio = float(cfg.get("robust_max_accel_ratio", 2.2))
        self.max_atr_ratio = float(cfg.get("max_atr_ratio", 0.06))
        self.max_ret_1d = float(cfg.get("max_ret_1d", 20.0))
        self.max_ret_5d = float(cfg.get("max_ret_5d", 100.0))
        self.max_ret_20d = float(cfg.get("max_ret_20d", 300.0))
        self.min_ret_20d = float(cfg.get("min_ret_20d", -100.0))
        self.min_ret_60d = float(cfg.get("min_ret_60d", -100.0))
        self.max_ma20_distance = float(cfg.get("max_ma20_distance", 99.0))
        self.min_ma20_slope = float(cfg.get("min_ma20_slope", -1e12))
        self.require_above_ma60 = bool(cfg.get("require_above_ma60", False))
        self.industry_cap = float(cfg.get("industry_cap", 0.30))
        self.max_holdings = int(cfg.get("max_holdings", 2))
        self.normal_position_pct = float(cfg.get("normal_position_pct", 0.18))
        self.top_position_pct = float(cfg.get("top_position_pct", 0.30))
        self.lot_size = int(cfg.get("lot_size", 100))

    def generate_signals(self, date: Any, env: str) -> list[dict[str, Any]]:
        if self.max_holdings <= 0:
            return []
        if env == "COLD":
            return []

        snapshots = self._build_snapshots(date)
        if not snapshots:
            return []

        industry_scores = self._calc_industry_momentum(snapshots)
        dynamic_codes = self._cluster_dynamic_blocks(snapshots)
        industry_allocated: dict[str, float] = defaultdict(float)
        signals: list[dict[str, Any]] = []

        for stock in snapshots:
            stock["industry_momentum"] = industry_scores.get(stock["industry"], 0.0)
            passed, _ = self._pass_basic_filter(stock)
            if not passed or stock["code"] not in dynamic_codes:
                continue

            score_count = self._calc_scorecard(stock)
            stock["scorecard_count"] = score_count
            if score_count < self.min_score_items:
                continue

            signal_score = self._calc_signal_score(stock)
            is_top = self._is_top_signal(stock, signal_score)
            passed, _ = self._robust_v1_filter(stock, signal_score, is_top)
            if not passed:
                continue

            allocated = self._calc_allocated_amount(is_top)
            if env == "WARM":
                allocated *= 0.5

            cap_remaining = max(self.hot_fund * self.industry_cap - industry_allocated[stock["industry"]], 0.0)
            final_amount = min(allocated, self._calc_atr_amount(stock, allocated), cap_remaining)
            if final_amount < stock["close"] * self.lot_size:
                continue

            industry_allocated[stock["industry"]] += final_amount
            signals.append(
                {
                    "code": stock["code"],
                    "track": "hot",
                    "signal_score": int(signal_score),
                    "scorecard_count": score_count,
                    "is_top": is_top,
                    "industry": stock["industry"],
                    "price": float(stock["close"]),
                    "atr": float(stock["atr"]),
                    "allocated_amount": round(float(final_amount), 2),
                    "reason": self._get_signal_reason(stock, signal_score, is_top),
                }
            )

        signals.sort(key=lambda item: (not item["is_top"], -item["signal_score"]))
        return signals[: self.max_holdings]

    def _build_snapshots(self, date: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for code, df in self.data.items():
            row = row_at(df, date)
            if row is None:
                continue
            rows.append(self._snapshot_from_row(code, row))

        if not rows:
            return []

        by_amount = sorted(rows, key=lambda item: item["amount"], reverse=True)
        by_ret = sorted(rows, key=lambda item: item["ret_1d"], reverse=True)
        total = len(rows)
        for rank, stock in enumerate(by_amount, start=1):
            stock["amount_rank"] = rank
        for rank, stock in enumerate(by_ret, start=1):
            stock["ret_rank"] = rank
            stock["ret_rank_pct"] = rank / total
        return rows

    def _snapshot_from_row(self, code: str, row: pd.Series) -> dict[str, Any]:
        industry = row.get("industry", "UNKNOWN")
        if pd.isna(industry):
            industry = "UNKNOWN"
        return {
            "code": code,
            "industry": str(industry),
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
            "volume": float(row["volume"]),
            "amount": float(row["amount"]),
            "ma20": float(row.get("ma20", np.nan)),
            "ma60": float(row.get("ma60", np.nan)),
            "atr": float(row.get("atr", 0.0)),
            "avg_volume_10d": float(row.get("avg_volume_10d", 0.0)),
            "avg_volume_20d": float(row.get("avg_volume_20d", 0.0)),
            "avg_amount_20d": float(row.get("avg_amount_20d", 0.0)),
            "high_10d": float(row.get("high_10d", row["high"])),
            "ret_1d": float(row.get("ret_1d", 0.0)),
            "ret_5d": float(row.get("ret_5d", 0.0)),
            "ret_10d": float(row.get("ret_10d", 0.0)),
            "ret_20d": float(row.get("ret_20d", 0.0)),
            "ret_60d": float(row.get("ret_60d", 0.0)),
            "ma20_slope": float(row.get("ma20_slope", 0.0)),
            "has_limit_up_recent": bool(row.get("limit_up_recent", False)),
            "hs300_ret": float(row.get("hs300_ret", 0.0)),
        }

    def _calc_industry_momentum(self, snapshots: list[dict[str, Any]]) -> dict[str, float]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for stock in snapshots:
            grouped[stock["industry"]].append(stock)

        raw = {}
        for industry, items in grouped.items():
            raw[industry] = {
                "ret_1d": float(np.nanmean([s["ret_1d"] for s in items])),
                "ret_5d": float(np.nanmean([s["ret_5d"] for s in items])),
                "ret_10d": float(np.nanmean([s["ret_10d"] for s in items])),
                "ret_20d": float(np.nanmean([s["ret_20d"] for s in items])),
            }

        industries = list(raw)
        scores = {industry: 0.0 for industry in industries}
        weights = {"ret_1d": 0.2, "ret_5d": 0.3, "ret_10d": 0.3, "ret_20d": 0.2}
        total = max(len(industries), 1)
        for field, weight in weights.items():
            ordered = sorted(industries, key=lambda name: raw[name][field], reverse=True)
            for rank, industry in enumerate(ordered, start=1):
                scores[industry] += (1 - (rank - 1) / total) * weight

        ranked = sorted(scores, key=scores.get, reverse=True)
        for rank, industry in enumerate(ranked, start=1):
            for stock in grouped[industry]:
                stock["industry_rank"] = rank
        return scores

    def _cluster_dynamic_blocks(self, snapshots: list[dict[str, Any]]) -> set[str]:
        if len(snapshots) <= self.top_industries:
            return {s["code"] for s in snapshots}

        features = np.array(
            [
                [s["ret_20d"], s["ret_10d"], s["ret_5d"], np.log1p(max(s["avg_amount_20d"], 0.0))]
                for s in snapshots
            ],
            dtype=float,
        )
        features = np.nan_to_num(features)

        labels = None
        if len(snapshots) >= 5:
            try:
                from sklearn.cluster import KMeans

                n_clusters = min(5, len(snapshots))
                labels = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42).fit_predict(features)
            except Exception:
                labels = None

        if labels is None:
            strength = features[:, 0] * 0.4 + features[:, 1] * 0.3 + features[:, 2] * 0.3
            order = np.argsort(-strength)
            keep = order[: max(self.top_industries, min(len(snapshots), 20))]
            return {snapshots[int(i)]["code"] for i in keep}

        cluster_scores: dict[int, float] = {}
        for label in set(labels):
            idx = np.where(labels == label)[0]
            cluster_scores[int(label)] = float(np.mean(features[idx, 0] * 0.4 + features[idx, 1] * 0.3 + features[idx, 2] * 0.3))

        top_labels = {label for label, _ in sorted(cluster_scores.items(), key=lambda item: item[1], reverse=True)[: self.top_industries]}
        return {snapshots[i]["code"] for i, label in enumerate(labels) if int(label) in top_labels}

    def _pass_basic_filter(self, stock: dict[str, Any]) -> tuple[bool, str | None]:
        if stock["amount"] < self.min_amount:
            return False, "TREND_ENTRY_AMOUNT_LOW"
        if stock["close"] <= stock["ma20"]:
            return False, "TREND_ENTRY_BELOW_MA20"
        accel = safe_ratio(stock["ret_5d"], stock["ret_20d"], default=0.0)
        if stock["ret_20d"] > 0 and accel >= self.max_accel_ratio:
            return False, "TREND_ENTRY_ACCEL_TOO_HIGH"
        return True, None

    def _calc_scorecard(self, stock: dict[str, Any]) -> int:
        count = 0
        if stock.get("industry_momentum", 0.0) > 0.55:
            count += 1
        if stock["avg_volume_10d"] > 0 and stock["volume"] > stock["avg_volume_10d"] * 1.3:
            count += 1
        if stock["close"] > stock["high_10d"] * 0.97:
            count += 1
        if stock["ret_1d"] > 3 or stock.get("ret_rank_pct", 1.0) <= 0.2:
            count += 1
        if safe_ratio(stock["close"], stock["high"], default=0.0) > 0.95 or stock["ret_1d"] > 5:
            count += 1
        if stock["ret_1d"] > stock.get("hs300_ret", 0.0) + 1:
            count += 1
        return count

    def _calc_signal_score(self, stock: dict[str, Any]) -> int:
        score = 0
        if stock.get("industry_momentum", 0.0) > 0.55:
            score += 20
        if stock["avg_volume_10d"] > 0 and stock["volume"] > stock["avg_volume_10d"] * 1.3:
            score += 20
        if stock["close"] > stock["high_10d"] * 0.97:
            score += 15
        if stock["ret_1d"] > 3 or stock.get("ret_rank_pct", 1.0) <= 0.2:
            score += 15
        if safe_ratio(stock["close"], stock["high"], default=0.0) > 0.95 or stock["ret_1d"] > 5:
            score += 15
        if stock["ret_1d"] > stock.get("hs300_ret", 0.0) + 1:
            score += 15
        if stock.get("industry_rank") == 1:
            score += 5
        if stock.get("amount_rank", 9999) <= 50:
            score += 3
        if stock.get("has_limit_up_recent", False):
            score += 3
        return min(score, 100)

    def _is_top_signal(self, stock: dict[str, Any], signal_score: int) -> bool:
        if signal_score < self.top_signal_threshold:
            return False
        return (
            stock.get("industry_rank", 9999) <= 3
            or stock.get("amount_rank", 9999) <= 30
            or stock.get("ret_rank", 9999) <= 10
            or bool(stock.get("has_limit_up_recent", False))
        )

    def _robust_v1_filter(self, stock: dict[str, Any], signal_score: int, is_top: bool) -> tuple[bool, str | None]:
        if safe_ratio(stock["atr"], stock["close"], default=0.0) > self.max_atr_ratio:
            return False, "TREND_ENTRY_ATR_TOO_HIGH"
        if stock["ret_1d"] > self.max_ret_1d:
            return False, "TREND_ENTRY_1D_TOO_EXTREME"
        if stock["ret_5d"] > self.max_ret_5d:
            return False, "TREND_ENTRY_5D_TOO_EXTREME"
        if stock["ret_20d"] > self.max_ret_20d:
            return False, "TREND_ENTRY_20D_TOO_EXTREME"
        if stock["ret_20d"] < self.min_ret_20d:
            return False, "TREND_ENTRY_20D_TOO_WEAK"
        if stock["ret_60d"] < self.min_ret_60d:
            return False, "TREND_ENTRY_60D_TOO_WEAK"
        if safe_ratio(stock["close"], stock["ma20"], default=0.0) > self.max_ma20_distance:
            return False, "TREND_ENTRY_TOO_FAR_FROM_MA20"
        if self.require_above_ma60 and stock["close"] <= stock["ma60"]:
            return False, "TREND_ENTRY_BELOW_MA60"
        if stock["ma20_slope"] < self.min_ma20_slope:
            return False, "TREND_ENTRY_MA20_SLOPE_WEAK"
        accel = safe_ratio(stock["ret_5d"], stock["ret_20d"], default=0.0)
        if stock["ret_20d"] > 0 and accel > self.robust_max_accel_ratio:
            return False, "TREND_ENTRY_ACCEL_TOO_HIGH"
        if stock.get("amount_rank", 9999) > 120:
            return False, "TREND_ENTRY_AMOUNT_RANK_LOW"
        if stock.get("scorecard_count", 0) < 5:
            return False, "TREND_ENTRY_BREAKOUT_SCORE_LOW"
        if stock["close"] < 10 and not is_top and signal_score < 80:
            return False, "TREND_ENTRY_LOW_PRICE_WEAK_SIGNAL"
        if stock["close"] < 5 and not is_top:
            return False, "TREND_ENTRY_LOW_PRICE_NOISE"
        return True, None

    def _calc_allocated_amount(self, is_top: bool) -> float:
        pct = self.top_position_pct if is_top else self.normal_position_pct
        return self.hot_fund * pct

    def _calc_atr_amount(self, stock: dict[str, Any], max_amount: float) -> float:
        size = calculate_position_size(stock["close"], stock["atr"], self.total_capital, max_amount, self.lot_size)
        return size.amount

    def _get_signal_reason(self, stock: dict[str, Any], signal_score: int, is_top: bool) -> str:
        level = "TOP" if is_top else "NORMAL"
        return f"{level}_SIGNAL score={signal_score} industry={stock['industry']}"

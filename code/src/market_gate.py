from __future__ import annotations

from typing import Any

import pandas as pd

try:
    from .utils import row_at
except ImportError:  # pragma: no cover - script execution fallback
    from utils import row_at


class MarketGate:
    def __init__(
        self,
        data: dict[str, pd.DataFrame],
        threshold_hot: float = 0.60,
        threshold_cold: float = 0.30,
    ) -> None:
        self.data = data
        self.threshold_hot = threshold_hot
        self.threshold_cold = threshold_cold

    def get_environment(self, date: Any) -> str:
        width = self.calc_market_width(date)
        if width > self.threshold_hot:
            return "HOT"
        if width >= self.threshold_cold:
            return "WARM"
        return "COLD"

    def calc_market_width(self, date: Any) -> float:
        count_above = 0
        total = 0
        for df in self.data.values():
            row = row_at(df, date)
            if row is None or pd.isna(row.get("ma20")):
                continue
            total += 1
            if float(row["close"]) > float(row["ma20"]):
                count_above += 1
        return count_above / total if total else 0.0

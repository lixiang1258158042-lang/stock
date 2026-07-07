from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ("date", "open", "high", "low", "close", "volume", "amount")


def as_timestamp(value: Any) -> pd.Timestamp:
    return pd.Timestamp(value).normalize()


def ensure_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    if "date" in df.columns:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.copy()
        df.index = pd.to_datetime(df.index)
    return df.sort_index()


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift(1)).abs()
    low_close = (df["low"] - df["close"].shift(1)).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(period, min_periods=1).mean()


def rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    def percentile(values: np.ndarray) -> float:
        current = values[-1]
        valid = values[~np.isnan(values)]
        if len(valid) == 0:
            return np.nan
        return float((valid <= current).sum() / len(valid))

    return series.rolling(window, min_periods=1).apply(percentile, raw=True)


def safe_ratio(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator is None or abs(float(denominator)) < 1e-12:
        return default
    return float(numerator) / float(denominator)


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    result = ensure_datetime_index(df)
    result = result.copy()

    numeric_cols = ["open", "high", "low", "close", "volume", "amount"]
    for col in numeric_cols:
        if col in result.columns:
            result[col] = pd.to_numeric(result[col], errors="coerce")

    result["ma10"] = result["close"].rolling(10, min_periods=1).mean()
    result["ma20"] = result["close"].rolling(20, min_periods=1).mean()
    result["ma60"] = result["close"].rolling(60, min_periods=1).mean()
    result["atr"] = calc_atr(result)
    result["avg_volume_10d"] = result["volume"].rolling(10, min_periods=1).mean()
    result["avg_volume_20d"] = result["volume"].rolling(20, min_periods=1).mean()
    result["avg_amount_20d"] = result["amount"].rolling(20, min_periods=1).mean()
    result["avg_amount_60d"] = result["amount"].rolling(60, min_periods=1).mean()
    result["high_10d"] = result["high"].rolling(10, min_periods=1).max()
    result["low_20d"] = result["low"].rolling(20, min_periods=1).min()
    result["low_60d"] = result["low"].rolling(60, min_periods=1).min()
    result["ret_1d"] = result["close"].pct_change(1).fillna(0) * 100
    result["ret_5d"] = result["close"].pct_change(5).fillna(0) * 100
    result["ret_10d"] = result["close"].pct_change(10).fillna(0) * 100
    result["ret_20d"] = result["close"].pct_change(20).fillna(0) * 100
    result["ret_60d"] = result["close"].pct_change(60).fillna(0) * 100
    result["price_pct_250d"] = rolling_percentile(result["close"], 250)
    result["ma20_slope"] = result["ma20"].diff(5).fillna(0)
    result["limit_up_recent"] = result["ret_1d"].rolling(20, min_periods=1).max().fillna(0) >= 9.5
    return result


def row_at(df: pd.DataFrame, date: Any) -> pd.Series | None:
    ts = as_timestamp(date)
    if ts not in df.index:
        return None
    row = df.loc[ts]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    return row


def code_market_allowed_for_value(code: str) -> bool:
    suffix = code.split(".")[-1]
    return suffix.startswith(("600", "601", "603", "605", "000", "001", "002"))


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


@dataclass(frozen=True)
class PositionSize:
    shares: int
    amount: float


def calculate_position_size(
    price: float,
    atr: float,
    total_capital: float,
    max_amount: float,
    lot_size: int = 100,
) -> PositionSize:
    if price <= 0 or max_amount <= 0:
        return PositionSize(0, 0.0)
    risk_per_trade = total_capital * 0.02
    risk_per_share = max(float(atr) * 1.5, price * 0.01)
    target_shares = int(risk_per_trade / risk_per_share)
    target_shares = (target_shares // lot_size) * lot_size
    max_shares = int(max_amount / price / lot_size) * lot_size
    shares = min(target_shares, max_shares)
    if shares <= 0 and max_amount >= price * lot_size:
        shares = lot_size
    return PositionSize(shares=shares, amount=shares * price)

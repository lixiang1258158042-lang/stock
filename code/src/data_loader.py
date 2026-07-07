from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    from .utils import REQUIRED_COLUMNS, calculate_indicators
except ImportError:  # pragma: no cover - script execution fallback
    from utils import REQUIRED_COLUMNS, calculate_indicators


def normalize_code_from_path(path: Path) -> str:
    return path.stem


def load_stock_csv(path: str | Path) -> pd.DataFrame:
    csv_path = Path(path)
    df = pd.read_csv(csv_path)
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} missing required columns: {missing}")
    return calculate_indicators(df)


def load_all_stocks(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data directory does not exist: {root}")

    stocks: dict[str, pd.DataFrame] = {}
    for path in sorted(root.glob("*.csv")):
        try:
            stocks[normalize_code_from_path(path)] = load_stock_csv(path)
        except Exception as exc:
            raise RuntimeError(f"Failed to load {path}") from exc
    return stocks


def update_daily(data_dir: str | Path, date: str) -> bool:
    """Placeholder for provider-specific incremental updates.

    The document does not specify a quote provider. This function verifies the
    local data directory so the daily workflow can fail fast when data is absent.
    """
    root = Path(data_dir)
    return root.exists() and any(root.glob("*.csv"))

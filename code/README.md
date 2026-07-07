# Dual Track Stock System

This project implements the development document in `D:/stock/development document.docx` style requirements:

- local CSV loading from `D:/stock/data` for backtests and historical audits
- live recommendation from the Eastmoney A-share quote endpoint
- market gate based on MA20 breadth
- hot track selector with the internal `robust_v1` filters
- value track selector with the legacy repair logic
- entry sizing, exit checks, and daily signal output
- optional Backtrader integration plus a lightweight fallback backtest

## Layout

```text
code/
  config/config.yaml
  src/
  tests/
```

## Run

```bash
cd D:/stock/code
python src/fetch_history_data.py --data-dir D:/stock/data --start 2024-01-01 --end 2026-07-07 --workers 24 --universe-source patterns --resume
python src/fetch_history_data.py --data-dir D:/stock/data --start 2024-01-01 --end 2026-07-07 --workers 12 --universe-source patterns --resume --prefix sh.688 --provider sina
python src/main.py --date 2026-07-06 --mode daily
python src/main.py --mode backtest --start 2025-06-29 --end 2026-06-29
python src/main.py --mode evaluate --start 2025-06-29 --end 2026-06-29 --horizon 20
python src/main.py --mode audit --code sz.002709 --date 2026-07-01 --horizon 20
python src/service.py --host 127.0.0.1 --port 8765
python -m unittest discover tests
```

## HTTP service

```text
GET /health
GET /daily?date=2026-07-06
GET /evaluate?start=2025-06-29&end=2026-06-29&horizon=20
GET /audit?code=sz.002709&date=2026-07-06&horizon=20
```

`D:/stock/data` is the historical K-line directory used by backtests and audits.
The stock recommendation page uses the live quote source by default and does not
require this directory.

Historical CSV files, when used, must contain:

```text
date,open,high,low,close,volume,amount
```

Optional columns such as `industry` are used when present. If no industry data exists, the selectors fall back to `UNKNOWN`.

`src/fetch_history_data.py` can rebuild the historical data directory. It uses
Tencent forward-adjusted daily K-line data by default, and supports a Sina daily
K-line fallback for prefixes such as `sh.688` when Tencent throttles or blocks
large batch requests.

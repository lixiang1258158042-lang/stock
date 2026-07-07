from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

try:
    from .live_market import fetch_json_with_retries
    from .quick_backtest import to_float
except ImportError:  # pragma: no cover - script execution fallback
    from live_market import fetch_json_with_retries
    from quick_backtest import to_float


EASTMONEY_CLIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"
TENCENT_KLINE_URL = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
SINA_KLINE_URL = "https://quotes.sina.cn/cn/api/jsonp_v2.php/var%20k=/CN_MarketDataService.getKLineData"
CSV_FIELDS = ("date", "open", "high", "low", "close", "volume", "amount", "industry")


@dataclass(frozen=True)
class StockInfo:
    code: str
    name: str
    industry: str


def fetch_a_share_list(page_size: int = 500) -> list[StockInfo]:
    stocks: list[StockInfo] = []
    page = 1
    while True:
        params = {
            "pn": page,
            "pz": page_size,
            "po": 1,
            "np": 1,
            "fltt": 2,
            "invt": 2,
            "fid": "f3",
            "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
            "fields": "f12,f13,f14,f100",
        }
        payload = fetch_json_with_retries(f"{EASTMONEY_CLIST_URL}?{urlencode(params)}", timeout=10)
        rows = payload.get("data", {}).get("diff", []) or []
        if not rows:
            break
        for row in rows:
            raw = str(row.get("f12", "")).strip()
            market_flag = str(row.get("f13", "")).strip()
            if not raw.isdigit() or len(raw) != 6:
                continue
            if market_flag not in {"0", "1"}:
                continue
            market = "sh" if market_flag == "1" else "sz"
            stocks.append(
                StockInfo(
                    code=f"{market}.{raw}",
                    name=str(row.get("f14", "") or ""),
                    industry=str(row.get("f100", "") or "UNKNOWN") or "UNKNOWN",
                )
            )
        if len(rows) < page_size:
            break
        page += 1
    return dedupe_stocks(stocks)


def generate_pattern_stock_list() -> list[StockInfo]:
    """Generate common Shanghai/Shenzhen A-share code ranges.

    This is a provider-independent fallback when quote-list APIs are unstable.
    Non-existing symbols are filtered out later because Tencent returns an empty
    K-line payload for them.
    """
    stocks: list[StockInfo] = []
    ranges = [
        ("sz", 1, 3999),
        ("sz", 300000, 302999),
        ("sh", 600000, 605999),
        ("sh", 688000, 689999),
    ]
    for market, start, end in ranges:
        for raw in range(start, end + 1):
            stocks.append(StockInfo(code=f"{market}.{raw:06d}", name="", industry="UNKNOWN"))
    return stocks


def fetch_stock_universe(source: str) -> list[StockInfo]:
    if source == "patterns":
        return generate_pattern_stock_list()
    if source == "eastmoney":
        return fetch_a_share_list()
    try:
        stocks = fetch_a_share_list()
        if stocks:
            return stocks
    except Exception as exc:
        print(f"eastmoney stock list unavailable, falling back to code patterns: {exc}", flush=True)
    return generate_pattern_stock_list()


def dedupe_stocks(stocks: list[StockInfo]) -> list[StockInfo]:
    by_code: dict[str, StockInfo] = {}
    for stock in stocks:
        by_code[stock.code] = stock
    return sorted(by_code.values(), key=lambda item: item.code)


def fetch_daily_rows(stock: StockInfo, start: str, end: str, provider: str = "auto") -> list[dict[str, Any]]:
    if provider == "sina":
        return fetch_sina_daily_rows(stock, start, end)
    if provider == "tencent":
        return fetch_tencent_daily_rows(stock, start, end)
    try:
        return fetch_tencent_daily_rows(stock, start, end)
    except Exception:
        return fetch_sina_daily_rows(stock, start, end)


def fetch_tencent_daily_rows(stock: StockInfo, start: str, end: str) -> list[dict[str, Any]]:
    symbol = stock.code.replace(".", "")
    url = f"{TENCENT_KLINE_URL}?param={symbol},day,{start},{end},800,qfq"
    payload = fetch_json_with_retries(url, timeout=10)
    data = payload.get("data", {}).get(symbol, {}) or {}
    klines = data.get("qfqday") or data.get("day") or []
    rows: list[dict[str, Any]] = []
    for item in klines:
        if len(item) < 6:
            continue
        close = to_float(item[2])
        volume = to_float(item[5])
        rows.append(
            {
                "date": item[0],
                "open": to_float(item[1]),
                "high": to_float(item[3]),
                "low": to_float(item[4]),
                "close": close,
                "volume": volume,
                "amount": round(close * volume * 100, 2),
                "industry": stock.industry,
            }
        )
    return rows


def fetch_sina_daily_rows(stock: StockInfo, start: str, end: str) -> list[dict[str, Any]]:
    symbol = stock.code.replace(".", "")
    params = {"symbol": symbol, "scale": 240, "ma": "no", "datalen": 900}
    text = fetch_text(f"{SINA_KLINE_URL}?{urlencode(params)}")
    match = re.search(r"=\((\[.*\])\);?\s*$", text, flags=re.S)
    if not match:
        return []
    items = json.loads(match.group(1))
    rows: list[dict[str, Any]] = []
    for item in items:
        day = str(item.get("day", ""))
        if day < start or day > end:
            continue
        close = to_float(item.get("close"))
        volume = to_float(item.get("volume"))
        rows.append(
            {
                "date": day,
                "open": to_float(item.get("open")),
                "high": to_float(item.get("high")),
                "low": to_float(item.get("low")),
                "close": close,
                "volume": volume,
                "amount": round(close * volume, 2),
                "industry": stock.industry,
            }
        )
    return rows


def fetch_text(url: str, timeout: int = 10) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
        ),
        "Accept": "*/*",
        "Referer": "https://finance.sina.com.cn/",
    }
    request = Request(url, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def write_stock_csv(data_dir: Path, stock: StockInfo, rows: list[dict[str, Any]]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{stock.code}.csv"
    tmp_path = data_dir / f"{stock.code}.csv.tmp"
    with tmp_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, path)


def download_one(data_dir: Path, stock: StockInfo, start: str, end: str, resume: bool, provider: str) -> dict[str, Any]:
    path = data_dir / f"{stock.code}.csv"
    if resume and path.exists() and path.stat().st_size > 100:
        return {"code": stock.code, "status": "skipped"}
    rows = fetch_daily_rows(stock, start, end, provider)
    if not rows:
        return {"code": stock.code, "status": "empty"}
    write_stock_csv(data_dir, stock, rows)
    return {"code": stock.code, "status": "ok", "rows": len(rows)}


def download_history(
    data_dir: str | Path,
    start: str,
    end: str,
    workers: int = 12,
    limit: int | None = None,
    resume: bool = False,
    universe_source: str = "auto",
    prefixes: list[str] | None = None,
    provider: str = "auto",
) -> dict[str, Any]:
    root = Path(data_dir)
    started = time.time()
    stocks = fetch_stock_universe(universe_source)
    if prefixes:
        normalized_prefixes = tuple(prefix.lower() for prefix in prefixes)
        stocks = [stock for stock in stocks if stock.code.lower().startswith(normalized_prefixes)]
    if limit:
        stocks = stocks[:limit]

    counts = {"ok": 0, "skipped": 0, "empty": 0, "failed": 0}
    failures: list[dict[str, str]] = []
    rows_written = 0

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(download_one, root, stock, start, end, resume, provider) for stock in stocks]
        for idx, future in enumerate(as_completed(futures), start=1):
            try:
                result = future.result()
            except Exception as exc:
                counts["failed"] += 1
                failures.append({"code": "unknown", "error": str(exc)})
                continue
            status = result.get("status", "failed")
            counts[status] = counts.get(status, 0) + 1
            rows_written += int(result.get("rows", 0) or 0)
            if status not in {"ok", "skipped"}:
                failures.append({"code": str(result.get("code", "")), "error": status})
            if idx % 200 == 0:
                print(f"progress {idx}/{len(stocks)} ok={counts['ok']} failed={counts['failed']}", flush=True)

    csv_count = len(list(root.glob("*.csv"))) if root.exists() else 0
    return {
        "status": "ok" if counts["ok"] or counts["skipped"] else "unavailable",
        "data_dir": str(root),
        "start": start,
        "end": end,
        "universe_source": universe_source,
        "provider": provider,
        "prefixes": prefixes or [],
        "stock_count": len(stocks),
        "csv_count": csv_count,
        "rows_written": rows_written,
        "counts": counts,
        "failures": failures[:30],
        "elapsed_seconds": round(time.time() - started, 2),
        "note": "amount is approximated as close * volume * 100 because Tencent daily K-line does not return turnover amount.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch A-share historical daily CSV files for local backtests")
    parser.add_argument("--data-dir", default="D:/stock/data")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default=date.today().isoformat())
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=0, help="Optional stock limit for smoke testing")
    parser.add_argument("--resume", action="store_true", help="Skip existing non-empty CSV files")
    parser.add_argument("--prefix", action="append", default=[], help="Only fetch codes with this prefix, e.g. sh.688")
    parser.add_argument("--provider", choices=["auto", "tencent", "sina"], default="auto")
    parser.add_argument(
        "--universe-source",
        choices=["auto", "eastmoney", "patterns"],
        default="auto",
        help="Stock universe source. patterns enumerates common SH/SZ A-share code ranges.",
    )
    args = parser.parse_args()
    result = download_history(
        data_dir=args.data_dir,
        start=args.start,
        end=args.end,
        workers=args.workers,
        limit=args.limit or None,
        resume=args.resume,
        universe_source=args.universe_source,
        prefixes=args.prefix or None,
        provider=args.provider,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

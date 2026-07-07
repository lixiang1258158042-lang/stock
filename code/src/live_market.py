from __future__ import annotations

import json
import subprocess
import time
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen


EASTMONEY_CLIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"


def fetch_live_a_share_quotes(limit: int = 200, timeout: int = 8) -> list[dict[str, Any]]:
    params = {
        "pn": 1,
        "pz": limit,
        "po": 1,
        "np": 1,
        "fltt": 2,
        "invt": 2,
        "fid": "f6",
        "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
        "fields": "f2,f3,f5,f6,f8,f12,f13,f14,f15,f16,f17,f18",
    }
    url = f"{EASTMONEY_CLIST_URL}?{urlencode(params)}"
    payload = fetch_json_with_retries(url, timeout=timeout)
    rows = payload.get("data", {}).get("diff", []) or []
    return [normalize_quote(row) for row in rows if is_valid_quote(row)]


def fetch_json_with_retries(url: str, timeout: int = 8, attempts: int = 3) -> dict[str, Any]:
    last_error: Exception | None = None
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/126.0 Safari/537.36"
        ),
        "Accept": "application/json,text/plain,*/*",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        "Connection": "close",
        "Referer": "https://quote.eastmoney.com/",
    }
    for attempt in range(attempts):
        try:
            request = Request(url, headers=headers)
            with urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            last_error = exc
            if attempt < attempts - 1:
                time.sleep(0.6 * (attempt + 1))
    try:
        return fetch_json_with_powershell(url, timeout=timeout + 5)
    except Exception as exc:
        raise RuntimeError(str(last_error or exc))


def fetch_json_with_powershell(url: str, timeout: int = 15) -> dict[str, Any]:
    safe_url = url.replace("'", "''")
    command = (
        "$ProgressPreference='SilentlyContinue'; "
        "[Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; "
        f"Invoke-RestMethod -Uri '{safe_url}' | ConvertTo-Json -Depth 12"
    )
    completed = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", command],
        capture_output=True,
        timeout=timeout,
        check=True,
    )
    stdout = completed.stdout.decode("utf-8-sig", errors="replace")
    return json.loads(stdout)


def check_live_source(timeout: int = 5) -> dict[str, Any]:
    try:
        quotes = fetch_live_a_share_quotes(limit=3, timeout=timeout)
        return {
            "ready": bool(quotes),
            "source": "eastmoney_live",
            "sample_count": len(quotes),
            "error": None,
        }
    except Exception as exc:
        return {
            "ready": False,
            "source": "eastmoney_live",
            "sample_count": 0,
            "error": str(exc),
        }


def build_live_recommendations(config: dict[str, Any], limit: int = 200) -> dict[str, Any]:
    quotes = fetch_live_a_share_quotes(limit=limit)
    candidates = [score_live_quote(quote) for quote in quotes]
    candidates = [item for item in candidates if item["score"] >= 60]
    candidates.sort(key=lambda item: (-item["score"], -item["amount"], -item["pct_chg"]))
    max_items = int(config.get("recommendation", {}).get("max_results", 10))
    recommendations = [format_live_recommendation(item, config) for item in candidates[:max_items]]
    return {
        "source": "eastmoney_live",
        "mode": "live_recommendation",
        "count": len(recommendations),
        "recommendations": recommendations,
        "note": "实时行情推荐是热点轨观察列表，不是直接买入指令；胜率需经过历史信号回放后才能统计。",
    }


def is_valid_quote(row: dict[str, Any]) -> bool:
    return to_float(row.get("f2")) > 0 and to_float(row.get("f6")) > 0 and str(row.get("f12", "")).isdigit()


def normalize_quote(row: dict[str, Any]) -> dict[str, Any]:
    market = "sh" if str(row.get("f13")) == "1" else "sz"
    code = str(row.get("f12"))
    price = to_float(row.get("f2"))
    preclose = to_float(row.get("f18"))
    high = to_float(row.get("f15"))
    low = to_float(row.get("f16"))
    open_price = to_float(row.get("f17"))
    amount = to_float(row.get("f6"))
    pct_chg = to_float(row.get("f3"))
    turnover = to_float(row.get("f8"))
    return {
        "code": f"{market}.{code}",
        "name": str(row.get("f14", "")),
        "price": price,
        "pct_chg": pct_chg,
        "volume": to_float(row.get("f5")),
        "amount": amount,
        "turnover": turnover,
        "high": high,
        "low": low,
        "open": open_price,
        "preclose": preclose,
        "intraday_position": (price - low) / (high - low) if high > low else 0.5,
    }


def score_live_quote(quote: dict[str, Any]) -> dict[str, Any]:
    score = 0
    amount = quote["amount"]
    pct = quote["pct_chg"]
    turnover = quote["turnover"]
    position = quote["intraday_position"]

    if amount >= 500_000_000:
        score += 30
    elif amount >= 200_000_000:
        score += 22
    elif amount >= 80_000_000:
        score += 14

    if 2 <= pct <= 9.5:
        score += 28
    elif 0.8 <= pct < 2:
        score += 16
    elif 9.5 < pct <= 20:
        score += 10

    if turnover >= 5:
        score += 16
    elif turnover >= 2:
        score += 10

    if position >= 0.72:
        score += 16
    elif position >= 0.55:
        score += 8

    if quote["price"] < 3:
        score -= 20
    if pct < 0:
        score -= 30

    return {**quote, "score": max(score, 0)}


def format_live_recommendation(item: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    price = item["price"]
    buy_low = price * 0.985
    buy_high = price * 1.015
    stop_loss = price * 0.92
    take_profit_1 = price * 1.08
    take_profit_2 = price * 1.15
    amount = item["amount"]
    hot_fund = float(config.get("funds", {}).get("hot_track", 45000))
    position_amount = min(hot_fund * 0.18, 8100)
    strength = "热点强观察" if item["score"] >= 78 else "热点观察"
    return {
        "code": item["code"],
        "name": item["name"],
        "track": "hot",
        "track_label": "热点轨-实时动量",
        "strength": strength,
        "score": item["score"],
        "reference_price": round(price, 2),
        "pct_chg": round(item["pct_chg"], 2),
        "amount": round(amount, 2),
        "turnover": round(item["turnover"], 2),
        "buy_point": f"{buy_low:.2f} - {buy_high:.2f}",
        "stop_loss": round(stop_loss, 2),
        "take_profit": f"{take_profit_1:.2f} / {take_profit_2:.2f}",
        "position_amount": round(position_amount, 2),
        "sell_rule": "跌破止损价退出；冲高后跌破分时均价或次日弱于大盘时减仓。",
        "advice": "观察，不等于买入。若次日高开远离买点不追；只在回踩买点区间且市场强度不转弱时小仓试错。",
    }


def to_float(value: Any) -> float:
    try:
        if value in (None, "-"):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0

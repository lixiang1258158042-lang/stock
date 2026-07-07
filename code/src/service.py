from __future__ import annotations

import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from advisor import generate_backtest_report, generate_holding_advice, generate_recommendations, get_system_status
from main import (
    load_config,
    run_audit_command,
    run_daily,
    run_evaluate_command,
)
from quick_backtest import run_quick_hot_backtest


class StockServiceHandler(BaseHTTPRequestHandler):
    config: dict[str, Any] = {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        query = {key: values[-1] for key, values in parse_qs(parsed.query).items()}

        try:
            if parsed.path == "/health":
                self._json({"status": "ok", "service": "dual-track-stock"})
            elif parsed.path == "/status":
                self._json(get_system_status(self.config))
            elif parsed.path == "/":
                self._html(render_index_html())
            elif parsed.path == "/recommend":
                date = query.get("date") or None
                self._json(generate_recommendations(self.config, date))
            elif parsed.path == "/backtest-report":
                start = self._required(query, "start")
                end = self._required(query, "end")
                horizon = int(query.get("horizon", "20"))
                self._json(generate_backtest_report(self.config, start, end, horizon))
            elif parsed.path == "/quick-backtest":
                start = query.get("start", "2025-06-29")
                end = query.get("end", "2026-06-29")
                horizon = int(query.get("horizon", "10"))
                universe_limit = int(query.get("universe_limit", "80"))
                daily_top_n = int(query.get("daily_top_n", "10"))
                codes = [item.strip() for item in query.get("codes", "").split(",") if item.strip()]
                self._json(
                    run_quick_hot_backtest(
                        start=start,
                        end=end,
                        horizon=horizon,
                        universe_limit=universe_limit,
                        daily_top_n=daily_top_n,
                        codes=codes or None,
                    )
                )
            elif parsed.path == "/daily":
                date = self._required(query, "date")
                signals = run_daily(date, self.config)
                self._json({"date": date, "signals": signals})
            elif parsed.path == "/evaluate":
                start = self._required(query, "start")
                end = self._required(query, "end")
                horizon = int(query.get("horizon", "20"))
                self._json(run_evaluate_command(start, end, horizon, self.config))
            elif parsed.path == "/audit":
                code = self._required(query, "code")
                date = self._required(query, "date")
                horizon = int(query.get("horizon", "20"))
                self._json(run_audit_command(code, date, horizon, self.config))
            else:
                self._json(
                    {
                        "error": "not found",
                        "routes": [
                            "/health",
                            "/status",
                            "/recommend?date=2026-07-06",
                            "/backtest-report?start=2025-06-29&end=2026-06-29&horizon=20",
                            "/quick-backtest?start=2025-06-29&end=2026-06-29&horizon=10",
                            "/holding-advice",
                            "/daily?date=2026-07-06",
                            "/evaluate?start=2025-06-29&end=2026-06-29&horizon=20",
                            "/audit?code=sz.002709&date=2026-07-06&horizon=20",
                        ],
                    },
                    status=404,
                )
        except ValueError as exc:
            self._json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/holding-advice":
                payload = self._read_json_body()
                holdings = payload.get("holdings", [])
                if not isinstance(holdings, list) or not holdings:
                    raise ValueError("holdings must be a non-empty list")
                self._json(generate_holding_advice(self.config, holdings))
            else:
                self._json({"error": "not found"}, status=404)
        except ValueError as exc:
            self._json({"error": str(exc)}, status=400)
        except Exception as exc:
            self._json({"error": str(exc)}, status=500)

    def log_message(self, fmt: str, *args: Any) -> None:
        safe_log("%s - %s" % (self.address_string(), fmt % args))

    def _required(self, query: dict[str, str], name: str) -> str:
        value = query.get(name)
        if not value:
            raise ValueError(f"missing required query parameter: {name}")
        return value

    def _json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8")
        return json.loads(raw)

    def _html(self, html: str, status: int = 200) -> None:
        body = html.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual track stock HTTP service")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "config" / "config.yaml"),
    )
    args = parser.parse_args()

    StockServiceHandler.config = load_config(args.config)
    server = ThreadingHTTPServer((args.host, args.port), StockServiceHandler)
    safe_log(f"dual-track-stock service listening on http://{args.host}:{args.port}")
    server.serve_forever()


def safe_log(message: str) -> None:
    if sys.stdout:
        print(message, flush=True)


def render_frontend_html() -> str:
    html_path = Path(__file__).resolve().parents[1] / "static" / "index.html"
    return html_path.read_text(encoding="utf-8")


def render_legacy_frontend_html() -> str:
    return r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>双轨股票推荐系统</title>
  <style>
    :root {
      --bg: #f4f6f8;
      --panel: #ffffff;
      --ink: #172033;
      --muted: #667085;
      --line: #d9dee7;
      --accent: #0f766e;
      --blue: #1d4ed8;
      --danger: #b42318;
      --ok: #047857;
      --warn: #b54708;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font: 14px/1.55 "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
    }
    header {
      background: #111827;
      color: white;
      padding: 22px 28px;
      border-bottom: 1px solid #263244;
    }
    .header-inner {
      max-width: 1200px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      gap: 18px;
      align-items: center;
    }
    h1 { margin: 0; font-size: 24px; }
    .subtitle { color: #cbd5e1; margin-top: 4px; }
    .health {
      border: 1px solid rgba(255,255,255,.18);
      border-radius: 8px;
      padding: 8px 12px;
      background: rgba(255,255,255,.08);
      white-space: nowrap;
    }
    main {
      max-width: 1200px;
      margin: 22px auto 42px;
      padding: 0 18px;
    }
    .modules {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 18px;
      align-items: start;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: 0 10px 25px rgba(15, 23, 42, .07);
      overflow: hidden;
    }
    .card h2 {
      margin: 0;
      padding: 16px 18px 6px;
      font-size: 18px;
    }
    .card .desc {
      padding: 0 18px 12px;
      color: var(--muted);
      min-height: 34px;
    }
    .body {
      padding: 16px 18px 18px;
      border-top: 1px solid var(--line);
      display: grid;
      gap: 12px;
    }
    .row {
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 10px;
    }
    label {
      display: block;
      margin-bottom: 5px;
      color: var(--muted);
      font-size: 12px;
    }
    input, select {
      width: 100%;
      height: 38px;
      border: 1px solid #cfd6e1;
      border-radius: 7px;
      padding: 8px 10px;
      color: var(--ink);
      background: white;
      outline: none;
    }
    input:focus, select:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(15, 118, 110, .12);
    }
    button {
      height: 40px;
      border: 0;
      border-radius: 7px;
      color: white;
      background: var(--accent);
      font-weight: 700;
      cursor: pointer;
    }
    button.blue { background: var(--blue); }
    button.light {
      background: #eef2f7;
      color: #344054;
      border: 1px solid var(--line);
    }
    button:disabled { opacity: .55; cursor: not-allowed; }
    .holding-row {
      display: grid;
      grid-template-columns: 1.1fr .8fr .8fr .7fr .8fr 40px;
      gap: 8px;
      align-items: end;
    }
    .remove {
      height: 38px;
      background: #fee2e2;
      color: #991b1b;
      border: 1px solid #fecaca;
    }
    .result-card {
      margin-top: 18px;
    }
    .summary {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 14px;
    }
    .metric {
      background: #f8fafc;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      min-height: 74px;
    }
    .metric .k { color: var(--muted); font-size: 12px; }
    .metric .v { margin-top: 6px; font-size: 19px; font-weight: 800; }
    table {
      width: 100%;
      border-collapse: collapse;
      background: white;
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
    }
    th, td {
      border-bottom: 1px solid var(--line);
      padding: 9px 10px;
      text-align: left;
      vertical-align: top;
    }
    th {
      background: #f8fafc;
      color: #475467;
      font-size: 12px;
      white-space: nowrap;
    }
    tr:last-child td { border-bottom: 0; }
    .pill {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 700;
      background: #e0f2fe;
      color: #075985;
      white-space: nowrap;
    }
    .pill.hot { background: #fee2e2; color: #991b1b; }
    .pill.value { background: #dcfce7; color: #166534; }
    .pill.sell { background: #fee2e2; color: var(--danger); }
    .pill.hold { background: #dcfce7; color: var(--ok); }
    .pill.watch { background: #fef3c7; color: var(--warn); }
    .empty {
      padding: 34px 18px;
      border: 1px dashed #c5cedb;
      border-radius: 8px;
      background: #f8fafc;
      color: var(--muted);
      text-align: center;
    }
    .note {
      color: var(--muted);
      font-size: 12px;
    }
    pre {
      margin: 12px 0 0;
      padding: 12px;
      border-radius: 8px;
      background: #0b1020;
      color: #dbeafe;
      overflow: auto;
      max-height: 280px;
      font-size: 12px;
    }
    @media (max-width: 980px) {
      .modules { grid-template-columns: 1fr; }
      .summary { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .holding-row { grid-template-columns: 1fr 1fr; }
      .remove { width: 100%; }
    }
  </style>
</head>
<body>
  <header>
    <div class="header-inner">
      <div>
        <h1>双轨股票推荐系统</h1>
        <div class="subtitle">股票推荐 + 持仓后续建议</div>
      </div>
      <div id="health" class="health">服务检查中</div>
    </div>
  </header>
  <main>
    <div class="modules">
      <section class="card">
        <h2>模块一：股票推荐</h2>
        <div class="desc">点击开始，生成未来可买的股票列表、买点、卖点和仓位建议。</div>
        <div class="body">
          <div class="row">
            <div>
              <label>推荐日期</label>
              <input id="recommendDate" type="date" />
            </div>
            <div>
              <label>模式</label>
              <select id="recommendMode">
                <option value="latest">使用最新数据</option>
                <option value="date">使用指定日期</option>
              </select>
            </div>
          </div>
          <button id="recommendBtn">开始推荐</button>
          <div class="note">推荐基于本地 D:\stock\data 的股票 CSV。没有数据时会提示先导入数据。</div>
        </div>
      </section>

      <section class="card">
        <h2>模块二：持仓股票建议</h2>
        <div class="desc">手动填写持仓股票、成本价、现价和仓位，生成后续处理建议。</div>
        <div class="body">
          <div id="holdingRows"></div>
          <button id="addHoldingBtn" class="light">添加一行持仓</button>
          <button id="holdingBtn" class="blue">生成后续建议</button>
          <div class="note">即使没有本地行情，也会按你填写的成本价和现价生成基础风控建议。</div>
        </div>
      </section>
    </div>

    <section class="card result-card">
      <h2>输出结果</h2>
      <div class="body">
        <div id="summary" class="summary"></div>
        <div id="result"><div class="empty">请先点击“开始推荐”或“生成后续建议”。</div></div>
      </div>
    </section>
  </main>

  <template id="holdingTemplate">
    <div class="holding-row">
      <div>
        <label>股票代码</label>
        <input class="h-code" placeholder="例如 sz.002709" />
      </div>
      <div>
        <label>成本价</label>
        <input class="h-cost" type="number" step="0.001" placeholder="买入价" />
      </div>
      <div>
        <label>现价</label>
        <input class="h-current" type="number" step="0.001" placeholder="当前价" />
      </div>
      <div>
        <label>股数</label>
        <input class="h-shares" type="number" step="100" placeholder="股数" />
      </div>
      <div>
        <label>类型</label>
        <select class="h-track">
          <option value="hot">热点轨</option>
          <option value="value">价值轨</option>
        </select>
      </div>
      <button class="remove" type="button">删</button>
    </div>
  </template>

  <script>
    const $ = (id) => document.getElementById(id);
    const today = new Date().toISOString().slice(0, 10);
    $("recommendDate").value = today;

    function addHolding(defaults = {}) {
      const node = $("holdingTemplate").content.cloneNode(true);
      const row = node.querySelector(".holding-row");
      row.querySelector(".h-code").value = defaults.code || "sz.002709";
      row.querySelector(".h-cost").value = defaults.cost_price || "";
      row.querySelector(".h-current").value = defaults.current_price || "";
      row.querySelector(".h-shares").value = defaults.shares || "";
      row.querySelector(".h-track").value = defaults.track || "hot";
      row.querySelector(".remove").onclick = () => {
        if (document.querySelectorAll(".holding-row").length > 1) row.remove();
      };
      $("holdingRows").appendChild(node);
    }
    addHolding();

    $("addHoldingBtn").onclick = () => addHolding({ code: "" });

    async function requestJson(url, options) {
      setLoading(true);
      try {
        const res = await fetch(url, options);
        const text = await res.text();
        try { return JSON.parse(text); } catch { return { error: text || "返回不是 JSON" }; }
      } catch (err) {
        return { error: String(err) };
      } finally {
        setLoading(false);
      }
    }

    function setLoading(loading) {
      document.querySelectorAll("button").forEach((btn) => btn.disabled = loading);
    }

    $("recommendBtn").onclick = async () => {
      const useDate = $("recommendMode").value === "date";
      const url = useDate ? `/recommend?date=${$("recommendDate").value}` : "/recommend";
      renderRecommendation(await requestJson(url));
    };

    $("holdingBtn").onclick = async () => {
      const holdings = [...document.querySelectorAll(".holding-row")].map((row) => ({
        code: row.querySelector(".h-code").value,
        cost_price: row.querySelector(".h-cost").value,
        current_price: row.querySelector(".h-current").value,
        shares: row.querySelector(".h-shares").value,
        track: row.querySelector(".h-track").value,
      })).filter((item) => item.code);
      renderHoldingAdvice(await requestJson("/holding-advice", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ holdings }),
      }));
    };

    function renderRecommendation(payload) {
      if (payload.error) return renderError(payload);
      const rows = payload.recommendations || [];
      renderSummary([
        ["日期", payload.date || "-"],
        ["市场环境", payload.environment || "-"],
        ["推荐数量", rows.length],
        ["状态", rows.length ? "有候选" : "暂无候选"],
      ]);
      if (!rows.length) {
        $("result").innerHTML = `<div class="empty">当前没有满足条件的可买股票。可检查数据日期，或等待更强信号。</div>${raw(payload)}`;
        return;
      }
      $("result").innerHTML = table(rows, [
        "code", "track", "strength", "score", "industry", "reference_price",
        "buy_point", "stop_loss", "take_profit", "position_amount", "sell_rule", "advice"
      ]);
    }

    function renderHoldingAdvice(payload) {
      if (payload.error) return renderError(payload);
      const rows = payload.holdings || [];
      const riskCount = rows.filter((r) => /止损|退出|减仓/.test(r.action || "")).length;
      renderSummary([
        ["持仓数量", rows.length],
        ["需处理", riskCount],
        ["可持有", rows.length - riskCount],
        ["状态", "已生成"],
      ]);
      if (!rows.length) {
        $("result").innerHTML = `<div class="empty">没有有效持仓，请填写股票代码。</div>`;
        return;
      }
      $("result").innerHTML = table(rows, [
        "code", "track", "cost_price", "current_price", "shares", "market_value",
        "pnl_pct", "action", "stop_loss", "take_profit", "advice"
      ]);
    }

    function renderError(payload) {
      renderSummary([["状态", "失败"], ["原因", "数据/请求问题"], ["数据目录", "D:\\stock\\data"], ["服务", "正常"]]);
      $("result").innerHTML = `<div class="empty">${escapeHtml(payload.error || "请求失败")}</div>${raw(payload)}`;
    }

    function renderSummary(items) {
      $("summary").innerHTML = items.map(([k, v]) =>
        `<div class="metric"><div class="k">${escapeHtml(k)}</div><div class="v">${escapeHtml(v)}</div></div>`
      ).join("");
    }

    function table(rows, cols) {
      return `<table><thead><tr>${cols.map((c) => `<th>${label(c)}</th>`).join("")}</tr></thead><tbody>` +
        rows.map((row) => `<tr>${cols.map((c) => `<td>${formatCell(c, row[c])}</td>`).join("")}</tr>`).join("") +
        `</tbody></table>`;
    }

    function formatCell(key, value) {
      if (value === undefined || value === null || value === "") return "-";
      if (key === "track") return `<span class="pill ${value}">${value === "value" ? "价值" : "热点"}</span>`;
      if (key === "action") {
        const s = String(value);
        const cls = /止损|退出|减仓/.test(s) ? "sell" : (/谨慎|观察/.test(s) ? "watch" : "hold");
        return `<span class="pill ${cls}">${escapeHtml(s)}</span>`;
      }
      if (key === "pnl_pct") {
        const n = Number(value);
        const cls = n < 0 ? "sell" : "hold";
        return `<span class="pill ${cls}">${escapeHtml(value)}%</span>`;
      }
      return escapeHtml(value);
    }

    function label(key) {
      const labels = {
        code: "股票", track: "轨道", strength: "信号", score: "分数", industry: "行业",
        reference_price: "参考价", buy_point: "买点", stop_loss: "止损", take_profit: "止盈",
        position_amount: "建议金额", sell_rule: "卖点规则", advice: "建议",
        cost_price: "成本价", current_price: "现价", shares: "股数", market_value: "市值",
        pnl_pct: "盈亏", action: "动作"
      };
      return labels[key] || key;
    }

    function raw(payload) {
      return `<pre>${escapeHtml(JSON.stringify(payload, null, 2))}</pre>`;
    }

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    requestJson("/health").then((payload) => {
      $("health").textContent = payload.status === "ok" ? "服务正常" : "服务异常";
      renderSummary([["服务", "正常"], ["推荐模块", "可用"], ["持仓建议", "可用"], ["地址", "127.0.0.1:8765"]]);
    });
  </script>
</body>
</html>"""


def render_index_html() -> str:
    return render_frontend_html()


def render_unused_html() -> str:
    return r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>双轨量化交易系统</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --ink: #1f2937;
      --muted: #6b7280;
      --line: #e5e7eb;
      --accent: #0f766e;
      --accent-2: #2563eb;
      --danger: #b91c1c;
      --warn: #b45309;
      --ok: #047857;
      --shadow: 0 10px 28px rgba(15, 23, 42, 0.08);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font: 14px/1.55 "Microsoft YaHei", "Segoe UI", Arial, sans-serif;
    }
    header {
      background: #101827;
      color: white;
      padding: 22px 28px;
    }
    .top {
      max-width: 1180px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      gap: 20px;
      align-items: center;
    }
    h1 { margin: 0; font-size: 24px; font-weight: 700; }
    .sub { margin-top: 5px; color: #cbd5e1; }
    .health {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border: 1px solid rgba(255,255,255,.16);
      border-radius: 8px;
      background: rgba(255,255,255,.07);
      white-space: nowrap;
    }
    .dot { width: 9px; height: 9px; border-radius: 99px; background: #94a3b8; }
    .dot.ok { background: #34d399; }
    main {
      max-width: 1180px;
      margin: 22px auto 42px;
      padding: 0 20px;
      display: grid;
      grid-template-columns: 380px 1fr;
      gap: 18px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      box-shadow: var(--shadow);
    }
    .panel h2 {
      margin: 0;
      padding: 16px 18px 8px;
      font-size: 16px;
    }
    .panel-body { padding: 14px 18px 18px; }
    .stack { display: grid; gap: 14px; }
    label {
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 5px;
    }
    input, select {
      width: 100%;
      height: 38px;
      border: 1px solid #d1d5db;
      border-radius: 7px;
      padding: 7px 10px;
      color: var(--ink);
      background: white;
      outline: none;
    }
    input:focus, select:focus {
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(15, 118, 110, .12);
    }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    button {
      height: 40px;
      border: 0;
      border-radius: 7px;
      background: var(--accent);
      color: white;
      font-weight: 700;
      cursor: pointer;
    }
    button.secondary { background: var(--accent-2); }
    button:disabled { opacity: .55; cursor: not-allowed; }
    .tabs {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      padding: 10px;
      border-bottom: 1px solid var(--line);
    }
    .tab {
      background: #eef2f7;
      color: #334155;
      height: 36px;
    }
    .tab.active { background: #101827; color: white; }
    .section { display: none; }
    .section.active { display: grid; gap: 14px; }
    .status-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
    }
    .metric {
      background: #f8fafc;
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 13px;
      min-height: 78px;
    }
    .metric .k { color: var(--muted); font-size: 12px; }
    .metric .v { margin-top: 7px; font-size: 20px; font-weight: 800; }
    .result {
      margin-top: 14px;
      border-top: 1px solid var(--line);
      padding-top: 14px;
    }
    .empty {
      padding: 38px 18px;
      text-align: center;
      color: var(--muted);
      background: #f8fafc;
      border: 1px dashed #cbd5e1;
      border-radius: 8px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      background: white;
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
    }
    th, td {
      border-bottom: 1px solid var(--line);
      padding: 9px 10px;
      text-align: left;
      vertical-align: top;
    }
    th { background: #f8fafc; color: #475569; font-size: 12px; }
    tr:last-child td { border-bottom: 0; }
    .pill {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      background: #e0f2fe;
      color: #075985;
      font-size: 12px;
      font-weight: 700;
    }
    .pill.hot { background: #fee2e2; color: #991b1b; }
    .pill.value { background: #dcfce7; color: #166534; }
    .pill.bad { background: #fee2e2; color: var(--danger); }
    .pill.good { background: #dcfce7; color: var(--ok); }
    pre {
      margin: 0;
      padding: 14px;
      background: #0b1020;
      color: #dbeafe;
      border-radius: 8px;
      overflow: auto;
      max-height: 360px;
      font-size: 12px;
    }
    .note {
      color: var(--muted);
      font-size: 12px;
      margin-top: 8px;
    }
    @media (max-width: 900px) {
      main { grid-template-columns: 1fr; }
      .status-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .top { align-items: flex-start; flex-direction: column; }
    }
  </style>
</head>
<body>
  <header>
    <div class="top">
      <div>
        <h1>双轨量化交易系统</h1>
        <div class="sub">热点轨 robust_v1 + 价值轨 legacy repair</div>
      </div>
      <div class="health"><span id="healthDot" class="dot"></span><span id="healthText">检查服务中</span></div>
    </div>
  </header>
  <main>
    <div class="panel">
      <div class="tabs">
        <button class="tab active" data-tab="daily">今日信号</button>
        <button class="tab" data-tab="audit">单票审计</button>
        <button class="tab" data-tab="evaluate">准确性</button>
      </div>
      <div class="panel-body">
        <section id="daily" class="section active">
          <div>
            <label>交易日期</label>
            <input id="dailyDate" type="date" />
          </div>
          <button id="dailyBtn">生成信号</button>
          <div class="note">读取 D:\stock\data 的 CSV，本地没数据时会显示缺数据提示。</div>
        </section>
        <section id="audit" class="section">
          <div>
            <label>股票代码</label>
            <input id="auditCode" value="sz.002709" />
          </div>
          <div class="row">
            <div>
              <label>信号日期</label>
              <input id="auditDate" type="date" />
            </div>
            <div>
              <label>观察天数</label>
              <input id="auditHorizon" type="number" min="1" max="120" value="20" />
            </div>
          </div>
          <button id="auditBtn" class="secondary">审计股票</button>
        </section>
        <section id="evaluate" class="section">
          <div class="row">
            <div>
              <label>开始日期</label>
              <input id="evalStart" type="date" value="2025-06-29" />
            </div>
            <div>
              <label>结束日期</label>
              <input id="evalEnd" type="date" />
            </div>
          </div>
          <div>
            <label>观察天数</label>
            <input id="evalHorizon" type="number" min="1" max="120" value="20" />
          </div>
          <button id="evalBtn">评估准确性</button>
        </section>
      </div>
    </div>
    <div class="panel">
      <h2>结果</h2>
      <div class="panel-body">
        <div id="summary" class="status-grid"></div>
        <div id="result" class="result"><div class="empty">选择左侧功能开始。</div></div>
      </div>
    </div>
  </main>
  <script>
    const $ = (id) => document.getElementById(id);
    const today = new Date().toISOString().slice(0, 10);
    $("dailyDate").value = today;
    $("auditDate").value = today;
    $("evalEnd").value = today;

    document.querySelectorAll(".tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
        document.querySelectorAll(".section").forEach((s) => s.classList.remove("active"));
        btn.classList.add("active");
        $(btn.dataset.tab).classList.add("active");
      });
    });

    async function getJson(url) {
      setLoading(true);
      try {
        const res = await fetch(url);
        const text = await res.text();
        try { return JSON.parse(text); } catch { return { raw: text }; }
      } finally {
        setLoading(false);
      }
    }

    function setLoading(loading) {
      document.querySelectorAll("button").forEach((btn) => {
        if (!btn.classList.contains("tab")) btn.disabled = loading;
      });
    }

    function metric(name, value) {
      return `<div class="metric"><div class="k">${escapeHtml(name)}</div><div class="v">${escapeHtml(value ?? "-")}</div></div>`;
    }

    function renderSummary(items) {
      $("summary").innerHTML = items.map(([k, v]) => metric(k, v)).join("");
    }

    function renderDaily(payload) {
      if (payload.error) return renderError(payload);
      const signals = payload.signals || [];
      renderSummary([["日期", payload.date], ["信号数", signals.length], ["服务", "运行中"], ["数据", signals.length ? "已加载" : "无信号"]]);
      if (!signals.length) {
        $("result").innerHTML = `<div class="empty">没有信号，或本地数据不足。</div><pre>${escapeHtml(JSON.stringify(payload, null, 2))}</pre>`;
        return;
      }
      $("result").innerHTML = table(signals, ["code", "track", "signal_score", "is_top", "industry", "price", "allocated_amount", "reason"]);
    }

    function renderAudit(payload) {
      if (payload.error) return renderError(payload);
      const perf = payload.forward_performance || {};
      renderSummary([
        ["代码", payload.code],
        ["是否推荐", payload.recommended ? "是" : "否"],
        ["最大回撤", pct(perf.max_drawdown_pct)],
        ["最终收益", pct(perf.final_return_pct)]
      ]);
      const parts = [];
      if (payload.matched_signals?.length) parts.push(`<h3>匹配信号</h3>${table(payload.matched_signals, ["code", "track", "signal_score", "is_top", "price", "allocated_amount", "reason"])}`);
      parts.push(`<h3>前向表现</h3>${kv(perf)}`);
      parts.push(`<h3>当日诊断</h3>${kv(payload.snapshot || {})}`);
      parts.push(`<h3>原始 JSON</h3><pre>${escapeHtml(JSON.stringify(payload, null, 2))}</pre>`);
      $("result").innerHTML = parts.join("");
    }

    function renderEvaluate(payload) {
      if (payload.error) return renderError(payload);
      renderSummary([
        ["信号数", payload.signals],
        ["胜率", pct(payload.win_rate_pct)],
        ["坏信号率", pct(payload.bad_signal_rate_pct)],
        ["平均收益", pct(payload.avg_forward_return_pct)]
      ]);
      const worst = payload.worst_signals || [];
      $("result").innerHTML =
        `<h3>分轨统计</h3>${kv(payload.by_track || {})}` +
        `<h3>最差信号</h3>${worst.length ? table(worst, ["code", "track", "signal_score", "final_return_pct", "max_drawdown_pct", "hard_stop_8pct_date"]) : '<div class="empty">没有可评估信号。</div>'}` +
        `<h3>原始 JSON</h3><pre>${escapeHtml(JSON.stringify(payload, null, 2))}</pre>`;
    }

    function renderError(payload) {
      renderSummary([["状态", "需要处理"], ["原因", "数据或请求错误"], ["服务", "运行中"], ["数据目录", "D:\\stock\\data"]]);
      $("result").innerHTML = `<div class="empty">${escapeHtml(payload.error || "请求失败")}</div><pre>${escapeHtml(JSON.stringify(payload, null, 2))}</pre>`;
    }

    function table(rows, cols) {
      return `<table><thead><tr>${cols.map(c => `<th>${escapeHtml(c)}</th>`).join("")}</tr></thead><tbody>` +
        rows.map(row => `<tr>${cols.map(c => `<td>${formatCell(c, row[c])}</td>`).join("")}</tr>`).join("") +
        `</tbody></table>`;
    }

    function kv(obj) {
      if (!obj || !Object.keys(obj).length) return `<div class="empty">暂无数据。</div>`;
      return `<table><tbody>${Object.entries(obj).map(([k, v]) => `<tr><th>${escapeHtml(k)}</th><td>${typeof v === "object" ? `<pre>${escapeHtml(JSON.stringify(v, null, 2))}</pre>` : escapeHtml(v)}</td></tr>`).join("")}</tbody></table>`;
    }

    function formatCell(key, value) {
      if (value === undefined || value === null || value === "") return "-";
      if (key === "track") return `<span class="pill ${value}">${escapeHtml(value)}</span>`;
      if (key === "is_top") return value ? `<span class="pill good">TOP</span>` : `<span class="pill">普通</span>`;
      if (String(key).includes("drawdown") || String(value).startsWith("-")) return `<span class="pill bad">${escapeHtml(value)}</span>`;
      return escapeHtml(value);
    }

    function pct(v) {
      return v === undefined || v === null ? "-" : `${v}%`;
    }

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    $("dailyBtn").onclick = async () => renderDaily(await getJson(`/daily?date=${$("dailyDate").value}`));
    $("auditBtn").onclick = async () => renderAudit(await getJson(`/audit?code=${encodeURIComponent($("auditCode").value)}&date=${$("auditDate").value}&horizon=${$("auditHorizon").value}`));
    $("evalBtn").onclick = async () => renderEvaluate(await getJson(`/evaluate?start=${$("evalStart").value}&end=${$("evalEnd").value}&horizon=${$("evalHorizon").value}`));

    getJson("/health").then((payload) => {
      $("healthDot").classList.add("ok");
      $("healthText").textContent = payload.status === "ok" ? "服务正常" : "服务异常";
      renderSummary([["服务", "正常"], ["根页面", "已启用"], ["API", "可用"], ["数据目录", "D:\\stock\\data"]]);
    }).catch(() => {
      $("healthText").textContent = "服务异常";
    });
  </script>
</body>
</html>"""


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log_dir = Path(__file__).resolve().parents[1] / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "service.err.log").write_text(traceback.format_exc(), encoding="utf-8")
        raise

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
合體版 A (Hybrid A) — 本機即時戰情監控儀表板 (Web UI)
============================================================
啟動後開啟 http://127.0.0.1:8765 ，即時顯示：
1. 帳戶與 1,500 U 上限進度 / 累計鎖利 / 持倉明細與 OKX 硬止損價
2. 4 幣種策略雷達 (1D 整體走勢 / 4H 狀態 / 2B 多頭評分 / 45 頭腦分派投票)
3. 即時交易資料與巨鯨動向 (OKX 多空比 Rubik API + 即時大額成交流 + 資金費率)
4. 即時加密市場新聞 (CoinDesk / Cointelegraph RSS，附來源與原文連結)
"""
import os
import sys
import json
import time
import pickle
import datetime
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Any, List

import ccxt
import requests
import xml.etree.ElementTree as ET
import numpy as np
from dotenv import load_dotenv

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)
import hybrid_a_bot as bot

PORT = 8765
_CACHE: Dict[str, Any] = {"ts": 0.0, "payload": None}
_NEWS_CACHE: Dict[str, Any] = {"ts": 0.0, "items": []}


def fetch_market_news(limit: int = 12) -> List[Dict[str, str]]:
    now = time.time()
    if now - _NEWS_CACHE["ts"] < 180 and _NEWS_CACHE["items"]:
        return _NEWS_CACHE["items"]

    feeds = [
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
        ("Cointelegraph", "https://cointelegraph.com/rss"),
    ]
    items: List[Dict[str, str]] = []
    for source_name, url in feeds:
        try:
            resp = requests.get(url, timeout=6, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                continue
            root = ET.fromstring(resp.content)
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "")[:25]
                if title:
                    items.append({
                        "source": source_name,
                        "title": title,
                        "link": link,
                        "published": pub,
                    })
        except Exception:
            continue

    _NEWS_CACHE["ts"] = now
    _NEWS_CACHE["items"] = items[:limit]
    return _NEWS_CACHE["items"]


def fetch_whale_and_sentiment(ex: ccxt.okx) -> Dict[str, Any]:
    """從 OKX 公開數據介面抓取多空人數比與最新大額成交（巨鯨動向代理）。"""
    out: Dict[str, Any] = {"long_short": {}, "whale_trades": [], "sources": []}
    out["sources"].append("OKX v5 Rubik API (/api/v5/rubik/stat/contracts/long-short-account-ratio)")
    out["sources"].append("OKX v5 Market Trades API (/api/v5/market/trades)")

    for s, cfg in bot.COINS.items():
        ccy = s
        try:
            res = ex.public_get_rubik_stat_contracts_long_short_account_ratio({"ccy": ccy, "period": "4H"})
            rows = res.get("data", [])
            if rows:
                out["long_short"][s] = float(rows[0][1])
        except Exception:
            pass

        try:
            trades = ex.fetch_trades(cfg["symbol"], limit=60)
            csize = float(ex.market(cfg["symbol"])["contractSize"])
            big = []
            for tr in trades:
                notional = float(tr["amount"]) * float(tr["price"]) * csize
                big.append({
                    "coin": s,
                    "side": tr["side"].upper(),
                    "price": float(tr["price"]),
                    "usd": round(notional, 1),
                    "time": datetime.datetime.fromtimestamp(tr["timestamp"] / 1000).strftime("%H:%M:%S"),
                })
            big.sort(key=lambda x: x["usd"], reverse=True)
            out["whale_trades"].extend(big[:3])
        except Exception:
            pass

    out["whale_trades"].sort(key=lambda x: x["usd"], reverse=True)
    out["whale_trades"] = out["whale_trades"][:10]
    return out


def infer_45_factions(df, coin_model, brains_spec) -> Dict[str, Any]:
    x_raw = df[bot.ALL_COLS].values[-1:].astype(float)
    xn = np.clip((x_raw - coin_model["mu"]) / coin_model["sd"], -5.0, 5.0)
    p_up = float(bot.predict_head(xn[:, :10], coin_model["m_2b_up"])[0])
    factions = {"channel": 0, "momentum": 0, "flow": 0}
    faction_names = ["channel", "momentum", "flow"]
    total_votes = 0
    for idx, ((cols, _, _, _), mod) in enumerate(zip(brains_spec, coin_model["m_brains"])):
        if float(bot.predict_head(xn[:, cols], mod)[0]) >= 0.50:
            total_votes += 1
            factions[faction_names[idx % 3]] += 1
    return {"p_up": p_up, "vd45": total_votes, "factions": factions}


def collect_status() -> Dict[str, Any]:
    now = time.time()
    if now - _CACHE["ts"] < 25 and _CACHE["payload"] is not None:
        return _CACHE["payload"]

    load_dotenv(os.path.join(BASE_DIR, ".env"))
    is_demo = os.getenv("IS_DEMO", "True").lower() in ("true", "1", "yes")
    pool_cap_u = float(os.getenv("POOL_CAP_U", "1500.0"))
    has_passphrase = bool(os.getenv("OKX_PASSPHRASE", "").strip())

    # 1. Public exchange for market/signals
    ex_pub = bot.create_exchange(require_auth=False)
    tickers = {}
    for s, cfg in bot.COINS.items():
        try:
            t = ex_pub.fetch_ticker(cfg["symbol"])
            tickers[s] = {
                "last": float(t.get("last") or 0.0),
                "pct24h": float(t.get("percentage") or 0.0),
                "vol24h_usd": float(t.get("quoteVolume") or 0.0),
            }
        except Exception:
            tickers[s] = {"last": 0.0, "pct24h": 0.0, "vol24h_usd": 0.0}

    # 2. Load models or train if absent
    dfs = {}
    for s, cfg in bot.COINS.items():
        raw_4h = bot.fetch_4h_history(ex_pub, cfg["symbol"], days=410)
        fmap = bot.fetch_funding_map(ex_pub, cfg["symbol"])
        dfs[s] = bot.build_features_from_4h(raw_4h, fmap)
    bundle = bot.load_or_train_models(dfs, force=False)
    brains_spec = bundle["brains_spec"]

    coins_panel = {}
    for s in bot.COINS:
        df = dfs[s]
        row = df.iloc[-1]
        inf = infer_45_factions(df, bundle["coins"][s], brains_spec)
        d1_b, d1_s, reg = int(row["is_1d_bull"]), int(row["is_1d_bear"]), int(row["regime"])
        if d1_b == 1:
            d1_label = "1D 多頭 (Bull)"
        elif d1_s == 1:
            d1_label = "1D 空頭 (Bear)"
        else:
            d1_label = "1D 震盪 (Neutral)"

        reg_label = {1: "牛市趨勢 (+1)", -1: "熊市趨勢 (-1)", 0: "猴市震盪 (0)"}[reg]
        # Determine strategy stance
        if d1_b == 1 and reg == 1 and inf["p_up"] >= 0.50:
            stance = "符合 2B 做多觀察區"
        elif d1_s == 1 and inf["vd45"] >= 28:
            stance = "符合 45 頭腦做空區"
        elif reg == 0 and float(row["er_4h"]) < 0.16:
            stance = "猴市極端區間待機"
        else:
            stance = "空手觀望（等待共振）"

        coins_panel[s] = {
            "price": tickers[s]["last"] or float(row["close"]),
            "pct24h": tickers[s]["pct24h"],
            "vol24h_usd": tickers[s]["vol24h_usd"],
            "d1_label": d1_label,
            "d1_b": d1_b,
            "d1_s": d1_s,
            "reg": reg,
            "reg_label": reg_label,
            "p_up": round(inf["p_up"], 3),
            "vd45": inf["vd45"],
            "factions": inf["factions"],
            "rsi": round(float(row["rsi"]), 1),
            "z": round(float(row["z_score"]), 2),
            "er": round(float(row["er_4h"]), 3),
            "fr_pct": round(float(row["fr_now"]) * 100, 4),
            "stance": stance,
        }

    # 3. Private account / state
    state = bot.load_state()
    account_info = {
        "mode": "OKX 模擬盤 (Demo)" if is_demo else "OKX 實盤 (LIVE)",
        "auth_ready": has_passphrase,
        "auth_note": "已連線" if has_passphrase else "尚未在 .env 填入 OKX_PASSPHRASE（請補填 OKX API 密碼）",
        "free_usdt": None,
        "total_usdt": None,
        "pool_cap_u": pool_cap_u,
        "total_swept_u": float(state.get("total_swept_u", 0.0)),
        "live_positions": [],
    }

    if has_passphrase:
        try:
            ex_priv = bot.create_exchange(require_auth=True)
            bal = ex_pub if False else ex_priv.fetch_balance({"type": "trading"})
            account_info["free_usdt"] = round(float(bal.get("USDT", {}).get("free") or 0.0), 2)
            account_info["total_usdt"] = round(float(bal.get("USDT", {}).get("total") or 0.0), 2)
            raw_pos = ex_priv.fetch_positions([cfg["symbol"] for cfg in bot.COINS.values()])
            for p in raw_pos:
                cnt = abs(float(p.get("contracts") or 0.0))
                if cnt <= 0:
                    continue
                sym_ccxt = p.get("symbol")
                coin = next((k for k, v in bot.COINS.items() if v["symbol"] == sym_ccxt), sym_ccxt)
                local_p = state.get("positions", {}).get(coin) or {}
                account_info["live_positions"].append({
                    "coin": coin,
                    "side": str(p.get("side", "")).upper(),
                    "contracts": cnt,
                    "entry": float(p.get("entryPrice") or 0.0),
                    "mark": float(p.get("markPrice") or 0.0),
                    "upnl": round(float(p.get("unrealizedPnl") or 0.0), 2),
                    "kind": local_p.get("kind", "TREND"),
                    "sl": local_p.get("sl"),
                    "sl_algo_id": local_p.get("sl_algo_id"),
                })
        except Exception as e:
            account_info["auth_note"] = f"OKX 驗證失敗 ({type(e).__name__})，請確認 Key/Secret/Passphrase 與模擬盤權限"

    whale_sentiment = fetch_whale_and_sentiment(ex_pub)
    news = fetch_market_news()

    payload = {
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "account": account_info,
        "coins": coins_panel,
        "whale_sentiment": whale_sentiment,
        "news": news,
        "data_sources": [
            "4H K線與確認狀態：OKX v5 Market Candles API (confirm=='1')",
            "資金費率：OKX v5 Public Funding Rate API",
            "多空持倉人數比：OKX v5 Rubik Stat API (4H)",
            "巨鯨即時大單：OKX v5 Recent Market Trades API (依單筆 USD 成交額排序)",
            "市場新聞：CoinDesk & Cointelegraph 官方 RSS",
        ],
    }
    _CACHE["ts"] = now
    _CACHE["payload"] = payload
    return payload


HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>合體版 A — 實盤戰情監控台</title>
<style>
  :root { --bg:#0b101b; --card:#131b2b; --border:#23304a; --text:#e6edf7; --muted:#8fa3c4; --green:#22c55e; --red:#ef4444; --amber:#f59e0b; --blue:#38bdf8; }
  * { box-sizing:border-box; }
  body { margin:0; padding:20px; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:1360px; margin:0 auto; }
  .header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:18px; }
  .title { font-size:22px; font-weight:700; display:flex; align-items:center; gap:10px; }
  .badge { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:#1e293b; border:1px solid var(--border); color:var(--blue); }
  .grid4 { display:grid; grid-template-columns:repeat(auto-fit, minmax(290px, 1fr)); gap:14px; margin-bottom:18px; }
  .grid2 { display:grid; grid-template-columns:repeat(auto-fit, minmax(460px, 1fr)); gap:16px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .card h3 { margin:0 0 12px 0; font-size:15px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; }
  .stat-row { display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px solid rgba(255,255,255,0.05); font-size:14px; }
  .stat-row:last-child { border-bottom:none; }
  .pill { padding:2px 8px; border-radius:6px; font-size:12px; font-weight:600; }
  .bull { background:rgba(34,197,94,.16); color:var(--green); }
  .bear { background:rgba(239,68,68,.16); color:var(--red); }
  .neut { background:rgba(245,158,11,.16); color:var(--amber); }
  .bar-bg { width:100%; height:8px; background:#090d16; border-radius:999px; overflow:hidden; margin-top:6px; }
  .bar-fill { height:100%; background:linear-gradient(90deg,#38bdf8,#22c55e); }
  .bar-bear { height:100%; background:linear-gradient(90deg,#f59e0b,#ef4444); }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:8px 6px; border-bottom:1px solid rgba(255,255,255,0.06); }
  th { color:var(--muted); font-weight:600; }
  a { color:var(--blue); text-decoration:none; }
  a:hover { text-decoration:underline; }
  .muted { color:var(--muted); font-size:12px; }
  .warn { background:rgba(245,158,11,.12); border:1px solid rgba(245,158,11,.35); color:#fcd34d; padding:10px 14px; border-radius:10px; margin-bottom:16px; font-size:13px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="title">🤖 合體版 A (Hybrid A) 即時戰情監控台 <span id="modeBadge" class="badge">載入中...</span></div>
    <div class="muted">最後更新：<span id="updatedAt">-</span>（每 30 秒自動刷新）</div>
  </div>
  <div id="authBanner" class="warn" style="display:none;"></div>

  <div class="grid2">
    <div class="card">
      <h3>💼 帳戶與 1,500 U 上限鎖利</h3>
      <div class="stat-row"><span>交易帳戶總權益</span><strong id="totUsdt">-</strong></div>
      <div class="stat-row"><span>可用保證金</span><strong id="freeUsdt">-</strong></div>
      <div class="stat-row"><span>交易池上限 / 累計鎖利</span><strong id="capSwept">-</strong></div>
      <div class="stat-row"><span>OKX API 連線狀態</span><span id="authNote">-</span></div>
    </div>
    <div class="card">
      <h3>📌 目前持倉明細（幾個艙位 + OKX 硬止損）</h3>
      <table>
        <thead><tr><th>幣種</th><th>方向 / 策略</th><th>開倉 / 現價</th><th>浮動盈虧</th><th>OKX 硬止損</th></tr></thead>
        <tbody id="posBody"><tr><td colspan="5" class="muted">載入中...</td></tr></tbody>
      </table>
    </div>
  </div>

  <div class="grid4" id="coinsGrid"></div>

  <div class="grid2">
    <div class="card">
      <h3>🐋 巨鯨動向與多空籌碼流向 (OKX Live Tape)</h3>
      <div id="lsRatioRow" class="muted" style="margin-bottom:10px;"></div>
      <table>
        <thead><tr><th>時間</th><th>幣種</th><th>方向</th><th>成交價</th><th>單筆金額 (USD)</th></tr></thead>
        <tbody id="whaleBody"></tbody>
      </table>
    </div>
    <div class="card">
      <h3>📰 即時市場新聞與資料來源</h3>
      <div id="newsList" style="max-height:270px; overflow-y:auto; margin-bottom:12px;"></div>
      <div class="muted" id="sourcesBox"></div>
    </div>
  </div>
</div>

<script>
async function refreshData() {
  try {
    const res = await fetch('/api/status');
    const d = await res.json();
    document.getElementById('updatedAt').textContent = d.updated_at;
    document.getElementById('modeBadge').textContent = d.account.mode;

    const banner = document.getElementById('authBanner');
    if (!d.account.auth_ready || (d.account.auth_note && d.account.auth_note.includes('失敗'))) {
      banner.style.display = 'block';
      banner.textContent = '⚠️ ' + d.account.auth_note;
    } else {
      banner.style.display = 'none';
    }

    document.getElementById('totUsdt').textContent = d.account.total_usdt !== null ? d.account.total_usdt.toFixed(2) + ' U' : '待授權查詢';
    document.getElementById('freeUsdt').textContent = d.account.free_usdt !== null ? d.account.free_usdt.toFixed(2) + ' U' : '待授權查詢';
    document.getElementById('capSwept').textContent = `${d.account.pool_cap_u.toFixed(0)} U / 已鎖 ${d.account.total_swept_u.toFixed(2)} U`;
    document.getElementById('authNote').textContent = d.account.auth_note;

    const posBody = document.getElementById('posBody');
    if (!d.account.live_positions.length) {
      posBody.innerHTML = '<tr><td colspan="5" class="muted">目前 0 持倉（空手觀望中）</td></tr>';
    } else {
      posBody.innerHTML = d.account.live_positions.map(p => `
        <tr>
          <td><strong>${p.coin}</strong></td>
          <td><span class="pill ${p.side==='LONG'?'bull':'bear'}">${p.side}</span> <span class="muted">${p.kind}</span></td>
          <td>${p.entry} / ${p.mark}</td>
          <td style="color:${p.upnl>=0?'var(--green)':'var(--red)'}">${p.upnl>=0?'+':''}${p.upnl} U</td>
          <td>${p.sl ? Number(p.sl).toPrecision(5) : '-'} <span class="muted">${p.sl_algo_id ? '✓OKX' : ''}</span></td>
        </tr>`).join('');
    }

    const cg = document.getElementById('coinsGrid');
    cg.innerHTML = Object.entries(d.coins).map(([coin, c]) => {
      const d1Cls = c.d1_b ? 'bull' : (c.d1_s ? 'bear' : 'neut');
      const rCls = c.reg===1 ? 'bull' : (c.reg===-1 ? 'bear' : 'neut');
      const vPct = Math.round((c.vd45 / 45) * 100);
      return `
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
          <strong style="font-size:18px;">${coin}</strong>
          <span style="color:${c.pct24h>=0?'var(--green)':'var(--red)'};font-weight:600;">${c.price} (${c.pct24h>=0?'+':''}${c.pct24h.toFixed(2)}%)</span>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;margin-bottom:10px;">
          <span class="pill ${d1Cls}">${c.d1_label}</span>
          <span class="pill ${rCls}">${c.reg_label}</span>
        </div>
        <div class="stat-row"><span>策略判斷</span><strong>${c.stance}</strong></div>
        <div class="stat-row"><span>2B 多頭評分 (門檻 ≥ 0.50)</span><strong>${c.p_up}</strong></div>
        <div class="stat-row"><span>45 大腦看空投票 (門檻 ≥ 28)</span><strong>${c.vd45} / 45 票</strong></div>
        <div class="bar-bg"><div class="bar-bear" style="width:${vPct}%"></div></div>
        <div class="muted" style="margin-top:6px;">通道派 ${c.factions.channel}/15 · 動能派 ${c.factions.momentum}/15 · 資金流派 ${c.factions.flow}/15</div>
        <div class="muted" style="margin-top:4px;">RSI ${c.rsi} · Z ${c.z} · ER ${c.er} · 費率 ${c.fr_pct}%</div>
      </div>`;
    }).join('');

    const lsParts = Object.entries(d.whale_sentiment.long_short).map(([k, v]) => `${k} 多空比: <strong>${v.toFixed(2)}</strong>`);
    document.getElementById('lsRatioRow').innerHTML = lsParts.join(' &nbsp;|&nbsp; ') || '多空比載入中';

    document.getElementById('whaleBody').innerHTML = d.whale_sentiment.whale_trades.map(w => `
      <tr>
        <td class="muted">${w.time}</td>
        <td><strong>${w.coin}</strong></td>
        <td><span class="pill ${w.side==='BUY'?'bull':'bear'}">${w.side}</span></td>
        <td>${w.price}</td>
        <td><strong>$${w.usd.toLocaleString()}</strong></td>
      </tr>`).join('');

    document.getElementById('newsList').innerHTML = d.news.map(n => `
      <div style="padding:7px 0;border-bottom:1px solid rgba(255,255,255,0.05);">
        <span class="badge" style="margin-right:6px;">${n.source}</span>
        <a href="${n.link}" target="_blank" rel="noopener">${n.title}</a>
        <div class="muted">${n.published}</div>
      </div>`).join('') || '<div class="muted">暫無新聞資料</div>';

    document.getElementById('sourcesBox').innerHTML = '<strong>資料來源透明揭露：</strong><br>' + d.data_sources.map(s => '• ' + s).join('<br>');
  } catch (err) {
    console.error(err);
  }
}
refreshData();
setInterval(refreshData, 30000);
</script>
</body>
</html>"""


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def do_GET(self):
        if self.path.startswith("/api/status"):
            data = collect_status()
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)
        else:
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)


def main():
    url = f"http://127.0.0.1:{PORT}"
    print(f"合體版 A 監控儀表板已啟動: {url}")
    try:
        webbrowser.open(url)
    except Exception:
        pass
    server = ThreadingHTTPServer(("127.0.0.1", PORT), DashboardHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
合體版 A (Hybrid A) — OKX 4H 自動化實盤 / 模擬盤機器人
============================================================
核心架構：
1. 策略引擎：牛市 2B 抱波段 + 熊市 45 頭腦投票做空 (>=28/45) + 猴市極端箱型高拋低吸
2. 交易所端硬止損：每次開倉立即掛 OKX 條件止損單 (reduceOnly)；移動止損上移時同步更新 OKX 止損單；
   若掛止損失敗則立即市價平倉保護，絕不裸奔。
3. 開機自動對帳 (State Recovery)：每次開倉/更新止損/平倉原子寫入 hybrid_a_state.json；
   重開機先向 OKX 查詢真實持倉與條件委託單，自動補齊或清理狀態，絕不失憶重複下單。
4. 1,500 U 交易池上限 + 超額自動鎖利：全部空倉且交易帳戶 > 1,500 U 時，
   零手續費內部劃轉進 OKX 資金帳戶，並可自動申購 OKX 活存賺幣 (Simple Earn)。
"""
import os
import sys
import json
import time
import math
import pickle
import logging
import argparse
import datetime
from typing import Dict, Optional, Tuple, Any, List

import ccxt
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)
STATE_FILE = os.path.join(BASE_DIR, "hybrid_a_state.json")
MODEL_FILE = os.path.join(BASE_DIR, "hybrid_a_models.pkl")
LOG_FILE = os.path.join(LOG_DIR, "hybrid_a_bot.log")
SNAPSHOT_FILE = os.path.join(LOG_DIR, "latest_snapshot.json")
JSONL_LOG_FILE = os.path.join(LOG_DIR, "cycle_report.jsonl")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("HybridA")

MS4H = 4 * 3600 * 1000
DAY_MS = 24 * 3600 * 1000
RETRAIN_DAYS = 91
TAKER_FEE = 0.0005

# 策略風控與移動止損參數（集中管理，避免硬編碼）
INITIAL_SL_ATR_MULT = 2.2
MONKEY_SL_ATR_MULT = 1.6
BREAKEVEN_ATR_MULT = 2.0
TRAILING_ATR_MULT = 2.6
ANTI_HARVEST_ATR_MULT = 1.2
RETRY_ATTEMPTS = 3
RETRY_DELAY_SEC = 45

COINS = {
    "BTC":  {"symbol": "BTC/USDT:USDT",  "lev": 5, "is_meme": False},
    "SOL":  {"symbol": "SOL/USDT:USDT",  "lev": 5, "is_meme": False},
    "DOGE": {"symbol": "DOGE/USDT:USDT", "lev": 4, "is_meme": True},
    "PEPE": {"symbol": "PEPE/USDT:USDT", "lev": 4, "is_meme": True},
}

GROUPS = {
    "channel":  ["don_pos_20", "don_pos_40", "bb_pos_20", "bb_z_40", "kelt_pos", "box_pos", "ema20_dist", "ema50_dist"],
    "momentum": ["ret_1", "ret_3", "ret_8", "ret_24", "rsi", "macd_h", "er_4h", "er_48", "d_trend", "dist_de50"],
    "flow":     ["vol_ratio", "vol_trend", "atr_pct", "atr_chg", "fr_now", "fr_ma6", "fr_chg", "ofi_1", "ofi_ma6", "body_ratio"],
}
ALL_COLS = sorted(set(GROUPS["channel"] + GROUPS["momentum"] + GROUPS["flow"]))


# ---------------------------------------------------------------------------
# 神經網路核心（純 NumPy 2 層 MLP，與 walkforward_3y_strict 一致）
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_head(X: np.ndarray, y: np.ndarray, epochs: int = 300, lr: float = 0.03, hidden_dim: int = 16) -> Tuple:
    n, d = X.shape
    w1 = np.random.randn(d, hidden_dim) * np.sqrt(2.0 / d)
    b1 = np.zeros(hidden_dim)
    w2 = np.random.randn(hidden_dim, 1) * np.sqrt(1.0 / hidden_dim)
    b2 = np.zeros(1)
    y_col = y.reshape(-1, 1)
    for _ in range(epochs):
        z1 = X @ w1 + b1
        a1 = np.maximum(0.0, z1)
        p = _sigmoid(a1 @ w2 + b2)
        dz2 = (p - y_col) / n
        dw2 = a1.T @ dz2 + 1e-4 * w2
        db2 = dz2.sum(axis=0)
        da1 = dz2 @ w2.T
        dz1 = da1 * (z1 > 0)
        dw1 = X.T @ dz1 + 1e-4 * w1
        db1 = dz1.sum(axis=0)
        w1 -= lr * dw1
        b1 -= lr * db1
        w2 -= lr * dw2
        b2 -= lr * db2
    return (w1, b1, w2, b2)


def predict_head(X: np.ndarray, model: Tuple) -> np.ndarray:
    w1, b1, w2, b2 = model
    a1 = np.maximum(0.0, X @ w1 + b1)
    return _sigmoid(a1 @ w2 + b2).ravel()


def build_45_brain_specs() -> List[Tuple[List[int], int, float, int]]:
    col_idx = {k: i for i, k in enumerate(ALL_COLS)}
    rng = np.random.default_rng(2026)
    brains = []
    group_names = ["channel", "momentum", "flow"]
    for b in range(45):
        primary = group_names[b % 3]
        pool_p = GROUPS[primary]
        pool_o = [k for k in ALL_COLS if k not in pool_p]
        sub_p = list(rng.choice(pool_p, size=min(6, len(pool_p)), replace=False))
        sub_o = list(rng.choice(pool_o, size=4, replace=False))
        cols = [col_idx[k] for k in (sub_p + sub_o)]
        hdim = [8, 12, 16, 24][b % 4]
        lr = [0.02, 0.03, 0.04][b % 3]
        brains.append((cols, hdim, lr, b + 101))
    return brains


# ---------------------------------------------------------------------------
# 指標與特徵工程（嚴格無未來函數，與 walkforward_3y_compare / ensemble45 一致）
# ---------------------------------------------------------------------------
def build_features_from_4h(df_4h: pd.DataFrame, fund_map: Dict[int, float]) -> pd.DataFrame:
    df = df_4h.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    c = df["close"].astype(float)
    o = df["open"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    v = df["volume"].astype(float)

    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / (loss + 1e-12)
    df["rsi"] = 100.0 - 100.0 / (1.0 + rs)

    std20 = c.rolling(20).std()
    df["z_score"] = (c - df["ema20"]) / (std20 + 1e-12)

    hi20 = h.rolling(20).max()
    lo20 = l.rolling(20).min()
    df["box_pos"] = (c - lo20) / (hi20 - lo20 + 1e-12)
    df["don_hi_10"] = h.rolling(10).max().shift(1)

    # Efficiency Ratio (4H & 48 bars)
    df["er_4h"] = (c - c.shift(10)).abs() / (c.diff().abs().rolling(10).sum() + 1e-12)
    df["er_48"] = (c - c.shift(48)).abs() / (c.diff().abs().rolling(48).sum() + 1e-12)

    # 4H Regime: +1 Bull, -1 Bear, 0 Monkey
    slope20 = df["ema20"] - df["ema20"].shift(5)
    reg = np.zeros(len(df), dtype=int)
    reg[(df["ema20"] > df["ema50"]) & (slope20 > 0) & (df["er_4h"] >= 0.18)] = 1
    reg[(df["ema20"] < df["ema50"]) & (slope20 < 0) & (df["er_4h"] >= 0.18)] = -1
    df["regime"] = reg

    # Causal 1D Trend (resampled to daily, shifted by 1 completed day so no lookahead)
    dt = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["_day"] = dt.dt.floor("D")
    daily = df.groupby("_day").agg(dc=("close", "last")).reset_index()
    daily["de20"] = daily["dc"].ewm(span=20, adjust=False).mean()
    daily["de50"] = daily["dc"].ewm(span=50, adjust=False).mean()
    daily["is_1d_bull"] = ((daily["dc"] > daily["de20"]) & (daily["de20"] > daily["de50"])).astype(int).shift(1).fillna(0).astype(int)
    daily["is_1d_bear"] = ((daily["dc"] < daily["de20"]) & (daily["de20"] < daily["de50"])).astype(int).shift(1).fillna(0).astype(int)
    daily["d_trend"] = ((daily["de20"] - daily["de50"]) / (daily["de50"] + 1e-12)).shift(1).fillna(0.0)
    daily["de50_prev"] = daily["de50"].shift(1)
    df = df.merge(daily[["_day", "is_1d_bull", "is_1d_bear", "d_trend", "de50_prev"]], on="_day", how="left")
    df["dist_de50"] = (c - df["de50_prev"]) / (df["de50_prev"] + 1e-12)

    # 45-brain rich features
    hi40, lo40 = h.rolling(40).max(), l.rolling(40).min()
    df["don_pos_20"] = df["box_pos"]
    df["don_pos_40"] = (c - lo40) / (hi40 - lo40 + 1e-12)
    df["bb_pos_20"] = (c - (df["ema20"] - 2 * std20)) / (4 * std20 + 1e-12)
    df["bb_z_40"] = (c - c.rolling(40).mean()) / (c.rolling(40).std() + 1e-12)
    df["kelt_pos"] = (c - df["ema20"]) / (2.0 * df["atr"] + 1e-12)
    df["ema20_dist"] = (c - df["ema20"]) / (df["ema20"] + 1e-12)
    df["ema50_dist"] = (c - df["ema50"]) / (df["ema50"] + 1e-12)

    df["ret_1"] = c.pct_change(1)
    df["ret_3"] = c.pct_change(3)
    df["ret_8"] = c.pct_change(8)
    df["ret_24"] = c.pct_change(24)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    df["macd_h"] = (macd - macd.ewm(span=9, adjust=False).mean()) / (c + 1e-12)

    v20 = v.rolling(20).mean()
    df["vol_ratio"] = v / (v20 + 1e-12)
    df["vol_trend"] = v.rolling(5).mean() / (v.rolling(30).mean() + 1e-12)
    df["atr_pct"] = df["atr"] / (c + 1e-12)
    df["atr_chg"] = df["atr"].pct_change(6)

    # Causal Funding Rate series
    ts_arr = df["timestamp"].values
    fr_arr = np.zeros(len(df), dtype=float)
    last_fr = 0.0
    for idx, t in enumerate(ts_arr):
        if int(t) in fund_map:
            last_fr = fund_map[int(t)]
        fr_arr[idx] = last_fr
    df["fr_now"] = fr_arr
    df["fr_ma6"] = pd.Series(fr_arr).rolling(6).mean().fillna(0.0).values
    df["fr_chg"] = pd.Series(fr_arr).diff(3).fillna(0.0).values

    # Proxy OFI from candle close location & volume (since OKX 4h OHLCV doesn't carry taker buy vol)
    clv = ((c - l) - (h - c)) / (h - l + 1e-12)
    df["ofi_1"] = clv * df["vol_ratio"]
    df["ofi_ma6"] = df["ofi_1"].rolling(6).mean().fillna(0.0)
    df["body_ratio"] = (c - o) / (h - l + 1e-12)

    df = df.drop(columns=["_day", "de50_prev"]).replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Telegram 通知 & 狀態讀寫
# ---------------------------------------------------------------------------
def _sanitize_msg(msg: str) -> str:
    """遮蔽任何可能出現在異常字串中的 API 金鑰、簽章或敏感欄位。"""
    text = str(msg)
    for env_key in ("OKX_API_KEY", "OKX_SECRET", "OKX_PASSPHRASE", "TELEGRAM_BOT_TOKEN"):
        val = os.getenv(env_key, "").strip()
        if val and len(val) >= 4:
            text = text.replace(val, "***REDACTED***")
    return text


def notify(msg: str) -> None:
    safe_msg = _sanitize_msg(msg)
    log.info(safe_msg)
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": safe_msg[:4000]},
            timeout=6,
        )
    except Exception as e:
        log.warning(f"Telegram 推播失敗: {type(e).__name__}")


def load_state() -> Dict[str, Any]:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            log.error(f"讀取狀態檔失敗，將以空狀態重建並對帳: {e}")
    return {"positions": {s: None for s in COINS}, "last_bar_ts": 0, "total_swept_u": 0.0}


def save_state(state: Dict[str, Any]) -> None:
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp, STATE_FILE)


# ---------------------------------------------------------------------------
# OKX 連線與數據抓取
# ---------------------------------------------------------------------------
def create_exchange(require_auth: bool = True) -> ccxt.okx:
    load_dotenv(os.path.join(BASE_DIR, ".env"))
    is_demo = os.getenv("IS_DEMO", "True").lower() in ("true", "1", "yes")
    cfg: Dict[str, Any] = {
        "options": {"defaultType": "swap"},
        "enableRateLimit": True,
        "timeout": 15000,
    }
    if require_auth:
        api_key = os.getenv("OKX_API_KEY", "").strip()
        secret = os.getenv("OKX_SECRET", "").strip()
        password = os.getenv("OKX_PASSPHRASE", "").strip()
        if not api_key or not secret or not password:
            raise RuntimeError("找不到 OKX_API_KEY / OKX_SECRET / OKX_PASSPHRASE，請先設定 .env")
        cfg.update({"apiKey": api_key, "secret": secret, "password": password})

    ex = ccxt.okx(cfg)
    if is_demo:
        ex.set_sandbox_mode(True)
    ex.load_markets()
    return ex


def fetch_4h_history(ex: ccxt.okx, symbol: str, days: int = 410) -> pd.DataFrame:
    """向 OKX 抓取足夠訓練 + 特徵暖機的 4H K 線，並以 confirm == '1' 嚴格過濾未收盤 K 線。"""
    now_ms = int(time.time() * 1000)
    since = now_ms - days * DAY_MS
    rows = []
    while since < now_ms - MS4H:
        batch = ex.fetch_ohlcv(symbol, timeframe="4h", since=since, limit=100)
        if not batch:
            break
        rows.extend(batch)
        last_ts = batch[-1][0]
        if last_ts <= since:
            break
        since = last_ts + MS4H
        if len(batch) < 100:
            break

    # 向 OKX v5 原生端點檢查最近幾根 K 線的 confirm 欄位，確保只保留 confirm == '1' 的已收盤 K 線
    confirmed_latest_ts: Optional[int] = None
    try:
        inst_id = ex.market(symbol)["id"]
        res = ex.public_get_market_candles({"instId": inst_id, "bar": "4H", "limit": "10"})
        raw_candles = res.get("data", [])
        confirmed_ts = [int(c[0]) for c in raw_candles if len(c) >= 9 and str(c[8]) == "1"]
        if confirmed_ts:
            confirmed_latest_ts = max(confirmed_ts)
    except Exception as e:
        log.warning(f"{symbol} 查詢 K 線 confirm 狀態失敗，退回本地時間戳過濾: {type(e).__name__}")

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    if confirmed_latest_ts is not None:
        df = df[df["timestamp"] <= confirmed_latest_ts].reset_index(drop=True)
    else:
        current_open_ts = (now_ms // MS4H) * MS4H
        df = df[df["timestamp"] < current_open_ts].reset_index(drop=True)
    return df


def fetch_funding_map(ex: ccxt.okx, symbol: str) -> Dict[int, float]:
    fmap: Dict[int, float] = {}
    try:
        hist = ex.fetch_funding_rate_history(symbol, limit=100)
        for item in hist:
            ts = int(item["timestamp"]) // MS4H * MS4H
            fmap[ts] = float(item["fundingRate"])
    except Exception as e:
        log.warning(f"{symbol} 歷史資金費率抓取失敗: {e}")
    try:
        cur = ex.fetch_funding_rate(symbol)
        if cur and cur.get("timestamp"):
            ts = int(cur["timestamp"]) // MS4H * MS4H
            fmap[ts] = float(cur["fundingRate"])
    except Exception:
        pass
    return fmap


# ---------------------------------------------------------------------------
# 模型訓練與快取（每 91 天重訓一次）
# ---------------------------------------------------------------------------
def train_all_models(dfs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    brains = build_45_brain_specs()
    bundle: Dict[str, Any] = {"trained_ts": int(time.time() * 1000), "brains_spec": brains, "coins": {}}
    horizon = 8

    for s, df in dfs.items():
        ts = df["timestamp"].values
        end_ts = ts[-1]
        tr_mask = (ts >= end_ts - 360 * DAY_MS) & (ts <= end_ts - (horizon + 1) * MS4H)
        if tr_mask.sum() < 400:
            tr_mask = np.arange(len(df)) < max(100, len(df) - horizon - 1)

        c, h, l, atr = df["close"].values, df["high"].values, df["low"].values, df["atr"].values
        fh = pd.Series(h).rolling(horizon).max().shift(-horizon).values
        fl = pd.Series(l).rolling(horizon).min().shift(-horizon).values
        y_up = ((fh - c >= 2.2 * atr) & (c - fl <= 1.5 * atr)).astype(float)
        y_dn = ((c - fl >= 2.2 * atr) & (fh - c <= 1.5 * atr)).astype(float)

        X_full = df[ALL_COLS].values.astype(float)
        Xtr = X_full[tr_mask]
        mu = Xtr.mean(0)
        sd = Xtr.std(0) + 1e-8
        Xn = np.clip((Xtr - mu) / sd, -5.0, 5.0)

        # 2B 模型（牛市多頭評分）
        np.random.seed(42)
        m_2b_up = fit_head(Xn[:, :10], y_up[tr_mask], epochs=300, lr=0.03, hidden_dim=16)

        # 45 頭腦（熊市做空投票）
        m_brains = []
        for cols, hdim, lr, seed in brains:
            np.random.seed(seed + 500)
            m_brains.append(fit_head(Xn[:, cols], y_dn[tr_mask], epochs=180, lr=lr, hidden_dim=hdim))

        bundle["coins"][s] = {"mu": mu, "sd": sd, "m_2b_up": m_2b_up, "m_brains": m_brains}
        log.info(f"[{s}] 模型訓練完成（訓練樣本: {int(tr_mask.sum())} 根 4H K 線）")

    with open(MODEL_FILE, "wb") as f:
        pickle.dump(bundle, f)
    return bundle


def load_or_train_models(dfs: Dict[str, pd.DataFrame], force: bool = False) -> Dict[str, Any]:
    now_ms = int(time.time() * 1000)
    if not force and os.path.exists(MODEL_FILE):
        try:
            with open(MODEL_FILE, "rb") as f:
                bundle = pickle.load(f)
            age_days = (now_ms - bundle.get("trained_ts", 0)) / DAY_MS
            if age_days < RETRAIN_DAYS and all(s in bundle.get("coins", {}) for s in COINS):
                log.info(f"載入現有模型權重（已使用 {age_days:.1f} 天，滿 {RETRAIN_DAYS} 天將自動重訓）")
                return bundle
        except Exception as e:
            log.warning(f"模型檔載入失敗，重新訓練: {e}")
    log.info("開始執行合體版 A 模型訓練 (2B + 45 頭腦)...")
    return train_all_models(dfs)


def infer_latest(df: pd.DataFrame, coin_model: Dict[str, Any], brains_spec: List[Tuple]) -> Tuple[float, int]:
    x_raw = df[ALL_COLS].values[-1:].astype(float)
    xn = np.clip((x_raw - coin_model["mu"]) / coin_model["sd"], -5.0, 5.0)
    p_up = float(predict_head(xn[:, :10], coin_model["m_2b_up"])[0])
    vd45 = 0
    for (cols, _, _, _), mod in zip(brains_spec, coin_model["m_brains"]):
        if float(predict_head(xn[:, cols], mod)[0]) >= 0.50:
            vd45 += 1
    return p_up, vd45


# ---------------------------------------------------------------------------
# OKX 交易所端硬止損 & 條件單管理
# ---------------------------------------------------------------------------
def fetch_pending_algo_sl(ex: ccxt.okx, symbol: str) -> List[Dict[str, Any]]:
    inst_id = ex.market(symbol)["id"]
    try:
        res = ex.private_get_trade_orders_algo_pending({"instType": "SWAP", "instId": inst_id, "ordType": "conditional"})
        return res.get("data", [])
    except Exception as e:
        log.warning(f"{symbol} 查詢條件單失敗: {e}")
        return []


def cancel_algo_orders(ex: ccxt.okx, symbol: str, algo_ids: List[str]) -> None:
    if not algo_ids:
        return
    inst_id = ex.market(symbol)["id"]
    payload = [{"instId": inst_id, "algoId": aid} for aid in algo_ids if aid]
    if not payload:
        return
    try:
        ex.private_post_trade_cancel_algos(payload)
    except Exception as e:
        log.warning(f"{symbol} 取消條件單失敗 {algo_ids}: {e}")


def place_exchange_sl(
    ex: ccxt.okx,
    symbol: str,
    close_side: str,
    contracts: float,
    sl_price: float,
    tp_price: Optional[float] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    將硬止損單（以及 MONKEY 模式的止盈單）直接送進 OKX 伺服器。
    使用 isolated + reduceOnly，確保斷網/停電時 OKX 仍會執行止損。
    """
    inst_id = ex.market(symbol)["id"]
    sz = str(ex.amount_to_precision(symbol, contracts))
    sl_px_str = str(ex.price_to_precision(symbol, sl_price))

    sl_params = {
        "instId": inst_id,
        "tdMode": "isolated",
        "side": close_side,
        "ordType": "conditional",
        "sz": sz,
        "reduceOnly": True,
        "slTriggerPx": sl_px_str,
        "slOrdPx": "-1",  # 觸發後市價平倉，確保不漏單
    }
    sl_algo_id = None
    for attempt in range(3):
        try:
            res = ex.private_post_trade_order_algo(sl_params)
            data = res.get("data", [])
            if data and data[0].get("sCode") == "0":
                sl_algo_id = data[0].get("algoId")
                break
            log.error(f"{symbol} 掛交易所止損被拒 (第{attempt+1}次): {res}")
        except Exception as e:
            log.error(f"{symbol} 掛交易所止損異常 (第{attempt+1}次): {e}")
        time.sleep(0.5)

    tp_algo_id = None
    if sl_algo_id and tp_price is not None:
        tp_px_str = str(ex.price_to_precision(symbol, tp_price))
        tp_params = {
            "instId": inst_id,
            "tdMode": "isolated",
            "side": close_side,
            "ordType": "conditional",
            "sz": sz,
            "reduceOnly": True,
            "tpTriggerPx": tp_px_str,
            "tpOrdPx": "-1",
        }
        try:
            res_tp = ex.private_post_trade_order_algo(tp_params)
            data_tp = res_tp.get("data", [])
            if data_tp and data_tp[0].get("sCode") == "0":
                tp_algo_id = data_tp[0].get("algoId")
        except Exception as e:
            log.warning(f"{symbol} 掛 MONKEY 止盈單失敗: {e}")

    return sl_algo_id, tp_algo_id


def close_position_market(ex: ccxt.okx, symbol: str, side: str, contracts: float) -> bool:
    close_side = "sell" if side == "LONG" else "buy"
    try:
        # 先清掉舊的條件單，再市價平倉
        pending = fetch_pending_algo_sl(ex, symbol)
        cancel_algo_orders(ex, symbol, [p["algoId"] for p in pending if p.get("algoId")])
        ex.create_order(
            symbol=symbol,
            type="market",
            side=close_side,
            amount=float(ex.amount_to_precision(symbol, contracts)),
            params={"tdMode": "isolated", "reduceOnly": True},
        )
        return True
    except Exception as e:
        log.error(f"{symbol} 市價平倉失敗: {e}")
        return False


# ---------------------------------------------------------------------------
# 開機自動對帳 (State Recovery)
# ---------------------------------------------------------------------------
def reconcile_with_exchange(ex: ccxt.okx, state: Dict[str, Any], dfs: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """
    重開機或每次 4H 檢查前執行：
    以 OKX 伺服器上的真實持倉為準，核對本地 hybrid_a_state.json，
    防止失憶重複開倉，並確保每一張在倉單在 OKX 上都有有效的硬止損單。
    """
    log.info("執行開機/週期自動對帳 (State Recovery)...")
    try:
        raw_positions = ex.fetch_positions([cfg["symbol"] for cfg in COINS.values()])
    except Exception as e:
        log.error(f"對帳查詢 OKX 持倉失敗: {e}")
        return state

    live_map: Dict[str, Dict[str, Any]] = {}
    for p in raw_positions:
        contracts = abs(float(p.get("contracts") or 0.0))
        if contracts <= 0:
            continue
        sym_ccxt = p.get("symbol")
        for s, cfg in COINS.items():
            if cfg["symbol"] == sym_ccxt:
                side = "LONG" if str(p.get("side", "")).lower() == "long" else "SHORT"
                live_map[s] = {
                    "side": side,
                    "contracts": contracts,
                    "entry": float(p.get("entryPrice") or dfs[s]["close"].iloc[-1]),
                    "margin": float(p.get("initialMargin") or p.get("collateral") or 0.0),
                    "notional": float(p.get("notional") or 0.0),
                }

    dirty = False
    for s, cfg in COINS.items():
        local_p = state["positions"].get(s)
        live_p = live_map.get(s)
        pending_algos = fetch_pending_algo_sl(ex, cfg["symbol"])
        has_sl_on_okx = any(a.get("slTriggerPx") for a in pending_algos)

        if live_p is None and local_p is not None:
            if local_p.get("status") == "PENDING":
                log.info(f"[{s}] 對帳發現上次寫入 PENDING 但 OKX 無持倉（委託未成交），清除待確認紀錄。")
            else:
                log.info(f"[{s}] 對帳發現倉位已在 OKX 平倉（可能觸發止損/止盈），清除本地紀錄與殘留委託。")
            cancel_algo_orders(ex, cfg["symbol"], [a["algoId"] for a in pending_algos if a.get("algoId")])
            state["positions"][s] = None
            dirty = True

        elif live_p is not None and local_p is None:
            atr = float(dfs[s]["atr"].iloc[-1])
            ep = live_p["entry"]
            sl_px = (ep - INITIAL_SL_ATR_MULT * atr) if live_p["side"] == "LONG" else (ep + INITIAL_SL_ATR_MULT * atr)
            log.warning(f"[{s}] 對帳發現 OKX 有未記錄持倉 ({live_p['side']} {live_p['contracts']}張 @ {ep})，自動接管並補掛止損！")
            sl_id = pending_algos[0]["algoId"] if has_sl_on_okx else None
            if not has_sl_on_okx:
                close_side = "sell" if live_p["side"] == "LONG" else "buy"
                sl_id, _ = place_exchange_sl(ex, cfg["symbol"], close_side, live_p["contracts"], sl_px)
            state["positions"][s] = {
                "status": "OPEN",
                "side": live_p["side"],
                "kind": "TREND" if live_p["side"] == "LONG" else "ENS_SHORT",
                "entry": ep,
                "contracts": live_p["contracts"],
                "margin": live_p["margin"],
                "notional": live_p["notional"],
                "atr": atr,
                "sl": sl_px,
                "tp": None,
                "best": ep,
                "tm": TRAILING_ATR_MULT,
                "sl_algo_id": sl_id,
                "tp_algo_id": None,
            }
            dirty = True

        elif live_p is not None and local_p is not None:
            if local_p.get("status") == "PENDING":
                log.info(f"[{s}] 對帳將 PENDING 倉位轉正為 OPEN（@ {live_p['entry']}）。")
                local_p["status"] = "OPEN"
                local_p["best"] = live_p["entry"]
                dirty = True
            local_p["contracts"] = live_p["contracts"]
            local_p["entry"] = live_p["entry"]
            if not has_sl_on_okx:
                log.warning(f"[{s}] 對帳發現交易所止損單遺失，立即依本地止損價 {local_p['sl']:.6g} 重新補掛！")
                close_side = "sell" if local_p["side"] == "LONG" else "buy"
                sl_id, tp_id = place_exchange_sl(ex, cfg["symbol"], close_side, local_p["contracts"], local_p["sl"], local_p.get("tp"))
                local_p["sl_algo_id"] = sl_id
                if tp_id:
                    local_p["tp_algo_id"] = tp_id
                dirty = True

    if dirty:
        save_state(state)
    return state


# ---------------------------------------------------------------------------
# 1,500 U 交易池上限 + 自動劃轉資金帳戶 / OKX 活存賺幣
# ---------------------------------------------------------------------------
def sweep_excess_profit(
    ex: ccxt.okx,
    state: Dict[str, Any],
    pool_cap_u: float,
    auto_earn: bool,
    is_demo: bool,
    sweep_only_when_flat: bool = False,
) -> None:
    """
    將超過交易池上限 (預設 1,500 U) 的超額資金自動劃轉進資金帳戶 / OKX 活存。
    - sweep_only_when_flat=False (實盤預設): 只要空閒可用餘額 > (上限 - 已鎖定保證金)，就立刻把多餘閒錢鎖利，不因某幣長抱而卡住其他獲利。
    - sweep_only_when_flat=True (嚴格對齊回測): 僅在 4 幣全空倉時才劃轉。
    """
    has_open = any(state["positions"].get(s) is not None for s in COINS)
    if sweep_only_when_flat and has_open:
        return
    try:
        bal = ex.fetch_balance({"type": "trading"})
        free_usdt = float(bal.get("USDT", {}).get("free") or 0.0)
    except Exception as e:
        log.warning(f"查詢交易帳戶餘額失敗: {type(e).__name__}")
        return

    locked = sum(float(p.get("margin") or 0.0) for p in state["positions"].values() if p is not None)
    target_free = max(0.0, pool_cap_u - locked)
    excess = math.floor(round((free_usdt - target_free) * 100.0, 6)) / 100.0
    if excess < 1.0:
        return

    try:
        ex.transfer("USDT", excess, "trading", "funding")
        state["total_swept_u"] = float(state.get("total_swept_u", 0.0)) + excess
        save_state(state)
        msg = (
            f"💰 [自動鎖利] 可用 {free_usdt:.2f} U + 持倉保證金 {locked:.2f} U > 上限 {pool_cap_u:.0f} U，"
            f"已零手續費劃轉 {excess:.2f} U 至 OKX 資金帳戶（累計鎖利 {state['total_swept_u']:.2f} U）"
        )
        if auto_earn and not is_demo:
            try:
                ex.private_post_finance_savings_purchase_redempt({
                    "ccy": "USDT",
                    "amt": str(excess),
                    "side": "purchase",
                    "rate": "0.01",
                })
                msg += "，並已自動申購 OKX 活存賺幣！"
            except Exception as earn_err:
                msg += f"（活存申購需手動或稍後重試: {type(earn_err).__name__}）"
        notify(msg)
    except Exception as e:
        log.error(f"超額資金內部劃轉失敗: {type(e).__name__}")


# ---------------------------------------------------------------------------
# 主交易週期 (每根 4H K 線收盤執行一次)
# ---------------------------------------------------------------------------
def run_cycle(dry_run: bool = False, force_retrain: bool = False) -> None:
    load_dotenv(os.path.join(BASE_DIR, ".env"))
    is_demo = os.getenv("IS_DEMO", "True").lower() in ("true", "1", "yes")
    pool_cap_u = float(os.getenv("POOL_CAP_U", "1500.0"))
    auto_earn = os.getenv("AUTO_SIMPLE_EARN", "True").lower() in ("true", "1", "yes")
    sweep_flat_only = os.getenv("SWEEP_ONLY_WHEN_FLAT", "False").lower() in ("true", "1", "yes")

    ex = create_exchange(require_auth=not dry_run)

    dfs: Dict[str, pd.DataFrame] = {}
    funds: Dict[str, Dict[int, float]] = {}
    for s, cfg in COINS.items():
        raw_4h = fetch_4h_history(ex, cfg["symbol"], days=410)
        fmap = fetch_funding_map(ex, cfg["symbol"])
        dfs[s] = build_features_from_4h(raw_4h, fmap)
        funds[s] = fmap

    bundle = load_or_train_models(dfs, force=force_retrain)
    brains_spec = bundle["brains_spec"]

    # 計算最新已收盤 4H K 線訊號
    signals: Dict[str, Dict[str, Any]] = {}
    for s in COINS:
        df = dfs[s]
        row = df.iloc[-1]
        p_up, vd45 = infer_latest(df, bundle["coins"][s], brains_spec)
        signals[s] = {
            "ts": int(row["timestamp"]),
            "px": float(row["close"]),
            "op": float(row["open"]),
            "hi": float(row["high"]),
            "lo": float(row["low"]),
            "atr": max(float(row["close"]) * 0.008, float(row["atr"])),
            "reg": int(row["regime"]),
            "dh10": float(row["don_hi_10"]),
            "rsi": float(row["rsi"]),
            "z": float(row["z_score"]),
            "bp": float(row["box_pos"]),
            "er": float(row["er_4h"]),
            "e20": float(row["ema20"]),
            "d1_b": int(row["is_1d_bull"]),
            "d1_s": int(row["is_1d_bear"]),
            "fr": float(row["fr_now"]),
            "p_up": p_up,
            "vd45": vd45,
        }

    if dry_run:
        log.info("=== DRY-RUN 模式（僅讀取公開行情，不送出任何委託）===")
        for s, sig in signals.items():
            log.info(
                f"[{s:4s}] px={sig['px']:.6g} | 1D(B/S)={sig['d1_b']}/{sig['d1_s']} | 4H_reg={sig['reg']:+d} | "
                f"p_up={sig['p_up']:.3f} | vd45={sig['vd45']:2d}/45 | z={sig['z']:+.2f} | rsi={sig['rsi']:.1f} | fr={sig['fr']*100:+.4f}%"
            )
        return

    # 1. 先對帳
    state = load_state()
    state = reconcile_with_exchange(ex, state, dfs)

    btc_sig = signals["BTC"]
    btc_reg, btc_db, btc_ds = btc_sig["reg"], btc_sig["d1_b"], btc_sig["d1_s"]

    # 2. 檢查既有持倉的移動止損與趨勢反轉平倉
    for s, cfg in COINS.items():
        p = state["positions"].get(s)
        if p is None:
            continue
        sig = signals[s]
        sym = cfg["symbol"]
        close_side = "sell" if p["side"] == "LONG" else "buy"

        if p["kind"] != "MONKEY":
            if p["side"] == "LONG" and (sig["fr"] >= 0.0005 or (sig["z"] >= 2.5 and sig["rsi"] >= 75.0)):
                p["tm"] = min(p["tm"], ANTI_HARVEST_ATR_MULT)
            if p["side"] == "SHORT" and (sig["fr"] <= -0.0005 or (sig["z"] <= -2.5 and sig["rsi"] <= 25.0)):
                p["tm"] = min(p["tm"], ANTI_HARVEST_ATR_MULT)

        should_close = False
        new_sl = p["sl"]
        if p["side"] == "LONG":
            p["best"] = max(p["best"], sig["hi"])
            if p["kind"] == "TREND":
                if p["best"] - p["entry"] >= BREAKEVEN_ATR_MULT * p["atr"]:
                    new_sl = max(new_sl, p["entry"] * 1.003)
                new_sl = max(new_sl, p["best"] - p["tm"] * p["atr"])
                if sig["reg"] == -1:
                    should_close = True
        else:
            p["best"] = min(p["best"], sig["lo"])
            if p["kind"] == "ENS_SHORT":
                if p["entry"] - p["best"] >= BREAKEVEN_ATR_MULT * p["atr"]:
                    new_sl = min(new_sl, p["entry"] * 0.997)
                new_sl = min(new_sl, p["best"] + p["tm"] * p["atr"])
                if sig["d1_s"] == 0 and btc_ds == 0:
                    should_close = True

        if should_close:
            if close_position_market(ex, sym, p["side"], p["contracts"]):
                notify(f"📤 [{s}] 趨勢反轉平倉 ({p['side']} {p['kind']}) @ ~{sig['px']:.6g}")
                state["positions"][s] = None
                save_state(state)
        else:
            # 只有當移動止損嚴格更有利時才更新 OKX 交易所止損單
            sl_improved = (p["side"] == "LONG" and new_sl > p["sl"] * 1.0005) or (p["side"] == "SHORT" and new_sl < p["sl"] * 0.9995)
            if sl_improved:
                old_id = p.get("sl_algo_id")
                new_sl_id, _ = place_exchange_sl(ex, sym, close_side, p["contracts"], new_sl, None)
                if new_sl_id:
                    if old_id:
                        cancel_algo_orders(ex, sym, [old_id])
                    p["sl"] = new_sl
                    p["sl_algo_id"] = new_sl_id
                    log.info(f"[{s}] 移動止損已同步更新至 OKX: {new_sl:.6g}")
                save_state(state)

    # 3. 查詢可用交易保證金，檢查新開倉訊號
    try:
        bal = ex.fetch_balance({"type": "trading"})
        free_usdt = float(bal.get("USDT", {}).get("free") or 0.0)
        tot_usdt = float(bal.get("USDT", {}).get("total") or free_usdt)
    except Exception as e:
        log.error(f"查詢帳戶餘額失敗，跳過本輪開倉: {e}")
        return

    locked = sum(p["margin"] for p in state["positions"].values() if p is not None)
    eff_tot = min(tot_usdt, pool_cap_u) if tot_usdt > pool_cap_u else tot_usdt

    for s, cfg in COINS.items():
        if state["positions"].get(s) is not None:
            continue
        sig = signals[s]
        px, op, atr, reg = sig["px"], sig["op"], sig["atr"], sig["reg"]
        db, ds, frk = sig["d1_b"], sig["d1_s"], sig["fr"]

        side = None
        rp = 0.02
        kind = "TREND"
        tp_px = None
        sld = INITIAL_SL_ATR_MULT * atr

        if db == 1 and btc_db == 1 and reg == 1 and (px > sig["dh10"] or (px > op and sig["rsi"] < 50)) and sig["p_up"] >= 0.50 and btc_reg != -1 and frk < 0.0008:
            side = "LONG"
            rp = 0.01 if (frk >= 0.0004 or sig["z"] >= 2.2) else 0.02
        elif ds == 1 and btc_ds == 1 and sig["vd45"] >= 28 and frk > -0.0008:
            side = "SHORT"
            kind = "ENS_SHORT"
            rp = 0.01 if (frk <= -0.0004 or sig["z"] <= -2.2) else 0.02
        elif reg == 0 and sig["er"] < 0.16:
            if sig["bp"] <= 0.12 and sig["z"] <= -1.8 and sig["rsi"] <= 34.0 and px > op and sig["p_up"] >= 0.42:
                side = "LONG"
                kind = "MONKEY"
                rp = 0.01
                sld = MONKEY_SL_ATR_MULT * atr
                tp_px = max(sig["e20"], px + 1.8 * atr)
            elif sig["bp"] >= 0.88 and sig["z"] >= 1.8 and sig["rsi"] >= 66.0 and px < op:
                side = "SHORT"
                kind = "MONKEY"
                rp = 0.01
                sld = MONKEY_SL_ATR_MULT * atr
                tp_px = min(sig["e20"], px - 1.8 * atr)

        if side is None:
            continue

        lev = cfg["lev"]
        sym = cfg["symbol"]
        slp = max(0.008, sld / px)
        mg = min(eff_tot * 0.22, (eff_tot * rp / slp) / lev)
        if free_usdt < mg or (locked + mg) > eff_tot * 0.65 or mg < 5.0:
            continue

        mkt = ex.market(sym)
        csize = float(mkt["contractSize"])
        min_amt = float(mkt["limits"]["amount"]["min"])
        raw_contracts = (mg * lev) / (px * csize)
        if raw_contracts < min_amt:
            continue
        contracts = float(ex.amount_to_precision(sym, raw_contracts))

        try:
            ex.set_leverage(lev, sym, params={"mgnMode": "isolated"})
        except Exception:
            pass

        order_side = "buy" if side == "LONG" else "sell"
        close_side = "sell" if side == "LONG" else "buy"
        pre_sl = (px - sld) if side == "LONG" else (px + sld)

        # Write-ahead PENDING state: 下單前先寫入待確認狀態，避免下單後崩潰產生孤兒倉位
        state["positions"][s] = {
            "status": "PENDING",
            "side": side,
            "kind": kind,
            "entry": px,
            "contracts": contracts,
            "margin": mg,
            "notional": mg * lev,
            "atr": atr,
            "sl": pre_sl,
            "tp": tp_px,
            "best": px,
            "tm": TRAILING_ATR_MULT,
            "sl_algo_id": None,
            "tp_algo_id": None,
        }
        save_state(state)

        try:
            order = ex.create_order(
                symbol=sym,
                type="market",
                side=order_side,
                amount=contracts,
                params={"tdMode": "isolated"},
            )
            ep = float(order.get("average") or order.get("price") or px)
        except Exception as e:
            log.error(f"[{s}] 開倉下單失敗: {type(e).__name__}")
            state["positions"][s] = None
            save_state(state)
            continue

        sl_px = (ep - sld) if side == "LONG" else (ep + sld)
        sl_id, tp_id = place_exchange_sl(ex, sym, close_side, contracts, sl_px, tp_px)
        if sl_id is None:
            # 鐵律：掛不到交易所硬止損單就立刻市價平倉，絕不裸奔
            log.critical(f"[{s}] 無法掛上 OKX 交易所止損單，執行緊急平倉！")
            close_position_market(ex, sym, side, contracts)
            state["positions"][s] = None
            save_state(state)
            notify(f"🚨 [{s}] 開倉後無法掛上 OKX 止損單，已自動緊急平倉！")
            continue

        free_usdt -= mg
        locked += mg
        state["positions"][s] = {
            "status": "OPEN",
            "side": side,
            "kind": kind,
            "entry": ep,
            "contracts": contracts,
            "margin": mg,
            "notional": mg * lev,
            "atr": atr,
            "sl": sl_px,
            "tp": tp_px,
            "best": ep,
            "tm": TRAILING_ATR_MULT,
            "sl_algo_id": sl_id,
            "tp_algo_id": tp_id,
        }
        save_state(state)
        notify(f"🚀 [{s}] 開倉 {side} ({kind}) {contracts}張 @ {ep:.6g} | OKX硬止損={sl_px:.6g}" + (f" | 止盈={tp_px:.6g}" if tp_px else ""))

    # 4. 超額鎖利：自動將超過 1,500 U 的獲利劃轉進資金帳戶 / 活存
    sweep_excess_profit(ex, state, pool_cap_u, auto_earn, is_demo, sweep_only_when_flat=sweep_flat_only)
    state["last_bar_ts"] = btc_sig["ts"]
    save_state(state)

    # 5. 匯出結構化 JSON 日誌到 logs/ 資料夾（方便之後打包回傳檢查）
    try:
        snapshot = {
            "time_local": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "is_demo": is_demo,
            "pool_cap_u": pool_cap_u,
            "free_usdt": free_usdt,
            "tot_usdt": tot_usdt,
            "total_swept_u": state.get("total_swept_u", 0.0),
            "positions": state["positions"],
            "signals": signals,
        }
        with open(SNAPSHOT_FILE + ".tmp", "w", encoding="utf-8") as f:
            json.dump(snapshot, f, indent=2, ensure_ascii=False)
        os.replace(SNAPSHOT_FILE + ".tmp", SNAPSHOT_FILE)
        with open(JSONL_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(snapshot, ensure_ascii=False) + "\n")
    except Exception as e:
        log.warning(f"寫入 logs/ JSON 快照失敗: {type(e).__name__}")

    log.info(f"本輪 4H 檢查完成 | BTC={btc_sig['px']:.1f} | 持倉數={sum(1 for p in state['positions'].values() if p is not None)}")


def sleep_until_next_4h_close() -> None:
    now_s = time.time()
    next_4h = ((int(now_s) // (4 * 3600)) + 1) * (4 * 3600) + 5
    wait_s = max(1.0, next_4h - now_s)
    wake_dt = datetime.datetime.fromtimestamp(next_4h, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    log.info(f"待機中，將於下根 4H K 線收盤後喚醒: {wake_dt} (約 {wait_s/60:.1f} 分鐘)")
    time.sleep(wait_s)


def main() -> None:
    parser = argparse.ArgumentParser(description="合體版 A OKX 4H 自動交易機器人")
    parser.add_argument("--dry-run", action="store_true", help="僅抓公開行情計算合體版 A 訊號，不下單也不需 API Key")
    parser.add_argument("--once", action="store_true", help="執行單次 4H 對帳＋交易＋鎖利檢查後結束")
    parser.add_argument("--retrain", action="store_true", help="強制重新訓練 2B + 45 頭腦模型")
    args = parser.parse_args()

    if args.dry_run or args.once:
        run_cycle(dry_run=args.dry_run, force_retrain=args.retrain)
        return

    notify("🤖 合體版 A 機器人已啟動（含 OKX 硬止損 + 開機自動對帳 + 1,500 U 超額自動鎖利）")
    while True:
        succeeded = False
        for attempt in range(1, RETRY_ATTEMPTS + 1):
            try:
                run_cycle(dry_run=False, force_retrain=False)
                succeeded = True
                break
            except Exception as e:
                log.exception(f"run_cycle 第 {attempt}/{RETRY_ATTEMPTS} 次執行失敗")
                if attempt < RETRY_ATTEMPTS:
                    log.warning(f"將於 {RETRY_DELAY_SEC} 秒後進行短重試...")
                    time.sleep(RETRY_DELAY_SEC)
                else:
                    notify(f"⚠️ 合體版 A 連續 {RETRY_ATTEMPTS} 次執行失敗 ({type(e).__name__})，已紀錄於本地 log，將於下根 4H 重試")
        if succeeded:
            sleep_until_next_4h_close()
        else:
            sleep_until_next_4h_close()


if __name__ == "__main__":
    main()

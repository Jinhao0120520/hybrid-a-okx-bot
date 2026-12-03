#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
合體版 A (Hybrid A) — 2026 實盤窗口 & 10 年全週期嚴格 Walk-Forward 回測 (本金 1,500 U 不加碼)
========================================================================================
1. 2026 YTD (2026-01-01 ~ 2026-11-15): 4 幣完整合體版 A (含真實資金費率)
2. 10 年 BTC (2016-11-16 ~ 2026-11-16): Bitstamp (2015-11~2017-08) + Binance (2017-08~2026-11)
3. 10 年動態多幣 (2016-11-16 ~ 2026-11-16): 隨幣種上市滿 360 天動態加入 (BTC -> +DOGE -> +SOL -> +PEPE)
"""
import os
import sys
import time
import datetime
import ccxt
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

SCRATCH = r"C:\Users\j1080\.gemini\antigravity\scratch"
HIST3Y = os.path.join(SCRATCH, "hist3y")
HIST10Y = os.path.join(SCRATCH, "hist10y")
os.makedirs(HIST10Y, exist_ok=True)
sys.path.insert(0, SCRATCH)
sys.path.insert(0, os.path.join(SCRATCH, "okx_trading_bot"))

from walkforward_3y_strict import COINS, DAY, TEST_START, fit_head, predict_head
from walkforward_3y_compare import MS4H, SAFE_LEV, build_4h_dataset, walk_forward_4h_ai
from walkforward_3y_antiharvest import build_causal_funding_series
from walkforward_3y_ensemble45 import build_rich_45_features, GROUPS
from hybrid_a_bot import build_features_from_4h, ALL_COLS, build_45_brain_specs

START_10Y_DATA = int(datetime.datetime(2015, 11, 16, tzinfo=datetime.timezone.utc).timestamp() * 1000)
TEST_10Y_START = int(datetime.datetime(2016, 11, 16, tzinfo=datetime.timezone.utc).timestamp() * 1000)
END_NOW = int(datetime.datetime(2026, 11, 16, tzinfo=datetime.timezone.utc).timestamp() * 1000)


def fetch_ohlcv_paginated(ex, symbol, timeframe, since_ms, end_ms, limit=1000):
    rows = []
    cur = since_ms
    while cur < end_ms:
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=cur, limit=limit)
        if not batch:
            break
        rows.extend(batch)
        last_ts = batch[-1][0]
        if last_ts <= cur or last_ts >= end_ms:
            break
        cur = last_ts + MS4H
        if len(batch) < min(limit, 500):
            # Bitstamp/some exchanges return smaller pages; advance carefully
            if len(batch) < 10:
                break
        time.sleep(0.08)
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df[(df["timestamp"] >= since_ms) & (df["timestamp"] < end_ms)]
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def prepare_10y_4h_data():
    cache_files = {s: os.path.join(HIST10Y, f"{s}_4h_10y.csv") for s in ["BTC", "DOGE", "SOL", "PEPE"]}
    if all(os.path.exists(p) for p in cache_files.values()):
        print("讀取已快取的 10 年 4H 歷史數據...")
        return {s: pd.read_csv(p) for s, p in cache_files.items()}

    print("從 Bitstamp + Binance 下載 10 年 4H 歷史 K 線（首次下載約需 20-40 秒）...")
    bs = ccxt.bitstamp({"enableRateLimit": True})
    bn = ccxt.binance({"options": {"defaultType": "spot"}, "enableRateLimit": True})

    # 1. BTC: Bitstamp (2015-11-16 ~ 2017-08-17) + Binance (2017-08-17 ~ 2026-11-16)
    t_bn_btc = int(datetime.datetime(2017, 8, 17, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    df_bs = fetch_ohlcv_paginated(bs, "BTC/USD", "4h", START_10Y_DATA, t_bn_btc, limit=1000)
    df_bn_btc = fetch_ohlcv_paginated(bn, "BTC/USDT", "4h", t_bn_btc, END_NOW, limit=1000)
    df_btc = pd.concat([df_bs, df_bn_btc], ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    df_btc.to_csv(cache_files["BTC"], index=False)
    print(f"  BTC 完成: {len(df_btc)} 根 4H K 線")

    # 2. DOGE, SOL, PEPE from Binance spot listing
    spot_specs = {
        "DOGE": ("DOGE/USDT", int(datetime.datetime(2019, 7, 5, tzinfo=datetime.timezone.utc).timestamp() * 1000)),
        "SOL":  ("SOL/USDT",  int(datetime.datetime(2020, 8, 11, tzinfo=datetime.timezone.utc).timestamp() * 1000)),
        "PEPE": ("PEPE/USDT", int(datetime.datetime(2023, 5, 5, tzinfo=datetime.timezone.utc).timestamp() * 1000)),
    }
    res = {"BTC": df_btc}
    for s, (sym, s_ms) in spot_specs.items():
        df_s = fetch_ohlcv_paginated(bn, sym, "4h", s_ms, END_NOW, limit=1000)
        df_s.to_csv(cache_files[s], index=False)
        res[s] = df_s
        print(f"  {s} 完成: {len(df_s)} 根 4H K 線")
    return res


def wf_train_hybrid_a_on_df(df, test_start_ms):
    """嚴格 Walk-Forward（每 91 天只用過去 360 天訓練 2B + 45 頭腦，預測未來 91 天）。"""
    ts = df["timestamp"].values
    c, h, l, atr = df["close"].values, df["high"].values, df["low"].values, df["atr"].values
    horizon = 8
    fh = pd.Series(h).rolling(horizon).max().shift(-horizon).values
    fl = pd.Series(l).rolling(horizon).min().shift(-horizon).values
    y_up = ((fh - c >= 2.2 * atr) & (c - fl <= 1.5 * atr)).astype(float)
    y_dn = ((c - fl >= 2.2 * atr) & (fh - c <= 1.5 * atr)).astype(float)

    X_full = df[ALL_COLS].values.astype(float)
    brains = build_45_brain_specs()

    p_up = np.zeros(len(df), dtype=float)
    vd45 = np.zeros(len(df), dtype=int)

    # Ensure at least 360 days of history before first fold
    first_possible = ts[0] + 360 * DAY
    fold_start = max(test_start_ms, int(first_possible))
    # Align fold_start to 4H grid
    fold_start = (fold_start // MS4H) * MS4H

    while fold_start < ts[-1]:
        fold_end = fold_start + 91 * DAY
        tr_mask = (ts >= fold_start - 360 * DAY) & (ts <= fold_start - (horizon + 1) * MS4H)
        te_mask = (ts >= fold_start) & (ts < fold_end)
        if tr_mask.sum() > 400 and te_mask.sum() > 0:
            Xtr = X_full[tr_mask]
            Xte = X_full[te_mask]
            mu = Xtr.mean(0)
            sd = Xtr.std(0) + 1e-8
            Xn_tr = np.clip((Xtr - mu) / sd, -5.0, 5.0)
            Xn_te = np.clip((Xte - mu) / sd, -5.0, 5.0)

            np.random.seed(42)
            m2b = fit_head(Xn_tr[:, :10], y_up[tr_mask], epochs=300, lr=0.03, hidden_dim=16)
            p_up[te_mask] = predict_head(Xn_te[:, :10], m2b)

            dn45 = np.zeros(te_mask.sum(), dtype=int)
            for cols, hdim, lr, seed in brains:
                np.random.seed(seed + 500)
                p_d = predict_head(Xn_te[:, cols], fit_head(Xn_tr[:, cols], y_dn[tr_mask], epochs=180, lr=lr, hidden_dim=hdim))
                dn45 += (p_d >= 0.50).astype(int)
            vd45[te_mask] = dn45
        fold_start = fold_end

    return p_up, vd45, int(max(test_start_ms, int(first_possible)))


def sim_hybrid_a_timeline(A, syms_active_fn, timeline_ts, *, slip_mult=1.0, init=1500.0):
    """在給定時間軸上模擬合體版 A（1,500 U 不加碼，超額抽進 5% 穩定幣金庫）。"""
    TAKER = 0.0005
    bar_st = (1.05) ** (1 / (365 * 6)) - 1
    bar_id = (1.03) ** (1 / (365 * 6)) - 1
    vault = init
    st_vault = 0.0
    peak = init
    mdd = 0.0
    pos_book = {s: None for s in A}
    st = {"l_n": 0, "l_pnl": 0.0, "s_n": 0, "s_pnl": 0.0, "m_n": 0, "m_pnl": 0.0, "liqs": 0, "wins": 0, "trades": 0}
    yearly_eq = {}

    def close_p(s, pos, px):
        nonlocal vault
        sgn = 1.0 if pos["side"] == "LONG" else -1.0
        net = max(-pos["margin"], sgn * (px - pos["entry"]) / pos["entry"] * pos["notional"] - pos["notional"] * 2 * TAKER)
        vault += pos["margin"] + net
        st["trades"] += 1
        if net > 0:
            st["wins"] += 1
        if pos["kind"] == "MONKEY":
            st["m_pnl"] += net
            st["m_n"] += 1
        elif sgn > 0:
            st["l_pnl"] += net
            st["l_n"] += 1
        else:
            st["s_pnl"] += net
            st["s_n"] += 1

    # Map timestamp -> index for each coin
    idx_maps = {s: {int(t): idx for idx, t in enumerate(A[s]["ts"])} for s in A}

    for t in timeline_ts:
        if t not in idx_maps["BTC"]:
            continue
        ib = idx_maps["BTC"][t]
        if ib < 1 or A["BTC"]["ts"][ib - 1] not in idx_maps["BTC"]:
            continue

        if st_vault > 0:
            st_vault *= (1 + bar_st)
        if vault > 0:
            vault *= (1 + bar_id)
        if all(pos_book[s] is None for s in A) and vault > init:
            st_vault += vault - init
            vault = init

        locked = sum(pos_book[s]["margin"] for s in A if pos_book[s] is not None)
        tot = vault + locked
        btc_reg = int(A["BTC"]["reg"][ib - 1])
        btc_db = int(A["BTC"]["d1_b"][ib - 1])
        btc_ds = int(A["BTC"]["d1_s"][ib - 1])

        active_syms = syms_active_fn(t)
        for s in active_syms:
            if t not in idx_maps[s]:
                continue
            i = idx_maps[s][t]
            if i < 1:
                continue
            a = A[s]
            lev = SAFE_LEV[s]
            is_meme = s in ("DOGE", "PEPE")
            slip = (0.0004 if is_meme else 0.0002) * slip_mult
            liq_pct = max(0.05, 1.0 / lev - 0.01)
            o, h, l = a["o"][i], a["h"][i], a["l"][i]

            j = i - 1
            px, op = a["c"][j], a["o"][j]
            atr = max(px * 0.008, a["atr"][j])
            reg = int(a["reg"][j])
            dh10, rsi, z, bp, er, e20 = a["dh10"][j], a["rsi"][j], a["z"][j], a["bp"][j], a["er"][j], a["e20"][j]
            db, ds = int(a["d1_b"][j]), int(a["d1_s"][j])
            p_up, vd, frk = a["p_up"][j], int(a["vd45"][j]), a["fr"][j]

            if pos_book[s] is None and a["ready"][j]:
                side = None
                rp = 0.02
                kind = "TREND"
                tp_px = None
                sld = 2.2 * atr
                if db == 1 and btc_db == 1 and reg == 1 and (px > dh10 or (px > op and rsi < 50)) and p_up >= 0.50 and btc_reg != -1 and frk < 0.0008:
                    side = "LONG"
                    rp = 0.01 if (frk >= 0.0004 or z >= 2.2) else 0.02
                elif ds == 1 and btc_ds == 1 and vd >= 28 and frk > -0.0008:
                    side = "SHORT"
                    kind = "ENS_SHORT"
                    rp = 0.01 if (frk <= -0.0004 or z <= -2.2) else 0.02
                elif reg == 0 and er < 0.16:
                    if bp <= 0.12 and z <= -1.8 and rsi <= 34.0 and px > op and p_up >= 0.42:
                        side = "LONG"
                        kind = "MONKEY"
                        rp = 0.01
                        sld = 1.6 * atr
                        tp_px = max(e20, o + 1.8 * atr)
                    elif bp >= 0.88 and z >= 1.8 and rsi >= 66.0 and px < op:
                        side = "SHORT"
                        kind = "MONKEY"
                        rp = 0.01
                        sld = 1.6 * atr
                        tp_px = min(e20, o - 1.8 * atr)

                if side is not None:
                    ep = o * (1 + slip) if side == "LONG" else o * (1 - slip)
                    slp = max(0.008, sld / ep)
                    mg = min(tot * 0.22, (tot * rp / slp) / lev)
                    if vault >= mg and (locked + mg) <= tot * 0.65 and mg >= 5.0:
                        vault -= mg
                        locked += mg
                        pos_book[s] = {
                            "side": side, "kind": kind, "entry": ep, "margin": mg, "notional": mg * lev,
                            "atr": atr, "sl": (ep - sld) if side == "LONG" else (ep + sld), "tp": tp_px, "best": ep, "tm": 2.6,
                        }

            p = pos_book[s]
            if p is not None:
                if p["kind"] != "MONKEY":
                    if p["side"] == "LONG" and (frk >= 0.0005 or (z >= 2.5 and rsi >= 75.0)):
                        p["tm"] = min(p["tm"], 1.2)
                    if p["side"] == "SHORT" and (frk <= -0.0005 or (z <= -2.5 and rsi <= 25.0)):
                        p["tm"] = min(p["tm"], 1.2)
                if p["side"] == "LONG":
                    liq_px = p["entry"] * (1 - liq_pct)
                    if o <= liq_px or (l <= liq_px and p["sl"] < liq_px):
                        st["liqs"] += 1
                        close_p(s, p, liq_px)
                        pos_book[s] = None
                    elif l <= p["sl"]:
                        close_p(s, p, min(p["sl"], o) * (1 - slip))
                        pos_book[s] = None
                    elif p["tp"] is not None and h >= p["tp"]:
                        close_p(s, p, p["tp"] * (1 - slip))
                        pos_book[s] = None
                    else:
                        p["best"] = max(p["best"], h)
                        if p["kind"] == "TREND":
                            if p["best"] - p["entry"] >= 2.0 * p["atr"]:
                                p["sl"] = max(p["sl"], p["entry"] * 1.003)
                            p["sl"] = max(p["sl"], p["best"] - p["tm"] * p["atr"])
                            if reg == -1:
                                close_p(s, p, a["c"][i] * (1 - slip))
                                pos_book[s] = None
                else:
                    liq_px = p["entry"] * (1 + liq_pct)
                    if o >= liq_px or (h >= liq_px and p["sl"] > liq_px):
                        st["liqs"] += 1
                        close_p(s, p, liq_px)
                        pos_book[s] = None
                    elif h >= p["sl"]:
                        close_p(s, p, max(p["sl"], o) * (1 + slip))
                        pos_book[s] = None
                    elif p["tp"] is not None and l <= p["tp"]:
                        close_p(s, p, p["tp"] * (1 + slip))
                        pos_book[s] = None
                    else:
                        p["best"] = min(p["best"], l)
                        if p["kind"] == "ENS_SHORT":
                            if p["entry"] - p["best"] >= 2.0 * p["atr"]:
                                p["sl"] = min(p["sl"], p["entry"] * 0.997)
                            p["sl"] = min(p["sl"], p["best"] + p["tm"] * p["atr"])
                            if ds == 0 and btc_ds == 0:
                                close_p(s, p, a["c"][i] * (1 + slip))
                                pos_book[s] = None

        w = c = vault
        for s, p in pos_book.items():
            if p is not None and t in idx_maps[s]:
                a = A[s]
                ii = idx_maps[s][t]
                sgn = 1.0 if p["side"] == "LONG" else -1.0
                wpx = a["l"][ii] if sgn > 0 else a["h"][ii]
                w += max(0.0, p["margin"] + sgn * (wpx - p["entry"]) / p["entry"] * p["notional"])
                c += max(0.0, p["margin"] + sgn * (a["c"][ii] - p["entry"]) / p["entry"] * p["notional"])
        peak = max(peak, c + st_vault)
        mdd = max(mdd, (peak - (w + st_vault)) / peak)
        yr = datetime.datetime.fromtimestamp(t / 1000, tz=datetime.timezone.utc).year
        yearly_eq[yr] = c + st_vault

    for s, p in pos_book.items():
        if p is not None:
            close_p(s, p, A[s]["c"][-1])
    if vault > init:
        st_vault += vault - init
        vault = init
    return vault + st_vault, vault, st_vault, mdd, st, yearly_eq


def main():
    # --- Part A: 10-Year Real Data (2016-11-16 ~ 2026-11-16) ---
    raw10 = prepare_10y_4h_data()
    A10 = {}
    ready_ms = {}
    for s, df_raw in raw10.items():
        df_feat = build_features_from_4h(df_raw, {})
        t_start = TEST_10Y_START if s == "BTC" else int(df_feat["timestamp"].iloc[0] + 360 * DAY)
        p_up, vd45, r_ms = wf_train_hybrid_a_on_df(df_feat, t_start)
        ready_ms[s] = r_ms
        ts = df_feat["timestamp"].values
        A10[s] = {
            "ts": ts, "o": df_feat["open"].values, "h": df_feat["high"].values, "l": df_feat["low"].values,
            "c": df_feat["close"].values, "atr": df_feat["atr"].values, "reg": df_feat["regime"].values,
            "dh10": df_feat["don_hi_10"].values, "rsi": df_feat["rsi"].values, "z": df_feat["z_score"].values,
            "bp": df_feat["box_pos"].values, "er": df_feat["er_4h"].values, "e20": df_feat["ema20"].values,
            "d1_b": df_feat["is_1d_bull"].values, "d1_s": df_feat["is_1d_bear"].values,
            "fr": np.zeros(len(df_feat), dtype=float),
            "p_up": p_up, "vd45": vd45,
            "ready": (ts >= r_ms),
        }
        r_dt = datetime.datetime.fromtimestamp(r_ms / 1000, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
        print(f"  [10Y 模型] {s:4s} 完成 | 可交易起點: {r_dt}")

    btc_ts = A10["BTC"]["ts"]
    tl_10y = btc_ts[btc_ts >= TEST_10Y_START]

    print("\n================ 10 年全週期回測 (2016-11-16 ~ 2026-11-16 | 本金 1,500 U 不加碼) ================")
    for label, syms_fn in [
        ("10Y BTC 單幣", lambda t: ["BTC"]),
        ("10Y 動態多幣 (上市滿360天依序加入 DOGE/SOL/PEPE)", lambda t: [s for s in ["BTC", "DOGE", "SOL", "PEPE"] if t >= ready_ms[s]]),
    ]:
        for sm in [1.0, 2.0]:
            fin, v, stv, mdd, st, yeq = sim_hybrid_a_timeline(A10, syms_fn, tl_10y, slip_mult=sm, init=1500.0)
            cagr = ((fin / 1500.0) ** (1 / 10.0) - 1) * 100
            wr = (st["wins"] / st["trades"] * 100) if st["trades"] > 0 else 0.0
            print(f"{label} ({sm:.0f}x滑價) | 期末:{fin:8,.2f} U ({(fin/1500-1)*100:+6.2f}%) | 年化:{cagr:5.2f}% | MDD:{mdd*100:5.2f}% | 交易:{st['trades']}筆(勝率{wr:.1f}%) | 多:{st['l_pnl']:+6.1f}U({st['l_n']}) 空:{st['s_pnl']:+6.1f}U({st['s_n']}) 猴:{st['m_pnl']:+5.1f}U({st['m_n']}) | 金庫:{stv:7,.1f}U | 爆倉:{st['liqs']}")
            if sm == 1.0:
                yr_str = " | ".join(f"{y}:{eq:,.0f}U" for y, eq in sorted(yeq.items()))
                print(f"  逐年年底權益: {yr_str}")

    # --- Part B: 2026 YTD (2026-01-01 ~ 2026-11-15) using exact hist3y + real funding ---
    from walkforward_3y_hybrid import train_60_brains_walkforward, sim_hybrid
    feats, FUND = {}, {}
    for s, cfg in COINS.items():
        base = build_4h_dataset(s, cfg)
        fd = pd.read_csv(os.path.join(HIST3Y, f"FUND_{cfg['bin']}.csv"))
        FUND[s] = {int(t // MS4H * MS4H): float(r) for t, r in zip(fd["fundingTime"], fd["rate"])}
        feats[s] = build_rich_45_features(base, FUND[s])
    common = sorted(set.intersection(*(set(feats[s]["timestamp"]) for s in COINS)))
    A3 = {}
    for s in COINS:
        df = feats[s][feats[s]["timestamp"].isin(common)].sort_values("timestamp").reset_index(drop=True)
        p2b = walk_forward_4h_ai(df)
        vd45, _ = train_60_brains_walkforward(df)
        A3[s] = {
            "ts": df["timestamp"].values, "o": df["open"].values, "h": df["high"].values, "l": df["low"].values,
            "c": df["close"].values, "atr": df["atr"].values, "reg": df["regime"].values,
            "dh10": df["don_hi_10"].values, "rsi": df["rsi"].values, "z": df["z_score"].values,
            "bp": df["box_pos"].values, "er": df["er_4h"].values, "e20": df["ema20"].values,
            "d1_b": df["is_1d_bull"].values, "d1_s": df["is_1d_bear"].values,
            "fr": build_causal_funding_series(df["timestamp"].values, FUND[s]),
            "p_up": p2b[:, 0], "vd45": vd45,
        }
    ts3 = A3["BTC"]["ts"]
    ts_2026 = int(datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    i26 = int(np.searchsorted(ts3, ts_2026))
    print("\n================ 2026 實盤窗口 (2026-01-01 ~ 2026-11-15 | 本金 1,500 U 不加碼，含真實資金費率) ================")
    for sm in [1.0, 2.0]:
        fin, v, stv, mdd, st = sim_hybrid(A3, FUND, i26, len(ts3), bear_engine="45", slip_mult=sm, init=1500.0)
        wr = (st["wins"] / st["trades"] * 100) if st["trades"] > 0 else 0.0
        print(f"2026 YTD ({sm:.0f}x滑價) | 期末:{fin:7,.2f} U ({(fin/1500-1)*100:+5.2f}%) | MDD:{mdd*100:5.2f}% | 交易:{st['trades']}筆(勝率{wr:.1f}%) | 多:{st['l_pnl']:+5.1f}U({st['l_n']}) 空:{st['s_pnl']:+5.1f}U({st['s_n']}) 猴:{st['m_pnl']:+5.1f}U({st['m_n']}) | 金庫:{stv:6.1f}U | 爆倉:{st['liqs']}")


if __name__ == "__main__":
    main()

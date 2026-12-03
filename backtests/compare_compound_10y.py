#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys, datetime
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

SCRATCH = r"C:\Users\j1080\.gemini\antigravity\scratch"
sys.path.insert(0, SCRATCH)
sys.path.insert(0, os.path.join(SCRATCH, "okx_trading_bot"))

from walkforward_3y_strict import COINS, DAY, TEST_START
from walkforward_3y_compare import MS4H, SAFE_LEV, build_4h_dataset, walk_forward_4h_ai
from walkforward_3y_antiharvest import build_causal_funding_series
from walkforward_3y_ensemble45 import build_rich_45_features
from walkforward_3y_hybrid import train_60_brains_walkforward
from hybrid_a_bot import build_features_from_4h
from walkforward_10y_and_2026 import prepare_10y_4h_data, wf_train_hybrid_a_on_df, TEST_10Y_START


def sim_with_cap(A, syms_active_fn, timeline_ts, *, pool_cap=1500.0, slip_mult=1.0, init=1500.0):
    TAKER = 0.0005
    bar_st = (1.05) ** (1 / (365 * 6)) - 1
    bar_id = (1.03) ** (1 / (365 * 6)) - 1
    vault = init
    st_vault = 0.0
    peak = init
    mdd = 0.0
    pos_book = {s: None for s in A}
    liqs = 0
    yearly_eq = {}
    idx_maps = {s: {int(t): idx for idx, t in enumerate(A[s]["ts"])} for s in A}

    def close_p(pos, px):
        nonlocal vault
        sgn = 1.0 if pos["side"] == "LONG" else -1.0
        net = max(-pos["margin"], sgn * (px - pos["entry"]) / pos["entry"] * pos["notional"] - pos["notional"] * 2 * TAKER)
        vault += pos["margin"] + net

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
        if pool_cap < 1e9 and all(pos_book[s] is None for s in A) and vault > pool_cap:
            st_vault += vault - pool_cap
            vault = pool_cap

        locked = sum(pos_book[s]["margin"] for s in A if pos_book[s] is not None)
        tot = vault + locked
        btc_reg = int(A["BTC"]["reg"][ib - 1])
        btc_db = int(A["BTC"]["d1_b"][ib - 1])
        btc_ds = int(A["BTC"]["d1_s"][ib - 1])

        for s in syms_active_fn(t):
            if t not in idx_maps[s]:
                continue
            i = idx_maps[s][t]
            if i < 1:
                continue
            a = A[s]
            lev = SAFE_LEV[s]
            slip = (0.0004 if s in ("DOGE", "PEPE") else 0.0002) * slip_mult
            liq_pct = max(0.05, 1.0 / lev - 0.01)
            o, h, l = a["o"][i], a["h"][i], a["l"][i]

            if "fund_map" in a and a["fund_map"] is not None and pos_book[s] is not None:
                fr = a["fund_map"].get(int(a["ts"][i]))
                if fr is not None:
                    sgn = 1.0 if pos_book[s]["side"] == "LONG" else -1.0
                    vault -= pos_book[s]["notional"] * fr * sgn

            j = i - 1
            px, op = a["c"][j], a["o"][j]
            atr = max(px * 0.008, a["atr"][j])
            reg = int(a["reg"][j])
            dh10, rsi, z, bp, er, e20 = a["dh10"][j], a["rsi"][j], a["z"][j], a["bp"][j], a["er"][j], a["e20"][j]
            db, ds = int(a["d1_b"][j]), int(a["d1_s"][j])
            p_up, vd, frk = a["p_up"][j], int(a["vd45"][j]), a["fr"][j]

            if pos_book[s] is None and a["ready"][j]:
                side = None; rp = 0.02; kind = "TREND"; tp_px = None; sld = 2.2 * atr
                if db == 1 and btc_db == 1 and reg == 1 and (px > dh10 or (px > op and rsi < 50)) and p_up >= 0.50 and btc_reg != -1 and frk < 0.0008:
                    side = "LONG"; rp = 0.01 if (frk >= 0.0004 or z >= 2.2) else 0.02
                elif ds == 1 and btc_ds == 1 and vd >= 28 and frk > -0.0008:
                    side = "SHORT"; kind = "ENS_SHORT"; rp = 0.01 if (frk <= -0.0004 or z <= -2.2) else 0.02
                elif reg == 0 and er < 0.16:
                    if bp <= 0.12 and z <= -1.8 and rsi <= 34.0 and px > op and p_up >= 0.42:
                        side = "LONG"; kind = "MONKEY"; rp = 0.01; sld = 1.6 * atr; tp_px = max(e20, o + 1.8 * atr)
                    elif bp >= 0.88 and z >= 1.8 and rsi >= 66.0 and px < op:
                        side = "SHORT"; kind = "MONKEY"; rp = 0.01; sld = 1.6 * atr; tp_px = min(e20, o - 1.8 * atr)

                if side is not None:
                    ep = o * (1 + slip) if side == "LONG" else o * (1 - slip)
                    slp = max(0.008, sld / ep)
                    mg = min(tot * 0.22, (tot * rp / slp) / lev)
                    if vault >= mg and (locked + mg) <= tot * 0.65 and mg >= 5.0:
                        vault -= mg; locked += mg
                        pos_book[s] = {"side": side, "kind": kind, "entry": ep, "margin": mg, "notional": mg * lev,
                                       "atr": atr, "sl": (ep - sld) if side == "LONG" else (ep + sld), "tp": tp_px, "best": ep, "tm": 2.6}

            p = pos_book[s]
            if p is not None:
                if p["kind"] != "MONKEY":
                    if p["side"] == "LONG" and (frk >= 0.0005 or (z >= 2.5 and rsi >= 75.0)): p["tm"] = min(p["tm"], 1.2)
                    if p["side"] == "SHORT" and (frk <= -0.0005 or (z <= -2.5 and rsi <= 25.0)): p["tm"] = min(p["tm"], 1.2)
                if p["side"] == "LONG":
                    liq_px = p["entry"] * (1 - liq_pct)
                    if o <= liq_px or (l <= liq_px and p["sl"] < liq_px): liqs += 1; close_p(p, liq_px); pos_book[s] = None
                    elif l <= p["sl"]: close_p(p, min(p["sl"], o) * (1 - slip)); pos_book[s] = None
                    elif p["tp"] is not None and h >= p["tp"]: close_p(p, p["tp"] * (1 - slip)); pos_book[s] = None
                    else:
                        p["best"] = max(p["best"], h)
                        if p["kind"] == "TREND":
                            if p["best"] - p["entry"] >= 2.0 * p["atr"]: p["sl"] = max(p["sl"], p["entry"] * 1.003)
                            p["sl"] = max(p["sl"], p["best"] - p["tm"] * p["atr"])
                            if reg == -1: close_p(p, a["c"][i] * (1 - slip)); pos_book[s] = None
                else:
                    liq_px = p["entry"] * (1 + liq_pct)
                    if o >= liq_px or (h >= liq_px and p["sl"] > liq_px): liqs += 1; close_p(p, liq_px); pos_book[s] = None
                    elif h >= p["sl"]: close_p(p, max(p["sl"], o) * (1 + slip)); pos_book[s] = None
                    elif p["tp"] is not None and l <= p["tp"]: close_p(p, p["tp"] * (1 + slip)); pos_book[s] = None
                    else:
                        p["best"] = min(p["best"], l)
                        if p["kind"] == "ENS_SHORT":
                            if p["entry"] - p["best"] >= 2.0 * p["atr"]: p["sl"] = min(p["sl"], p["entry"] * 0.997)
                            p["sl"] = min(p["sl"], p["best"] + p["tm"] * p["atr"])
                            if ds == 0 and btc_ds == 0: close_p(p, a["c"][i] * (1 + slip)); pos_book[s] = None

        w = c = vault
        for s, p in pos_book.items():
            if p is not None and t in idx_maps[s]:
                a = A[s]; ii = idx_maps[s][t]
                sgn = 1.0 if p["side"] == "LONG" else -1.0
                wpx = a["l"][ii] if sgn > 0 else a["h"][ii]
                w += max(0.0, p["margin"] + sgn * (wpx - p["entry"]) / p["entry"] * p["notional"])
                c += max(0.0, p["margin"] + sgn * (a["c"][ii] - p["entry"]) / p["entry"] * p["notional"])
        peak = max(peak, c + st_vault)
        mdd = max(mdd, (peak - (w + st_vault)) / peak)
        yr = datetime.datetime.fromtimestamp(t / 1000, tz=datetime.timezone.utc).year
        yearly_eq[yr] = c + st_vault

    for s, p in pos_book.items():
        if p is not None: close_p(p, A[s]["c"][-1])
    if pool_cap < 1e9 and vault > pool_cap:
        st_vault += vault - pool_cap; vault = pool_cap
    return vault + st_vault, vault, st_vault, mdd, liqs, yearly_eq


def main():
    raw10 = prepare_10y_4h_data()
    A10, ready_ms = {}, {}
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
            "fr": np.zeros(len(df_feat), dtype=float), "p_up": p_up, "vd45": vd45, "ready": (ts >= r_ms),
        }
    tl_10y = A10["BTC"]["ts"][A10["BTC"]["ts"] >= TEST_10Y_START]

    print("\n=== 10 年全週期 (2016-11 ~ 2026-11): 鎖利上限 vs 100% 全額複利 (1x滑價) ===")
    for name, fn in [("10Y BTC單幣", lambda t: ["BTC"]), ("10Y 動態多幣", lambda t: [s for s in ["BTC", "DOGE", "SOL", "PEPE"] if t >= ready_ms[s]])]:
        print(f"-- {name} --")
        for cap_lbl, cap in [("1,500 U封頂", 1500.0), ("3,000 U封頂", 3000.0), ("5,000 U封頂", 5000.0), ("100%全額複利", 1e12)]:
            fin, v, stv, mdd, liqs, _ = sim_with_cap(A10, fn, tl_10y, pool_cap=cap, slip_mult=1.0, init=1500.0)
            cagr = ((fin / 1500.0) ** (1 / 10.0) - 1) * 100
            print(f"  {cap_lbl:12s} | 期末:{fin:9,.2f} U ({(fin/1500-1)*100:+7.2f}%) | 年化:{cagr:5.2f}% | MDD:{mdd*100:5.2f}% | 交易池:{v:8,.1f}U | 金庫:{stv:7,.1f}U | 爆倉:{liqs}")

    # 3Y & 2026 YTD with real funding
    HIST3Y = os.path.join(SCRATCH, "hist3y")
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
            "fund_map": FUND[s], "p_up": p2b[:, 0], "vd45": vd45, "ready": np.ones(len(df), dtype=bool),
        }
    ts3 = A3["BTC"]["ts"]
    tl_3y = ts3[ts3 >= TEST_START]
    ts_2026 = int(datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    tl_26 = ts3[ts3 >= ts_2026]
    for lbl, tl, yrs in [("近 3 年 (2023-11 ~ 2026-11)", tl_3y, 3.0), ("2026 YTD (2026-01 ~ 2026-11)", tl_26, 10.5/12.0)]:
        print(f"\n=== {lbl}: 鎖利上限 vs 100% 全額複利 (1x滑價) ===")
        for cap_lbl, cap in [("1,500 U封頂", 1500.0), ("3,000 U封頂", 3000.0), ("100%全額複利", 1e12)]:
            fin, v, stv, mdd, liqs, _ = sim_with_cap(A3, lambda t: list(COINS.keys()), tl, pool_cap=cap, slip_mult=1.0, init=1500.0)
            print(f"  {cap_lbl:12s} | 期末:{fin:9,.2f} U ({(fin/1500-1)*100:+7.2f}%) | MDD:{mdd*100:5.2f}% | 交易池:{v:8,.1f}U | 金庫:{stv:7,.1f}U | 爆倉:{liqs}")


if __name__ == "__main__":
    main()

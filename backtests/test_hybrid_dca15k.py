#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import os, sys
import numpy as np
import pandas as pd

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

SCRATCH = r"C:\Users\j1080\.gemini\antigravity\scratch"
DATA_DIR = os.path.join(SCRATCH, "hist3y")
sys.path.insert(0, SCRATCH)

from walkforward_3y_strict import COINS, DAY, TEST_START, fit_head, predict_head
from walkforward_3y_compare import MS4H, SAFE_LEV, build_4h_dataset, walk_forward_4h_ai
from walkforward_3y_antiharvest import build_causal_funding_series
from walkforward_3y_ensemble45 import build_rich_45_features, GROUPS

NTD_PER_U = 32.0
MONTHLY_NTD = 15000.0
MONTHLY_U = MONTHLY_NTD / NTD_PER_U  # 468.75 U


def train_45_brains_wf(df):
    ts = df['timestamp'].values
    c, h, l, atr = df['close'].values, df['high'].values, df['low'].values, df['atr'].values
    horizon = 8
    fh = pd.Series(h).rolling(horizon).max().shift(-horizon).values
    fl = pd.Series(l).rolling(horizon).min().shift(-horizon).values
    y_dn = ((c - fl >= 2.2 * atr) & (fh - c <= 1.5 * atr)).astype(float)

    all_cols = sorted(set(GROUPS['channel'] + GROUPS['momentum'] + GROUPS['flow']))
    X_full = df[all_cols].values.astype(float)
    col_idx = {k: i for i, k in enumerate(all_cols)}
    rng = np.random.default_rng(2026)
    brains = []
    group_names = ['channel', 'momentum', 'flow']
    for b in range(45):
        primary = group_names[b % 3]
        pool_p = GROUPS[primary]
        pool_o = [k for k in all_cols if k not in pool_p]
        sub_p = list(rng.choice(pool_p, size=min(6, len(pool_p)), replace=False))
        sub_o = list(rng.choice(pool_o, size=4, replace=False))
        cols = [col_idx[k] for k in (sub_p + sub_o)]
        hdim = [8, 12, 16, 24][b % 4]
        lr = [0.02, 0.03, 0.04][b % 3]
        brains.append((cols, hdim, lr, b + 101))

    vd45 = np.zeros(len(df), dtype=int)
    fold_start = TEST_START
    while fold_start < ts[-1]:
        fold_end = fold_start + 91 * DAY
        tr_mask = (ts >= fold_start - 360 * DAY) & (ts <= fold_start - (horizon + 1) * MS4H)
        te_mask = (ts >= fold_start) & (ts < fold_end)
        if tr_mask.sum() > 400 and te_mask.sum() > 0:
            Xtr_all = X_full[tr_mask]; Xte_all = X_full[te_mask]
            mu = Xtr_all.mean(0); sd = Xtr_all.std(0) + 1e-8
            Xn_tr_all = np.clip((Xtr_all - mu) / sd, -5.0, 5.0)
            Xn_te_all = np.clip((Xte_all - mu) / sd, -5.0, 5.0)
            dn45 = np.zeros(te_mask.sum(), dtype=int)
            for cols, hdim, lr, seed in brains:
                np.random.seed(seed + 500)
                p_d = predict_head(Xn_te_all[:, cols], fit_head(Xn_tr_all[:, cols], y_dn[tr_mask], epochs=180, lr=lr, hidden_dim=hdim))
                dn45 += (p_d >= 0.50).astype(int)
            vd45[te_mask] = dn45
        fold_start = fold_end
    return vd45


def sim_hybrid_dca(A, FUND, start, end, *, mode='cap_1500', monthly_u=MONTHLY_U, slip_mult=1.0):
    """
    mode:
      - 'no_cap': 每月加碼全進交易池，不設金庫抽水上限（純複利滾倉）
      - 'cap_1500': 交易池養到 1,500 U 後，多餘本金與獲利全部抽進 5% 穩定幣金庫
      - 'cap_3000': 交易池養到 3,000 U 後，多餘本金與獲利全部抽進 5% 穩定幣金庫
      - 'cap_5000': 交易池養到 5,000 U 後，多餘本金與獲利全部抽進 5% 穩定幣金庫
      - 'only_vault': 固定先放 1,500 U 當交易引擎，每月 15,000 NTD 直接存 5% 穩定幣金庫
    """
    syms = list(COINS); TAKER = 0.0005
    bar_st = (1.05)**(1/(365*6)) - 1; bar_id = (1.03)**(1/(365*6)) - 1
    cap_map = {'cap_1500': 1500.0, 'cap_3000': 3000.0, 'cap_5000': 5000.0}

    if mode == 'only_vault':
        vault = 1500.0; st_vault = 0.0; invested = 1500.0
    else:
        vault = monthly_u; st_vault = 0.0; invested = monthly_u

    peak_tot = invested
    max_dd_pct = 0.0
    max_dd_u = 0.0
    pos_book = {s: None for s in syms}
    liqs = 0
    bars_per_month = 180  # 30 days * 6 bars/day
    next_dca_bar = start + bars_per_month

    def close_p(s, pos, px):
        nonlocal vault
        sgn = 1.0 if pos['side'] == 'LONG' else -1.0
        net = max(-pos['margin'], sgn*(px - pos['entry'])/pos['entry']*pos['notional'] - pos['notional']*2*TAKER)
        vault += pos['margin'] + net

    for i in range(start, end):
        if st_vault > 0: st_vault *= (1 + bar_st)
        if vault > 0: vault *= (1 + bar_id)

        if i >= next_dca_bar:
            invested += monthly_u
            if mode == 'only_vault':
                st_vault += monthly_u
            else:
                vault += monthly_u
            next_dca_bar += bars_per_month

        if mode in cap_map and all(pos_book[s] is None for s in syms) and vault > cap_map[mode]:
            st_vault += vault - cap_map[mode]
            vault = cap_map[mode]

        locked = sum(pos_book[s]['margin'] for s in syms if pos_book[s] is not None)
        tot = vault + locked
        btc_reg = int(A['BTC']['reg'][i-1]); btc_db = int(A['BTC']['d1_b'][i-1]); btc_ds = int(A['BTC']['d1_s'][i-1])

        for s in syms:
            a = A[s]; cfg = COINS[s]; lev = SAFE_LEV[s]
            slip = (0.0004 if cfg['is_meme'] else 0.0002) * slip_mult
            liq_pct = max(0.05, 1.0/lev - 0.01)
            o, h, l = a['o'][i], a['h'][i], a['l'][i]

            fr = FUND[s].get(int(a['ts'][i]))
            if fr is not None and pos_book[s] is not None:
                sgn = 1.0 if pos_book[s]['side'] == 'LONG' else -1.0
                vault -= pos_book[s]['notional']*fr*sgn

            j = i - 1
            px, op = a['c'][j], a['o'][j]; atr = max(px*0.008, a['atr'][j]); reg = int(a['reg'][j])
            dh10, rsi, z, bp, er, e20 = a['dh10'][j], a['rsi'][j], a['z'][j], a['bp'][j], a['er'][j], a['e20'][j]
            db, ds = int(a['d1_b'][j]), int(a['d1_s'][j])
            p_up, frk = a['p_up'][j], a['fr'][j]
            vd = int(a['vd45'][j])

            if pos_book[s] is None:
                side = None; rp = 0.02; kind = 'TREND'; tp_px = None; sld = 2.2*atr
                if db == 1 and btc_db == 1 and reg == 1 and (px > dh10 or (px > op and rsi < 50)) and p_up >= 0.50 and btc_reg != -1 and frk < 0.0008:
                    side = 'LONG'; rp = 0.01 if (frk >= 0.0004 or z >= 2.2) else 0.02
                elif ds == 1 and btc_ds == 1 and vd >= 28 and frk > -0.0008:
                    side = 'SHORT'; kind = 'ENS_SHORT'; rp = 0.01 if (frk <= -0.0004 or z <= -2.2) else 0.02
                elif reg == 0 and er < 0.16:
                    if bp <= 0.12 and z <= -1.8 and rsi <= 34.0 and px > op and p_up >= 0.42:
                        side = 'LONG'; kind = 'MONKEY'; rp = 0.01; sld = 1.6*atr; tp_px = max(e20, o + 1.8*atr)
                    elif bp >= 0.88 and z >= 1.8 and rsi >= 66.0 and px < op:
                        side = 'SHORT'; kind = 'MONKEY'; rp = 0.01; sld = 1.6*atr; tp_px = min(e20, o - 1.8*atr)

                if side is not None:
                    ep = o*(1+slip) if side=='LONG' else o*(1-slip)
                    slp = max(0.008, sld/ep)
                    mg = min(tot*0.22, (tot*rp/slp)/lev)
                    if vault >= mg and (locked + mg) <= tot*0.65 and mg >= 5.0:
                        vault -= mg; locked += mg
                        pos_book[s] = {'side': side, 'kind': kind, 'entry': ep, 'margin': mg, 'notional': mg*lev,
                                       'atr': atr, 'sl': (ep-sld) if side=='LONG' else (ep+sld), 'tp': tp_px, 'best': ep, 'tm': 2.6}

            p = pos_book[s]
            if p is not None:
                if p['kind'] != 'MONKEY':
                    if p['side'] == 'LONG' and (frk >= 0.0005 or (z >= 2.5 and rsi >= 75.0)): p['tm'] = min(p['tm'], 1.2)
                    if p['side'] == 'SHORT' and (frk <= -0.0005 or (z <= -2.5 and rsi <= 25.0)): p['tm'] = min(p['tm'], 1.2)
                if p['side'] == 'LONG':
                    liq_px = p['entry']*(1-liq_pct)
                    if o <= liq_px or (l <= liq_px and p['sl'] < liq_px): liqs += 1; close_p(s, p, liq_px); pos_book[s] = None
                    elif l <= p['sl']: close_p(s, p, min(p['sl'], o)*(1-slip)); pos_book[s] = None
                    elif p['tp'] is not None and h >= p['tp']: close_p(s, p, p['tp']*(1-slip)); pos_book[s] = None
                    else:
                        p['best'] = max(p['best'], h)
                        if p['kind'] == 'TREND':
                            if p['best'] - p['entry'] >= 2.0*p['atr']: p['sl'] = max(p['sl'], p['entry']*1.003)
                            p['sl'] = max(p['sl'], p['best'] - p['tm']*p['atr'])
                            if reg == -1: close_p(s, p, a['c'][i]*(1-slip)); pos_book[s] = None
                else:
                    liq_px = p['entry']*(1+liq_pct)
                    if o >= liq_px or (h >= liq_px and p['sl'] > liq_px): liqs += 1; close_p(s, p, liq_px); pos_book[s] = None
                    elif h >= p['sl']: close_p(s, p, max(p['sl'], o)*(1+slip)); pos_book[s] = None
                    elif p['tp'] is not None and l <= p['tp']: close_p(s, p, p['tp']*(1+slip)); pos_book[s] = None
                    else:
                        p['best'] = min(p['best'], l)
                        if p['kind'] == 'ENS_SHORT':
                            if p['entry'] - p['best'] >= 2.0*p['atr']: p['sl'] = min(p['sl'], p['entry']*0.997)
                            p['sl'] = min(p['sl'], p['best'] + p['tm']*p['atr'])
                            if ds == 0 and btc_ds == 0: close_p(s, p, a['c'][i]*(1+slip)); pos_book[s] = None

        w = c = vault
        for s in syms:
            p = pos_book[s]
            if p is not None:
                a = A[s]; sgn = 1.0 if p['side']=='LONG' else -1.0; wpx = a['l'][i] if sgn>0 else a['h'][i]
                w += max(0.0, p['margin'] + sgn*(wpx-p['entry'])/p['entry']*p['notional'])
                c += max(0.0, p['margin'] + sgn*(a['c'][i]-p['entry'])/p['entry']*p['notional'])
        # Adjust peak for new capital injected? Track pure equity peak including injected capital
        tot_c = c + st_vault
        tot_w = w + st_vault
        if tot_c > peak_tot: peak_tot = tot_c
        dd_u = peak_tot - tot_w
        if dd_u > max_dd_u: max_dd_u = dd_u
        if peak_tot > 0: max_dd_pct = max(max_dd_pct, dd_u / peak_tot)

    for s in syms:
        if pos_book[s] is not None: close_p(s, pos_book[s], A[s]['c'][end-1])
    if mode in cap_map and vault > cap_map[mode]:
        st_vault += vault - cap_map[mode]; vault = cap_map[mode]
    final_u = vault + st_vault
    return invested, final_u, vault, st_vault, max_dd_pct, max_dd_u, liqs


def main():
    feats, FUND = {}, {}
    for s, cfg in COINS.items():
        base = build_4h_dataset(s, cfg)
        fd = pd.read_csv(os.path.join(DATA_DIR, f"FUND_{cfg['bin']}.csv"))
        FUND[s] = {int(t // MS4H * MS4H): float(r) for t, r in zip(fd['fundingTime'], fd['rate'])}
        feats[s] = build_rich_45_features(base, FUND[s])

    common = sorted(set.intersection(*(set(feats[s]['timestamp']) for s in COINS)))
    A = {}
    for s in COINS:
        df = feats[s][feats[s]['timestamp'].isin(common)].sort_values('timestamp').reset_index(drop=True)
        p2b = walk_forward_4h_ai(df)
        vd45 = train_45_brains_wf(df)
        A[s] = {
            'ts': df['timestamp'].values, 'o': df['open'].values, 'h': df['high'].values, 'l': df['low'].values,
            'c': df['close'].values, 'atr': df['atr'].values, 'reg': df['regime'].values,
            'dh10': df['don_hi_10'].values, 'rsi': df['rsi'].values, 'z': df['z_score'].values,
            'bp': df['box_pos'].values, 'er': df['er_4h'].values, 'e20': df['ema20'].values,
            'd1_b': df['is_1d_bull'].values, 'd1_s': df['is_1d_bear'].values,
            'fr': build_causal_funding_series(df['timestamp'].values, FUND[s]),
            'p_up': p2b[:, 0], 'vd45': vd45
        }

    ts = A['BTC']['ts']
    i3y = int(np.searchsorted(ts, TEST_START))
    import datetime
    ts_2026 = int(datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    i26 = int(np.searchsorted(ts, ts_2026))
    end = len(ts)

    for label, s_idx in [("全 3 年 (2023-11 ~ 2026-11)", i3y), ("2026 YTD (2026-01 ~ 2026-11)", i26)]:
        print(f"\n=== {label} | 每月投入 {MONTHLY_NTD:,.0f} NTD ({MONTHLY_U:.2f} U) ===")
        for mode in ['cap_1500', 'cap_3000', 'cap_5000', 'no_cap', 'only_vault']:
            inv, fin, v, stv, dd_pct, dd_u, liqs = sim_hybrid_dca(A, FUND, s_idx, end, mode=mode)
            prof = fin - inv
            roi = prof / inv * 100
            print(f"{mode:10s} | 投入:{inv*NTD_PER_U:8,.0f} NTD ({inv:7,.1f}U) | 期末:{fin*NTD_PER_U:9,.0f} NTD ({fin:7,.1f}U) | 淨賺:{prof*NTD_PER_U:+8,.0f} NTD ({roi:+5.2f}%) | 交易池:{v:6,.0f}U | 金庫:{stv:7,.0f}U | MDD:{dd_pct*100:5.2f}% ({dd_u*NTD_PER_U:7,.0f} NTD) | 爆倉:{liqs}")


if __name__ == '__main__':
    main()

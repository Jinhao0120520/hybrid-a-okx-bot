#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
3 年嚴格無未來函數 Walk-Forward — 合體雙引擎實測
=========================================================
對比：
1. 單純 2B + 1D 三態全天候（基準冠軍：3年+54.11%, 2026 +1.81%）
2. 單純 45頭腦 + 1D（熊市冠軍：3年+30.23%, 2026 +18.32%）
3. 【牛市用 2B 抱波段 ＋ 熊市用 45頭腦投票做空 ＋ 猴市領息/極端高拋低吸】合體版
4. 【牛市用 2B 抱波段 ＋ 熊市用 60頭腦投票做空】合體版 (增加15個1D趨勢派頭腦)
"""
import os, sys, datetime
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


def train_60_brains_walkforward(df):
    """訓練 60 個異質頭腦（前45個為原本3派，後15個為專精大週期1D+通道動能），回傳45票與60票做空結果。"""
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
    for b in range(60):
        if b < 45:
            primary = group_names[b % 3]
            pool_p = GROUPS[primary]
            pool_o = [k for k in all_cols if k not in pool_p]
            sub_p = list(rng.choice(pool_p, size=min(6, len(pool_p)), replace=False))
            sub_o = list(rng.choice(pool_o, size=4, replace=False))
            cols = [col_idx[k] for k in (sub_p + sub_o)]
            hdim = [8, 12, 16, 24][b % 4]
            lr = [0.02, 0.03, 0.04][b % 3]
        else:
            # 額外 15 個專門強化「大趨勢+通道+資金費率」的空頭頭腦
            macro_pool = ['dist_de50', 'd_trend', 'er_48', 'don_pos_40', 'bb_z_40', 'fr_ma6', 'ofi_ma6', 'ret_24', 'ret_8']
            sub_m = list(rng.choice(macro_pool, size=6, replace=False))
            sub_o = list(rng.choice(all_cols, size=4, replace=False))
            cols = [col_idx[k] for k in (sub_m + sub_o)]
            hdim = [12, 16, 24][b % 3]
            lr = [0.02, 0.03][b % 2]
        brains.append((cols, hdim, lr, b + 101))

    vd45 = np.zeros(len(df), dtype=int)
    vd60 = np.zeros(len(df), dtype=int)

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
            dn60 = np.zeros(te_mask.sum(), dtype=int)
            for idx, (cols, hdim, lr, seed) in enumerate(brains):
                np.random.seed(seed + 500)
                p_d = predict_head(Xn_te_all[:, cols], fit_head(Xn_tr_all[:, cols], y_dn[tr_mask], epochs=180, lr=lr, hidden_dim=hdim))
                hit = (p_d >= 0.50).astype(int)
                if idx < 45:
                    dn45 += hit
                dn60 += hit
            vd45[te_mask] = dn45
            vd60[te_mask] = dn60
        fold_start = fold_end
    return vd45, vd60


def sim_hybrid(A, FUND, start, end, *, bear_engine='45', slip_mult=1.0, init=1500.0):
    """
    合體策略：
    - 牛市 (1D Bull + 4H Bull): 用 2B 抱波段做多
    - 熊市 (1D Bear): 用 45 頭腦 (>=28/45) 或 60 頭腦 (>=38/60) 投票做空
    - 猴市: 領 3% 活期 + 極端箱型高拋低吸
    - 超過 1500U 抽進 5% 穩定幣
    """
    syms = list(COINS); TAKER = 0.0005
    bar_st = (1.05)**(1/(365*6)) - 1; bar_id = (1.03)**(1/(365*6)) - 1
    vault = init; st_vault = 0.0; peak = init; mdd = 0.0
    pos_book = {s: None for s in syms}
    st = {'l_n': 0, 'l_pnl': 0.0, 's_n': 0, 's_pnl': 0.0, 'm_n': 0, 'm_pnl': 0.0, 'liqs': 0, 'wins': 0, 'trades': 0}

    def close_p(s, pos, px):
        nonlocal vault
        sgn = 1.0 if pos['side'] == 'LONG' else -1.0
        net = max(-pos['margin'], sgn*(px - pos['entry'])/pos['entry']*pos['notional'] - pos['notional']*2*TAKER)
        vault += pos['margin'] + net; st['trades'] += 1
        if net > 0: st['wins'] += 1
        if pos['kind'] == 'MONKEY': st['m_pnl'] += net; st['m_n'] += 1
        elif sgn > 0: st['l_pnl'] += net; st['l_n'] += 1
        else: st['s_pnl'] += net; st['s_n'] += 1

    for i in range(start, end):
        if st_vault > 0: st_vault *= (1 + bar_st)
        if vault > 0: vault *= (1 + bar_id)
        if all(pos_book[s] is None for s in syms) and vault > init:
            st_vault += vault - init; vault = init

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
                fc = pos_book[s]['notional']*fr*sgn
                vault -= fc
                if pos_book[s]['kind'] == 'MONKEY': st['m_pnl'] -= fc

            j = i - 1
            px, op = a['c'][j], a['o'][j]; atr = max(px*0.008, a['atr'][j]); reg = int(a['reg'][j])
            dh10, rsi, z, bp, er, e20 = a['dh10'][j], a['rsi'][j], a['z'][j], a['bp'][j], a['er'][j], a['e20'][j]
            db, ds = int(a['d1_b'][j]), int(a['d1_s'][j])
            p_up, frk = a['p_up'][j], a['fr'][j]
            vd = int(a['vd45'][j]) if bear_engine == '45' else int(a['vd60'][j])
            req = 28 if bear_engine == '45' else 38

            if pos_book[s] is None:
                side = None; rp = 0.02; kind = 'TREND'; tp_px = None; sld = 2.2*atr
                # 牛市: 2B 抱波段
                if db == 1 and btc_db == 1 and reg == 1 and (px > dh10 or (px > op and rsi < 50)) and p_up >= 0.50 and btc_reg != -1 and frk < 0.0008:
                    side = 'LONG'; rp = 0.01 if (frk >= 0.0004 or z >= 2.2) else 0.02
                # 熊市: 45/60 頭腦投票做空
                elif ds == 1 and btc_ds == 1 and vd >= req and frk > -0.0008:
                    side = 'SHORT'; kind = 'ENS_SHORT'; rp = 0.01 if (frk <= -0.0004 or z <= -2.2) else 0.02
                # 猴市: 極端箱型高拋低吸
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
                    if o <= liq_px or (l <= liq_px and p['sl'] < liq_px): st['liqs'] += 1; close_p(s, p, liq_px); pos_book[s] = None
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
                    if o >= liq_px or (h >= liq_px and p['sl'] > liq_px): st['liqs'] += 1; close_p(s, p, liq_px); pos_book[s] = None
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
        peak = max(peak, c + st_vault); mdd = max(mdd, (peak - (w + st_vault))/peak)

    for s in syms:
        if pos_book[s] is not None: close_p(s, pos_book[s], A[s]['c'][end-1])
    if vault > init: st_vault += vault - init; vault = init
    return vault + st_vault, vault, st_vault, mdd, st


def main():
    print("訓練雙引擎合體系統（牛市 2B 抱波段 ＋ 熊市 45/60 頭腦投票 ＋ 猴市領息與極端邊緣）...")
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
        vd45, vd60 = train_60_brains_walkforward(df)
        A[s] = {
            'ts': df['timestamp'].values, 'o': df['open'].values, 'h': df['high'].values, 'l': df['low'].values,
            'c': df['close'].values, 'atr': df['atr'].values, 'reg': df['regime'].values,
            'dh10': df['don_hi_10'].values, 'rsi': df['rsi'].values, 'z': df['z_score'].values,
            'bp': df['box_pos'].values, 'er': df['er_4h'].values, 'e20': df['ema20'].values,
            'd1_b': df['is_1d_bull'].values, 'd1_s': df['is_1d_bear'].values,
            'fr': build_causal_funding_series(df['timestamp'].values, FUND[s]),
            'p_up': p2b[:, 0], 'vd45': vd45, 'vd60': vd60
        }
        print(f"  {s} 完成")

    ts = A['BTC']['ts']
    s_3y = int(np.searchsorted(ts, TEST_START)) + 2
    Y2026_START = int(datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000)
    s_26 = int(np.searchsorted(ts, Y2026_START))
    end = len(ts)

    print()
    for tag, st_idx in [('2026 今年', s_26), ('完整 3 年', s_3y)]:
        for eng, sm, nm in [
            ('45', 1.0, '合體版 A: 牛市 2B + 熊市 45頭腦(1D)'),
            ('45', 2.0, '合體版 A (2倍滑價壓力測試)'),
            ('60', 1.0, '合體版 B: 牛市 2B + 熊市 60頭腦(1D)'),
            ('60', 2.0, '合體版 B (2倍滑價壓力測試)'),
        ]:
            tot, tr, sv, mdd, st = sim_hybrid(A, FUND, st_idx, end, bear_engine=eng, slip_mult=sm)
            ln, lp, sn, sp, mn, mp, lq = st['l_n'], st['l_pnl'], st['s_n'], st['s_pnl'], st['m_n'], st['m_pnl'], st['liqs']
            print(f"[{tag}] {nm}: {tot:,.2f}U ({(tot/1500-1)*100:+.2f}%) | MDD={mdd*100:.2f}% | 多({ln}){lp:+.1f} | 空({sn}){sp:+.1f} | 猴({mn}){mp:+.1f} | 金庫{sv:.0f}U | 強平{lq}")
        print()


if __name__ == '__main__':
    main()

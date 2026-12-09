import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(__file__).resolve().parent / "step2_cache"
sys.path.insert(0, str(ROOT))

from app.signals.auto_scanner import SPREAD_PIPS as SCANNER_SPREADS

CLEAN10 = ["EURUSD", "GBPUSD", "USDCHF", "USDCAD", "EURJPY", "EURGBP", "EURCHF", "EURCAD", "EURAUD", "CHFJPY"]
ALL22 = CLEAN10 + ["USDJPY", "AUDUSD", "NZDUSD", "AUDCAD", "AUDCHF", "GBPJPY", "AUDJPY", "CADJPY", "CADCHF", "EURNZD", "GBPAUD", "NZDCAD"]


def load_all(sym):
    out = {}
    for tf in ("D1", "H4", "H1", "M15", "M5", "M3"):
        p = CACHE / f"{sym}_{tf}.parquet"
        df = pd.read_parquet(p).sort_values("time").drop_duplicates("time").reset_index(drop=True)
        out[tf] = df
    return out


def sim_m3_trade(m3_times_ns, m3_h, m3_l, sig_ns, direction, entry, sl, tp, spread_px):
    """Strict M3 forward simulation (SL checked before TP on same candle; spread shifted against entry)."""
    eff_entry = entry + spread_px if direction == "BUY" else entry - spread_px
    risk = abs(eff_entry - sl)
    reward = abs(tp - eff_entry)
    if risk <= 0 or reward <= 0:
        return None
    i0 = int(np.searchsorted(m3_times_ns, sig_ns, side="right"))
    end_i = min(len(m3_times_ns), i0 + 600)
    if direction == "BUY":
        for k in range(i0, end_i):
            if m3_l[k] <= sl:
                return -1.0, m3_times_ns[k]
            if m3_h[k] >= tp:
                return round(reward / risk, 3), m3_times_ns[k]
    else:
        for k in range(i0, end_i):
            if m3_h[k] >= sl:
                return -1.0, m3_times_ns[k]
            if m3_l[k] <= tp:
                return round(reward / risk, 3), m3_times_ns[k]
    return None


def eval_models_for_pair(sym, rr_target=2.0):
    data = load_all(sym)
    d1, h4, h1, m15, m5, m3 = data["D1"], data["H4"], data["H1"], data["M15"], data["M5"], data["M3"]

    is_jpy = "JPY" in sym
    pip = 0.01 if is_jpy else 0.0001
    spr_pips = float(SCANNER_SPREADS.get(sym, 1.8 if is_jpy else 1.4))
    spread_px = spr_pips * pip
    min_sl_px = max(6.5, spr_pips * 4.5) * pip
    max_sl_px = (28.0 if is_jpy else 20.0) * pip

    # Precompute closed D1 ADX(14) mapped by date
    d1_h = d1["high"].astype(float); d1_l = d1["low"].astype(float); d1_c = d1["close"].astype(float)
    up = d1_h.diff(); dn = -d1_l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0))
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0))
    tr = pd.concat([d1_h - d1_l, (d1_h - d1_c.shift(1)).abs(), (d1_l - d1_c.shift(1)).abs()], axis=1).max(axis=1)
    atr14_d1 = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    pdi = 100.0 * pdm.ewm(alpha=1/14, adjust=False).mean() / atr14_d1
    ndi = 100.0 * ndm.ewm(alpha=1/14, adjust=False).mean() / atr14_d1
    adx_d1 = (100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)).ewm(alpha=1/14, adjust=False).mean().shift(1)  # closed prior day
    d1_dates = d1["time"].dt.date.values
    adx_by_date = {d1_dates[i]: float(adx_d1.iloc[i]) if pd.notna(adx_d1.iloc[i]) else 20.0 for i in range(len(d1_dates))}

    # H4 closed EMAs
    h4_c = h4["close"].astype(float)
    h4_e20 = h4_c.ewm(span=20, adjust=False).mean().values
    h4_e50 = h4_c.ewm(span=50, adjust=False).mean().values
    h4_t_ns = h4["time"].values.astype("datetime64[ns]").astype(np.int64)
    h4_c_arr = h4_c.values

    # H1 closed EMAs + RSI(14)
    h1_c = h1["close"].astype(float)
    h1_e20 = h1_c.ewm(span=20, adjust=False).mean().values
    h1_e50 = h1_c.ewm(span=50, adjust=False).mean().values
    h1_e200 = h1_c.ewm(span=200, adjust=False).mean().values
    h1_t_ns = h1["time"].values.astype("datetime64[ns]").astype(np.int64)
    h1_c_arr = h1_c.values
    h1_h_arr = h1["high"].values.astype(float)
    h1_l_arr = h1["low"].values.astype(float)

    # M15 arrays + ATR + EMAs + RSI
    m15_t_ns = m15["time"].values.astype("datetime64[ns]").astype(np.int64)
    m15_o = m15["open"].values.astype(float)
    m15_h = m15["high"].values.astype(float)
    m15_l = m15["low"].values.astype(float)
    m15_c = m15["close"].values.astype(float)
    m15_s = pd.Series(m15_c)
    m15_e20 = m15_s.ewm(span=20, adjust=False).mean().values
    m15_e50 = m15_s.ewm(span=50, adjust=False).mean().values
    m15_tr = np.maximum(m15_h[1:] - m15_l[1:], np.maximum(np.abs(m15_h[1:] - m15_c[:-1]), np.abs(m15_l[1:] - m15_c[:-1])))
    m15_atr = np.concatenate([[0.001], pd.Series(m15_tr).rolling(14).mean().fillna(0.001).values])
    # BB(20, 2) on M15
    m15_ma20 = m15_s.rolling(20).mean().values
    m15_sd20 = m15_s.rolling(20).std().values
    # RSI(14) on M15
    d_m15 = m15_s.diff()
    gain = d_m15.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-d_m15.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    m15_rsi = (100.0 - 100.0 / (1.0 + gain / loss)).fillna(50.0).values

    # M5 arrays + ATR(14)
    m5_times = pd.to_datetime(m5["time"])
    m5_t_ns = m5_times.values.astype("datetime64[ns]").astype(np.int64)
    m5_o = m5["open"].values.astype(float)
    m5_h = m5["high"].values.astype(float)
    m5_l = m5["low"].values.astype(float)
    m5_c = m5["close"].values.astype(float)
    m5_tr = np.maximum(m5_h[1:] - m5_l[1:], np.maximum(np.abs(m5_h[1:] - m5_c[:-1]), np.abs(m5_l[1:] - m5_c[:-1])))
    m5_atr = np.concatenate([[0.0005], pd.Series(m5_tr).rolling(14).mean().fillna(0.0005).values])

    # Precompute daily session levels by calendar date from M5
    m5_df_idx = pd.DataFrame({
        "date": m5_times.dt.date, "hour": m5_times.dt.hour,
        "h": m5_h, "l": m5_l, "c": m5_c, "o": m5_o
    })
    day_hl = {}
    asian_hl = {}
    london_hl = {}
    dates_sorted = sorted(m5_df_idx["date"].unique())
    for di, d in enumerate(dates_sorted):
        sub_d = m5_df_idx[m5_df_idx["date"] == d]
        day_hl[d] = (float(sub_d["h"].max()), float(sub_d["l"].min()))
        sub_as = sub_d[sub_d["hour"] < 6]
        if len(sub_as) >= 12:
            asian_hl[d] = (float(sub_as["h"].max()), float(sub_as["l"].min()))
        sub_lo = sub_d[(sub_d["hour"] >= 6) & (sub_d["hour"] < 12)]
        if len(sub_lo) >= 12:
            london_hl[d] = (float(sub_lo["h"].max()), float(sub_lo["l"].min()))
    prev_day_map = {dates_sorted[i]: day_hl[dates_sorted[i - 1]] for i in range(1, len(dates_sorted))}

    m3_t_ns = pd.to_datetime(m3["time"]).values.astype("datetime64[ns]").astype(np.int64)
    m3_h = m3["high"].values.astype(float)
    m3_l = m3["low"].values.astype(float)

    start_ns = np.datetime64("2026-05-01T00:00:00").astype("datetime64[ns]").astype(np.int64)
    end_ns = np.datetime64("2026-12-08T12:00:00").astype("datetime64[ns]").astype(np.int64)
    i_start = int(np.searchsorted(m5_t_ns, start_ns, side="left"))
    i_end = int(np.searchsorted(m5_t_ns, end_ns, side="right"))

    # Per-model tracking (independent last_exit per model, so each new model evaluates cleanly)
    models_out = []
    last_exit = {}
    last_open = {}
    NS_4H = 4 * 3600 * 10**9
    NS_55M = 55 * 60 * 10**9
    NS_10M = 10 * 60 * 10**9
    NS_1H = 3600 * 10**9

    def _can_enter(mname, t_ns):
        le = last_exit.get(mname, 0)
        lo = last_open.get(mname, 0)
        if t_ns <= le:
            return False
        if t_ns - lo < NS_1H:
            return False
        return True

    def _record(mname, t_ns, t_dt, direction, entry, sl, d1_adx_val, h4_aligned, h1_aligned):
        tp = entry + abs(entry - sl) * rr_target if direction == "BUY" else entry - abs(entry - sl) * rr_target
        tp = round(tp, 5)
        sl = round(sl, 5)
        entry = round(entry, 5)
        res = sim_m3_trade(m3_t_ns, m3_h, m3_l, t_ns, direction, entry, sl, tp, spread_px)
        if res is None:
            return
        r_mult, ex_ns = res
        last_open[mname] = t_ns
        last_exit[mname] = ex_ns
        models_out.append({
            "model": mname, "sym": sym, "month": t_dt.strftime("%Y-%m"),
            "hour": t_dt.hour, "dir": direction,
            "d1_adx": d1_adx_val, "h4_ok": h4_aligned, "h1_ok": h1_aligned,
            "r": r_mult, "win": r_mult > 0,
        })

    for i in range(max(50, i_start), i_end):
        t_ns = m5_t_ns[i]
        t_dt = m5_times.iloc[i]
        hr = t_dt.hour
        d = t_dt.date()

        c = m5_c[i]; o = m5_o[i]; h = m5_h[i]; l = m5_l[i]
        atr5 = m5_atr[i]
        body = abs(c - o)
        d_adx = adx_by_date.get(d, 20.0)

        # Closed H4 index (open_time <= t_m5 - 4h)
        h4_i = int(np.searchsorted(h4_t_ns, t_ns - NS_4H, side="right")) - 1
        h4_bull = (h4_c_arr[h4_i] > h4_e20[h4_i] and h4_c_arr[h4_i] > h4_e50[h4_i]) if h4_i >= 20 else True
        h4_bear = (h4_c_arr[h4_i] < h4_e20[h4_i] and h4_c_arr[h4_i] < h4_e50[h4_i]) if h4_i >= 20 else True

        # Closed H1 index (open_time <= t_m5 - 55m)
        h1_i = int(np.searchsorted(h1_t_ns, t_ns - NS_55M, side="right")) - 1
        h1_bull = (h1_c_arr[h1_i] > h1_e20[h1_i] > h1_e50[h1_i]) if h1_i >= 50 else True
        h1_bear = (h1_c_arr[h1_i] < h1_e20[h1_i] < h1_e50[h1_i]) if h1_i >= 50 else True

        # Closed M15 index (open_time <= t_m5 - 10m)
        m15_i = int(np.searchsorted(m15_t_ns, t_ns - NS_10M, side="right")) - 1

        # ── MODEL A: U7_JUDAS_SWEEP (London/NY Sweep of Asian/London/PDH/PDL + Rejection Close) ──
        if (6 <= hr < 17) and _can_enter("U7_JUDAS", t_ns):
            lvls_hi = []
            lvls_lo = []
            if d in prev_day_map:
                lvls_hi.append(prev_day_map[d][0]); lvls_lo.append(prev_day_map[d][1])
            if hr >= 6 and d in asian_hl:
                lvls_hi.append(asian_hl[d][0]); lvls_lo.append(asian_hl[d][1])
            if hr >= 12 and d in london_hl:
                lvls_hi.append(london_hl[d][0]); lvls_lo.append(london_hl[d][1])
            # Bearish sweep rejection: candle pokes above level, closes strictly below level, bearish body >= 0.4 ATR5 or upper wick > body
            fired = False
            for lvl in lvls_hi:
                if h > lvl + 0.5 * pip and c < lvl and (c < o) and ((h - max(o, c)) >= 0.35 * atr5 or body >= 0.5 * atr5):
                    sl_dist = max(min_sl_px, (h + max(2.0 * pip, 0.25 * atr5)) - c)
                    if sl_dist <= max_sl_px:
                        _record("U7_JUDAS", t_ns, t_dt, "SELL", c, c + sl_dist, d_adx, h4_bear, h1_bear)
                        fired = True
                        break
            if not fired:
                for lvl in lvls_lo:
                    if l < lvl - 0.5 * pip and c > lvl and (c > o) and ((min(o, c) - l) >= 0.35 * atr5 or body >= 0.5 * atr5):
                        sl_dist = max(min_sl_px, c - (l - max(2.0 * pip, 0.25 * atr5)))
                        if sl_dist <= max_sl_px:
                            _record("U7_JUDAS", t_ns, t_dt, "BUY", c, c - sl_dist, d_adx, h4_bull, h1_bull)
                            break

        # ── MODEL B: U8_M15_FVG (Closed M15 Trend + M15 FVG Impulse + M5 Touch & Rejection Close) ──
        if (0 <= hr < 17) and m15_i >= 25 and _can_enter("U8_M15_FVG", t_ns):
            m15_bull = m15_c[m15_i] > m15_e20[m15_i] > m15_e50[m15_i]
            m15_bear = m15_c[m15_i] < m15_e20[m15_i] < m15_e50[m15_i]
            if m15_bull and c > o and body >= 0.5 * atr5:
                # Look back 2..10 closed M15 bars for bullish FVG: low[j] > high[j-2]
                for j in range(m15_i, max(2, m15_i - 8), -1):
                    if m15_l[j] > m15_h[j - 2] + 1.5 * pip:
                        fvg_top, fvg_bot = m15_l[j], m15_h[j - 2]
                        # M5 pulled into [fvg_bot, fvg_top] and closed bullish above fvg_bot
                        if l <= fvg_top and c >= fvg_bot and c > fvg_bot:
                            sl_px = min(l, fvg_bot) - max(2.0 * pip, 0.25 * atr5)
                            sl_dist = max(min_sl_px, c - sl_px)
                            if sl_dist <= max_sl_px:
                                _record("U8_M15_FVG", t_ns, t_dt, "BUY", c, c - sl_dist, d_adx, h4_bull, h1_bull)
                                break
            elif m15_bear and c < o and body >= 0.5 * atr5:
                for j in range(m15_i, max(2, m15_i - 8), -1):
                    if m15_h[j] < m15_l[j - 2] - 1.5 * pip:
                        fvg_top, fvg_bot = m15_l[j - 2], m15_h[j]
                        if h >= fvg_bot and c <= fvg_top and c < fvg_top:
                            sl_px = max(h, fvg_top) + max(2.0 * pip, 0.25 * atr5)
                            sl_dist = max(min_sl_px, sl_px - c)
                            if sl_dist <= max_sl_px:
                                _record("U8_M15_FVG", t_ns, t_dt, "SELL", c, c + sl_dist, d_adx, h4_bear, h1_bear)
                                break

        # ── MODEL C: U9_CHOP_MR (Volatility Stretch Mean-Reversion on M15 BB(20,2) + RSI Extreme + M5 Reversal) ──
        if (0 <= hr < 17) and m15_i >= 25 and _can_enter("U9_CHOP_MR", t_ns):
            ma = m15_ma20[m15_i]; sd = m15_sd20[m15_i]; rsi = m15_rsi[m15_i]
            if not np.isnan(sd) and sd > 0:
                upper_bb = ma + 2.0 * sd
                lower_bb = ma - 2.0 * sd
                if h >= upper_bb and rsi >= 68.0 and c < o and c < upper_bb and body >= 0.5 * atr5:
                    sl_dist = max(min_sl_px, (h + max(2.0 * pip, 0.25 * atr5)) - c)
                    if sl_dist <= max_sl_px:
                        _record("U9_CHOP_MR", t_ns, t_dt, "SELL", c, c + sl_dist, d_adx, h4_bear, h1_bear)
                elif l <= lower_bb and rsi <= 32.0 and c > o and c > lower_bb and body >= 0.5 * atr5:
                    sl_dist = max(min_sl_px, c - (l - max(2.0 * pip, 0.25 * atr5)))
                    if sl_dist <= max_sl_px:
                        _record("U9_CHOP_MR", t_ns, t_dt, "BUY", c, c - sl_dist, d_adx, h4_bull, h1_bull)

        # ── MODEL D: U10_H1_PULLBACK (Closed H1 Trend + M5 3-bar Swing Sweep + Strong Reversal) ──
        if (0 <= hr < 17) and i >= 20 and _can_enter("U10_H1_SWEEP", t_ns):
            prev_hi = float(np.max(m5_h[i - 12 : i - 2]))
            prev_lo = float(np.min(m5_l[i - 12 : i - 2]))
            # Pullback sweep of recent M5 swing within H1+H4 trend
            if h1_bull and h4_bull and l < prev_lo and c > prev_lo and c > o and body >= 0.6 * atr5:
                sl_dist = max(min_sl_px, c - (l - max(2.0 * pip, 0.25 * atr5)))
                if sl_dist <= max_sl_px:
                    _record("U10_H1_SWEEP", t_ns, t_dt, "BUY", c, c - sl_dist, d_adx, True, True)
            elif h1_bear and h4_bear and h > prev_hi and c < prev_hi and c < o and body >= 0.6 * atr5:
                sl_dist = max(min_sl_px, (h + max(2.0 * pip, 0.25 * atr5)) - c)
                if sl_dist <= max_sl_px:
                    _record("U10_H1_SWEEP", t_ns, t_dt, "SELL", c, c + sl_dist, d_adx, True, True)

    return models_out


def main():
    rr = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    t0 = time.time()
    all_rows = []
    for sym in ALL22:
        all_rows.extend(eval_models_for_pair(sym, rr_target=rr))
    df = pd.DataFrame(all_rows)
    df.to_pickle(ROOT / "scratch" / "u1_more_lab_2r" / f"pro_models_rr{rr:.1f}.pkl")
    print(f"DONE ALL22 x 4 models (RR={rr:.1f}) -> {len(df)} rows in {time.time()-t0:.1f}s")
    for m, g in df.groupby("model"):
        w = int(g["win"].sum())
        c10 = g[g["sym"].isin(CLEAN10)]
        wc10 = int(c10["win"].sum())
        print(f"\n=== {m} (RR={rr:.1f}) ===")
        print(f"  ALL22  : {len(g):4d}T ({w:4d}W, {w/len(g)*100:5.1f}%) Net={g['r'].sum():+7.1f}R")
        print(f"  CLEAN10: {len(c10):4d}T ({wc10:4d}W, {wc10/len(c10)*100 if len(c10) else 0:5.1f}%) Net={c10['r'].sum():+7.1f}R")
        for label, sub in [("H4+H1 aligned", g[g["h4_ok"] & g["h1_ok"]]), ("H4 aligned", g[g["h4_ok"]]), ("ADX>=18", g[g["d1_adx"] >= 18]), ("ADX<22", g[g["d1_adx"] < 22])]:
            ws = int(sub["win"].sum()) if len(sub) else 0
            print(f"    {label:15s}: {len(sub):4d}T ({ws:4d}W, {ws/len(sub)*100 if len(sub) else 0:5.1f}%) Net={sub['r'].sum() if len(sub) else 0:+7.1f}R")


if __name__ == "__main__":
    main()

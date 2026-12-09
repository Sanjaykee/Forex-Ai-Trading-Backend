import concurrent.futures
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(__file__).resolve().parent / "step2_cache"
OUT_DIR = Path(__file__).resolve().parent / "u1_more_lab_2r"
sys.path.insert(0, str(ROOT))

from app.signals.auto_scanner import SPREAD_PIPS as SCANNER_SPREADS

CLEAN10 = ["EURUSD", "GBPUSD", "USDCHF", "USDCAD", "EURJPY", "EURGBP", "EURCHF", "EURCAD", "EURAUD", "CHFJPY"]
EXTRA12 = ["USDJPY", "AUDUSD", "NZDUSD", "AUDCAD", "AUDCHF", "GBPJPY", "AUDJPY", "CADJPY", "CADCHF", "EURNZD", "GBPAUD", "NZDCAD"]
ALL22 = CLEAN10 + EXTRA12


def load_all(sym):
    out = {}
    for tf in ("D1", "H1", "M15", "M5", "M3"):
        p = CACHE / f"{sym}_{tf}.parquet"
        out[tf] = pd.read_parquet(p).sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return out


def sim_exact_mtf_m3(m3_t_ns, m3_h, m3_l, sig_ns, m5_close, direction, entry, sl, tp, rr_target, spread_pips, pip, fill_tol_px):
    risk_pips = abs(entry - sl) / pip
    if risk_pips <= 0:
        return None
    i0 = int(np.searchsorted(m3_t_ns, sig_ns, side="right"))
    end_i = min(len(m3_t_ns), i0 + 500)
    ttl_ns = sig_ns + 6 * 3600 * 10**9

    is_filled = False
    if direction == "BUY":
        if sl < m5_close <= entry:
            is_filled = True
        for k in range(i0, end_i):
            if not is_filled:
                if m3_t_ns[k] > ttl_ns:
                    return None
                if m3_h[k] >= tp and m3_l[k] > (entry + fill_tol_px):
                    return None
                if m3_l[k] <= (entry + fill_tol_px):
                    is_filled = True
                else:
                    continue
            if m3_l[k] <= sl:
                return -1.0, -1.0 - (spread_pips / risk_pips), m3_t_ns[k]
            if m3_h[k] >= tp:
                return rr_target, rr_target - (spread_pips / risk_pips), m3_t_ns[k]
    else:
        if entry <= m5_close < sl:
            is_filled = True
        for k in range(i0, end_i):
            if not is_filled:
                if m3_t_ns[k] > ttl_ns:
                    return None
                if m3_l[k] <= tp and m3_h[k] < (entry - fill_tol_px):
                    return None
                if m3_h[k] >= (entry - fill_tol_px):
                    is_filled = True
                else:
                    continue
            if m3_h[k] >= sl:
                return -1.0, -1.0 - (spread_pips / risk_pips), m3_t_ns[k]
            if m3_l[k] <= tp:
                return rr_target, rr_target - (spread_pips / risk_pips), m3_t_ns[k]
    return None


def eval_pair(sym):
    data = load_all(sym)
    d1, h1, m15, m5, m3 = data["D1"], data["H1"], data["M15"], data["M5"], data["M3"]

    is_jpy = "JPY" in sym
    pip = 0.01 if is_jpy else 0.0001
    spr_pips = float(SCANNER_SPREADS.get(sym, 1.8 if is_jpy else 1.4))
    min_sl_px = max(6.5, spr_pips * 4.5) * pip
    max_sl_px = (28.0 if is_jpy else 20.0) * pip
    fill_tol_px = 1.5 * pip
    min_buf_px = (2.5 if is_jpy else 2.2) * pip

    m15_t_ns = pd.to_datetime(m15["time"]).values.astype("datetime64[ns]").astype(np.int64)
    m15_h = m15["high"].values.astype(float)
    m15_l = m15["low"].values.astype(float)
    m15_c = m15["close"].values.astype(float)
    m15_s = pd.Series(m15_c)
    m15_ma20 = m15_s.rolling(20).mean().values
    m15_sd20 = m15_s.rolling(20).std().values
    d_m15 = m15_s.diff()
    g = d_m15.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    ls = (-d_m15.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    m15_rsi = (100.0 - 100.0 / (1.0 + g / ls)).fillna(50.0).values

    m5_dt = pd.to_datetime(m5["time"])
    m5_t_ns = m5_dt.values.astype("datetime64[ns]").astype(np.int64)
    m5_hours = m5_dt.dt.hour.values
    m5_dates = m5_dt.dt.date.values
    m5_months = m5_dt.dt.strftime("%Y-%m").values
    m5_o = m5["open"].values.astype(float)
    m5_h = m5["high"].values.astype(float)
    m5_l = m5["low"].values.astype(float)
    m5_c = m5["close"].values.astype(float)
    m5_tr = np.maximum(m5_h[1:] - m5_l[1:], np.maximum(np.abs(m5_h[1:] - m5_c[:-1]), np.abs(m5_l[1:] - m5_c[:-1])))
    m5_atr = np.concatenate([[0.0005], pd.Series(m5_tr).rolling(14).mean().fillna(0.0005).values])

    df_tmp = pd.DataFrame({"d": m5_dates, "hr": m5_hours, "h": m5_h, "l": m5_l})
    asian_hl, london_hl = {}, {}
    for d in sorted(set(m5_dates)):
        sd = df_tmp[df_tmp["d"] == d]
        sas = sd[(sd["hr"] >= 1) & (sd["hr"] < 6)]
        if len(sas) >= 12:
            asian_hl[d] = (float(sas["h"].max()), float(sas["l"].min()))
        slo = sd[(sd["hr"] >= 6) & (sd["hr"] < 12)]
        if len(slo) >= 12:
            london_hl[d] = (float(slo["h"].max()), float(slo["l"].min()))

    m3_t_ns = pd.to_datetime(m3["time"]).values.astype("datetime64[ns]").astype(np.int64)
    m3_h = m3["high"].values.astype(float)
    m3_l = m3["low"].values.astype(float)

    start_ns = np.datetime64("2026-04-01T00:00:00").astype("datetime64[ns]").astype(np.int64)
    end_ns = np.datetime64("2026-12-08T12:00:00").astype("datetime64[ns]").astype(np.int64)
    i_start = max(60, int(np.searchsorted(m5_t_ns, start_ns, side="left")))
    i_end = int(np.searchsorted(m5_t_ns, end_ns, side="right"))

    NS_10M = 10 * 60 * 10**9
    NS_1H = 3600 * 10**9
    m15_idx_arr = np.searchsorted(m15_t_ns, m5_t_ns - NS_10M, side="right") - 1

    rows = []
    for pb in [0.35, 0.45, 0.55, 0.65]:
        last_exit, last_open, last_sl = {}, {}, {}

        def _can(mname, t_ns):
            return t_ns > last_exit.get(mname, 0) and (t_ns - last_open.get(mname, 0)) >= NS_1H

        def _rec(mname, tag, i, direction, entry, sl_raw):
            entry = round(float(entry), 5)
            sl = round(float(sl_raw), 5)
            dist = abs(entry - sl)
            if dist < min_sl_px:
                sl = round(entry - min_sl_px if direction == "BUY" else entry + min_sl_px, 5)
                dist = min_sl_px
            if dist > max_sl_px:
                return False
            prev_sl = last_sl.get((mname, direction))
            if prev_sl is not None and abs(prev_sl[0] - sl) <= 1.5 * pip and m5_t_ns[i] <= prev_sl[1]:
                return False
            tp = round(entry + dist * 2.0 if direction == "BUY" else entry - dist * 2.0, 5)
            res = sim_exact_mtf_m3(m3_t_ns, m3_h, m3_l, m5_t_ns[i], m5_c[i], direction, entry, sl, tp, 2.0, spr_pips, pip, fill_tol_px)
            if res is None:
                return False
            r_gross, r_adj, ex_ns = res
            last_open[mname] = m5_t_ns[i]; last_exit[mname] = ex_ns; last_sl[(mname, direction)] = (sl, ex_ns)
            rows.append({"model": mname, "pb": pb, "tag": tag, "sym": sym, "month": m5_months[i], "r": r_gross, "adj_r": r_adj, "win": r_gross > 0})
            return True

        for i in range(i_start, i_end):
            hr = int(m5_hours[i])
            if hr < 1 or hr >= 17:
                continue
            t_ns = m5_t_ns[i]; d = m5_dates[i]
            o, h, l, c = m5_o[i], m5_h[i], m5_l[i], m5_c[i]
            atr5 = m5_atr[i]; body = abs(c - o)
            m15_i = int(m15_idx_arr[i])
            if m15_i < 25:
                continue
            ma = m15_ma20[m15_i]; sd = m15_sd20[m15_i]; rsi = m15_rsi[m15_i]

            if _can("U8_CORE", t_ns) and body >= 0.55 * atr5:
                if c < o and rsi >= 68.0:
                    choch_lo = float(np.min(m5_l[i - 5 : i]))
                    if c < choch_lo:
                        sh_win = float(np.max(m5_h[i - 6 : i + 1]))
                        lvls = []
                        if hr >= 6 and d in asian_hl: lvls.append(("ASH", asian_hl[d][0]))
                        if hr >= 12 and d in london_hl: lvls.append(("LOH", london_hl[d][0]))
                        for tag, lvl in lvls:
                            if sh_win > lvl + 1.0 * pip and np.any((m5_h[i - 5 : i + 1] > lvl + 1.0 * pip) & (m5_c[i - 5 : i + 1] <= lvl)):
                                _rec("U8_CORE", tag, i, "SELL", c + pb * (o - c), sh_win + max(min_buf_px, 0.25 * atr5))
                                break
                elif c > o and rsi <= 32.0:
                    choch_hi = float(np.max(m5_h[i - 5 : i]))
                    if c > choch_hi:
                        sl_win = float(np.min(m5_l[i - 6 : i + 1]))
                        lvl = float(np.min(m15_l[m15_i - 16 : m15_i]))
                        if sl_win < lvl - 1.0 * pip and np.any((m5_l[i - 5 : i + 1] < lvl - 1.0 * pip) & (m5_c[i - 5 : i + 1] >= lvl)):
                            _rec("U8_CORE", "M15L", i, "BUY", c - pb * (c - o), sl_win - max(min_buf_px, 0.25 * atr5))

            if _can("U7_FAIL", t_ns) and body >= 0.50 * atr5 and not np.isnan(sd) and sd > 0:
                if c < o and rsi >= 66.0 and m15_h[m15_i] >= ma + 1.8 * sd:
                    choch_lo = float(np.min(m5_l[i - 4 : i]))
                    if c < choch_lo:
                        sh_win = float(np.max(m5_h[i - 5 : i + 1]))
                        if sh_win <= float(np.max(m5_h[i - 16 : i - 5])):
                            _rec("U7_FAIL", "TOP", i, "SELL", c + pb * (o - c), sh_win + max(min_buf_px, 0.25 * atr5))
                elif c > o and rsi <= 34.0 and m15_l[m15_i] <= ma - 1.8 * sd:
                    choch_hi = float(np.max(m5_h[i - 4 : i]))
                    if c > choch_hi:
                        sl_win = float(np.min(m5_l[i - 5 : i + 1]))
                        if sl_win >= float(np.min(m5_l[i - 16 : i - 5])):
                            _rec("U7_FAIL", "BOT", i, "BUY", c - pb * (c - o), sl_win - max(min_buf_px, 0.25 * atr5))
    return rows


def main():
    t0 = time.time()
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(eval_pair, ALL22):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    df.to_pickle(OUT_DIR / "pro_v6_depth.pkl")
    print(f"DONE depth sweep -> {len(df)} rows in {time.time()-t0:.1f}s")
    for (m, pb), g in df.groupby(["model", "pb"]):
        so = g[g["month"] == "2026-04"]
        si = g[g["month"] >= "2026-05"]
        wo = int(so["win"].sum()); wi = int(si["win"].sum()); wa = int(g["win"].sum())
        print(f"  {m:8s} pb={pb:.2f} | ALL9M:{len(g):3d}T {wa/len(g)*100:5.1f}% {g['adj_r'].sum():+6.1f}R | OOS_Apr:{len(so):2d}T {wo/len(so)*100:5.1f}% {so['adj_r'].sum():+5.1f}R | IS:{len(si):3d}T {wi/len(si)*100:5.1f}% {si['adj_r'].sum():+6.1f}R")


if __name__ == "__main__":
    main()

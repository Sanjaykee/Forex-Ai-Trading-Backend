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

ALL18 = [
    "EURUSD", "GBPUSD", "USDCHF", "USDCAD", "EURJPY", "EURGBP", "EURCHF", "EURCAD", "EURAUD", "CHFJPY",
    "USDJPY", "NZDUSD", "AUDCAD", "AUDCHF", "GBPJPY", "CADCHF", "EURNZD", "GBPAUD",
]


def load_all(sym):
    out = {}
    for tf in ("D1", "H4", "H1", "M15", "M5", "M3"):
        p = CACHE / f"{sym}_{tf}.parquet"
        out[tf] = pd.read_parquet(p).sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return out


def sim_exact_mtf_m3(m3_t_ns, m3_h, m3_l, sig_ns, m5_close, direction, entry, sl, tp, rr_target, spread_pips, pip, fill_tol_px):
    risk_pips = abs(entry - sl) / pip
    if risk_pips <= 0:
        return None
    i0 = int(np.searchsorted(m3_t_ns, sig_ns, side="right"))
    end_i = min(len(m3_t_ns), i0 + 600)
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


def check_m3_shift(m3_t_ns, m3_h, m3_l, m3_c, sig_ns, direction):
    end_i = int(np.searchsorted(m3_t_ns, sig_ns, side="right"))
    start_i = max(0, end_i - 16)
    if end_i - start_i < 6:
        return False
    h = m3_h[start_i:end_i]; l = m3_l[start_i:end_i]; c = m3_c[start_i:end_i]
    if direction == "SELL":
        return bool(np.any(c[-3:] < float(np.min(l[:-3]))))
    return bool(np.any(c[-3:] > float(np.max(h[:-3]))))


def eval_pair(sym):
    data = load_all(sym)
    d1, h4, h1, m15, m5, m3 = data["D1"], data["H4"], data["H1"], data["M15"], data["M5"], data["M3"]

    is_jpy = "JPY" in sym
    pip = 0.01 if is_jpy else 0.0001
    spr_pips = float(SCANNER_SPREADS.get(sym, 1.8 if is_jpy else 1.4))
    min_sl_px = max(6.5, spr_pips * 4.5) * pip
    max_sl_px = (28.0 if is_jpy else 20.0) * pip
    fill_tol_px = 1.5 * pip
    min_buf_px = (2.5 if is_jpy else 2.2) * pip

    # D1 closed ADX
    d1_h = d1["high"].astype(float); d1_l = d1["low"].astype(float); d1_c = d1["close"].astype(float)
    up = d1_h.diff(); dn = -d1_l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0))
    ndm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0))
    tr = pd.concat([d1_h - d1_l, (d1_h - d1_c.shift(1)).abs(), (d1_l - d1_c.shift(1)).abs()], axis=1).max(axis=1)
    atr_d1 = tr.ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    pdi = 100.0 * pdm.ewm(alpha=1/14, adjust=False).mean() / atr_d1
    ndi = 100.0 * ndm.ewm(alpha=1/14, adjust=False).mean() / atr_d1
    adx_d1 = (100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)).ewm(alpha=1/14, adjust=False).mean().shift(1)
    d1_dates = d1["time"].dt.date.values
    adx_map = {d1_dates[i]: float(adx_d1.iloc[i]) if pd.notna(adx_d1.iloc[i]) else 20.0 for i in range(len(d1_dates))}

    h4_c = h4["close"].astype(float)
    h4_e20 = h4_c.ewm(span=20, adjust=False).mean().values
    h4_e50 = h4_c.ewm(span=50, adjust=False).mean().values
    h4_t_ns = pd.to_datetime(h4["time"]).values.astype("datetime64[ns]").astype(np.int64)
    h4_c_arr = h4_c.values

    h1_c = h1["close"].astype(float)
    h1_e20 = h1_c.ewm(span=20, adjust=False).mean().values
    h1_e50 = h1_c.ewm(span=50, adjust=False).mean().values
    h1_t_ns = pd.to_datetime(h1["time"]).values.astype("datetime64[ns]").astype(np.int64)
    h1_c_arr = h1_c.values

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

    m3_t_ns = pd.to_datetime(m3["time"]).values.astype("datetime64[ns]").astype(np.int64)
    m3_h = m3["high"].values.astype(float)
    m3_l = m3["low"].values.astype(float)
    m3_c = m3["close"].values.astype(float)

    start_ns = np.datetime64("2026-04-01T00:00:00").astype("datetime64[ns]").astype(np.int64)
    end_ns = np.datetime64("2026-12-08T12:00:00").astype("datetime64[ns]").astype(np.int64)
    i_start = max(60, int(np.searchsorted(m5_t_ns, start_ns, side="left")))
    i_end = int(np.searchsorted(m5_t_ns, end_ns, side="right"))

    NS_4H = 4 * 3600 * 10**9; NS_55M = 55 * 60 * 10**9; NS_10M = 10 * 60 * 10**9; NS_1H = 3600 * 10**9
    h4_idx_arr = np.searchsorted(h4_t_ns, m5_t_ns - NS_4H, side="right") - 1
    h1_idx_arr = np.searchsorted(h1_t_ns, m5_t_ns - NS_55M, side="right") - 1
    m15_idx_arr = np.searchsorted(m15_t_ns, m5_t_ns - NS_10M, side="right") - 1

    rows = []
    for pb in [0.55, 0.68]:
        last_exit, last_open, last_sl = 0, 0, None
        for i in range(i_start, i_end):
            hr = int(m5_hours[i])
            if hr < 1 or hr >= 17:
                continue
            t_ns = m5_t_ns[i]
            if t_ns <= last_exit or (t_ns - last_open) < NS_1H:
                continue
            o, h, l, c = m5_o[i], m5_h[i], m5_l[i], m5_c[i]
            atr5 = m5_atr[i]; body = abs(c - o)
            if atr5 <= 0 or body < 0.50 * atr5:
                continue
            m15_i = int(m15_idx_arr[i])
            if m15_i < 25:
                continue
            ma = m15_ma20[m15_i]; sd = m15_sd20[m15_i]; rsi = m15_rsi[m15_i]
            if np.isnan(sd) or sd <= 0:
                continue

            direction, entry, sl_raw, rsi_ext, bb_z = None, None, None, 0.0, 0.0
            if c < o and rsi >= 65.0 and m15_h[m15_i] >= ma + 1.6 * sd:
                if c < float(np.min(m5_l[i - 4 : i])):
                    sh_win = float(np.max(m5_h[i - 5 : i + 1]))
                    if sh_win <= float(np.max(m5_h[i - 16 : i - 5])):
                        direction = "SELL"
                        entry = c + pb * (o - c)
                        sl_raw = sh_win + max(min_buf_px, 0.25 * atr5)
                        rsi_ext = rsi
                        bb_z = (m15_h[m15_i] - ma) / sd
            elif c > o and not (6 <= hr < 12) and rsi <= 35.0 and m15_l[m15_i] <= ma - 1.6 * sd:
                if c > float(np.max(m5_h[i - 4 : i])):
                    sl_win = float(np.min(m5_l[i - 5 : i + 1]))
                    if sl_win >= float(np.min(m5_l[i - 16 : i - 5])):
                        direction = "BUY"
                        entry = c - pb * (c - o)
                        sl_raw = sl_win - max(min_buf_px, 0.25 * atr5)
                        rsi_ext = 100.0 - rsi
                        bb_z = (ma - m15_l[m15_i]) / sd
            if direction is None:
                continue
            entry = round(float(entry), 5); sl = round(float(sl_raw), 5)
            dist = abs(entry - sl)
            if dist < min_sl_px:
                sl = round(entry - min_sl_px if direction == "BUY" else entry + min_sl_px, 5); dist = min_sl_px
            if dist > max_sl_px:
                continue
            if last_sl is not None and abs(last_sl[0] - sl) <= 1.5 * pip and t_ns <= last_sl[1]:
                continue
            tp = round(entry + dist * 2.0 if direction == "BUY" else entry - dist * 2.0, 5)
            res = sim_exact_mtf_m3(m3_t_ns, m3_h, m3_l, t_ns, c, direction, entry, sl, tp, 2.0, spr_pips, pip, fill_tol_px)
            if res is None:
                continue
            r_gross, r_adj, ex_ns = res
            last_open = t_ns; last_exit = ex_ns; last_sl = (sl, ex_ns)

            h4_i = int(h4_idx_arr[i]); h1_i = int(h1_idx_arr[i])
            h4_ok = ((h4_c_arr[h4_i] > h4_e20[h4_i] and h4_c_arr[h4_i] > h4_e50[h4_i]) if direction == "BUY" else (h4_c_arr[h4_i] < h4_e20[h4_i] and h4_c_arr[h4_i] < h4_e50[h4_i])) if h4_i >= 20 else False
            h1_ok = ((h1_c_arr[h1_i] > h1_e20[h1_i] > h1_e50[h1_i]) if direction == "BUY" else (h1_c_arr[h1_i] < h1_e20[h1_i] < h1_e50[h1_i])) if h1_i >= 50 else False
            m3_ok = check_m3_shift(m3_t_ns, m3_h, m3_l, m3_c, t_ns, direction)
            rows.append({
                "pb": pb, "sym": sym, "month": m5_months[i], "hr": hr, "dir": direction,
                "rsi": rsi_ext, "bb_z": bb_z, "body_atr": body / atr5, "d1_adx": adx_map.get(m5_dates[i], 20.0),
                "h4_ok": h4_ok, "h1_ok": h1_ok, "m3_ok": m3_ok,
                "r": r_gross, "adj_r": r_adj, "win": r_gross > 0,
            })
    return rows


def main():
    t0 = time.time()
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(eval_pair, ALL18):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    df.to_pickle(OUT_DIR / "u8_55wr_lab.pkl")
    print(f"DONE u8_55wr_lab -> {len(df)} rows in {time.time()-t0:.1f}s")
    for pb in [0.55, 0.68]:
        g = df[df["pb"] == pb]
        print(f"\n=== pb={pb:.2f} ===")
        for lbl, m in [
            ("Baseline (rsi>=66, bb>=1.8)", (g["rsi"] >= 66) & (g["bb_z"] >= 1.8)),
            ("rsi>=68 & bb>=2.0", (g["rsi"] >= 68) & (g["bb_z"] >= 2.0)),
            ("rsi>=70 & bb>=2.0", (g["rsi"] >= 70) & (g["bb_z"] >= 2.0)),
            ("rsi>=68 & bb>=2.2", (g["rsi"] >= 68) & (g["bb_z"] >= 2.2)),
            ("rsi>=66 & bb>=1.8 & m3_ok", (g["rsi"] >= 66) & (g["bb_z"] >= 1.8) & (g["m3_ok"])),
            ("rsi>=66 & bb>=1.8 & h4_ok", (g["rsi"] >= 66) & (g["bb_z"] >= 1.8) & (g["h4_ok"])),
            ("rsi>=66 & bb>=1.8 & h1_ok", (g["rsi"] >= 66) & (g["bb_z"] >= 1.8) & (g["h1_ok"])),
            ("rsi>=66 & bb>=1.8 & adx<20", (g["rsi"] >= 66) & (g["bb_z"] >= 1.8) & (g["d1_adx"] < 20)),
            ("rsi>=66 & bb>=1.8 & adx<22", (g["rsi"] >= 66) & (g["bb_z"] >= 1.8) & (g["d1_adx"] < 22)),
            ("rsi>=66 & bb>=1.8 & body>=0.8", (g["rsi"] >= 66) & (g["bb_z"] >= 1.8) & (g["body_atr"] >= 0.8)),
            ("rsi>=68 & bb>=2.0 & m3_ok", (g["rsi"] >= 68) & (g["bb_z"] >= 2.0) & (g["m3_ok"])),
            ("rsi>=68 & bb>=2.0 & adx<22", (g["rsi"] >= 68) & (g["bb_z"] >= 2.0) & (g["d1_adx"] < 22)),
        ]:
            sub = g[m]
            is_s = sub[sub["month"] >= "2026-05"]
            oos_s = sub[sub["month"] == "2026-04"]
            print(f"  {lbl:30s} | IS:{len(is_s):3d}T {is_s.win.mean()*100 if len(is_s) else 0:5.1f}% {is_s.adj_r.sum():+6.1f}R | OOS:{len(oos_s):2d}T {oos_s.win.mean()*100 if len(oos_s) else 0:5.1f}% {oos_s.adj_r.sum():+5.1f}R")


if __name__ == "__main__":
    main()

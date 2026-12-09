import concurrent.futures
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(__file__).resolve().parent / "step2_cache"
OUT_DIR = Path(__file__).resolve().parent / "u1_more_lab_2r"
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))

from app.signals.auto_scanner import SPREAD_PIPS as SCANNER_SPREADS

CLEAN10 = ["EURUSD", "GBPUSD", "USDCHF", "USDCAD", "EURJPY", "EURGBP", "EURCHF", "EURCAD", "EURAUD", "CHFJPY"]
EXTRA12 = ["USDJPY", "AUDUSD", "NZDUSD", "AUDCAD", "AUDCHF", "GBPJPY", "AUDJPY", "CADJPY", "CADCHF", "EURNZD", "GBPAUD", "NZDCAD"]
ALL22 = CLEAN10 + EXTRA12


def load_all(sym):
    out = {}
    for tf in ("D1", "H4", "H1", "M15", "M5", "M3"):
        p = CACHE / f"{sym}_{tf}.parquet"
        out[tf] = pd.read_parquet(p).sort_values("time").drop_duplicates("time").reset_index(drop=True)
    return out


def sim_limit_m3(m3_t_ns, m3_h, m3_l, sig_ns, m5_close, direction, entry, sl, tp, spread_px, fill_tol_px):
    eff_entry = entry + spread_px if direction == "BUY" else entry - spread_px
    risk = abs(eff_entry - sl)
    reward = abs(tp - eff_entry)
    if risk <= 0 or reward <= 0:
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
                return -1.0, m3_t_ns[k]
            if m3_h[k] >= tp:
                return round(reward / risk, 3), m3_t_ns[k]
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
                return -1.0, m3_t_ns[k]
            if m3_l[k] <= tp:
                return round(reward / risk, 3), m3_t_ns[k]
    return None


def eval_pair(args):
    sym, rr_target = args
    data = load_all(sym)
    d1, h4, h1, m15, m5, m3 = data["D1"], data["H4"], data["H1"], data["M15"], data["M5"], data["M3"]

    is_jpy = "JPY" in sym
    pip = 0.01 if is_jpy else 0.0001
    spr_pips = float(SCANNER_SPREADS.get(sym, 1.8 if is_jpy else 1.4))
    spread_px = spr_pips * pip
    min_sl_px = max(6.5, spr_pips * 4.5) * pip
    max_sl_px = (28.0 if is_jpy else 20.0) * pip
    fill_tol_px = 1.5 * pip
    min_buf_px = (2.5 if is_jpy else 2.2) * pip

    # D1 closed ADX(14)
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

    # M5 RSI(14) + M5 BB(20, 2) too!
    m5_s = pd.Series(m5_c)
    dm5 = m5_s.diff()
    gm5 = dm5.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    lm5 = (-dm5.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    m5_rsi = (100.0 - 100.0 / (1.0 + gm5 / lm5)).fillna(50.0).values

    df_tmp = pd.DataFrame({"d": m5_dates, "hr": m5_hours, "h": m5_h, "l": m5_l})
    day_hl, asian_hl, london_hl = {}, {}, {}
    dates_sorted = sorted(set(m5_dates))
    for d in dates_sorted:
        sd = df_tmp[df_tmp["d"] == d]
        sdc = sd[sd["hr"] >= 1]
        if len(sdc):
            day_hl[d] = (float(sdc["h"].max()), float(sdc["l"].min()))
        sas = sd[(sd["hr"] >= 1) & (sd["hr"] < 6)]
        if len(sas) >= 12:
            asian_hl[d] = (float(sas["h"].max()), float(sas["l"].min()))
        slo = sd[(sd["hr"] >= 6) & (sd["hr"] < 12)]
        if len(slo) >= 12:
            london_hl[d] = (float(slo["h"].max()), float(slo["l"].min()))
    prev_day = {dates_sorted[k]: day_hl[dates_sorted[k - 1]] for k in range(1, len(dates_sorted)) if dates_sorted[k - 1] in day_hl}

    m3_t_ns = pd.to_datetime(m3["time"]).values.astype("datetime64[ns]").astype(np.int64)
    m3_h = m3["high"].values.astype(float)
    m3_l = m3["low"].values.astype(float)

    start_ns = np.datetime64("2026-05-01T00:00:00").astype("datetime64[ns]").astype(np.int64)
    end_ns = np.datetime64("2026-12-08T12:00:00").astype("datetime64[ns]").astype(np.int64)
    i_start = max(60, int(np.searchsorted(m5_t_ns, start_ns, side="left")))
    i_end = int(np.searchsorted(m5_t_ns, end_ns, side="right"))

    NS_4H = 4 * 3600 * 10**9
    NS_55M = 55 * 60 * 10**9
    NS_10M = 10 * 60 * 10**9
    NS_1H = 3600 * 10**9

    h4_idx_arr = np.searchsorted(h4_t_ns, m5_t_ns - NS_4H, side="right") - 1
    h1_idx_arr = np.searchsorted(h1_t_ns, m5_t_ns - NS_55M, side="right") - 1
    m15_idx_arr = np.searchsorted(m15_t_ns, m5_t_ns - NS_10M, side="right") - 1

    last_exit, last_open, last_sl = {}, {}, {}
    rows = []

    def _can(mname, t_ns):
        return t_ns > last_exit.get(mname, 0) and (t_ns - last_open.get(mname, 0)) >= NS_1H

    def _rec(mname, tag, i, direction, entry, sl_raw, meta):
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
        tp = round(entry + dist * rr_target if direction == "BUY" else entry - dist * rr_target, 5)
        res = sim_limit_m3(m3_t_ns, m3_h, m3_l, m5_t_ns[i], m5_c[i], direction, entry, sl, tp, spread_px, fill_tol_px)
        if res is None:
            return False
        r_mult, ex_ns = res
        last_open[mname] = m5_t_ns[i]
        last_exit[mname] = ex_ns
        last_sl[(mname, direction)] = (sl, ex_ns)

        h4_i = h4_idx_arr[i]; h1_i = h1_idx_arr[i]
        h4_dir = (1 if h4_c_arr[h4_i] > h4_e20[h4_i] and h4_c_arr[h4_i] > h4_e50[h4_i] else (-1 if h4_c_arr[h4_i] < h4_e20[h4_i] and h4_c_arr[h4_i] < h4_e50[h4_i] else 0)) if h4_i >= 20 else 0
        h1_dir = (1 if h1_c_arr[h1_i] > h1_e20[h1_i] > h1_e50[h1_i] else (-1 if h1_c_arr[h1_i] < h1_e20[h1_i] < h1_e50[h1_i] else 0)) if h1_i >= 50 else 0
        want = 1 if direction == "BUY" else -1
        rows.append({
            "model": mname, "tag": tag, "sym": sym, "month": m5_months[i],
            "hour": int(m5_hours[i]), "dir": direction, "d1_adx": adx_map.get(m5_dates[i], 20.0),
            "h4_ok": (h4_dir == want), "h1_ok": (h1_dir == want),
            "r": r_mult, "win": r_mult > 0, **meta,
        })
        return True

    for i in range(i_start, i_end):
        hr = int(m5_hours[i])
        if hr < 1 or hr >= 17:
            continue
        t_ns = m5_t_ns[i]
        d = m5_dates[i]
        o, h, l, c = m5_o[i], m5_h[i], m5_l[i], m5_c[i]
        atr5 = m5_atr[i]
        body = abs(c - o)
        rng5 = max(1e-9, h - l)
        m15_i = int(m15_idx_arr[i])
        if m15_i < 25:
            continue
        ma = m15_ma20[m15_i]; sd = m15_sd20[m15_i]; rsi = m15_rsi[m15_i]
        bb_z = ((m15_h[m15_i] - ma) / sd) if (not np.isnan(sd) and sd > 0 and c < o) else (((ma - m15_l[m15_i]) / sd) if (not np.isnan(sd) and sd > 0 and c > o) else 0.0)

        # ── U7_CHOP_OB (M4 enhanced metadata for structural slicing) ──
        if _can("U7_CHOP_OB", t_ns) and body >= 0.50 * atr5 and not np.isnan(sd) and sd > 0:
            if c < o and rsi >= 62.0 and m15_h[m15_i] >= ma + 1.8 * sd:
                choch_lo = float(np.min(m5_l[i - 4 : i]))
                if c < choch_lo:
                    sh_win = float(np.max(m5_h[i - 5 : i + 1]))
                    swept_12 = sh_win > float(np.max(m5_h[i - 16 : i - 5]))
                    close_str = (h - c) / rng5  # closer to 1.0 = closed near low
                    _rec("U7_CHOP_OB", "TOP", i, "SELL", c + 0.45 * (o - c), sh_win + max(min_buf_px, 0.25 * atr5),
                         {"rsi": rsi, "bb_z": bb_z, "body_atr": body / atr5, "swept_12": swept_12, "close_str": close_str, "m5_rsi": m5_rsi[i]})
            elif c > o and rsi <= 38.0 and m15_l[m15_i] <= ma - 1.8 * sd:
                choch_hi = float(np.max(m5_h[i - 4 : i]))
                if c > choch_hi:
                    sl_win = float(np.min(m5_l[i - 5 : i + 1]))
                    swept_12 = sl_win < float(np.min(m5_l[i - 16 : i - 5]))
                    close_str = (c - l) / rng5
                    _rec("U7_CHOP_OB", "BOT", i, "BUY", c - 0.45 * (c - o), sl_win - max(min_buf_px, 0.25 * atr5),
                         {"rsi": 100.0 - rsi, "bb_z": bb_z, "body_atr": body / atr5, "swept_12": swept_12, "close_str": close_str, "m5_rsi": 100.0 - m5_rsi[i]})

        # ── U8_SESS_RAID_SHARP: ASH/LOH/M15L/PDH/PDL + RSI/CloseStr/Body features ──
        if _can("U8_SESS_RAID", t_ns) and body >= 0.55 * atr5:
            lvls_hi, lvls_lo = [], []
            if d in prev_day:
                lvls_hi.append(("PDH", prev_day[d][0])); lvls_lo.append(("PDL", prev_day[d][1]))
            if hr >= 6 and d in asian_hl:
                lvls_hi.append(("ASH", asian_hl[d][0])); lvls_lo.append(("ASL", asian_hl[d][1]))
            if hr >= 12 and d in london_hl:
                lvls_hi.append(("LOH", london_hl[d][0])); lvls_lo.append(("LOL", london_hl[d][1]))
            lvls_hi.append(("M15H", float(np.max(m15_h[m15_i - 16 : m15_i]))))
            lvls_lo.append(("M15L", float(np.min(m15_l[m15_i - 16 : m15_i]))))
            if c < o:
                choch_lo = float(np.min(m5_l[i - 5 : i]))
                if c < choch_lo:
                    sh_win = float(np.max(m5_h[i - 6 : i + 1]))
                    for tag, lvl in lvls_hi:
                        if sh_win > lvl + 1.0 * pip and np.any((m5_h[i - 5 : i + 1] > lvl + 1.0 * pip) & (m5_c[i - 5 : i + 1] <= lvl)):
                            _rec("U8_SESS_RAID", tag, i, "SELL", c + 0.45 * (o - c), sh_win + max(min_buf_px, 0.25 * atr5),
                                 {"rsi": rsi, "bb_z": bb_z, "body_atr": body / atr5, "swept_12": True, "close_str": (h - c) / rng5, "m5_rsi": m5_rsi[i]})
                            break
            elif c > o:
                choch_hi = float(np.max(m5_h[i - 5 : i]))
                if c > choch_hi:
                    sl_win = float(np.min(m5_l[i - 6 : i + 1]))
                    for tag, lvl in lvls_lo:
                        if sl_win < lvl - 1.0 * pip and np.any((m5_l[i - 5 : i + 1] < lvl - 1.0 * pip) & (m5_c[i - 5 : i + 1] >= lvl)):
                            _rec("U8_SESS_RAID", tag, i, "BUY", c - 0.45 * (c - o), sl_win - max(min_buf_px, 0.25 * atr5),
                                 {"rsi": 100.0 - rsi, "bb_z": bb_z, "body_atr": body / atr5, "swept_12": True, "close_str": (c - l) / rng5, "m5_rsi": 100.0 - m5_rsi[i]})
                            break

    return rows


def main():
    rr = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    t0 = time.time()
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(eval_pair, [(s, rr) for s in ALL22]):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    df.to_pickle(OUT_DIR / f"pro_v4_rr{rr:.1f}.pkl")
    print(f"DONE pro_v4 (RR={rr:.1f}) -> {len(df)} rows in {time.time()-t0:.1f}s")
    for m, g in df.groupby("model"):
        print(f"\n=== {m} ===")
        for label, sub in [
            ("ALL", g),
            ("rsi>=66", g[g["rsi"] >= 66]),
            ("rsi>=68", g[g["rsi"] >= 68]),
            ("bb_z>=2.2", g[g["bb_z"] >= 2.2]),
            ("swept_12", g[g["swept_12"]]),
            ("body>=0.7", g[g["body_atr"] >= 0.7]),
            ("close_str>=0.7", g[g["close_str"] >= 0.7]),
            ("rsi>=66 & bb>=2.1", g[(g["rsi"] >= 66) & (g["bb_z"] >= 2.1)]),
            ("rsi>=66 & swept12", g[(g["rsi"] >= 66) & (g["swept_12"])]),
            ("LullHrs(1,3,4,5,11,13,14,16)", g[g["hour"].isin([1,3,4,5,11,13,14,16])]),
            ("Lull + rsi>=66 + bb>=2.0", g[g["hour"].isin([1,3,4,5,11,13,14,16]) & (g["rsi"] >= 66) & (g["bb_z"] >= 2.0)]),
        ]:
            w = int(sub["win"].sum()) if len(sub) else 0
            print(f"  {label:28s}: {len(sub):4d}T ({w:4d}W, {w/len(sub)*100 if len(sub) else 0:5.1f}%) Net={sub['r'].sum() if len(sub) else 0:+7.1f}R")


if __name__ == "__main__":
    main()

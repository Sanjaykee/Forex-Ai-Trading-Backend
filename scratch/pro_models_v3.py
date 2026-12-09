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


def check_m3_shift(m3_t_ns, m3_o, m3_h, m3_l, m3_c, sig_ns, direction):
    """Fast NumPy check: in last 45m (<= sig_ns), M3 swept/rejected and closed beyond recent M3 swing."""
    end_i = int(np.searchsorted(m3_t_ns, sig_ns, side="right"))
    start_i = max(0, end_i - 16)
    if end_i - start_i < 6:
        return False
    h = m3_h[start_i:end_i]
    l = m3_l[start_i:end_i]
    c = m3_c[start_i:end_i]
    if direction == "SELL":
        # Any of last 3 M3 bars closed below the min low of preceding bars in window
        prior_lo = float(np.min(l[:-3]))
        return bool(np.any(c[-3:] < prior_lo))
    else:
        prior_hi = float(np.max(h[:-3]))
        return bool(np.any(c[-3:] > prior_hi))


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

    # H4 closed EMAs
    h4_c = h4["close"].astype(float)
    h4_e20 = h4_c.ewm(span=20, adjust=False).mean().values
    h4_e50 = h4_c.ewm(span=50, adjust=False).mean().values
    h4_t_ns = pd.to_datetime(h4["time"]).values.astype("datetime64[ns]").astype(np.int64)
    h4_c_arr = h4_c.values

    # H1 closed EMAs
    h1_c = h1["close"].astype(float)
    h1_e20 = h1_c.ewm(span=20, adjust=False).mean().values
    h1_e50 = h1_c.ewm(span=50, adjust=False).mean().values
    h1_e200 = h1_c.ewm(span=200, adjust=False).mean().values
    h1_t_ns = pd.to_datetime(h1["time"]).values.astype("datetime64[ns]").astype(np.int64)
    h1_c_arr = h1_c.values

    # M15 arrays
    m15_t_ns = pd.to_datetime(m15["time"]).values.astype("datetime64[ns]").astype(np.int64)
    m15_h = m15["high"].values.astype(float)
    m15_l = m15["low"].values.astype(float)
    m15_c = m15["close"].values.astype(float)
    m15_s = pd.Series(m15_c)
    m15_e20 = m15_s.ewm(span=20, adjust=False).mean().values
    m15_e50 = m15_s.ewm(span=50, adjust=False).mean().values
    m15_ma20 = m15_s.rolling(20).mean().values
    m15_sd20 = m15_s.rolling(20).std().values
    d_m15 = m15_s.diff()
    g = d_m15.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    ls = (-d_m15.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean().replace(0, np.nan)
    m15_rsi = (100.0 - 100.0 / (1.0 + g / ls)).fillna(50.0).values
    m15_tr = np.maximum(m15_h[1:] - m15_l[1:], np.maximum(np.abs(m15_h[1:] - m15_c[:-1]), np.abs(m15_l[1:] - m15_c[:-1])))
    m15_atr = np.concatenate([[0.001], pd.Series(m15_tr).rolling(14).mean().fillna(0.001).values])

    # M5 arrays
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

    # Closed daily/session levels (exclude hr=0!)
    df_tmp = pd.DataFrame({"d": m5_dates, "hr": m5_hours, "h": m5_h, "l": m5_l})
    day_hl, asian_hl, london_hl, early_asian_hl = {}, {}, {}, {}
    dates_sorted = sorted(set(m5_dates))
    for d in dates_sorted:
        sd = df_tmp[df_tmp["d"] == d]
        sdc = sd[sd["hr"] >= 1]
        if len(sdc):
            day_hl[d] = (float(sdc["h"].max()), float(sdc["l"].min()))
        sea = sd[(sd["hr"] >= 1) & (sd["hr"] < 3)]
        if len(sea) >= 12:
            early_asian_hl[d] = (float(sea["h"].max()), float(sea["l"].min()), (float(sea["h"].max()) - float(sea["l"].min())) / pip)
        sas = sd[(sd["hr"] >= 1) & (sd["hr"] < 6)]
        if len(sas) >= 12:
            asian_hl[d] = (float(sas["h"].max()), float(sas["l"].min()), (float(sas["h"].max()) - float(sas["l"].min())) / pip)
        slo = sd[(sd["hr"] >= 6) & (sd["hr"] < 12)]
        if len(slo) >= 12:
            london_hl[d] = (float(slo["h"].max()), float(slo["l"].min()), (float(slo["h"].max()) - float(slo["l"].min())) / pip)
    prev_day = {dates_sorted[k]: day_hl[dates_sorted[k - 1]] for k in range(1, len(dates_sorted)) if dates_sorted[k - 1] in day_hl}

    m3_t_ns = pd.to_datetime(m3["time"]).values.astype("datetime64[ns]").astype(np.int64)
    m3_o = m3["open"].values.astype(float)
    m3_h = m3["high"].values.astype(float)
    m3_l = m3["low"].values.astype(float)
    m3_c = m3["close"].values.astype(float)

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
    used_fvg = set()
    rows = []

    def _can(mname, t_ns):
        return t_ns > last_exit.get(mname, 0) and (t_ns - last_open.get(mname, 0)) >= NS_1H

    def _rec(mname, subtag, i, direction, entry, sl_raw):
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

        h4_i = h4_idx_arr[i]
        h1_i = h1_idx_arr[i]
        m15_i = m15_idx_arr[i]
        h4_dir = (1 if h4_c_arr[h4_i] > h4_e20[h4_i] and h4_c_arr[h4_i] > h4_e50[h4_i] else (-1 if h4_c_arr[h4_i] < h4_e20[h4_i] and h4_c_arr[h4_i] < h4_e50[h4_i] else 0)) if h4_i >= 20 else 0
        h1_dir = (1 if h1_c_arr[h1_i] > h1_e20[h1_i] > h1_e50[h1_i] else (-1 if h1_c_arr[h1_i] < h1_e20[h1_i] < h1_e50[h1_i] else 0)) if h1_i >= 50 else 0
        # M15 location % of last 20 M15 bars
        loc_ok = True
        if m15_i >= 20:
            rh = float(np.max(m15_h[m15_i - 20 : m15_i + 1]))
            rl = float(np.min(m15_l[m15_i - 20 : m15_i + 1]))
            if rh > rl:
                pct = (entry - rl) / (rh - rl) * 100.0
                loc_ok = (pct <= 58.0) if direction == "BUY" else (pct >= 42.0)

        m3_ok = check_m3_shift(m3_t_ns, m3_o, m3_h, m3_l, m3_c, m5_t_ns[i], direction)
        want = 1 if direction == "BUY" else -1
        rows.append({
            "model": mname, "tag": subtag, "sym": sym, "month": m5_months[i],
            "hour": int(m5_hours[i]), "dir": direction,
            "d1_adx": adx_map.get(m5_dates[i], 20.0),
            "h4_ok": (h4_dir == want), "h1_ok": (h1_dir == want),
            "loc_ok": loc_ok, "m3_ok": m3_ok,
            "r": r_mult, "win": r_mult > 0,
        })
        return True

    for i in range(i_start, i_end):
        hr = int(m5_hours[i])
        if hr < 1 or hr >= 18:
            continue
        t_ns = m5_t_ns[i]
        d = m5_dates[i]
        o, h, l, c = m5_o[i], m5_h[i], m5_l[i], m5_c[i]
        atr5 = m5_atr[i]
        body = abs(c - o)
        m15_i = int(m15_idx_arr[i])
        h4_i = int(h4_idx_arr[i])
        h1_i = int(h1_idx_arr[i])

        # ── 1) M1_H4H1_FVG_M3: Unmitigated first-touch M15 FVG + M5 sweep/rejection + M3 check tracked ──
        if hr < 17 and _can("M1_H4H1_FVG", t_ns) and h4_i >= 20 and h1_i >= 50 and m15_i >= 15 and body >= 0.45 * atr5:
            h4_b = h4_c_arr[h4_i] > h4_e20[h4_i] and h4_c_arr[h4_i] > h4_e50[h4_i]
            h4_s = h4_c_arr[h4_i] < h4_e20[h4_i] and h4_c_arr[h4_i] < h4_e50[h4_i]
            h1_b = h1_c_arr[h1_i] > h1_e20[h1_i] > h1_e50[h1_i]
            h1_s = h1_c_arr[h1_i] < h1_e20[h1_i] < h1_e50[h1_i]
            if h4_b and h1_b and c > o:
                for j in range(m15_i, max(2, m15_i - 10), -1):
                    if (j, "BUY") in used_fvg:
                        continue
                    gap = m15_l[j] - m15_h[j - 2]
                    if gap >= max(2.0 * pip, 0.35 * m15_atr[j]):
                        fvg_top, fvg_bot = m15_l[j], m15_h[j - 2]
                        # Tap + close above 50% FVG + swept prior bar low
                        if l <= fvg_top and c >= fvg_bot and l < m5_l[i - 1]:
                            entry_lim = c - 0.35 * (c - o)
                            sl_px = min(l, fvg_bot) - max(min_buf_px, 0.25 * atr5)
                            if _rec("M1_H4H1_FVG", "FVG_PB", i, "BUY", entry_lim, sl_px):
                                used_fvg.add((j, "BUY"))
                                break
            elif h4_s and h1_s and c < o:
                for j in range(m15_i, max(2, m15_i - 10), -1):
                    if (j, "SELL") in used_fvg:
                        continue
                    gap = m15_l[j - 2] - m15_h[j]
                    if gap >= max(2.0 * pip, 0.35 * m15_atr[j]):
                        fvg_top, fvg_bot = m15_l[j - 2], m15_h[j]
                        if h >= fvg_bot and c <= fvg_top and h > m5_h[i - 1]:
                            entry_lim = c + 0.35 * (o - c)
                            sl_px = max(h, fvg_top) + max(min_buf_px, 0.25 * atr5)
                            if _rec("M1_H4H1_FVG", "FVG_PB", i, "SELL", entry_lim, sl_px):
                                used_fvg.add((j, "SELL"))
                                break

        # ── 2) M2_SESS_RAID_OB: Genuine Session Sweep (>= 1.0p) + M5 CHoCH -> Limit Pullback ──
        if 1 <= hr < 17 and _can("M2_SESS_RAID_OB", t_ns) and body >= 0.55 * atr5 and m15_i >= 20:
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
                            entry_lim = c + 0.45 * (o - c)
                            sl_px = sh_win + max(min_buf_px, 0.25 * atr5)
                            if _rec("M2_SESS_RAID_OB", tag, i, "SELL", entry_lim, sl_px):
                                break
            elif c > o:
                choch_hi = float(np.max(m5_h[i - 5 : i]))
                if c > choch_hi:
                    sl_win = float(np.min(m5_l[i - 6 : i + 1]))
                    for tag, lvl in lvls_lo:
                        if sl_win < lvl - 1.0 * pip and np.any((m5_l[i - 5 : i + 1] < lvl - 1.0 * pip) & (m5_c[i - 5 : i + 1] >= lvl)):
                            entry_lim = c - 0.45 * (c - o)
                            sl_px = sl_win - max(min_buf_px, 0.25 * atr5)
                            if _rec("M2_SESS_RAID_OB", tag, i, "BUY", entry_lim, sl_px):
                                break

        # ── 3) M3_ASIAN_FADE_PRO: Closed H1-aligned Box Sweep across all pairs (Early Asian 3..5, London 6..10) ──
        if _can("M3_BOX_FADE_PRO", t_ns) and h1_i >= 50:
            h1_b = h1_c_arr[h1_i] > h1_e20[h1_i] > h1_e50[h1_i]
            h1_s = h1_c_arr[h1_i] < h1_e20[h1_i] < h1_e50[h1_i]
            if 3 <= hr <= 5 and d in early_asian_hl:
                bh, bl, bspan = early_asian_hl[d]
                if 8.0 <= bspan <= 35.0:
                    if h1_s and h >= bh and c < bh:
                        _rec("M3_BOX_FADE_PRO", "EA_FADE", i, "SELL", c, h + min_buf_px)
                    elif h1_b and l <= bl and c > bl:
                        _rec("M3_BOX_FADE_PRO", "EA_FADE", i, "BUY", c, l - min_buf_px)
            elif 6 <= hr <= 10 and d in asian_hl:
                bh, bl, bspan = asian_hl[d]
                if 10.0 <= bspan <= 42.0:
                    if h1_s and h >= bh and c < bh:
                        _rec("M3_BOX_FADE_PRO", "LON_BOX_H1", i, "SELL", c, h + min_buf_px)
                    elif h1_b and l <= bl and c > bl:
                        _rec("M3_BOX_FADE_PRO", "LON_BOX_H1", i, "BUY", c, l - min_buf_px)

        # ── 4) M4_RANGE_CHOP_OB: M15 RSI+BB Extreme + M5 Sweep + M5 CHoCH -> Limit OB ──
        if 1 <= hr < 17 and _can("M4_RANGE_CHOP_OB", t_ns) and m15_i >= 25 and body >= 0.55 * atr5:
            ma = m15_ma20[m15_i]; sd = m15_sd20[m15_i]; rsi = m15_rsi[m15_i]
            if not np.isnan(sd) and sd > 0:
                if c < o and rsi >= 65.0 and m15_h[m15_i] >= ma + 2.0 * sd:
                    choch_lo = float(np.min(m5_l[i - 4 : i]))
                    if c < choch_lo:
                        sh_win = float(np.max(m5_h[i - 5 : i + 1]))
                        _rec("M4_RANGE_CHOP_OB", "CHOP_TOP", i, "SELL", c + 0.45 * (o - c), sh_win + max(min_buf_px, 0.25 * atr5))
                elif c > o and rsi <= 35.0 and m15_l[m15_i] <= ma - 2.0 * sd:
                    choch_hi = float(np.max(m5_h[i - 4 : i]))
                    if c > choch_hi:
                        sl_win = float(np.min(m5_l[i - 5 : i + 1]))
                        _rec("M4_RANGE_CHOP_OB", "CHOP_BOT", i, "BUY", c - 0.45 * (c - o), sl_win - max(min_buf_px, 0.25 * atr5))

    return rows


def main():
    rr = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
    t0 = time.time()
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(eval_pair, [(s, rr) for s in ALL22]):
            all_rows.extend(res)
    df = pd.DataFrame(all_rows)
    df.to_pickle(OUT_DIR / f"pro_v3_rr{rr:.1f}.pkl")
    print(f"DONE pro_v3 (RR={rr:.1f}) -> {len(df)} trades in {time.time()-t0:.1f}s")
    for m, g in df.groupby("model"):
        w = int(g["win"].sum())
        c10 = g[g["sym"].isin(CLEAN10)]
        wc10 = int(c10["win"].sum())
        print(f"\n=== {m} (RR={rr:.1f}) ===")
        print(f"  ALL22     : {len(g):4d}T ({w:4d}W, {w/len(g)*100:5.1f}%) Net={g['r'].sum():+7.1f}R")
        print(f"  CLEAN10   : {len(c10):4d}T ({wc10:4d}W, {wc10/len(c10)*100 if len(c10) else 0:5.1f}%) Net={c10['r'].sum():+7.1f}R")
        for label, sub in [
            ("loc_ok", g[g["loc_ok"]]),
            ("m3_ok", g[g["m3_ok"]]),
            ("loc+m3", g[g["loc_ok"] & g["m3_ok"]]),
            ("h4+h1", g[g["h4_ok"] & g["h1_ok"]]),
            ("h1_ok", g[g["h1_ok"]]),
            ("ADX>=18", g[g["d1_adx"] >= 18]),
            ("ADX<20", g[g["d1_adx"] < 20]),
            ("Aug+Dec", g[g["month"].isin(["2026-08", "2026-12"])]),
        ]:
            ws = int(sub["win"].sum()) if len(sub) else 0
            print(f"    {label:8s}: {len(sub):4d}T ({ws:4d}W, {ws/len(sub)*100 if len(sub) else 0:5.1f}%) Net={sub['r'].sum() if len(sub) else 0:+7.1f}R")


if __name__ == "__main__":
    main()

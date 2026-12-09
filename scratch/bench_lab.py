import concurrent.futures
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(__file__).resolve().parent / "step2_cache"
OUT_DIR = Path(__file__).resolve().parent / "u1_more_lab_2r"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MONTHS_7 = [
    ("2026-05", "2026-05-01", "2026-05-30"),
    ("2026-06", "2026-06-01", "2026-06-30"),
    ("2026-07", "2026-07-01", "2026-07-30"),
    ("2026-08", "2026-08-01", "2026-08-30"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-10", "2026-10-01", "2026-10-30"),
    ("2026-11", "2026-11-01", "2026-11-30"),
]

MONTHS_4 = [
    ("2026-05", "2026-05-01", "2026-05-30"),
    ("2026-07", "2026-07-01", "2026-07-30"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-11", "2026-11-01", "2026-11-30"),
]


def _slice_ctx(df, s_dt, e_dt, back_days, fwd_days=2):
    f = datetime.strptime(s_dt, "%Y-%m-%d") - timedelta(days=back_days)
    t = datetime.strptime(e_dt, "%Y-%m-%d") + timedelta(days=fwd_days)
    return df[(df["time"] >= f) & (df["time"] <= t)].copy().reset_index(drop=True)


def _fast_swings(highs, lows, n=2):
    L = len(highs)
    if L <= 2 * n:
        return [], []
    w = 2 * n + 1
    hw = np.lib.stride_tricks.sliding_window_view(highs, w)
    lw = np.lib.stride_tricks.sliding_window_view(lows, w)
    h_idx = np.flatnonzero(highs[n:L - n] == hw.max(axis=1)) + n
    l_idx = np.flatnonzero(lows[n:L - n] == lw.min(axis=1)) + n
    return [(int(i), float(highs[i])) for i in h_idx], [(int(i), float(lows[i])) for i in l_idx]


def _patch_no_ema200(strat):
    """Same as get_m15_bias but drops the H1 EMA200 macro lock (since H4 EMA20/50 already enforces macro)."""
    def _bias(df_m15_slice):
        if df_m15_slice is None or len(df_m15_slice) < 20:
            return {"bias": "RANGING", "reason": "Insufficient candles", "is_valid": False}
        highs = df_m15_slice["high"].values.astype(float)
        lows = df_m15_slice["low"].values.astype(float)
        closes = df_m15_slice["close"].values.astype(float)
        ema50 = pd.Series(closes).ewm(span=50, adjust=False).mean().values
        price_above_ema50 = closes[-1] > ema50[-1]
        sh, sl = _fast_swings(highs, lows, n=2)
        if len(sh) < 3 or len(sl) < 3:
            bias = "BULLISH" if price_above_ema50 else "BEARISH"
            return {"bias": bias, "reason": "EMA50 fallback", "is_valid": True, "sh_list": sh, "sl_list": sl}
        sh3, sl3 = sh[-3:], sl[-3:]
        hh_count = sum(1 for i in range(1, len(sh3)) if sh3[i][1] > sh3[i - 1][1])
        hl_count = sum(1 for i in range(1, len(sl3)) if sl3[i][1] > sl3[i - 1][1])
        lh_count = sum(1 for i in range(1, len(sh3)) if sh3[i][1] < sh3[i - 1][1])
        ll_count = sum(1 for i in range(1, len(sl3)) if sl3[i][1] < sl3[i - 1][1])
        last_sh, last_sl = sh3[-1][1], sl3[-1][1]
        bullish_structure = (hh_count >= 2 and hl_count >= 1) or (hh_count >= 1 and last_sh > sh3[0][1] and hl_count >= 1)
        bearish_structure = (lh_count >= 2 and ll_count >= 1) or (lh_count >= 1 and last_sh < sh3[0][1] and ll_count >= 1)
        if bullish_structure and price_above_ema50:
            return {"bias": "BULLISH", "reason": "Bullish structure+EMA50", "is_valid": True, "sh_list": sh, "sl_list": sl, "last_sh": last_sh, "last_sl": last_sl}
        if bearish_structure and not price_above_ema50:
            return {"bias": "BEARISH", "reason": "Bearish structure+EMA50", "is_valid": True, "sh_list": sh, "sl_list": sl, "last_sh": last_sh, "last_sl": last_sl}
        if closes[-1] > last_sh and price_above_ema50:
            return {"bias": "BULLISH", "reason": "Bullish BOS+EMA50", "is_valid": True, "sh_list": sh, "sl_list": sl, "last_sh": last_sh, "last_sl": last_sl}
        if closes[-1] < last_sl and not price_above_ema50:
            return {"bias": "BEARISH", "reason": "Bearish BOS+EMA50", "is_valid": True, "sh_list": sh, "sl_list": sl, "last_sh": last_sh, "last_sl": last_sl}
        return {"bias": "RANGING", "reason": "Conflicting", "is_valid": False, "sh_list": sh, "sl_list": sl, "last_sh": last_sh, "last_sl": last_sl}
    strat.get_m15_bias = _bias


def _run_job(args):
    sym, mode, label, s_dt, e_dt = args
    sys.path.insert(0, str(ROOT))
    import app.analysis.smc.mtf_strategy as strat
    from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest, compute_closed_d1_adx

    if mode not in ("verify_prod_option_a", "verify_prod_4x4"):
        strat.ALLOWED_SESSIONS = {"Asian": (0, 6), "London": (6, 12), "New York": (12, 17)}
        strat.U1_BLOCKED_SESSIONS = set()
        strat.LONDON_ONLY_U1_PAIRS = set()
        strat.NO_ASIAN_FADE_PAIRS = set()  # Allow Asian fade inspection on all pairs!
        strat.U1_D1_ADX_MIN = 0.0
        strat.U1_D1_ADX_MIN_OVERRIDES = {}
    strat.find_swings = _fast_swings

    if mode in ("no_ema200",):
        _patch_no_ema200(strat)
    if mode in ("all_hours24", "h1ema_nom15_all24"):
        strat.ALLOWED_SESSIONS = {"Asian": (0, 6), "London": (6, 12), "New York": (12, 24)}
    if mode in ("h1_ema_bias", "h1ema_nom15", "h1ema_nom15_v2", "h1ema_nom15_all24", "full7m_h1ema_nom15"):
        # If H1 swing structure says RANGING, check clean H1 EMA20 vs EMA50 + price alignment (still closed H1 <= t_m5 - 55m!)
        orig_bias = strat.get_m15_bias
        def _h1_ema_bias(df_m15_slice):
            res = orig_bias(df_m15_slice)
            if res.get("is_valid") or df_m15_slice is None or len(df_m15_slice) < 50:
                return res
            closes = df_m15_slice["close"].values.astype(float)
            highs = df_m15_slice["high"].values.astype(float)
            lows = df_m15_slice["low"].values.astype(float)
            e20 = float(pd.Series(closes).ewm(span=20, adjust=False).mean().iloc[-1])
            e50 = float(pd.Series(closes).ewm(span=50, adjust=False).mean().iloc[-1])
            c = float(closes[-1])
            sh, sl = _fast_swings(highs, lows, n=2)
            if c > e20 > e50:
                return {"bias": "BULLISH", "reason": "H1 EMA20>EMA50", "is_valid": True, "sh_list": sh, "sl_list": sl}
            if c < e20 < e50:
                return {"bias": "BEARISH", "reason": "H1 EMA20<EMA50", "is_valid": True, "sh_list": sh, "sl_list": sl}
            return res
        strat.get_m15_bias = _h1_ema_bias
    if mode in ("no_m15align", "h1ema_nom15", "h1ema_nom15_v2", "h1ema_nom15_all24", "full7m_h1ema_nom15"):
        strat.check_m15_intermediate_alignment = lambda *args, **kwargs: (True, "disabled")
    if mode in ("h1ema_nom15_all24", "full7m_h1ema_nom15"):
        strat.NO_ASIAN_FADE_PAIRS = {"EURUSD", "USDCHF", "EURJPY", "USDCAD", "EURCAD", "EURAUD", "CHFJPY"}
    if mode == "h1ema_nom15_v2":
        strat.NO_ASIAN_FADE_PAIRS = {"EURUSD", "USDCHF", "EURJPY", "USDCAD", "EURCAD", "CHFJPY", "EURAUD"}
        strat.JUDAS_OPEN_HOURS_UTC = {0, 7, 12}
    if mode in ("retest_16", "h1ema_retest16"):
        def _retest_16(df_m5_slice, zone, trade_dir, symbol="EURUSD"):
            zh, zl = zone.get("zone_high"), zone.get("zone_low")
            if zh is None or zl is None:
                return False
            tol = strat.calculate_atr(df_m5_slice, period=14) * 0.5
            for _, row in df_m5_slice.tail(16).iterrows():
                h, lo, c = float(row["high"]), float(row["low"]), float(row["close"])
                if trade_dir == "SELL" and h >= zl - tol and c <= zh + tol:
                    return True
                if trade_dir == "BUY" and lo <= zh + tol and c >= zl - tol:
                    return True
            return False
        strat.check_zone_retest = _retest_16

    orig_eval = strat.evaluate_mtf_smc_setup
    strat.evaluate_mtf_smc_setup = lambda df15, df5, df3, symbol="EURUSD", disp_threshold=0.8, min_score=11, min_rr=3.0, allowed_sessions=None, df_m15=None, df_h4=None, df_d1=None: orig_eval(
        df15=df15,
        df5=df5.tail(1500) if len(df5) > 1500 else df5,
        df3=df3,
        symbol=symbol, disp_threshold=disp_threshold, min_score=min_score, min_rr=min_rr,
        allowed_sessions=allowed_sessions,
        df_m15=df_m15,
        df_h4=df_h4, df_d1=df_d1,
    )

    d1, h4, h1, m15, m5, m3 = [
        pd.read_parquet(CACHE / f"{sym}_{tf}.parquet").sort_values("time").reset_index(drop=True)
        for tf in ("D1", "H4", "H1", "M15", "M5", "M3")
    ]
    t0 = time.time()
    res = run_mtf_smc_backtest(
        df15=_slice_ctx(h1, s_dt, e_dt, 90, 2),
        df5=_slice_ctx(m5, s_dt, e_dt, 10, 2),
        df3=_slice_ctx(m3, s_dt, e_dt, 5, 3),
        symbol=sym, start_date=s_dt, end_date=e_dt,
        min_score=11, min_rr=3.0,
        allowed_sessions=["Asian", "London", "New York"],
        apply_daily_protection=(mode != "nolock"),
        max_daily_trades=20, max_daily_loss_r=10.0, max_consec_losses=(3 if mode == "h1ema_nom15_v2" else (99 if mode == "consec99" else 2)),
        df_m15=_slice_ctx(m15, s_dt, e_dt, 45, 2),
        df_h4=_slice_ctx(h4, s_dt, e_dt, 55, 2),
        df_d1=_slice_ctx(d1, s_dt, e_dt, 90, 2),
    )

    out = []
    for t in res["all_trades"]:
        sig_ts = pd.Timestamp(t["timestamp"])
        adx = compute_closed_d1_adx(d1, sig_ts)
        spr_r = float(t["spread_pips"]) / float(t["risk_pips"]) if float(t["risk_pips"]) > 0 else 0.0
        r_val = float(t["r_multiple"])
        out.append({
            "sym": sym, "mode": mode, "month": label, "tier": t["strategy_tier"],
            "session": t.get("session", ""), "hour": sig_ts.hour,
            "dir": t.get("direction", ""),
            "score": int(t.get("score", 0)),
            "setup_class": str(t.get("setup_class", "")),
            "is_asian_fade": "Asian Range Fade" in str(t.get("setup_class", "")),
            "m15_loc": str(t.get("m15_location", "")),
            "liq_type": str(t.get("liquidity_type", "")),
            "d1_adx": float(adx) if adx is not None else -1.0,
            "r": r_val, "adj_r": r_val - spr_r, "win": r_val > 0,
        })
    return out, res["rejections"], round(time.time() - t0, 1)


def main():
    cmd = sys.argv[1]
    if cmd == "time1":
        rows, rej, sec = _run_job(("EURGBP", "base", "2026-05", "2026-05-01", "2026-05-30"))
        print(f"time1: {sec}s | trades={len(rows)} | rej={rej}")
        return

    if cmd == "extra3":
        pairs = ["AUDCAD", "AUDCHF", "NZDUSD"]
        months = MONTHS_7
        mode = "extra3"
    elif cmd in ("full7m_h1ema_nom15", "verify_prod_option_a"):
        pairs = ["EURUSD", "GBPUSD", "USDCHF", "USDCAD", "EURJPY", "EURGBP", "EURCHF", "EURCAD", "EURAUD", "CHFJPY"]
        months = MONTHS_7
        mode = cmd
    else:
        pairs = ["EURGBP", "EURUSD", "GBPUSD", "USDCAD"]
        months = MONTHS_4
        mode = cmd

    t0 = time.time()
    jobs = [(sym, mode, m, s_dt, e_dt) for sym in pairs for (m, s_dt, e_dt) in months]
    rows = []
    tot_rej = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for res_rows, rej, sec in ex.map(_run_job, jobs):
            rows.extend(res_rows)
            for k, v in rej.items():
                tot_rej[k] = tot_rej.get(k, 0) + v
    df = pd.DataFrame(rows)
    out_p = OUT_DIR / f"lab_{mode}.parquet"
    df.to_parquet(out_p, index=False)
    print(f"DONE {mode} ({len(df)} rows) in {time.time()-t0:.1f}s", flush=True)
    for tier in ["U6_SNIPER", "U1_STANDARD"]:
        s = df[df["tier"] == tier] if len(df) else pd.DataFrame()
        w = int(s["win"].sum()) if len(s) else 0
        print(f"  {tier:12s}: {len(s):3d}T ({w:3d}W, {w/len(s)*100 if len(s) else 0:5.1f}%) Adj={s['adj_r'].sum() if len(s) else 0:+7.2f}R")
    print("  Rej:", tot_rej)


if __name__ == "__main__":
    main()

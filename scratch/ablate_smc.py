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
sys.path.insert(0, str(ROOT))

ALL10 = ["EURUSD", "GBPUSD", "USDCHF", "USDCAD", "EURJPY", "EURGBP", "EURCHF", "EURCAD", "EURAUD", "CHFJPY"]
EXTRA4 = ["AUDCHF", "CADCHF", "CADJPY", "AUDJPY"]
MONTHS_4 = [
    ("2026-05", "2026-05-01", "2026-05-30"),
    ("2026-08", "2026-08-01", "2026-08-30"),
    ("2026-10", "2026-10-01", "2026-10-30"),
    ("2026-12", "2026-12-01", "2026-12-08"),
]


def _load_tf(sym, tf):
    return pd.read_parquet(CACHE / f"{sym}_{tf}.parquet").sort_values("time").reset_index(drop=True)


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


def _run_one(args):
    sym, mode, label, s_dt, e_dt = args
    sys.path.insert(0, str(ROOT))
    import app.analysis.smc.mtf_strategy as strat
    from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest, compute_closed_d1_adx

    strat.find_swings = _fast_swings
    max_consec = 2

    if mode == "m1_clean":
        # 1) Block hr=7 Judas in U1 too? No -> test dropping weak Asian SSL in U6 + expand U1 Asian {0,1,2,3,4,5} & NY {12,13,14,15,16}
        strat.U6_EXCLUDED_LIQUIDITY_TYPES = strat.U6_EXCLUDED_LIQUIDITY_TYPES | {"Asian Session Low (SSL)"}
        strat.U1_ASIAN_ALLOWED_HOURS_UTC = {1, 2, 3, 4, 5}
        strat.U1_NY_ALLOWED_HOURS_UTC = {12, 13, 14, 15, 16}

    elif mode == "m2_consec3_nohr7":
        max_consec = 3
        strat.U6_EXCLUDED_LIQUIDITY_TYPES = strat.U6_EXCLUDED_LIQUIDITY_TYPES | {"Asian Session Low (SSL)"}
        orig_eval = strat.evaluate_mtf_smc_setup
        def _eval_no_hr7(*a, **kw):
            r = orig_eval(*a, **kw)
            return r
        # Filter after classify inside backtest? Better: patch classify_setup_tier to drop U1 at hr=7
        orig_cls = strat.classify_setup_tier
        def _cls(setup, sym_u, d1_adx, h4_aligned):
            t, r, info = orig_cls(setup, sym_u, d1_adx, h4_aligned)
            if t == "U1_STANDARD":
                hr = pd.Timestamp(setup["entry_time"]).hour
                if hr == 7 and "Asian Range Fade" not in str(setup.get("setup_class", "")):
                    return "REJECTED", 0.0, {**info, "reason": "u1_judas_hr7"}
            return t, r, info
        strat.classify_setup_tier = _cls

    elif mode == "m3_relax_loc":
        # Allow location 0..75% BUY / 25..100% SELL in get_m15_range_and_location + allow H1_EMA20_50 even during pullback
        orig_loc = strat.get_m15_range_and_location
        def _loc75(df_m15_slice, current_price, trade_dir):
            res = orig_loc(df_m15_slice, current_price, trade_dir)
            if res["zone_desc"] == "UNKNOWN":
                return res
            pct = res["location_pct"]
            if trade_dir == "BUY" and pct <= 75.0:
                res["valid"] = True
            elif trade_dir == "SELL" and pct >= 25.0:
                res["valid"] = True
            return res
        strat.get_m15_range_and_location = _loc75

    elif mode == "m4_h4_ema50":
        def _h4_50(df_h4, t_m5, current_close, trade_dir):
            if df_h4 is None or df_h4.empty:
                return True, "ok"
            ch4 = df_h4[df_h4["time"] <= pd.to_datetime(t_m5) - timedelta(hours=4)]
            if len(ch4) < 20:
                return True, "ok"
            closes = ch4["close"].tail(250).astype(float)
            e50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
            c4 = float(closes.iloc[-1])
            e50_live = (2.0 / 51.0) * current_close + (49.0 / 51.0) * e50
            if trade_dir == "BUY":
                return (c4 > e50 or current_close > e50_live), "h4_50"
            return (c4 < e50 or current_close < e50_live), "h4_50"
        strat.check_h4_alignment = _h4_50

    elif mode == "m5_no_idm_disp05":
        strat.detect_inducement_sweep = lambda df_m5_slice, sweep_info, trade_dir: {"idm_detected": True, "idm_level": None, "idm_swept": True}
        orig_disp = strat.detect_strong_displacement
        strat.detect_strong_displacement = lambda df_m5_slice, sweep_idx, trade_dir, atr_multiplier=0.8: orig_disp(
            df_m5_slice, sweep_idx, trade_dir, atr_multiplier=0.5
        )

    elif mode == "m6_no_m3_limit":
        # Instead of requiring strict M3 shift inside OB, allow M5 OB front-edge Limit entry when M3 doesn't confirm
        orig_m3 = strat.confirm_m3_micro_choch
        def _m3_or_ob(df_m3, m5_time, zone, trade_dir):
            res = orig_m3(df_m3, m5_time, zone, trade_dir)
            if res["confirmed"]:
                return res
            zh, zl = zone["zone_high"], zone["zone_low"]
            ep = round(zl if trade_dir == "SELL" else zh, 5)
            return {"confirmed": True, "trigger": "OB Front Edge Limit", "entry_price": ep, "entry_time": m5_time, "score_pts": 2}
        strat.confirm_m3_micro_choch = _m3_or_ob

    orig_eval = strat.evaluate_mtf_smc_setup
    strat.evaluate_mtf_smc_setup = lambda df15, df5, df3, symbol="EURUSD", disp_threshold=0.8, min_score=11, min_rr=3.0, allowed_sessions=None, df_m15=None, df_h4=None, df_d1=None: orig_eval(
        df15=df15, df5=df5.tail(1500) if len(df5) > 1500 else df5, df3=df3,
        symbol=symbol, disp_threshold=disp_threshold, min_score=min_score, min_rr=min_rr,
        allowed_sessions=allowed_sessions, df_m15=df_m15, df_h4=df_h4, df_d1=df_d1,
    )

    d1, h4, h1, m15, m5, m3 = [_load_tf(sym, tf) for tf in ("D1", "H4", "H1", "M15", "M5", "M3")]
    res = run_mtf_smc_backtest(
        df15=_slice_ctx(h1, s_dt, e_dt, 90, 2),
        df5=_slice_ctx(m5, s_dt, e_dt, 10, 2),
        df3=_slice_ctx(m3, s_dt, e_dt, 5, 3),
        symbol=sym, start_date=s_dt, end_date=e_dt,
        min_score=11, min_rr=3.0,
        allowed_sessions=["Asian", "London", "New York"],
        apply_daily_protection=True,
        max_daily_trades=20, max_daily_loss_r=10.0, max_consec_losses=max_consec,
        df_m15=_slice_ctx(m15, s_dt, e_dt, 45, 2),
        df_h4=_slice_ctx(h4, s_dt, e_dt, 55, 2),
        df_d1=_slice_ctx(d1, s_dt, e_dt, 90, 2),
    )
    out = []
    for t in res["all_trades"]:
        spr_r = float(t["spread_pips"]) / float(t["risk_pips"]) if float(t["risk_pips"]) > 0 else 0.0
        r_val = float(t["r_multiple"])
        out.append({
            "mode": mode, "sym": sym, "month": label, "tier": t["strategy_tier"],
            "session": t.get("session", ""), "hour": pd.Timestamp(t["timestamp"]).hour,
            "r": r_val, "adj_r": r_val - spr_r, "win": r_val > 0,
        })
    return out


def main():
    modes = sys.argv[1:] if len(sys.argv) > 1 else ["baseline", "m1_clean", "m2_consec3_nohr7", "m3_relax_loc", "m4_h4_ema50", "m5_no_idm_disp05", "m6_no_m3_limit"]
    for mode in modes:
        t0 = time.time()
        jobs = [(s, mode, m, sd, ed) for s in ALL10 for (m, sd, ed) in MONTHS_4]
        rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
            for r in ex.map(_run_one, jobs):
                rows.extend(r)
        df = pd.DataFrame(rows)
        df.to_pickle(OUT_DIR / f"ablate_{mode}.pkl")
        w = int(df["win"].sum())
        gm = df.groupby("month").agg(T=("win","count"), W=("win","sum"), R=("adj_r","sum"))
        gm_str = " | ".join(f"{m[-2:]}:{int(r.T)}T/{r.W/r.T*100:.0f}%/{r.R:+.1f}R" for m, r in gm.iterrows())
        print(f"[{mode:17s}] {len(df):3d}T ({w:3d}W, {w/len(df)*100:5.1f}%) Adj={df['adj_r'].sum():+7.2f}R ({time.time()-t0:.0f}s) :: {gm_str}", flush=True)


if __name__ == "__main__":
    main()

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

PAIRS5 = ["EURUSD", "GBPUSD", "EURCHF", "EURGBP", "EURAUD"]
MONTHS_5 = [
    ("2026-04", "2026-04-01", "2026-04-30"),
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
    from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest

    strat.find_swings = _fast_swings
    max_consec = 2

    if "clean" in mode:
        max_consec = 3 if "c3" in mode else 2
        strat.SNIPER_PAIRS = {"EURUSD", "GBPUSD", "USDCHF", "EURCHF", "EURCAD", "USDCAD"}  # Move EURGBP/EURJPY to U1 (only EURGBP in PAIRS5)
        strat.SNIPER_ONLY_PAIRS = {"EURCAD", "EURUSD", "EURJPY", "USDCHF"}
        strat.U6_EXCLUDED_LIQUIDITY_TYPES = strat.U6_EXCLUDED_LIQUIDITY_TYPES | {"Asian Session Low (SSL)"}
        orig_cls = strat.classify_setup_tier
        def _cls(setup, sym_u, d1_adx, h4_aligned):
            t, r, info = orig_cls(setup, sym_u, d1_adx, h4_aligned)
            if t == "U1_STANDARD":
                hr = pd.Timestamp(setup["entry_time"]).hour
                if hr == 7 and "Asian Range Fade" not in str(setup.get("setup_class", "")):
                    return "REJECTED", 0.0, {**info, "reason": "u1_judas_hr7"}
            return t, r, info
        strat.classify_setup_tier = _cls

    if "loc75" in mode:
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

    if "front" in mode:
        # Move entry 1.5p toward market price cleanly & recompute TP to preserve exact RR? Done inside run_mtf_smc_backtest via M3 entry, OR relax M3 fallback -> OB edge!
        orig_m3 = strat.confirm_m3_micro_choch
        def _m3_front(df_m3, m5_time, zone, trade_dir):
            res = orig_m3(df_m3, m5_time, zone, trade_dir)
            if res["confirmed"]:
                return res
            zh, zl = zone["zone_high"], zone["zone_low"]
            ep = round(zl if trade_dir == "SELL" else zh, 5)
            return {"confirmed": True, "trigger": "OB Front Edge", "entry_price": ep, "entry_time": m5_time, "score_pts": 2}
        strat.confirm_m3_micro_choch = _m3_front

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
    modes = sys.argv[1:] if len(sys.argv) > 1 else ["base", "clean_c2", "clean_c3", "loc75", "front"]
    for mode in modes:
        t0 = time.time()
        jobs = [(s, mode, m, sd, ed) for s in PAIRS5 for (m, sd, ed) in MONTHS_5]
        rows = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=6) as ex:
            for r in ex.map(_run_one, jobs):
                rows.extend(r)
        df = pd.DataFrame(rows)
        w = int(df["win"].sum())
        gm = df.groupby("month").agg(cnt=("win","count"), w=("win","sum"), r=("adj_r","sum"))
        gm_str = " | ".join(f"{m[-2:]}:{int(row.cnt)}T/{row.w/row.cnt*100:.0f}%/{row.r:+.1f}R" for m, row in gm.iterrows())
        print(f"[{mode:10s}] {len(df):3d}T ({w:3d}W, {w/len(df)*100:5.1f}%) Adj={df['adj_r'].sum():+7.2f}R ({time.time()-t0:.0f}s) :: {gm_str}", flush=True)


if __name__ == "__main__":
    main()

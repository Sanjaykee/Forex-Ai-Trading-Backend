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

MONTHS = [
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


def _run_job(args):
    sym, mode, label, s_dt, e_dt = args
    sys.path.insert(0, str(ROOT))
    import app.analysis.smc.mtf_strategy as strat
    from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest, compute_closed_d1_adx

    strat.ALLOWED_SESSIONS = {"Asian": (0, 6), "London": (6, 12), "New York": (12, 17)}
    strat.U1_BLOCKED_SESSIONS = set()
    strat.LONDON_ONLY_U1_PAIRS = set()
    strat.NO_ASIAN_FADE_PAIRS = strat.SNIPER_ONLY_PAIRS
    strat.U1_D1_ADX_MIN = 0.0
    strat.U1_D1_ADX_MIN_OVERRIDES = {}
    strat.find_swings = _fast_swings

    d1, h4, h1, m15, m5, m3 = [
        pd.read_parquet(CACHE / f"{sym}_{tf}.parquet").sort_values("time").reset_index(drop=True)
        for tf in ("D1", "H4", "H1", "M15", "M5", "M3")
    ]

    if mode == "m15_bias":
        # Shift M15 time by +45m when passing as df15? NO — pass M15 directly AND adjust the -55m slice!
        orig_eval = strat.evaluate_mtf_smc_setup

        def _eval_m15(df15, df5, df3, symbol="EURUSD", disp_threshold=0.8, min_score=11, min_rr=3.0, allowed_sessions=None, df_m15=None, df_h4=None, df_d1=None):
            # df_m15 has true M15 candles; shift a shallow copy +45m ONLY for df15's (t_m5 - 55m) cutoff -> becomes (t_m5 - 10m)!
            m15_as_htf = df_m15.copy()
            m15_as_htf["time"] = m15_as_htf["time"] + timedelta(minutes=45)
            return orig_eval(
                df15=m15_as_htf,
                df5=df5.tail(1500) if len(df5) > 1500 else df5,
                df3=df3, symbol=symbol, disp_threshold=disp_threshold,
                min_score=min_score, min_rr=min_rr,
                allowed_sessions=allowed_sessions, df_m15=df_m15, df_h4=df_h4, df_d1=df_d1,
            )

        strat.evaluate_mtf_smc_setup = _eval_m15
    else:
        orig_eval = strat.evaluate_mtf_smc_setup
        strat.evaluate_mtf_smc_setup = lambda df15, df5, df3, symbol="EURUSD", disp_threshold=0.8, min_score=11, min_rr=3.0, allowed_sessions=None, df_m15=None, df_h4=None, df_d1=None: orig_eval(
            df15=df15, df5=df5.tail(1500) if len(df5) > 1500 else df5, df3=df3,
            symbol=symbol, disp_threshold=disp_threshold, min_score=min_score, min_rr=min_rr,
            allowed_sessions=allowed_sessions, df_m15=df_m15, df_h4=df_h4, df_d1=df_d1,
        )

    res = run_mtf_smc_backtest(
        df15=_slice_ctx(h1, s_dt, e_dt, 90, 2),
        df5=_slice_ctx(m5, s_dt, e_dt, 10, 2),
        df3=_slice_ctx(m3, s_dt, e_dt, 5, 3),
        symbol=sym, start_date=s_dt, end_date=e_dt,
        min_score=11, min_rr=3.0,
        allowed_sessions=["Asian", "London", "New York"],
        apply_daily_protection=True,
        max_daily_trades=20, max_daily_loss_r=10.0, max_consec_losses=2,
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
            "is_asian_fade": "Asian Range Fade" in str(t.get("setup_class", "")),
            "m15_loc": str(t.get("m15_location", "")),
            "liq_type": str(t.get("liquidity_type", "")),
            "d1_adx": float(adx) if adx is not None else -1.0,
            "r": r_val, "adj_r": r_val - spr_r, "win": r_val > 0,
        })
    return out


def main():
    mode = sys.argv[1]
    pairs = ["EURGBP", "EURUSD", "GBPUSD", "USDCAD"]
    t0 = time.time()
    jobs = [(sym, mode, m, s_dt, e_dt) for sym in pairs for (m, s_dt, e_dt) in MONTHS]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_run_job, jobs):
            rows.extend(res)
    df = pd.DataFrame(rows)
    out_p = OUT_DIR / f"fast4_{mode}.parquet"
    df.to_parquet(out_p, index=False)
    print(f"DONE {mode} ({len(df)} rows) in {time.time()-t0:.1f}s", flush=True)
    for tier in ["U6_SNIPER", "U1_STANDARD"]:
        s = df[df["tier"] == tier]
        w = int(s["win"].sum()) if len(s) else 0
        print(f"  {tier:12s}: {len(s):3d}T ({w:3d}W, {w/len(s)*100 if len(s) else 0:5.1f}%) Adj={s['adj_r'].sum() if len(s) else 0:+7.2f}R")


if __name__ == "__main__":
    main()

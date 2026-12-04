import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app.analysis.smc.mtf_strategy as strat
from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest, compute_closed_d1_adx

SNIPER_CACHE = Path(__file__).resolve().parent / "sniper_cache"
STEP2_CACHE = Path(__file__).resolve().parent / "step2_cache"
OUT_DIR = Path(__file__).resolve().parent / "u1_lab"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLEAN_PAIRS = ["EURUSD", "GBPUSD", "USDCHF", "EURJPY", "USDCAD", "EURCHF", "EURGBP"]
MONTHS = [
    ("2026-05", "2026-05-01", "2026-05-30"),
    ("2026-06", "2026-06-01", "2026-06-30"),
    ("2026-07", "2026-07-01", "2026-07-30"),
    ("2026-08", "2026-08-01", "2026-08-30"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-10", "2026-10-01", "2026-10-30"),
    ("2026-11", "2026-11-01", "2026-11-30"),
]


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


strat.find_swings = _fast_swings
_orig = strat.evaluate_mtf_smc_setup
strat.evaluate_mtf_smc_setup = lambda df15, df5, df3, symbol="EURUSD", disp_threshold=0.8, min_score=11, min_rr=3.0, allowed_sessions=None, df_m15=None, df_h4=None, df_d1=None: _orig(
    df15=df15,
    df5=df5.tail(1500) if len(df5) > 1500 else df5,
    df3=df3,
    symbol=symbol, disp_threshold=disp_threshold,
    min_score=min_score, min_rr=min_rr,
    allowed_sessions=allowed_sessions,
    df_m15=df_m15, df_h4=df_h4, df_d1=df_d1,
)


def _load_pair(sym: str):
    cache = SNIPER_CACHE if (SNIPER_CACHE / f"{sym}_M5.parquet").exists() else STEP2_CACHE
    return [
        pd.read_parquet(cache / f"{sym}_{tf}.parquet").sort_values("time").reset_index(drop=True)
        for tf in ("D1", "H4", "H1", "M15", "M5", "M3")
    ]


def _slice_ctx(df, s_dt, e_dt, ctx_days):
    f = datetime.strptime(s_dt, "%Y-%m-%d") - timedelta(days=ctx_days)
    t = datetime.strptime(e_dt, "%Y-%m-%d") + timedelta(days=1)
    return df[(df["time"] >= f) & (df["time"] <= t)].copy().reset_index(drop=True)


def _sim_rr(df3, signal_ts, direction, entry, sl, rr_target, pip_size, spread_pips):
    tp = entry + rr_target * abs(entry - sl) if direction == "BUY" else entry - rr_target * abs(entry - sl)
    sub = df3[df3["time"] > signal_ts].head(400)
    fill_tol = 1.5 * pip_size
    is_filled = True  # trade already entered in base run; re-check TP/SL cleanly from signal_ts
    is_filled = False
    for _, row in sub.iterrows():
        h, l, t = float(row["high"]), float(row["low"]), row["time"]
        if not is_filled:
            if (pd.to_datetime(t) - pd.to_datetime(signal_ts)).total_seconds() > 6 * 3600:
                return None
            if direction == "BUY":
                if h >= tp and l > (entry + fill_tol):
                    return None
                if l <= (entry + fill_tol):
                    is_filled = True
                else:
                    continue
            else:
                if l <= tp and h < (entry - fill_tol):
                    return None
                if h >= (entry - fill_tol):
                    is_filled = True
                else:
                    continue
        if direction == "SELL":
            if h >= sl:
                return -1.0
            if l <= tp:
                return rr_target
        else:
            if l <= sl:
                return -1.0
            if h >= tp:
                return rr_target
    return None


target_syms = [sys.argv[1].upper()] if len(sys.argv) > 1 else CLEAN_PAIRS
for sym in target_syms:
    t0 = time.time()
    d1, h4, h1, m15, m5, m3 = _load_pair(sym)
    pip_size = 0.01 if "JPY" in sym else 0.0001
    rows = []
    for label, s_dt, e_dt in MONTHS:
        res = run_mtf_smc_backtest(
            df15=_slice_ctx(h1, s_dt, e_dt, 120),
            df5=_slice_ctx(m5, s_dt, e_dt, 30),
            df3=_slice_ctx(m3, s_dt, e_dt, 20),
            symbol=sym, start_date=s_dt, end_date=e_dt,
            min_score=11, min_rr=3.0,
            allowed_sessions=["Asian", "London", "New York"],
            apply_daily_protection=True,
            max_daily_trades=10, max_daily_loss_r=5.0, max_consec_losses=2,
            df_m15=_slice_ctx(m15, s_dt, e_dt, 60),
            df_h4=_slice_ctx(h4, s_dt, e_dt, 60),
            df_d1=_slice_ctx(d1, s_dt, e_dt, 90),
        )
        m3_ctx = _slice_ctx(m3, s_dt, e_dt, 20)
        for t in res["all_trades"]:
            sig_ts = pd.Timestamp(t["timestamp"])
            adx = compute_closed_d1_adx(d1, sig_ts)
            spr_r = float(t["spread_pips"]) / float(t["risk_pips"]) if float(t["risk_pips"]) > 0 else 0.0
            r_curr = float(t["r_multiple"])
            r_20 = _sim_rr(
                m3_ctx, sig_ts, t["direction"],
                float(t["entry"]), float(t["stop_loss"]),
                2.0, pip_size, float(t["spread_pips"]),
            )
            if r_20 is None:
                r_20 = r_curr
            rows.append({
                "sym": sym,
                "month": label,
                "tier": t["strategy_tier"],
                "session": t.get("session", ""),
                "is_asian_fade": "Asian Range Fade" in str(t.get("setup_class", "")),
                "d1_adx": float(adx) if adx is not None else -1.0,
                "win_curr": t["result"] == "WIN",
                "r_curr": r_curr,
                "adj_curr": r_curr - spr_r,
                "win_20": r_20 > 0,
                "r_20": float(r_20),
                "adj_20": float(r_20) - spr_r,
            })
        u1m = [x for x in rows if x["month"] == label and x["tier"] == "U1_STANDARD"]
        print(f"  {sym} {label}: U1={len(u1m)}T ({sum(x['win_curr'] for x in u1m)}W) ({time.time()-t0:.1f}s)", flush=True)
    df_out = pd.DataFrame(rows)
    df_out.to_parquet(OUT_DIR / f"{sym}.parquet", index=False)
    print(f"DONE {sym} ({time.time()-t0:.1f}s) -> saved {len(df_out)} rows", flush=True)

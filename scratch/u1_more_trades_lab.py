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

# Allow wider sessions & unblock NY for raw signal collection so we can slice hours/scores/RR cleanly
strat.ALLOWED_SESSIONS = {
    "Asian":    (0, 6),    # 00-06 UTC (incl. 04-05 late Asian)
    "London":   (6, 12),   # 06-12 UTC (incl. 06 Frankfurt & 11 Pre-NY)
    "New York": (12, 17),  # 12-17 UTC (incl. 12 Judas & 13-16 Clean NY)
}
strat.U1_BLOCKED_SESSIONS = set()  # collect all sessions to evaluate hour-by-hour

CACHE = Path(__file__).resolve().parent / "step2_cache"
OUT_DIR = Path(__file__).resolve().parent / "u1_more_lab"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
# Override dynamic min_score inside evaluate_mtf_smc_setup? We pass min_score=9,
# note lines 1397-1404 clamp non-majors to max(min_score, 12) in original code,
# so let's record everything down to score=10 by temporarily setting min_score=10 cleanly if needed,
# OR keep exact score thresholds and check score >= 10 via monkeypatch on calculate_a_plus_score?
# Even simpler: run with min_score=10 on majors, and check exact rules! Wait: we want to test score=10/11 on ALL pairs!
# Let's temporarily relax only the pair score clamp? No — check how many trades are added if all pairs allow score>=10 vs 11!
strat.evaluate_mtf_smc_setup = lambda df15, df5, df3, symbol="EURUSD", disp_threshold=0.8, min_score=10, min_rr=2.0, allowed_sessions=None, df_m15=None, df_h4=None, df_d1=None: _orig(
    df15=df15,
    df5=df5.tail(1500) if len(df5) > 1500 else df5,
    df3=df3,
    symbol=symbol, disp_threshold=disp_threshold,
    min_score=min_score, min_rr=min_rr,
    allowed_sessions=allowed_sessions,
    df_m15=df_m15, df_h4=df_h4, df_d1=df_d1,
)


def _slice_ctx(df, s_dt, e_dt, back_days, fwd_days=2):
    f = datetime.strptime(s_dt, "%Y-%m-%d") - timedelta(days=back_days)
    t = datetime.strptime(e_dt, "%Y-%m-%d") + timedelta(days=fwd_days)
    return df[(df["time"] >= f) & (df["time"] <= t)].copy().reset_index(drop=True)


def _sim_rr(df3, signal_ts, direction, entry, sl, rr_target, pip_size):
    tp = entry + rr_target * abs(entry - sl) if direction == "BUY" else entry - rr_target * abs(entry - sl)
    sub = df3[df3["time"] > signal_ts].head(400)
    fill_tol = 1.5 * pip_size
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


sym = sys.argv[1].upper()
t0 = time.time()
d1, h4, h1, m15, m5, m3 = [
    pd.read_parquet(CACHE / f"{sym}_{tf}.parquet").sort_values("time").reset_index(drop=True)
    for tf in ("D1", "H4", "H1", "M15", "M5", "M3")
]
pip_size = 0.01 if "JPY" in sym else 0.0001
rows = []
for label, s_dt, e_dt in MONTHS:
    res = run_mtf_smc_backtest(
        df15=_slice_ctx(h1, s_dt, e_dt, 90, 2),
        df5=_slice_ctx(m5, s_dt, e_dt, 10, 2),
        df3=_slice_ctx(m3, s_dt, e_dt, 5, 3),
        symbol=sym, start_date=s_dt, end_date=e_dt,
        min_score=10, min_rr=2.0,
        allowed_sessions=["Asian", "London", "New York"],
        apply_daily_protection=True,
        max_daily_trades=10, max_daily_loss_r=5.0, max_consec_losses=2,
        df_m15=_slice_ctx(m15, s_dt, e_dt, 45, 2),
        df_h4=_slice_ctx(h4, s_dt, e_dt, 55, 2),
        df_d1=_slice_ctx(d1, s_dt, e_dt, 90, 2),
    )
    m3_ctx = _slice_ctx(m3, s_dt, e_dt, 5, 3)
    for t in res["all_trades"]:
        sig_ts = pd.Timestamp(t["timestamp"])
        adx = compute_closed_d1_adx(d1, sig_ts)
        spr_r = float(t["spread_pips"]) / float(t["risk_pips"]) if float(t["risk_pips"]) > 0 else 0.0
        r_20 = float(t["r_multiple"])
        r_15 = _sim_rr(m3_ctx, sig_ts, t["direction"], float(t["entry"]), float(t["stop_loss"]), 1.5, pip_size)
        r_18 = _sim_rr(m3_ctx, sig_ts, t["direction"], float(t["entry"]), float(t["stop_loss"]), 1.8, pip_size)
        if r_15 is None:
            r_15 = r_20 if r_20 < 0 else 1.5
        if r_18 is None:
            r_18 = r_20 if r_20 < 0 else 1.8
        rows.append({
            "sym": sym,
            "month": label,
            "tier": t["strategy_tier"],
            "session": t.get("session", ""),
            "hour": sig_ts.hour,
            "score": int(t.get("score", 0)),
            "is_asian_fade": "Asian Range Fade" in str(t.get("setup_class", "")),
            "d1_adx": float(adx) if adx is not None else -1.0,
            "r_20": r_20, "adj_20": r_20 - spr_r, "win_20": r_20 > 0,
            "r_18": float(r_18), "adj_18": float(r_18) - spr_r, "win_18": float(r_18) > 0,
            "r_15": float(r_15), "adj_15": float(r_15) - spr_r, "win_15": float(r_15) > 0,
        })
    u1m = [x for x in rows if x["month"] == label and x["tier"] == "U1_STANDARD"]
    print(f"  {sym} {label}: U1={len(u1m)}T ({sum(x['win_20'] for x in u1m)}W) ({time.time()-t0:.1f}s)", flush=True)

pd.DataFrame(rows).to_parquet(OUT_DIR / f"{sym}.parquet", index=False)
print(f"DONE {sym} ({time.time()-t0:.1f}s) -> {len(rows)} rows", flush=True)

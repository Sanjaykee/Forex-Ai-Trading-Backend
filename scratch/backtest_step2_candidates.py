import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import app.analysis.smc.mtf_strategy as strat
from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest

CANDIDATES = ["USDCAD", "NZDUSD", "EURCHF", "CHFJPY", "EURAUD", "EURCAD"]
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


strat.SNIPER_PAIRS = set(CANDIDATES)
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

CACHE = Path(__file__).resolve().parent / "step2_cache"


def _slice_ctx(df, s_dt, e_dt, ctx_days):
    f = datetime.strptime(s_dt, "%Y-%m-%d") - timedelta(days=ctx_days)
    t = datetime.strptime(e_dt, "%Y-%m-%d") + timedelta(days=1)
    return df[(df["time"] >= f) & (df["time"] <= t)].copy().reset_index(drop=True)


target_syms = [sys.argv[1].upper()] if len(sys.argv) > 1 else CANDIDATES
for sym in target_syms:
    t0 = time.time()
    d1, h4, h1, m15, m5, m3 = [
        pd.read_parquet(CACHE / f"{sym}_{tf}.parquet").sort_values("time").reset_index(drop=True)
        for tf in ("D1", "H4", "H1", "M15", "M5", "M3")
    ]
    sym_rows = []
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
        m_u6 = [t for t in res["all_trades"] if t["strategy_tier"] == "U6_SNIPER"]
        mw = sum(1 for t in m_u6 if t["result"] == "WIN")
        m_gross = sum(float(t["r_multiple"]) * float(t.get("risk_multiplier", 1.0)) for t in m_u6)
        print(f"  {sym} {label}: U6={len(m_u6)}T ({mw}W/{len(m_u6)-mw}L, ${m_gross:+.2f}) ({time.time()-t0:.1f}s)", flush=True)
        for t in res["all_trades"]:
            mult = float(t.get("risk_multiplier", 1.0))
            spr_r = float(t["spread_pips"]) / float(t["risk_pips"]) if float(t["risk_pips"]) > 0 else 0.0
            sym_rows.append({
                "sym": sym,
                "month": label,
                "tier": t["strategy_tier"],
                "win": t["result"] == "WIN",
                "r_gross": float(t["r_multiple"]) * mult,
                "r_adj": (float(t["r_multiple"]) - spr_r) * mult,
            })
    df_s = pd.DataFrame(sym_rows)
    u6 = df_s[df_s["tier"] == "U6_SNIPER"] if not df_s.empty else df_s
    n = len(u6)
    w = int(u6["win"].sum()) if n else 0
    u1 = df_s[df_s["tier"] == "U1_STANDARD"] if not df_s.empty else df_s
    u1_n = len(u1)
    u1_w = int(u1["win"].sum()) if u1_n else 0
    print(
        f"DONE {sym:6s} ({time.time()-t0:.1f}s) | U6: {n}T ({w}W/{n-w}L, {(w/n*100 if n else 0):.1f}%) Gross=${(u6['r_gross'].sum() if n else 0):+.2f} Adj=${(u6['r_adj'].sum() if n else 0):+.2f} | U1: {u1_n}T ({u1_w}W/{u1_n-u1_w}L, {(u1_w/u1_n*100 if u1_n else 0):.1f}%) Gross=${(u1['r_gross'].sum() if u1_n else 0):+.2f}",
        flush=True,
    )

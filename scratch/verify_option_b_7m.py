import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app.analysis.smc.mtf_strategy as strat
from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest
from app.signals.scanner import PAIRS

def fast_find_swings(highs, lows, n=2):
    L = len(highs)
    if L <= 2 * n:
        return [], []
    w = 2 * n + 1
    hw = np.lib.stride_tricks.sliding_window_view(highs, w)
    lw = np.lib.stride_tricks.sliding_window_view(lows, w)
    h_idx = np.flatnonzero(highs[n:L - n] == hw.max(axis=1)) + n
    l_idx = np.flatnonzero(lows[n:L - n] == lw.min(axis=1)) + n
    return [(int(i), float(highs[i])) for i in h_idx], [(int(i), float(lows[i])) for i in l_idx]

strat.find_swings = fast_find_swings
_orig_eval = strat.evaluate_mtf_smc_setup
def fast_eval(df15, df5, df3, symbol="EURUSD", disp_threshold=0.8, min_score=11, min_rr=3.0, allowed_sessions=None, df_m15=None, df_h4=None, df_d1=None):
    return _orig_eval(
        df15=df15,
        df5=df5.tail(1500) if len(df5) > 1500 else df5,
        df3=df3,
        symbol=symbol, disp_threshold=disp_threshold,
        min_score=min_score, min_rr=min_rr,
        allowed_sessions=allowed_sessions,
        df_m15=df_m15,
        df_h4=df_h4,
        df_d1=df_d1,
    )
strat.evaluate_mtf_smc_setup = fast_eval

CACHE = Path(__file__).resolve().parent / "all_pairs_cache"
months = [
    ("2026-05", "2026-05-01", "2026-05-30"),
    ("2026-06", "2026-06-01", "2026-06-30"),
    ("2026-07", "2026-07-01", "2026-07-30"),
    ("2026-08", "2026-08-01", "2026-08-30"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-10", "2026-10-01", "2026-10-30"),
    ("2026-11", "2026-11-01", "2026-11-27"),
]

def slice_ctx(df, s_dt, e_dt, ctx_days):
    f = datetime.strptime(s_dt, "%Y-%m-%d") - timedelta(days=ctx_days)
    t = datetime.strptime(e_dt, "%Y-%m-%d") + timedelta(days=1)
    return df[(df["time"] >= f) & (df["time"] <= t)].copy().reset_index(drop=True)

all_trades = []
t_start = time.time()
for sym in PAIRS:
    d1  = pd.read_parquet(CACHE / f"{sym}_D1.parquet").sort_values("time").reset_index(drop=True)
    h4  = pd.read_parquet(CACHE / f"{sym}_H4.parquet").sort_values("time").reset_index(drop=True)
    h1  = pd.read_parquet(CACHE / f"{sym}_H1.parquet").sort_values("time").reset_index(drop=True)
    m15 = pd.read_parquet(CACHE / f"{sym}_M15.parquet").sort_values("time").reset_index(drop=True)
    m5  = pd.read_parquet(CACHE / f"{sym}_M5.parquet").sort_values("time").reset_index(drop=True)
    m3  = pd.read_parquet(CACHE / f"{sym}_M3.parquet").sort_values("time").reset_index(drop=True)
    sym_w, sym_l, sym_adj = 0, 0, 0.0
    for label, s_dt, e_dt in months:
        res = run_mtf_smc_backtest(
            df15=slice_ctx(h1, s_dt, e_dt, 120),
            df5=slice_ctx(m5, s_dt, e_dt, 30),
            df3=slice_ctx(m3, s_dt, e_dt, 20),
            symbol=sym, start_date=s_dt, end_date=e_dt,
            min_score=11, min_rr=3.0,
            allowed_sessions=["Asian", "London", "New York"],
            apply_daily_protection=True,
            max_daily_trades=10, max_daily_loss_r=5.0, max_consec_losses=2,
            df_m15=slice_ctx(m15, s_dt, e_dt, 60),
            df_h4=slice_ctx(h4, s_dt, e_dt, 60),
            df_d1=slice_ctx(d1, s_dt, e_dt, 90),
        )
        for t in res["all_trades"]:
            mult = float(t.get("risk_multiplier", 1.0))
            spread_r = float(t["spread_pips"]) / float(t["risk_pips"]) if float(t["risk_pips"]) > 0 else 0.0
            adj_usd = (float(t["r_multiple"]) - spread_r) * mult
            all_trades.append({
                "pair": sym, "month": label, "res": t["result"],
                "tier": t["strategy_tier"], "mult": mult,
                "r": float(t["r_multiple"]), "adj_usd": adj_usd,
            })
            if t["result"] == "WIN": sym_w += 1
            else: sym_l += 1
            sym_adj += adj_usd
    tot = sym_w + sym_l
    print(f"  {sym}: {tot:3d}T ({sym_w:2d}W/{sym_l:2d}L, {(sym_w/tot*100 if tot else 0):5.1f}%) SpreadAdj=${sym_adj:+7.2f}", flush=True)

df = pd.DataFrame(all_trades)
print(f"\n=== OPTION B VERIFIED 7-MONTH SUMMARY ({time.time()-t_start:.1f}s) ===", flush=True)
w = int((df["res"] == "WIN").sum())
l = int((df["res"] == "LOSS").sum())
print(f"Total: {len(df)}T ({w}W/{l}L, {w/len(df)*100:.1f}%) SpreadAdj=${df['adj_usd'].sum():+.2f}", flush=True)
for tier, g in df.groupby("tier"):
    tw = int((g["res"] == "WIN").sum())
    print(f"  {tier:12s}: {len(g):3d}T ({tw:3d}W/{len(g)-tw:3d}L, {tw/len(g)*100:5.1f}%) SpreadAdj=${g['adj_usd'].sum():+7.2f}", flush=True)
print("Monthly:", flush=True)
for m, g in df.groupby("month"):
    mw = int((g["res"] == "WIN").sum())
    print(f"  {m}: {len(g):3d}T ({mw:2d}W/{len(g)-mw:2d}L, {mw/len(g)*100:5.1f}%) SpreadAdj=${g['adj_usd'].sum():+7.2f}", flush=True)

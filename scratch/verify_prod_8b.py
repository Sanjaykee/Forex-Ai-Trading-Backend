import concurrent.futures
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path(__file__).resolve().parent / "step2_cache"

MONTHS = [
    ("2026-05", "2026-05-01", "2026-05-30"),
    ("2026-06", "2026-06-01", "2026-06-30"),
    ("2026-07", "2026-07-01", "2026-07-30"),
    ("2026-08", "2026-08-01", "2026-08-30"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-10", "2026-10-01", "2026-10-30"),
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
    sym, label, s_dt, e_dt = args
    sys.path.insert(0, str(ROOT))
    import app.analysis.smc.mtf_strategy as strat
    from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest

    strat.find_swings = _fast_swings

    d1, h4, h1, m15, m5, m3 = [
        pd.read_parquet(CACHE / f"{sym}_{tf}.parquet").sort_values("time").reset_index(drop=True)
        for tf in ("D1", "H4", "H1", "M15", "M5", "M3")
    ]
    res = run_mtf_smc_backtest(
        df15=_slice_ctx(h1, s_dt, e_dt, 90, 2),
        df5=_slice_ctx(m5, s_dt, e_dt, 10, 2),
        df3=_slice_ctx(m3, s_dt, e_dt, 5, 3),
        symbol=sym, start_date=s_dt, end_date=e_dt,
        min_score=11, min_rr=3.0,
        allowed_sessions=["Asian", "London", "New York"],
        apply_daily_protection=True,
        max_daily_trades=10, max_daily_loss_r=5.0, max_consec_losses=2,
        df_m15=_slice_ctx(m15, s_dt, e_dt, 45, 2),
        df_h4=_slice_ctx(h4, s_dt, e_dt, 55, 2),
        df_d1=_slice_ctx(d1, s_dt, e_dt, 90, 2),
    )

    out = []
    for t in res["all_trades"]:
        spr_r = float(t["spread_pips"]) / float(t["risk_pips"]) if float(t["risk_pips"]) > 0 else 0.0
        r_val = float(t["r_multiple"])
        out.append({
            "sym": sym,
            "month": label,
            "tier": t["strategy_tier"],
            "session": t.get("session", ""),
            "r": r_val,
            "adj_r": r_val - spr_r,
            "win": r_val > 0,
        })
    return out


def main():
    sys.path.insert(0, str(ROOT))
    from app.signals.scanner import PAIRS
    t0 = time.time()
    jobs = [(sym, m, s_dt, e_dt) for sym in PAIRS for (m, s_dt, e_dt) in MONTHS]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_run_job, jobs):
            rows.extend(res)
    df = pd.DataFrame(rows)
    df.to_parquet(Path(__file__).resolve().parent / "u1_more_lab_2r" / "prod_8b_verify.parquet", index=False)
    print(f"VERIFIED PROD #8b ({len(PAIRS)} pairs, May-Nov 2026) in {time.time()-t0:.1f}s")
    for label, sub in [
        ("PORTFOLIO TOTAL", df),
        ("U1_STANDARD (1:2.0R)", df[df["tier"] == "U1_STANDARD"]),
        ("U6_SNIPER (1:2.5R)", df[df["tier"] == "U6_SNIPER"]),
    ]:
        t = len(sub)
        w = int(sub["win"].sum()) if t else 0
        print(f"  {label:22s}: {t:3d}T ({w:3d}W/{t-w:3d}L, {w/t*100 if t else 0:5.1f}%) Gross={sub['r'].sum():+7.2f}R Adj={sub['adj_r'].sum():+7.2f}R")

    print("\n--- U1 MONTHLY ---")
    u1 = df[df["tier"] == "U1_STANDARD"]
    for m in sorted(u1["month"].unique()):
        s = u1[u1["month"] == m]
        w = int(s["win"].sum())
        print(f"  {m}: {len(s):2d}T ({w:2d}W/{len(s)-w:2d}L, {w/len(s)*100:5.1f}%) Adj={s['adj_r'].sum():+6.2f}R")


if __name__ == "__main__":
    main()

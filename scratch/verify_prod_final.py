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
sys.path.insert(0, str(ROOT))

ALL20 = [
    "EURUSD", "GBPUSD", "USDCHF", "USDCAD", "EURJPY", "EURCHF", "EURCAD", "EURAUD",
    "USDJPY", "NZDUSD", "AUDCAD", "AUDCHF", "GBPJPY", "CADCHF", "EURNZD", "GBPAUD",
]

MONTHS_9 = [
    ("2026-04", "2026-04-01", "2026-04-30"),
    ("2026-05", "2026-05-01", "2026-05-30"),
    ("2026-06", "2026-06-01", "2026-06-30"),
    ("2026-07", "2026-07-01", "2026-07-30"),
    ("2026-08", "2026-08-01", "2026-08-30"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-10", "2026-10-01", "2026-10-30"),
    ("2026-11", "2026-11-01", "2026-11-30"),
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


def _run_pair_month(args):
    sym, label, s_dt, e_dt = args
    sys.path.insert(0, str(ROOT))
    import app.analysis.smc.mtf_strategy as strat
    from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest

    orig_swings = strat.find_swings
    orig_adx = strat.compute_closed_d1_adx
    orig_eval = strat.evaluate_mtf_smc_setup
    try:
        strat.find_swings = _fast_swings
        _adx_cache = {}
        def _fast_adx(df_d1, t_ref):
            key = pd.Timestamp(t_ref).date()
            if key not in _adx_cache:
                _adx_cache[key] = orig_adx(df_d1, t_ref)
            return _adx_cache[key]
        strat.compute_closed_d1_adx = _fast_adx

        d1, h4, h1, m15, m5, m3 = [_load_tf(sym, tf) for tf in ("D1", "H4", "H1", "M15", "M5", "M3")]
        h1_c = _slice_ctx(h1, s_dt, e_dt, 90, 2)
        m5_c = _slice_ctx(m5, s_dt, e_dt, 10, 2)
        m3_c = _slice_ctx(m3, s_dt, e_dt, 5, 3)
        m15_c = _slice_ctx(m15, s_dt, e_dt, 45, 2)
        h4_c = _slice_ctx(h4, s_dt, e_dt, 55, 2)
        d1_c = _slice_ctx(d1, s_dt, e_dt, 90, 2)

        m15_ns = m15_c["time"].values.astype("datetime64[ns]").astype(np.int64)
        m3_ns = m3_c["time"].values.astype("datetime64[ns]").astype(np.int64)
        h1_ns = h1_c["time"].values.astype("datetime64[ns]").astype(np.int64)
        h4_ns = h4_c["time"].values.astype("datetime64[ns]").astype(np.int64)
        m5_ns = m5_c["time"].values.astype("datetime64[ns]").astype(np.int64)

        def _fast_eval(df15, df5, df3, symbol="EURUSD", disp_threshold=0.8, min_score=11, min_rr=3.0, allowed_sessions=None, df_m15=None, df_h4=None, df_d1=None):
            t_ns = pd.Timestamp(df5.iloc[-1]["time"]).to_datetime64().astype("datetime64[ns]").astype(np.int64)
            i1 = int(np.searchsorted(h1_ns, t_ns, side="right"))
            i15 = int(np.searchsorted(m15_ns, t_ns, side="right"))
            i3 = int(np.searchsorted(m3_ns, t_ns, side="right"))
            i4 = int(np.searchsorted(h4_ns, t_ns, side="right"))
            i5 = int(np.searchsorted(m5_ns, t_ns, side="right"))
            return orig_eval(
                df15=h1_c.iloc[max(0, i1 - 500) : i1],
                df5=m5_c.iloc[max(0, i5 - 500) : i5],
                df3=m3_c.iloc[max(0, i3 - 400) : i3],
                symbol=symbol, disp_threshold=disp_threshold, min_score=min_score, min_rr=min_rr,
                allowed_sessions=allowed_sessions,
                df_m15=m15_c.iloc[max(0, i15 - 200) : i15],
                df_h4=h4_c.iloc[max(0, i4 - 200) : i4],
                df_d1=d1_c,
            )
        strat.evaluate_mtf_smc_setup = _fast_eval

        res = run_mtf_smc_backtest(
            df15=h1_c, df5=m5_c, df3=m3_c,
            symbol=sym, start_date=s_dt, end_date=e_dt,
            min_score=11, min_rr=3.0,
            allowed_sessions=["Asian", "London", "New York"],
            apply_daily_protection=True,
            max_daily_trades=20, max_daily_loss_r=10.0, max_consec_losses=2,
            df_m15=m15_c, df_h4=h4_c, df_d1=d1_c,
        )
    finally:
        strat.find_swings = orig_swings
        strat.compute_closed_d1_adx = orig_adx
        strat.evaluate_mtf_smc_setup = orig_eval

    out = []
    for t in res["all_trades"]:
        spr_r = float(t["spread_pips"]) / float(t["risk_pips"]) if float(t["risk_pips"]) > 0 else 0.0
        r_val = float(t["r_multiple"])
        out.append({
            "sym": sym, "month": label, "tier": t["strategy_tier"],
            "session": t.get("session", ""), "dir": t.get("direction", ""),
            "liq_type": str(t.get("liquidity_type", "")),
            "ts": str(t["timestamp_ist"]),
            "r": r_val, "adj_r": r_val - spr_r, "win": r_val > 0,
        })
    return out


def main():
    t_all = time.time()
    sel = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    months = [m for m in MONTHS_9 if (not sel or m[0] in sel)]
    all_rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for m, s_dt, e_dt in months:
            tm = time.time()
            jobs = [(sym, m, s_dt, e_dt) for sym in ALL20]
            m_rows = []
            for r in ex.map(_run_pair_month, jobs):
                m_rows.extend(r)
            all_rows.extend(m_rows)
            mdf = pd.DataFrame(m_rows)
            mdf.to_pickle(OUT_DIR / f"core3_20p_{m}.pkl")
            if len(mdf):
                w = int(mdf["win"].sum())
                tiers = []
                for tr in ["U6_SNIPER", "U1_STANDARD", "U7_RAID_RSI", "U8_FAIL_SWING"]:
                    s = mdf[mdf["tier"] == tr]
                    if len(s):
                        tiers.append(f"{tr[:2]}:{len(s)}T/{s['win'].mean()*100:.0f}%/{s['adj_r'].sum():+.1f}R")
                print(f"[{m}] ALL: {len(mdf):3d}T ({w:3d}W, {w/len(mdf)*100:5.1f}%) Gross={mdf['r'].sum():+6.1f}R Adj={mdf['adj_r'].sum():+6.1f}R ({time.time()-tm:.0f}s) | " + " | ".join(tiers), flush=True)
            else:
                print(f"[{m}] 0 trades ({time.time()-tm:.0f}s)", flush=True)

    # Combine all available core3_20p_*.pkl files for complete 9M summary
    parts = [pd.read_pickle(OUT_DIR / f"core3_20p_{m[0]}.pkl") for m in MONTHS_9 if (OUT_DIR / f"core3_20p_{m[0]}.pkl").exists()]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(all_rows)
    df.to_pickle(OUT_DIR / "core3_20p_9m.pkl")
    print(f"\n=== FINAL PRODUCTION ENGINE SUMMARY ({len(df)}T in {time.time()-t_all:.1f}s) ===", flush=True)
    for label, sub in [("OOS Apr 2026", df[df["month"] == "2026-04"]), ("IS May-Dec8", df[df["month"] >= "2026-05"]), ("ALL 9M (Apr-Dec8)", df)]:
        if not len(sub): continue
        w = int(sub["win"].sum())
        print(f"  {label:18s}: {len(sub):4d}T ({w:4d}W, {w/len(sub)*100:5.1f}%) Gross={sub['r'].sum():+7.2f}R Adj={sub['adj_r'].sum():+7.2f}R", flush=True)
    print("\n--- Per-Model Breakdown (May-Dec8) ---", flush=True)
    is_df = df[df["month"] >= "2026-05"]
    for tr in ["U6_SNIPER", "U1_STANDARD", "U7_RAID_RSI", "U8_FAIL_SWING"]:
        s = is_df[is_df["tier"] == tr]
        w = int(s["win"].sum()) if len(s) else 0
        print(f"  {tr:14s}: {len(s):4d}T ({w:4d}W, {w/len(s)*100 if len(s) else 0:5.1f}%) Gross={s['r'].sum():+7.2f}R Adj={s['adj_r'].sum():+7.2f}R", flush=True)


if __name__ == "__main__":
    main()

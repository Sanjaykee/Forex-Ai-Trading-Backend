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


def _run_one(args):
    sym, mode, label, s_dt, e_dt = args
    sys.path.insert(0, str(ROOT))
    import app.analysis.smc.mtf_strategy as strat
    from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest, compute_closed_d1_adx

    strat.ALLOWED_SESSIONS = {
        "Asian":    (0, 6),
        "London":   (6, 12),
        "New York": (12, 17),
    }
    strat.U1_BLOCKED_SESSIONS = set()
    strat.find_swings = _fast_swings

    if mode == "adx0":
        strat.U1_D1_ADX_MIN = 0.0
    elif mode == "no200":
        orig_bias = strat.get_m15_bias

        def no200(df):
            r = orig_bias(df)
            if r["bias"] == "RANGING" and df is not None and len(df) >= 50:
                c = df["close"].values.astype(float)
                ema50 = pd.Series(c).ewm(span=50, adjust=False).mean().values
                sh, sl = strat.find_swings(df["high"].values.astype(float), df["low"].values.astype(float), 2)
                if len(sh) >= 3 and len(sl) >= 3:
                    sh3, sl3 = sh[-3:], sl[-3:]
                    hh = sum(1 for i in range(1, len(sh3)) if sh3[i][1] > sh3[i - 1][1])
                    hl = sum(1 for i in range(1, len(sl3)) if sl3[i][1] > sl3[i - 1][1])
                    lh = sum(1 for i in range(1, len(sh3)) if sh3[i][1] < sh3[i - 1][1])
                    ll = sum(1 for i in range(1, len(sl3)) if sl3[i][1] < sl3[i - 1][1])
                    if ((hh >= 2 and hl >= 1) or c[-1] > sh3[-1][1]) and c[-1] > ema50[-1]:
                        return {**r, "bias": "BULLISH", "is_valid": True}
                    if ((lh >= 2 and ll >= 1) or c[-1] < sl3[-1][1]) and c[-1] < ema50[-1]:
                        return {**r, "bias": "BEARISH", "is_valid": True}
            return r

        strat.get_m15_bias = no200

    disp = 0.6 if mode == "disp06" else 0.8
    orig_eval = strat.evaluate_mtf_smc_setup
    strat.evaluate_mtf_smc_setup = lambda df15, df5, df3, symbol="EURUSD", disp_threshold=disp, min_score=10, min_rr=2.0, allowed_sessions=None, df_m15=None, df_h4=None, df_d1=None: orig_eval(
        df15=df15,
        df5=df5.tail(1500) if len(df5) > 1500 else df5,
        df3=df3,
        symbol=symbol, disp_threshold=disp,
        min_score=min_score, min_rr=min_rr,
        allowed_sessions=allowed_sessions,
        df_m15=df_m15, df_h4=df_h4, df_d1=df_d1,
    )

    d1, h4, h1, m15, m5, m3 = [
        pd.read_parquet(CACHE / f"{sym}_{tf}.parquet").sort_values("time").reset_index(drop=True)
        for tf in ("D1", "H4", "H1", "M15", "M5", "M3")
    ]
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

    out = []
    for t in res["all_trades"]:
        sig_ts = pd.Timestamp(t["timestamp"])
        adx = compute_closed_d1_adx(d1, sig_ts)
        spr_r = float(t["spread_pips"]) / float(t["risk_pips"]) if float(t["risk_pips"]) > 0 else 0.0
        r_20 = float(t["r_multiple"])
        out.append({
            "sym": sym,
            "mode": mode,
            "month": label,
            "tier": t["strategy_tier"],
            "session": t.get("session", ""),
            "hour": sig_ts.hour,
            "score": int(t.get("score", 0)),
            "is_asian_fade": "Asian Range Fade" in str(t.get("setup_class", "")),
            "setup_class": str(t.get("setup_class", "")),
            "d1_adx": float(adx) if adx is not None else -1.0,
            "r_20": r_20,
            "adj_20": r_20 - spr_r,
            "win_20": r_20 > 0,
        })
    return out


def main():
    mode = sys.argv[1]
    syms = [s.strip().upper() for s in sys.argv[2].split(",") if s.strip()]
    t0 = time.time()
    jobs = [(sym, mode, m, s_dt, e_dt) for sym in syms for (m, s_dt, e_dt) in MONTHS]
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=7) as ex:
        for res in ex.map(_run_one, jobs):
            rows.extend(res)
    df = pd.DataFrame(rows)
    tag = "_".join(syms) if len(syms) <= 3 else f"{len(syms)}pairs"
    out_path = OUT_DIR / f"{mode}_{tag}.parquet"
    df.to_parquet(out_path, index=False)
    print(f"DONE {mode} ({syms}) in {time.time()-t0:.1f}s -> {len(df)} rows -> {out_path}", flush=True)
    if not df.empty:
        for sym in syms:
            sub = df[(df["sym"] == sym) & (df["tier"] == "U1_STANDARD")]
            w = int(sub["win_20"].sum()) if len(sub) else 0
            print(f"  {sym} U1: {len(sub)}T ({w}W, {w/len(sub)*100 if len(sub) else 0:.1f}%) Adj={sub['adj_20'].sum() if len(sub) else 0:+.2f}R")


if __name__ == "__main__":
    main()

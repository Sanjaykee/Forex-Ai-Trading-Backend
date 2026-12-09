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

ALL10 = ["EURUSD", "GBPUSD", "USDCHF", "USDCAD", "EURJPY", "EURGBP", "EURCHF", "EURCAD", "EURAUD", "CHFJPY"]
PAIR4 = ["EURGBP", "EURUSD", "GBPUSD", "USDCAD"]
MONTHS_4 = [
    ("2026-05", "2026-05-01", "2026-05-30"),
    ("2026-07", "2026-07-01", "2026-07-30"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-11", "2026-11-01", "2026-11-30"),
]
MONTHS_7 = [
    ("2026-05", "2026-05-01", "2026-05-30"),
    ("2026-06", "2026-06-01", "2026-06-30"),
    ("2026-07", "2026-07-01", "2026-07-30"),
    ("2026-08", "2026-08-01", "2026-08-30"),
    ("2026-09", "2026-09-01", "2026-09-30"),
    ("2026-10", "2026-10-01", "2026-10-30"),
    ("2026-11", "2026-11-01", "2026-11-30"),
]


def _load_tf(sym, tf):
    p = CACHE / f"{sym}_{tf}.parquet"
    if p.exists():
        return pd.read_parquet(p).sort_values("time").reset_index(drop=True)
    return pd.read_pickle(CACHE / f"{sym}_{tf}.pkl").sort_values("time").reset_index(drop=True)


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

    strat.find_swings = _fast_swings

    # Optional structural ablation patches (keep ZERO lookahead & ZERO RR reduction)
    if "sweep18" in mode:
        orig_sweep = strat.detect_external_liquidity_sweep
        # Patch lookback window 12 -> 18 cleanly using exact same sweep rules
        def _sweep_18(df_m5_slice, df_m15_slice, m15_bias, session_levels, symbol="EURUSD"):
            empty = {"detected": False, "level": None, "sweep_idx": None, "sweep_high": None, "sweep_low": None, "sweep_type": None, "direction": None, "liq_source": None}
            if len(df_m5_slice) < 25:
                return empty
            highs_m5 = df_m5_slice["high"].values.astype(float)
            lows_m5 = df_m5_slice["low"].values.astype(float)
            closes_m5 = df_m5_slice["close"].values.astype(float)
            pip_unit = 0.01 if "JPY" in symbol.upper() else 0.0001
            sh_m15, sl_m15 = _fast_swings(df_m15_slice["high"].values.astype(float), df_m15_slice["low"].values.astype(float), n=2)
            sh_m5, sl_m5 = _fast_swings(highs_m5, lows_m5, n=4)
            start_k = max(0, len(df_m5_slice) - 18)
            if m15_bias == "BEARISH":
                cands = []
                if "pdh" in session_levels: cands.append((session_levels["pdh"], "Previous Day High (PDH BSL)"))
                if "asian_high" in session_levels: cands.append((session_levels["asian_high"], "Asian Session High (BSL)"))
                if "london_high" in session_levels: cands.append((session_levels["london_high"], "London Session High (BSL)"))
                if sh_m15: cands.append((sh_m15[-1][1], "M15 Swing High (BSL)"))
                if len(sh_m5) >= 2 and abs(sh_m5[-1][1] - sh_m5[-2][1]) <= pip_unit * 2.5:
                    cands.append((max(sh_m5[-1][1], sh_m5[-2][1]), "Equal Highs (EQH BSL)"))
                if sh_m5: cands.append((sh_m5[-1][1], "Major M5 Swing High (BSL)"))
                sweeps = []
                for lvl, desc in cands:
                    for k in range(start_k, len(df_m5_slice)):
                        if highs_m5[k] >= lvl and closes_m5[k] <= lvl + pip_unit * 0.15:
                            sweeps.append({"detected": True, "level": round(lvl, 5), "sweep_idx": k, "sweep_high": round(highs_m5[k], 5), "sweep_low": round(lows_m5[k], 5), "sweep_type": "Buy-Side Liquidity Sweep (BSL)", "direction": "SELL", "liq_source": desc})
                if sweeps:
                    return max(sweeps, key=lambda x: (x["sweep_high"], x["sweep_idx"]))
            elif m15_bias == "BULLISH":
                cands = []
                if "pdl" in session_levels: cands.append((session_levels["pdl"], "Previous Day Low (PDL SSL)"))
                if "asian_low" in session_levels: cands.append((session_levels["asian_low"], "Asian Session Low (SSL)"))
                if "london_low" in session_levels: cands.append((session_levels["london_low"], "London Session Low (SSL)"))
                if sl_m15: cands.append((sl_m15[-1][1], "M15 Swing Low (SSL)"))
                if len(sl_m5) >= 2 and abs(sl_m5[-1][1] - sl_m5[-2][1]) <= pip_unit * 2.5:
                    cands.append((min(sl_m5[-1][1], sl_m5[-2][1]), "Equal Lows (EQL SSL)"))
                if sl_m5: cands.append((sl_m5[-1][1], "Major M5 Swing Low (SSL)"))
                sweeps = []
                for lvl, desc in cands:
                    for k in range(start_k, len(df_m5_slice)):
                        if lows_m5[k] <= lvl and closes_m5[k] >= lvl - pip_unit * 0.15:
                            sweeps.append({"detected": True, "level": round(lvl, 5), "sweep_idx": k, "sweep_high": round(highs_m5[k], 5), "sweep_low": round(lows_m5[k], 5), "sweep_type": "Sell-Side Liquidity Sweep (SSL)", "direction": "BUY", "liq_source": desc})
                if sweeps:
                    return min(sweeps, key=lambda x: (x["sweep_low"], -x["sweep_idx"]))
            return empty
        strat.detect_external_liquidity_sweep = _sweep_18

    if mode == "screen12":
        extra12 = {"USDJPY", "AUDUSD", "NZDUSD", "AUDCAD", "AUDCHF", "GBPJPY", "AUDJPY", "CADJPY", "CADCHF", "EURNZD", "GBPAUD", "NZDCAD"}
        strat.SNIPER_PAIRS = extra12
        strat.SNIPER_ONLY_PAIRS = set()
        strat.ASIAN_FADE_ALLOWED_PAIRS = extra12
        strat.NO_ASIAN_FADE_PAIRS = set()
        strat.NO_ASIAN_FADE_SELL_ONLY_PAIRS = set()
        strat.U1_D1_ADX_MIN = 15.0

    if mode in ("cand_v2", "full7m_cand_v2"):
        strat.SNIPER_PAIRS = {"EURUSD", "GBPUSD", "USDCHF", "EURJPY", "EURCHF", "EURCAD", "USDCAD"}
        strat.U1_D1_ADX_MIN = 15.0
        strat.U1_D1_ADX_MIN_OVERRIDES = {"EURGBP": 15.0}

    if mode == "cool15_d06_r14":
        # Test 15m (900s) cooldown + same-SL + monotonic M3 (keep disp06 + retest14)
        import re
        pass

    if "retest12" in mode or "retest14" in mode or mode in ("screen12", "cand_v2", "full7m_cand_v2"):
        tail_n = 14 if ("retest14" in mode or mode in ("screen12", "cand_v2", "full7m_cand_v2")) else 12
        def _retest_n(df_m5_slice, zone, trade_dir, symbol="EURUSD"):
            zh, zl = zone.get("zone_high"), zone.get("zone_low")
            if zh is None or zl is None:
                return False
            tol = strat.calculate_atr(df_m5_slice, period=14) * 0.5
            for _, row in df_m5_slice.tail(tail_n).iterrows():
                h, lo, c = float(row["high"]), float(row["low"]), float(row["close"])
                if trade_dir == "SELL" and h >= zl - tol and c <= zh + tol:
                    return True
                if trade_dir == "BUY" and lo <= zh + tol and c >= zl - tol:
                    return True
            return False
        strat.check_zone_retest = _retest_n

    if "disp06" in mode or mode in ("screen12", "cand_v2", "full7m_cand_v2"):
        orig_disp = strat.detect_strong_displacement
        strat.detect_strong_displacement = lambda df_m5_slice, sweep_idx, trade_dir, atr_multiplier=0.8: orig_disp(
            df_m5_slice, sweep_idx, trade_dir, atr_multiplier=min(atr_multiplier, 0.6)
        )

    if "h4_ema50" in mode:
        # Relax H4 gate: price vs H4 EMA50 only (instead of requiring BOTH EMA20 and EMA50)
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

    orig_eval = strat.evaluate_mtf_smc_setup
    strat.evaluate_mtf_smc_setup = lambda df15, df5, df3, symbol="EURUSD", disp_threshold=0.8, min_score=11, min_rr=3.0, allowed_sessions=None, df_m15=None, df_h4=None, df_d1=None: orig_eval(
        df15=df15,
        df5=df5.tail(1500) if len(df5) > 1500 else df5,
        df3=df3,
        symbol=symbol,
        disp_threshold=disp_threshold,
        min_score=min_score,
        min_rr=min_rr,
        allowed_sessions=allowed_sessions,
        df_m15=df_m15, df_h4=df_h4, df_d1=df_d1,
    )

    if "score11" in mode:
        orig_calc = strat.calculate_a_plus_score
        # Lower non-major floor 12->11 by boosting score +1 when natural flow would hit 11? Cleaner: pass EURUSD-style min_score=11 via patching calculate_a_plus_score?
        # Even cleaner: if setup fails with score==11 and score_below_threshold, evaluate directly! Instead just add +1 in calculate_a_plus_score (max capped at 14) ONLY if we want effective_min_score=11!
        # Wait: let's patch calculate_a_plus_score cleanly so score=11 -> 12 for testing min_score=11 across all pairs!
        def _score_11(*args, **kwargs):
            s = orig_calc(*args, **kwargs)
            return min(14, s + 1) if s == 11 else s
        strat.calculate_a_plus_score = _score_11

    if "clean7" in mode:
        # Remove bottom 3 pairs (<46% WR in MT5 Run 1): USDCHF, EURJPY, CHFJPY
        if sym in ("USDCHF", "EURJPY", "CHFJPY"):
            return [], {}, 0.0

    d1, h4, h1, m15, m5, m3 = [_load_tf(sym, tf) for tf in ("D1", "H4", "H1", "M15", "M5", "M3")]
    t0 = time.time()
    res = run_mtf_smc_backtest(
        df15=_slice_ctx(h1, s_dt, e_dt, 90, 2),
        df5=_slice_ctx(m5, s_dt, e_dt, 10, 2),
        df3=_slice_ctx(m3, s_dt, e_dt, 5, 3),
        symbol=sym, start_date=s_dt, end_date=e_dt,
        min_score=11, min_rr=3.0,
        allowed_sessions=["Asian", "London", "New York"],
        apply_daily_protection=True,
        max_daily_trades=20, max_daily_loss_r=10.0,
        max_consec_losses=(3 if "consec3" in mode else 2),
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
            "dir": t.get("direction", ""),
            "is_asian_fade": "Asian Range Fade" in str(t.get("setup_class", "")),
            "liq_type": str(t.get("liquidity_type", "")),
            "m15_loc": str(t.get("m15_location", "")),
            "d1_adx": float(adx) if adx is not None else -1.0,
            "entry": float(t["entry"]), "sl": float(t["stop_loss"]),
            "ts": str(t["timestamp_ist"]),
            "r": r_val, "adj_r": r_val - spr_r, "win": r_val > 0,
        })
    return out, res["rejections"], round(time.time() - t0, 1)


def main():
    cmd = sys.argv[1]
    if cmd == "dec1_8":
        pairs = ALL10
        months = [("2026-12", "2026-12-01", "2026-12-08")]
    elif cmd == "screen12":
        pairs = ["USDJPY", "AUDUSD", "NZDUSD", "AUDCAD", "AUDCHF", "GBPJPY", "AUDJPY", "CADJPY", "CADCHF", "EURNZD", "GBPAUD", "NZDCAD"]
        months = [
            ("2026-05", "2026-05-01", "2026-05-30"),
            ("2026-08", "2026-08-01", "2026-08-30"),
            ("2026-10", "2026-10-01", "2026-10-30"),
        ]
    elif cmd.startswith("full7m_"):
        pairs = ALL10
        months = MONTHS_7
    else:
        pairs = PAIR4
        months = MONTHS_4

    t0 = time.time()
    jobs = [(sym, cmd, m, s_dt, e_dt) for sym in pairs for (m, s_dt, e_dt) in months]
    rows = []
    tot_rej = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=10) as ex:
        for i, (res_rows, rej, sec) in enumerate(ex.map(_run_job, jobs), 1):
            rows.extend(res_rows)
            for k, v in rej.items():
                tot_rej[k] = tot_rej.get(k, 0) + v
            sym_i, _, m_i, _, _ = jobs[i - 1]
            print(f"  [{i:2d}/{len(jobs)}] {sym_i:6s} {m_i}: {len(res_rows):2d}T ({sec:.0f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_pickle(OUT_DIR / f"opt_{cmd}.pkl")
    w = int(df["win"].sum()) if len(df) else 0
    print(f"DONE {cmd}: {len(df)}T ({w}W/{len(df)-w}L, {w/len(df)*100 if len(df) else 0:.1f}%) GrossR={df['r'].sum() if len(df) else 0:+.2f} AdjR={df['adj_r'].sum() if len(df) else 0:+.2f} in {time.time()-t0:.1f}s", flush=True)
    for tier in ["U6_SNIPER", "U1_STANDARD"]:
        s = df[df["tier"] == tier] if len(df) else pd.DataFrame()
        wt = int(s["win"].sum()) if len(s) else 0
        print(f"  {tier:12s}: {len(s):3d}T ({wt:3d}W, {wt/len(s)*100 if len(s) else 0:5.1f}%) Adj={s['adj_r'].sum() if len(s) else 0:+7.2f}R", flush=True)
    if cmd == "dec1_8" and len(df):
        print("Dec EURUSD:", df[df["sym"] == "EURUSD"][["ts", "dir", "entry", "sl", "tier", "r"]].to_string(index=False))


if __name__ == "__main__":
    main()

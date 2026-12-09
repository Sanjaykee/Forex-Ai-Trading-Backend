import sys
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd, numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import app.analysis.smc.mtf_strategy as strat

def _fast_swings(highs, lows, n=2):
    L = len(highs)
    if L <= 2 * n: return [], []
    w = 2 * n + 1
    hw = np.lib.stride_tricks.sliding_window_view(highs, w)
    lw = np.lib.stride_tricks.sliding_window_view(lows, w)
    return [(int(i), float(highs[i])) for i in (np.flatnonzero(highs[n:L-n]==hw.max(axis=1))+n)], [(int(i), float(lows[i])) for i in (np.flatnonzero(lows[n:L-n]==lw.min(axis=1))+n)]

strat.find_swings = _fast_swings
d1, h4, h1, m15, m5, m3 = [pd.read_parquet(f"scratch/step2_cache/EURGBP_{tf}.parquet").sort_values("time").reset_index(drop=True) for tf in ("D1","H4","H1","M15","M5","M3")]

s_dt, e_dt = datetime(2026, 5, 1), datetime(2026, 5, 30)
m5_ctx = m5[(m5["time"] >= s_dt - timedelta(days=10)) & (m5["time"] <= e_dt + timedelta(days=2))].reset_index(drop=True)
idxs = m5_ctx[(m5_ctx["time"] >= s_dt) & (m5_ctx["time"] <= e_dt)].index

hits = []
for i in idxs:
    df5_sl = m5_ctx.iloc[:i+1].tail(1500)
    st = strat.evaluate_mtf_smc_setup(h1, df5_sl, m3, symbol="EURGBP", min_score=11, min_rr=3.0, df_m15=m15, df_h4=h4, df_d1=d1)
    if st["valid"]:
        hits.append((str(m5_ctx.iloc[i]["time"]), st["strategy_tier"], st["setup_class"], st["direction"], st["entry_price"], st["stop_loss"], str(st["entry_time"])))

print(f"Total raw M5 valid hits on EURGBP May 2026: {len(hits)}")
for h in hits:
    print(" ", h)

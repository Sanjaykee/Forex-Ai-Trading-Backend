import sys
from datetime import datetime
from pathlib import Path
import MetaTrader5 as mt5
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.mt5.data_fetcher import TIMEFRAMES

CANDIDATES = ["USDCAD", "NZDUSD", "EURCHF", "CHFJPY", "EURAUD", "EURCAD"]
OUT = Path("scratch/step2_cache")
OUT.mkdir(parents=True, exist_ok=True)

MONTH_CHUNKS = [
    (datetime(2026, 4, 1), datetime(2026, 5, 1)),
    (datetime(2026, 5, 1), datetime(2026, 6, 1)),
    (datetime(2026, 6, 1), datetime(2026, 7, 1)),
    (datetime(2026, 7, 1), datetime(2026, 8, 1)),
    (datetime(2026, 8, 1), datetime(2026, 9, 1)),
    (datetime(2026, 9, 1), datetime(2026, 10, 1)),
    (datetime(2026, 10, 1), datetime(2026, 11, 1)),
    (datetime(2026, 11, 1), datetime(2026, 12, 1)),
]

if not mt5.initialize():
    raise RuntimeError(f"MT5 initialize failed: {mt5.last_error()}")

for sym in CANDIDATES:
    mt5.symbol_select(sym, True)
    # Warm up M3 chart data
    mt5.copy_rates_from_pos(sym, TIMEFRAMES["M3"], 0, 5000)
    parts = []
    for f_dt, t_dt in MONTH_CHUNKS:
        raw = mt5.copy_rates_range(sym, TIMEFRAMES["M3"], f_dt, t_dt)
        if raw is not None and len(raw) > 0:
            parts.append(pd.DataFrame(raw))
    if not parts:
        print(f"{sym} M3: 0 bars", flush=True)
        continue
    df = pd.concat(parts, ignore_index=True)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.rename(columns={"tick_volume": "volume"})[["time", "open", "high", "low", "close", "volume"]]
    df = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    df.to_parquet(OUT / f"{sym}_M3.parquet", index=False)
    print(f"{sym} M3: {len(df)} bars ({df['time'].min()} -> {df['time'].max()})", flush=True)

mt5.shutdown()

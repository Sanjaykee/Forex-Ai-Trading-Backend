import sys
from datetime import datetime
from pathlib import Path

import MetaTrader5 as mt5
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.mt5.data_fetcher import TIMEFRAMES

OUT = Path("scratch/step2_cache")
OUT.mkdir(parents=True, exist_ok=True)
PAIRS = ["EURUSD", "GBPUSD", "USDCHF", "USDCAD", "EURJPY", "EURGBP", "EURCHF", "EURCAD", "EURAUD", "CHFJPY"]
TFS = ["D1", "H4", "H1", "M15", "M5"]
FROM_DT = datetime(2026, 1, 1)
TO_DT = datetime(2026, 12, 10)
MONTH_CHUNKS = [(datetime(2026, m, 1), datetime(2026, m + 1, 1) if m < 12 else TO_DT) for m in range(4, 13)]


def _save_df(df: pd.DataFrame, stem: str):
    try:
        df.to_parquet(OUT / f"{stem}.parquet", index=False)
    except Exception:
        df.to_pickle(OUT / f"{stem}.pkl")


if not mt5.initialize():
    raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

for sym in PAIRS:
    mt5.symbol_select(sym, True)
    counts = {}
    for tf in TFS:
        mt5.copy_rates_from_pos(sym, TIMEFRAMES[tf], 0, 500)
        raw = mt5.copy_rates_range(sym, TIMEFRAMES[tf], FROM_DT, TO_DT)
        if raw is None or len(raw) == 0:
            raise RuntimeError(f"{sym} {tf}: 0 bars from MT5")
        df = pd.DataFrame(raw)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.rename(columns={"tick_volume": "volume"})[["time", "open", "high", "low", "close", "volume"]]
        df = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
        _save_df(df, f"{sym}_{tf}")
        counts[tf] = len(df)

    mt5.copy_rates_from_pos(sym, TIMEFRAMES["M3"], 0, 5000)
    parts = []
    for f_dt, t_dt in MONTH_CHUNKS:
        raw = mt5.copy_rates_range(sym, TIMEFRAMES["M3"], f_dt, t_dt)
        if raw is not None and len(raw) > 0:
            parts.append(pd.DataFrame(raw))
    if not parts:
        raise RuntimeError(f"{sym} M3: 0 bars from MT5")
    df3 = pd.concat(parts, ignore_index=True)
    df3["time"] = pd.to_datetime(df3["time"], unit="s")
    df3 = df3.rename(columns={"tick_volume": "volume"})[["time", "open", "high", "low", "close", "volume"]]
    df3 = df3.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    _save_df(df3, f"{sym}_M3")
    counts["M3"] = len(df3)
    print(f"{sym}: {counts} (last M5={df['time'].max() if tf=='M5' else ''}, M3={df3['time'].max()})", flush=True)

mt5.shutdown()
print("FETCH COMPLETE", flush=True)

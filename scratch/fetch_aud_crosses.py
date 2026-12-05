import sys
from datetime import datetime
from pathlib import Path
import MetaTrader5 as mt5
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.mt5.data_fetcher import TIMEFRAMES

OUT = Path("scratch/step2_cache")
OUT.mkdir(parents=True, exist_ok=True)
TFS = ["D1", "H4", "H1", "M15", "M5"]
FROM_DT = datetime(2026, 2, 1)
TO_DT = datetime(2026, 12, 1)
MONTH_CHUNKS = [(datetime(2026, m, 1), datetime(2026, m + 1, 1)) for m in range(4, 12)]

if not mt5.initialize():
    raise RuntimeError(f"MT5 init failed: {mt5.last_error()}")

for sym in ["AUDCAD", "AUDCHF"]:
    mt5.symbol_select(sym, True)
    tick = mt5.symbol_info_tick(sym)
    sp = round((tick.ask - tick.bid) / 0.0001, 2) if tick else None
    for tf in TFS:
        raw = mt5.copy_rates_range(sym, TIMEFRAMES[tf], FROM_DT, TO_DT)
        df = pd.DataFrame(raw)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df = df.rename(columns={"tick_volume": "volume"})[["time", "open", "high", "low", "close", "volume"]]
        df = df.sort_values("time").reset_index(drop=True)
        df.to_parquet(OUT / f"{sym}_{tf}.parquet", index=False)
    mt5.copy_rates_from_pos(sym, TIMEFRAMES["M3"], 0, 5000)
    parts = []
    for f_dt, t_dt in MONTH_CHUNKS:
        raw = mt5.copy_rates_range(sym, TIMEFRAMES["M3"], f_dt, t_dt)
        if raw is not None and len(raw) > 0:
            parts.append(pd.DataFrame(raw))
    df3 = pd.concat(parts, ignore_index=True)
    df3["time"] = pd.to_datetime(df3["time"], unit="s")
    df3 = df3.rename(columns={"tick_volume": "volume"})[["time", "open", "high", "low", "close", "volume"]]
    df3 = df3.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    df3.to_parquet(OUT / f"{sym}_M3.parquet", index=False)
    print(f"{sym} (spread={sp}p): M5={len(pd.read_parquet(OUT / f'{sym}_M5.parquet'))}, M3={len(df3)}", flush=True)

mt5.shutdown()

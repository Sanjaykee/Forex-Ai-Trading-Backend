


try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    mt5 = None
    HAS_MT5 = False

import os
import time
import pandas as pd
from datetime import datetime, timedelta

_CACHED_BROKER_OFFSET_HOURS: int | None = None


def _broker_utc_offset_hours(symbol: str = "EURUSD") -> int:
    """Detect MT5 broker server UTC offset (e.g. +2 winter / +3 summer) safely.

    MT5 `copy_rates_*` returns bar timestamps in broker server time, not UTC.
    Auto-detects from live tick time vs system UTC epoch when market is open
    (|diff| <= 14h), caches the result across weekend closes, and falls back
    to MT5_BROKER_UTC_OFFSET_HOURS env var (default 2) if never seen live.
    """
    global _CACHED_BROKER_OFFSET_HOURS
    env_off = os.environ.get("MT5_BROKER_UTC_OFFSET_HOURS")
    if env_off is not None and env_off.strip() != "":
        try:
            return int(env_off.strip())
        except ValueError:
            pass

    if HAS_MT5 and mt5 is not None:
        try:
            tick = mt5.symbol_info_tick(symbol) or mt5.symbol_info_tick("EURUSD")
            if tick is not None and getattr(tick, "time", 0):
                diff_s = float(tick.time) - time.time()
                off = int(round(diff_s / 3600.0))
                # Only trust live tick auto-detection when the tick is fresh (within
                # 2 min of a whole-hour UTC offset). On weekends/holidays (e.g. Christmas
                # close) tick.time freezes and drifts behind system UTC, which previously
                # corrupted offset_h to e.g. -9 and shifted all candles by +11 hours!
                if 0 <= off <= 12 and abs(diff_s - off * 3600.0) <= 120.0:
                    _CACHED_BROKER_OFFSET_HOURS = off
                    return off
        except Exception:
            pass

    if _CACHED_BROKER_OFFSET_HOURS is not None:
        return _CACHED_BROKER_OFFSET_HOURS
    return 2

TIMEFRAMES = {
    "M1":  getattr(mt5, "TIMEFRAME_M1", 1) if mt5 else 1,
    "M2":  getattr(mt5, "TIMEFRAME_M2", 2) if mt5 else 2,
    "M3":  getattr(mt5, "TIMEFRAME_M3", 3) if mt5 else 3,
    "M4":  getattr(mt5, "TIMEFRAME_M4", 4) if mt5 else 4,
    "M5":  getattr(mt5, "TIMEFRAME_M5", 5) if mt5 else 5,
    "M6":  getattr(mt5, "TIMEFRAME_M6", 6) if mt5 else 6,
    "M10": getattr(mt5, "TIMEFRAME_M10", 10) if mt5 else 10,
    "M12": getattr(mt5, "TIMEFRAME_M12", 12) if mt5 else 12,
    "M15": getattr(mt5, "TIMEFRAME_M15", 15) if mt5 else 15,
    "M20": getattr(mt5, "TIMEFRAME_M20", 20) if mt5 else 20,
    "M30": getattr(mt5, "TIMEFRAME_M30", 30) if mt5 else 30,
    "H1":  getattr(mt5, "TIMEFRAME_H1", 16385) if mt5 else 16385,
    "H2":  getattr(mt5, "TIMEFRAME_H2", 16386) if mt5 else 16386,
    "H3":  getattr(mt5, "TIMEFRAME_H3", 16387) if mt5 else 16387,
    "H4":  getattr(mt5, "TIMEFRAME_H4", 16388) if mt5 else 16388,
    "H6":  getattr(mt5, "TIMEFRAME_H6", 16390) if mt5 else 16390,
    "H8":  getattr(mt5, "TIMEFRAME_H8", 16392) if mt5 else 16392,
    "H12": getattr(mt5, "TIMEFRAME_H12", 16396) if mt5 else 16396,
    "D1":  getattr(mt5, "TIMEFRAME_D1", 16408) if mt5 else 16408,
    "W1":  getattr(mt5, "TIMEFRAME_W1", 32769) if mt5 else 32769,
    "MN":  getattr(mt5, "TIMEFRAME_MN1", 49153) if mt5 else 49153,
}

def _normalize_broker_times(ts_series: pd.Series, offset_h: int) -> pd.Series:
    """Convert MT5 broker server timestamps to True UTC (DST-aware for EET +2/+3 brokers)."""
    import os
    dt = pd.to_datetime(ts_series, unit="s")
    if offset_h in (2, 3) and not os.getenv("MT5_BROKER_UTC_OFFSET_HOURS"):
        try:
            return (
                dt.dt.tz_localize("Europe/Athens", ambiguous=True, nonexistent="shift_forward")
                .dt.tz_convert("UTC")
                .dt.tz_localize(None)
            )
        except Exception:
            pass
    return dt - pd.Timedelta(hours=offset_h)


def get_candles(symbol: str, timeframe: str, count: int = 500) -> pd.DataFrame:
    if not HAS_MT5 or mt5 is None:
        return pd.DataFrame()
    tf  = TIMEFRAMES.get(timeframe, getattr(mt5, "TIMEFRAME_M15", 15))
    raw = mt5.copy_rates_from_pos(symbol, tf, 0, count)
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(raw)
    offset_h = _broker_utc_offset_hours(symbol)
    df["time"] = _normalize_broker_times(df["time"], offset_h)
    df.rename(columns={"tick_volume": "volume"}, inplace=True)
    return df[["time", "open", "high", "low", "close", "volume"]]


def get_candles_range(symbol: str, timeframe: str, from_date: datetime, to_date: datetime) -> pd.DataFrame:
    """Fetch candles by date range (UTC) using copy_rates_range — no count limit."""
    if not HAS_MT5 or mt5 is None:
        return pd.DataFrame()
    tf  = TIMEFRAMES.get(timeframe, getattr(mt5, "TIMEFRAME_M15", 15))
    offset_h = _broker_utc_offset_hours(symbol)
    import os
    if offset_h in (2, 3) and not os.getenv("MT5_BROKER_UTC_OFFSET_HOURS"):
        # Pad query window to cover both EET (UTC+2) and EEST (UTC+3) across DST boundaries
        q_from = from_date + timedelta(hours=2)
        q_to = to_date + timedelta(hours=3)
    else:
        q_from = from_date + timedelta(hours=offset_h)
        q_to = to_date + timedelta(hours=offset_h)
    raw = mt5.copy_rates_range(symbol, tf, q_from, q_to)
    if raw is None or len(raw) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(raw)
    df["time"] = _normalize_broker_times(df["time"], offset_h)
    df = df[(df["time"] >= from_date) & (df["time"] <= to_date)].reset_index(drop=True)
    df.rename(columns={"tick_volume": "volume"}, inplace=True)
    return df[["time", "open", "high", "low", "close", "volume"]]

def get_live_price(symbol: str) -> dict:
    tick = mt5.symbol_info_tick(symbol)
    if not tick:
        return {}
    return {"bid": tick.bid, "ask": tick.ask, "spread": round((tick.ask - tick.bid) / mt5.symbol_info(symbol).point, 1)}

def get_symbol_info(symbol: str) -> dict:
    info = mt5.symbol_info(symbol)
    if not info:
        return {}
    return {
        "point":        info.point,
        "digits":       info.digits,
        "trade_contract_size": info.trade_contract_size,
        "volume_min":   info.volume_min,
        "volume_step":  info.volume_step,
    }

def get_all_pairs() -> list:
    return [
        "EURUSD", "GBPUSD", "USDCHF", "USDCAD",
        "EURJPY", "EURCHF", "EURCAD", "EURAUD",
        "USDJPY", "NZDUSD", "AUDCAD", "AUDCHF",
        "GBPJPY", "CADCHF", "EURNZD", "GBPAUD",
    ]

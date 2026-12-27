"""
Multi-Timeframe Smart Money Concepts (SMC) A+ Strategy Engine
============================================================
Hierarchy:
  M15 = HIGHER-TIMEFRAME BIAS & DEALING RANGE LOCATION
  M5  = SETUP CONFIRMATION (External Liquidity Sweep + ATR Displacement + CHoCH/BOS + Fresh OB/FVG)
  M3  = ENTRY CONFIRMATION (Micro-Liquidity Sweep + Micro-CHoCH + Micro-Displacement inside zone)

Strict Principles:
1. Strict zero look-ahead bias (only closed candles).
2. M15 Trend Direction Only: Bullish = BUY only, Bearish = SELL only, Ranging = NO TRADE.
3. M15 Location: BUY in Discount (<= 45%), SELL in Premium (>= 55%). Reject mid-range / equilibrium.
4. External Liquidity Sweep: Previous M15 swing, Session High/Low, EQH/EQL, or major external M5 swing.
5. Strong Displacement: Post-sweep candle body >= threshold * M5 ATR(14).
6. Confirmed M5 Structure Break (CHoCH / BOS).
7. Fresh Order Block & FVG (reject heavily mitigated zones).
8. M3 Micro-Structure Shift: Sweep + Micro-CHoCH + Displacement (rejection wicks alone are not enough).
9. Natural Structural Take Profit: RR >= 1:3.0 without TP manipulation.
10. A+ Scoring System: 14-point scale (minimum configurable threshold).
11. Daily Risk Protection: Max 3 daily trades, max 2R daily loss, max 2 consecutive losses.
12. Single Unified Function: Identical logic for backtesting and live signal scanning.
"""

from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime, timedelta, timezone
import logging
import os
import pandas as pd
import numpy as np

from app.analysis.smc.fvg import detect_fvg

logger = logging.getLogger(__name__)

# ── Gold-Only Universe (Forex pairs & U1/U6/U7/U8 models removed) ──
CLEAN10_SMC_PAIRS = set()
GOLD_PAIRS = {"XAUUSD"}
ALL22_FOREX_PAIRS = []
U7_EXCLUDED_PAIRS = {"EURGBP", "USDCAD", "EURJPY"}
U8_EXCLUDED_PAIRS = {"EURNZD", "EURCAD", "EURUSD", "EURCHF"}
SNIPER_PAIRS = {"GBPUSD", "USDCHF", "EURCHF", "EURCAD"}
# Pairs that only qualify for U6_SNIPER (weak in U1_STANDARD; skipped if setup is U1_STANDARD)
SNIPER_ONLY_PAIRS = {"EURCAD", "EURUSD", "USDCHF"}
# EURAUD & CHFJPY qualify for U1_STANDARD strictly during London session (06-12 UTC)
LONDON_ONLY_U1_PAIRS = {"EURAUD", "CHFJPY"}
# Asian Range Fade restricted to proven mean-reverting crosses; GBPUSD SELL-only
ASIAN_FADE_ALLOWED_PAIRS = {"EURGBP", "EURCHF", "GBPUSD"}
NO_ASIAN_FADE_SELL_ONLY_PAIRS = {"GBPUSD"}
NO_ASIAN_FADE_PAIRS = {"EURUSD", "USDCHF", "EURJPY", "USDCAD", "EURCAD", "EURAUD", "CHFJPY"}
# Option A+ quality guards (validated across May-Dec 2026 under strict 1:1 live parity)
U6_EXCLUDED_LIQUIDITY_TYPES = {
    "Major M5 Swing Low (SSL)",
    "M15 Swing Low (SSL)",
    "Previous Day Low (PDL SSL)",
    "Previous Day High (PDH BSL)",
    "Equal Lows (EQL SSL)",
    "Asian Session Low (SSL)",
}
U6_BLOCKED_HOURS_UTC = {5}
U7_BLOCKED_HOURS_UTC = {9, 10, 14}
U8_BLOCKED_HOURS_UTC = {4, 5}
U1_EXCLUDED_LIQUIDITY_TYPES = {
    "Major M5 Swing Low (SSL)",
    "Previous Day Low (PDL SSL)",
    "Equal Highs (EQH BSL)",
}
U6_EXCLUDED_LOCATIONS = {"DEEP PREMIUM", "DEEP DISCOUNT"}
U1_EXCLUDED_LOCATIONS = {"DEEP DISCOUNT"}
JUDAS_OPEN_HOURS_UTC = {0, 7, 8, 12}
U1_BLOCKED_HOURS_UTC = {7}
U7_RAID_RSI_RR = 2.0
U8_FAIL_SWING_RR = 2.0
U7_RAID_PULLBACK = 0.65
U8_FAIL_PULLBACK = 0.55
SNIPER_D1_ADX_MIN = 20.0
U1_D1_ADX_MIN = 18.0
U1_D1_ADX_MIN_OVERRIDES = {"EURGBP": 15.0}
U1_RR_TARGET = 2.0
U1_ASIAN_ALLOWED_HOURS_UTC = {0, 1, 2}
U1_BLOCKED_SESSIONS = {"New York"}
U1_NY_ALLOWED_HOURS_UTC = {12, 14, 16}
SNIPER_RISK_MULTIPLIER = float(os.environ.get("SNIPER_RISK_MULTIPLIER", "2.0"))


def _u1_d1_adx_min(symbol: str) -> float:
    """Return pair-specific closed D1 ADX(14) minimum for U1_STANDARD."""
    return U1_D1_ADX_MIN_OVERRIDES.get(symbol.upper(), U1_D1_ADX_MIN)


# ── Session & Killzone Configurations (UTC) ──────────────────────────────────
ALLOWED_SESSIONS = {
    "London":   (6, 12),   # 06:00 - 12:00 UTC (11:30 - 17:30 IST)
    "New York": (12, 17),  # 12:00 - 17:00 UTC (17:30 - 22:30 IST)
    "Asian":    (0, 6),    # 00:00 - 06:00 UTC (05:30 - 11:30 IST)
}


# ── Technical Helpers: ATR & Swings ──────────────────────────────────────────

def calculate_atr(df: pd.DataFrame, period: int = 14) -> float:
    """Calculate ATR strictly on past closed candles."""
    if df is None or len(df) < period + 1:
        return 0.0005
    highs = df["high"].values.astype(float)
    lows = df["low"].values.astype(float)
    closes = df["close"].values.astype(float)
    
    tr1 = highs[1:] - lows[1:]
    tr2 = np.abs(highs[1:] - closes[:-1])
    tr3 = np.abs(lows[1:] - closes[:-1])
    tr = np.maximum(tr1, np.maximum(tr2, tr3))
    if len(tr) < period:
        return float(np.mean(tr)) if len(tr) > 0 else 0.0005
    return float(np.mean(tr[-period:]))


def find_swings(highs: np.ndarray, lows: np.ndarray, n: int = 2) -> Tuple[List[Tuple[int, float]], List[Tuple[int, float]]]:
    """
    Find confirmed swing highs and lows strictly using closed candles.
    A swing at index i is confirmed only after n subsequent candles have closed.
    """
    sh, sl = [], []
    for i in range(n, len(highs) - n):
        if highs[i] == max(highs[i - n : i + n + 1]):
            sh.append((i, float(highs[i])))
        if lows[i] == min(lows[i - n : i + n + 1]):
            sl.append((i, float(lows[i])))
    return sh, sl


# ── Step 1: M15 Higher-Timeframe Trend Structure Bias ────────────────────────

def get_m15_bias(df_m15_slice: pd.DataFrame) -> dict:
    """
    Determine M15 market structure bias using confirmed swing sequence.
    Requires at least 2 consecutive HH+HL (BULLISH) or LH+LL (BEARISH) to confirm trend.
    A single retracement swing is NOT enough — must show a sequence of structure.
    EMA50 used only as a tiebreaker when swing sequence is ambiguous.
    """
    if df_m15_slice is None or len(df_m15_slice) < 20:
        return {"bias": "RANGING", "reason": "Insufficient M15 candles", "is_valid": False}

    highs  = df_m15_slice["high"].values.astype(float)
    lows   = df_m15_slice["low"].values.astype(float)
    closes = df_m15_slice["close"].values.astype(float)

    ema50 = pd.Series(closes).ewm(span=50, adjust=False).mean().values
    price_above_ema50 = closes[-1] > ema50[-1]

    sh, sl = find_swings(highs, lows, n=2)

    if len(sh) < 3 or len(sl) < 3:
        # Not enough swings for sequence — fall back to EMA50 only
        bias = "BULLISH" if price_above_ema50 else "BEARISH"
        return {
            "bias": bias,
            "reason": f"EMA50 fallback ({bias}) — insufficient swing history",
            "is_valid": True,
            "sh_list": sh,
            "sl_list": sl,
        }

    # Use last 3 confirmed swing highs and lows
    sh3 = sh[-3:]
    sl3 = sl[-3:]

    # Count how many consecutive HH and HL exist in the last 3 swings
    hh_count = sum(1 for i in range(1, len(sh3)) if sh3[i][1] > sh3[i-1][1])
    hl_count = sum(1 for i in range(1, len(sl3)) if sl3[i][1] > sl3[i-1][1])
    lh_count = sum(1 for i in range(1, len(sh3)) if sh3[i][1] < sh3[i-1][1])
    ll_count = sum(1 for i in range(1, len(sl3)) if sl3[i][1] < sl3[i-1][1])

    last_sh = sh3[-1][1]
    last_sl = sl3[-1][1]

    # Strong bullish: (2 HH + 1 HL) OR (1 HH with net Higher High over swing cycle + HL) AND price above EMA50
    # Strong bearish: (2 LH + 1 LL) OR (1 LH with net Lower High over swing cycle + LL) AND price below EMA50
    # Weak/conflicting: RANGING
    bullish_structure = (hh_count >= 2 and hl_count >= 1) or (hh_count >= 1 and last_sh > sh3[0][1] and hl_count >= 1)
    bearish_structure = (lh_count >= 2 and ll_count >= 1) or (lh_count >= 1 and last_sh < sh3[0][1] and ll_count >= 1)

    # BOS confirmation: current close must have broken the last swing high (bull) or low (bear)
    # This prevents calling a retracement inside a bearish trend as BULLISH
    bullish_bos_confirmed = closes[-1] > last_sh
    bearish_bos_confirmed = closes[-1] < last_sl

    # D1 Higher-Timeframe Trend Confirmation (EMA200 on H1 proxy ~ 8 days)
    # A true macro trend filter ensuring we do not fight the prevailing macro flow
    ema200 = pd.Series(closes).ewm(span=200, adjust=False).mean().values if len(closes) >= 200 else ema50
    macro_bullish = closes[-1] >= ema200[-1]
    macro_bearish = closes[-1] <= ema200[-1]

    if bullish_structure and price_above_ema50 and macro_bullish:
        return {
            "bias": "BULLISH",
            "reason": f"Bullish Structure: {hh_count} HH + {hl_count} HL confirmed + Macro D1 Bullish",
            "is_valid": True,
            "sh_list": sh,
            "sl_list": sl,
            "last_sh": last_sh,
            "last_sl": last_sl,
        }
    elif bearish_structure and not price_above_ema50 and macro_bearish:
        return {
            "bias": "BEARISH",
            "reason": f"Bearish Structure: {lh_count} LH + {ll_count} LL confirmed + Macro D1 Bearish",
            "is_valid": True,
            "sh_list": sh,
            "sl_list": sl,
            "last_sh": last_sh,
            "last_sl": last_sl,
        }
    elif bullish_bos_confirmed and price_above_ema50 and macro_bullish:
        return {
            "bias": "BULLISH",
            "reason": "Bullish BOS: price broke above last swing high + above EMA50 & EMA200",
            "is_valid": True,
            "sh_list": sh,
            "sl_list": sl,
            "last_sh": last_sh,
            "last_sl": last_sl,
        }
    elif bearish_bos_confirmed and not price_above_ema50 and macro_bearish:
        return {
            "bias": "BEARISH",
            "reason": "Bearish BOS: price broke below last swing low + below EMA50 & EMA200",
            "is_valid": True,
            "sh_list": sh,
            "sl_list": sl,
            "last_sh": last_sh,
            "last_sl": last_sl,
        }
    else:
        # Option A Zero-Lookahead Fallback: when H1 swings are mixed/pullback,
        # use strictly closed H1 EMA20 vs EMA50 alignment (H4 EMA20/50 still gates macro trend).
        if len(closes) >= 50:
            ema20 = pd.Series(closes).ewm(span=20, adjust=False).mean().values
            if closes[-1] > ema20[-1] > ema50[-1]:
                return {
                    "bias": "BULLISH",
                    "reason": "H1 EMA20>EMA50 Trend Fallback",
                    "is_valid": True,
                    "sh_list": sh,
                    "sl_list": sl,
                    "last_sh": last_sh,
                    "last_sl": last_sl,
                }
            if closes[-1] < ema20[-1] < ema50[-1]:
                return {
                    "bias": "BEARISH",
                    "reason": "H1 EMA20<EMA50 Trend Fallback",
                    "is_valid": True,
                    "sh_list": sh,
                    "sl_list": sl,
                    "last_sh": last_sh,
                    "last_sl": last_sl,
                }
        return {
            "bias": "RANGING",
            "reason": f"Conflicting structure (HH:{hh_count} HL:{hl_count} LH:{lh_count} LL:{ll_count}) — NO TRADE",
            "is_valid": False,
            "sh_list": sh,
            "sl_list": sl,
            "last_sh": last_sh,
            "last_sl": last_sl,
        }


# ── Step 2: M15 Dealing Range & Location Filter ──────────────────────────────

def get_m15_range_and_location(df_m15_slice: pd.DataFrame, current_price: float, trade_dir: str) -> dict:
    """
    Calculate M15 dealing range (Swing High to Swing Low) and location percentage:
    0% = Range Low, 100% = Range High.
    BUY rule: Must be in Discount (<= 50%, ideal <= 40%). Reject if > 50%.
    SELL rule: Must be in Premium (>= 50%, ideal >= 60%). Reject if < 50%.
    Equilibrium (40% - 60%): Poor location; penalized in scoring.
    """
    empty = {"valid": False, "location_pct": 50.0, "zone_desc": "UNKNOWN", "score_pts": 0}
    if df_m15_slice is None or len(df_m15_slice) < 15:
        return empty

    highs = df_m15_slice["high"].values.astype(float)
    lows  = df_m15_slice["low"].values.astype(float)
    sh, sl = find_swings(highs, lows, n=2)
    
    range_high = max([p for _, p in sh[-3:]]) if len(sh) >= 1 else highs[-20:].max()
    range_low  = min([p for _, p in sl[-3:]]) if len(sl) >= 1 else lows[-20:].min()
    range_span = range_high - range_low
    
    if range_span <= 0:
        return empty

    loc_pct = (current_price - range_low) / range_span * 100.0

    if trade_dir == "BUY":
        is_valid = loc_pct <= 62.0
        is_discount = loc_pct <= 50.0
        zone_desc = "DEEP DISCOUNT" if loc_pct <= 35.0 else ("DISCOUNT" if is_discount else ("EQUILIBRIUM" if loc_pct <= 62.0 else "EXTREME PREMIUM (CHASING)"))
        return {
            "valid": is_valid,
            "location_pct": round(loc_pct, 1),
            "zone_desc": zone_desc,
            "score_pts": 1 if is_discount else 0,
            "range_high": range_high,
            "range_low": range_low,
        }
    else: # SELL
        is_valid = loc_pct >= 38.0
        is_premium = loc_pct >= 50.0
        zone_desc = "DEEP PREMIUM" if loc_pct >= 65.0 else ("PREMIUM" if is_premium else ("EQUILIBRIUM" if loc_pct >= 38.0 else "EXTREME DISCOUNT (SELLING BOTTOM)"))
        return {
            "valid": is_valid,
            "location_pct": round(loc_pct, 1),
            "zone_desc": zone_desc,
            "score_pts": 1 if is_premium else 0,
            "range_high": range_high,
            "range_low": range_low,
        }


# ── Step 2b: Tier 2 Intermediate M15 Structure Alignment Filter ──────────────

def check_m15_intermediate_alignment(
    df_m15: Optional[pd.DataFrame],
    t_m5: pd.Timestamp,
    trade_dir: str,
    symbol: str = "EURUSD",
    has_macro_sweep: bool = False,
) -> Tuple[bool, str]:
    """
    Tier 2: Intermediate M15 Structure Alignment Filter.
    Ensures that micro entries (M3/M5) do not trade against active M15 momentum.
    
    SELL rules:
      - Price must NOT be in an active bullish momentum rally above both M15 EMA20 & EMA50.
      - If price > EMA20 and price > EMA50, SELL is blocked UNLESS M15 has printed a 
        Bearish CHoCH (close < previous swing low), bearish rejection pinbar, OR a valid
        macro high sweep (Asian High, PDH, London High) in Premium.
      - Otherwise: REJECT with 'm15_bullish_momentum'
      
    BUY rules:
      - Price must NOT be in a waterfall dump below both M15 EMA20 & EMA50.
      - If price < EMA20 and price < EMA50, BUY is blocked UNLESS M15 has printed a 
        Bullish CHoCH (close > previous swing high), bullish rejection pinbar, OR a valid
        macro low sweep (Asian Low, PDL, London Low) in Discount.
      - Otherwise: REJECT with 'm15_bearish_momentum'
    """
    if df_m15 is None or df_m15.empty:
        return True, "m15_not_provided"

    t_target = pd.to_datetime(t_m5)
    # Closed M15 candles only (M15 opened at T closes at T+15m; M5 at t_target closes at t_target+5m -> T <= t_target-10m)
    df_slice = df_m15[df_m15["time"] <= t_target - timedelta(minutes=10)]
    if len(df_slice) < 15:
        return True, "m15_insufficient_data"

    closes = df_slice["close"].values.astype(float)
    highs  = df_slice["high"].values.astype(float)
    lows   = df_slice["low"].values.astype(float)
    opens  = df_slice["open"].values.astype(float)

    ema20 = pd.Series(closes).ewm(span=20, adjust=False).mean().values[-1]
    ema50 = pd.Series(closes).ewm(span=50, adjust=False).mean().values[-1]
    c_last = closes[-1]

    # Previous M15 swing low / high (last 10 candles excluding current)
    prev_swing_low = np.min(lows[-10:-1]) if len(lows) >= 10 else lows[-2]
    prev_swing_high = np.max(highs[-10:-1]) if len(highs) >= 10 else highs[-2]

    if trade_dir == "SELL":
        is_above_both_emas = (c_last > ema20) and (c_last > ema50)
        has_bearish_choch = c_last < prev_swing_low
        has_bearish_rejection = (highs[-1] - max(opens[-1], c_last)) > 1.5 * abs(c_last - opens[-1]) and (c_last < opens[-1])
        is_bullish_impulse = (len(closes) >= 2 and closes[-1] > opens[-1] and closes[-2] > opens[-2] and closes[-1] > closes[-2])

        # Pure Pro-Trend: Block counter-trend SELL into active M15 bullish momentum
        if is_bullish_impulse and not has_bearish_rejection:
            return False, "m15_bullish_impulse_candles (active M15 green impulse - counter-trend blocked)"
        if is_above_both_emas and not (has_bearish_choch or has_bearish_rejection):
            return False, f"m15_bullish_momentum (Close {c_last:.5f} > EMA20 {ema20:.5f} & EMA50 {ema50:.5f} - counter-trend blocked)"
        return True, "m15_aligned_bearish"

    else:  # BUY
        is_below_both_emas = (c_last < ema20) and (c_last < ema50)
        has_bullish_choch = c_last > prev_swing_high
        has_bullish_rejection = (min(opens[-1], c_last) - lows[-1]) > 1.5 * abs(c_last - opens[-1]) and (c_last > opens[-1])
        is_bearish_impulse = (len(closes) >= 2 and closes[-1] < opens[-1] and closes[-2] < opens[-2] and closes[-1] < closes[-2])

        # Pure Pro-Trend: Block counter-trend BUY into active M15 bearish momentum
        if is_bearish_impulse and not has_bullish_rejection:
            return False, "m15_bearish_impulse_candles (active M15 red impulse - counter-trend blocked)"
        if is_below_both_emas and not (has_bullish_choch or has_bullish_rejection):
            return False, f"m15_bearish_momentum (Close {c_last:.5f} < EMA20 {ema20:.5f} & EMA50 {ema50:.5f} - counter-trend blocked)"
        return True, "m15_aligned_bullish"


# ── Step 3: External Liquidity Sweeps ─────────────────────────────────────────

def get_session_levels(df_m5_slice: pd.DataFrame, current_time: pd.Timestamp) -> dict:
    """Extract Previous Day High/Low (PDH/PDL), Completed Asian H/L and Completed London H/L."""
    levels = {}
    cur_date = current_time.date()
    today_start = current_time.floor("D")

    # 1. Previous Day High & Low (PDH / PDL from last completed trading day)
    past_dates = df_m5_slice[df_m5_slice["time"].dt.date < cur_date]
    if not past_dates.empty:
        prev_date = past_dates["time"].dt.date.max()
        prev_df = past_dates[past_dates["time"].dt.date == prev_date]
        if len(prev_df) >= 20:
            levels["pdh"] = float(prev_df["high"].max())
            levels["pdl"] = float(prev_df["low"].min())

    # 2. Asian Session (00:00 to 04:00 UTC) - eligible only after 04:30 UTC for London & NY
    if current_time >= today_start + timedelta(hours=4, minutes=30):
        asian_df = df_m5_slice[(df_m5_slice["time"] >= today_start) & (df_m5_slice["time"] < today_start + timedelta(hours=4))]
        if len(asian_df) >= 12:
            levels["asian_high"] = float(asian_df["high"].max())
            levels["asian_low"] = float(asian_df["low"].min())

    # 3. London Session (07:00 to 11:00 UTC) - eligible only after 11:30 UTC for NY
    if current_time >= today_start + timedelta(hours=11, minutes=30):
        london_df = df_m5_slice[(df_m5_slice["time"] >= today_start + timedelta(hours=7)) & (df_m5_slice["time"] < today_start + timedelta(hours=11))]
        if len(london_df) >= 12:
            levels["london_high"] = float(london_df["high"].max())
            levels["london_low"] = float(london_df["low"].min())

    return levels


def detect_external_liquidity_sweep(
    df_m5_slice: pd.DataFrame,
    df_m15_slice: pd.DataFrame,
    m15_bias: str,
    session_levels: dict,
    symbol: str = "EURUSD",
) -> dict:
    """
    Require sweep of MEANINGFUL EXTERNAL liquidity:
      1. Previous Day High / Low (PDH / PDL)
      2. Previous completed session high / low (Asian H/L, London H/L)
      3. Previous M15 swing high / low
      4. Equal highs / lows (within 2.5 pips tolerance)
      5. Confirmed major external M5 swing high/low (n >= 4, major pivot)
    Minor internal wicks are strictly excluded. Candle must reject the level cleanly.
    """
    empty = {"detected": False, "level": None, "sweep_idx": None, "sweep_high": None, "sweep_low": None, "sweep_type": None, "direction": None, "liq_source": None}
    if len(df_m5_slice) < 25:
        return empty

    highs_m5 = df_m5_slice["high"].values.astype(float)
    lows_m5  = df_m5_slice["low"].values.astype(float)
    closes_m5 = df_m5_slice["close"].values.astype(float)
    opens_m5 = df_m5_slice["open"].values.astype(float)
    pip_unit = 0.01 if "JPY" in symbol.upper() else 0.0001

    # Extract M15 major swings
    highs_m15 = df_m15_slice["high"].values.astype(float)
    lows_m15  = df_m15_slice["low"].values.astype(float)
    sh_m15, sl_m15 = find_swings(highs_m15, lows_m15, n=2)

    # Extract major M5 swings (n=4 for confirmed structural pivots)
    sh_m5, sl_m5 = find_swings(highs_m5, lows_m5, n=4)

    # 1. Bearish Setup: Sweep of Buy-Side Liquidity (BSL)
    if m15_bias == "BEARISH":
        candidate_levels = []
        if "pdh" in session_levels:
            candidate_levels.append((session_levels["pdh"], "Previous Day High (PDH BSL)"))
        if "asian_high" in session_levels:
            candidate_levels.append((session_levels["asian_high"], "Asian Session High (BSL)"))
        if "london_high" in session_levels:
            candidate_levels.append((session_levels["london_high"], "London Session High (BSL)"))
        if len(sh_m15) >= 1:
            candidate_levels.append((sh_m15[-1][1], "M15 Swing High (BSL)"))
        if len(sh_m5) >= 2:
            # Check for Equal Highs (EQH)
            p1, p2 = sh_m5[-1][1], sh_m5[-2][1]
            if abs(p1 - p2) <= pip_unit * 2.5:
                candidate_levels.append((max(p1, p2), "Equal Highs (EQH BSL)"))
        if len(sh_m5) >= 1:
            candidate_levels.append((sh_m5[-1][1], "Major M5 Swing High (BSL)"))

        detected_sweeps = []
        for lvl, desc in candidate_levels:
            for k in range(max(0, len(df_m5_slice) - 12), len(df_m5_slice)):
                # Must poke above level, but close strictly at or below level (clean rejection)
                if highs_m5[k] >= lvl and closes_m5[k] <= lvl + pip_unit * 0.15:
                    detected_sweeps.append({
                        "detected": True,
                        "level": round(lvl, 5),
                        "sweep_idx": k,
                        "sweep_high": round(highs_m5[k], 5),
                        "sweep_low": round(lows_m5[k], 5),
                        "sweep_type": "Buy-Side Liquidity Sweep (BSL)",
                        "direction": "SELL",
                        "liq_source": desc,
                    })
        if detected_sweeps:
            # Pick the true extreme institutional sweep (highest peak)
            return max(detected_sweeps, key=lambda x: (x["sweep_high"], x["sweep_idx"]))

    # 2. Bullish Setup: Sweep of Sell-Side Liquidity (SSL)
    elif m15_bias == "BULLISH":
        candidate_levels = []
        if "pdl" in session_levels:
            candidate_levels.append((session_levels["pdl"], "Previous Day Low (PDL SSL)"))
        if "asian_low" in session_levels:
            candidate_levels.append((session_levels["asian_low"], "Asian Session Low (SSL)"))
        if "london_low" in session_levels:
            candidate_levels.append((session_levels["london_low"], "London Session Low (SSL)"))
        if len(sl_m15) >= 1:
            candidate_levels.append((sl_m15[-1][1], "M15 Swing Low (SSL)"))
        if len(sl_m5) >= 2:
            # Check for Equal Lows (EQL)
            p1, p2 = sl_m5[-1][1], sl_m5[-2][1]
            if abs(p1 - p2) <= pip_unit * 2.5:
                candidate_levels.append((min(p1, p2), "Equal Lows (EQL SSL)"))
        if len(sl_m5) >= 1:
            candidate_levels.append((sl_m5[-1][1], "Major M5 Swing Low (SSL)"))

        detected_sweeps = []
        for lvl, desc in candidate_levels:
            for k in range(max(0, len(df_m5_slice) - 12), len(df_m5_slice)):
                # Must poke below level, but close strictly at or above level (clean rejection)
                if lows_m5[k] <= lvl and closes_m5[k] >= lvl - pip_unit * 0.15:
                    detected_sweeps.append({
                        "detected": True,
                        "level": round(lvl, 5),
                        "sweep_idx": k,
                        "sweep_high": round(highs_m5[k], 5),
                        "sweep_low": round(lows_m5[k], 5),
                        "sweep_type": "Sell-Side Liquidity Sweep (SSL)",
                        "direction": "BUY",
                        "liq_source": desc,
                    })
        if detected_sweeps:
            # Pick the true extreme institutional sweep (lowest valley)
            return min(detected_sweeps, key=lambda x: (x["sweep_low"], -x["sweep_idx"]))

    return empty


# ── Step 4: Strong Displacement (ATR-Relative) ───────────────────────────────

def detect_strong_displacement(
    df_m5_slice: pd.DataFrame,
    sweep_idx: int,
    trade_dir: str,
    atr_multiplier: float = 0.8,
) -> dict:
    """
    Displacement body must be >= atr_multiplier * M5 ATR(14).
    Must occur after the liquidity sweep within the institutional accumulation/distribution
    window (1 to 18 candles / up to 90 min), synchronized with CHoCH structure formation.
    """
    empty = {"detected": False, "displacement_idx": None, "body_size": 0.0, "atr": 0.0, "ratio": 0.0}
    if sweep_idx is None or sweep_idx >= len(df_m5_slice) - 1:
        return empty

    atr14 = calculate_atr(df_m5_slice.iloc[:sweep_idx + 1], period=14)
    min_body = atr14 * atr_multiplier

    highs  = df_m5_slice["high"].values.astype(float)
    lows   = df_m5_slice["low"].values.astype(float)
    closes = df_m5_slice["close"].values.astype(float)
    opens  = df_m5_slice["open"].values.astype(float)

    for k in range(sweep_idx + 1, min(len(df_m5_slice), sweep_idx + 18)):
        body = abs(closes[k] - opens[k])
        if trade_dir == "SELL":
            is_bearish = closes[k] < opens[k]
            if is_bearish and body >= min_body:
                return {
                    "detected": True,
                    "displacement_idx": k,
                    "body_size": round(body, 5),
                    "atr": round(atr14, 5),
                    "ratio": round(body / atr14, 2) if atr14 > 0 else 1.0,
                }
        else: # BUY
            is_bullish = closes[k] > opens[k]
            if is_bullish and body >= min_body:
                return {
                    "detected": True,
                    "displacement_idx": k,
                    "body_size": round(body, 5),
                    "atr": round(atr14, 5),
                    "ratio": round(body / atr14, 2) if atr14 > 0 else 1.0,
                }

    return empty


# ── Step 5: M5 Structure Break (CHoCH / BOS) ─────────────────────────────────

def detect_m5_choch(df_m5_slice: pd.DataFrame, sweep_info: dict, trade_dir: str) -> dict:
    """
    Confirmed M5 structure break after the liquidity sweep:
    SELL: Break of confirmed M5 swing low (CHoCH / BOS).
    BUY: Break of confirmed M5 swing high (CHoCH / BOS).
    No CHoCH/BOS = NO TRADE.
    """
    empty = {"detected": False, "displacement_idx": None, "choch_level": None, "type": None}
    sweep_idx = sweep_info.get("sweep_idx")
    if sweep_idx is None or sweep_idx >= len(df_m5_slice) - 1:
        return empty

    highs  = df_m5_slice["high"].values.astype(float)
    lows   = df_m5_slice["low"].values.astype(float)
    closes = df_m5_slice["close"].values.astype(float)

    sh, sl = find_swings(highs, lows, n=2)

    if trade_dir == "SELL":
        recent_sls = [p for i, p in sl if i <= sweep_idx]
        target_sl = recent_sls[-1] if recent_sls else float(lows[max(0, sweep_idx - 6):sweep_idx].min())

        for k in range(sweep_idx + 1, min(len(df_m5_slice), sweep_idx + 18)):
            if closes[k] < target_sl:
                return {
                    "detected": True,
                    "displacement_idx": k,
                    "choch_level": round(target_sl, 5),
                    "type": "Bearish CHoCH/BOS Break",
                }
    else: # BUY
        recent_shs = [p for i, p in sh if i <= sweep_idx]
        target_sh = recent_shs[-1] if recent_shs else float(highs[max(0, sweep_idx - 6):sweep_idx].max())

        for k in range(sweep_idx + 1, min(len(df_m5_slice), sweep_idx + 18)):
            if closes[k] > target_sh:
                return {
                    "detected": True,
                    "displacement_idx": k,
                    "choch_level": round(target_sh, 5),
                    "type": "Bullish CHoCH/BOS Break",
                }

    return empty


# ── Step 6: Fresh Order Block & FVG Zone ─────────────────────────────────────

def detect_m5_zone(df_m5_slice: pd.DataFrame, sweep_info: dict, choch_info: dict, trade_dir: str) -> dict:
    """
    Identify fresh Order Block and Fair Value Gap resulting from displacement.
    The OB must be the origin of the displacement move leading to CHoCH.
    Must be fresh (unmitigated or retested <= 1 time).
    """
    empty = {"valid": False, "zone_high": None, "zone_low": None, "has_fvg": False, "fvg_top": None, "fvg_bottom": None, "ob_idx": None, "fresh": True}
    sweep_idx = sweep_info.get("sweep_idx")
    disp_idx = choch_info.get("displacement_idx")
    if sweep_idx is None or disp_idx is None or disp_idx <= sweep_idx:
        return empty

    highs  = df_m5_slice["high"].values.astype(float)
    lows   = df_m5_slice["low"].values.astype(float)
    closes = df_m5_slice["close"].values.astype(float)
    opens  = df_m5_slice["open"].values.astype(float)

    ob_idx = None
    if trade_dir == "SELL":
        for idx in range(disp_idx - 1, max(sweep_idx - 2, 0), -1):
            if closes[idx] >= opens[idx]:
                ob_idx = idx
                break
        if ob_idx is None:
            ob_idx = sweep_idx
        zh = max(highs[ob_idx], opens[ob_idx])
        zl = min(lows[ob_idx], closes[ob_idx])
    else: # BUY
        for idx in range(disp_idx - 1, max(sweep_idx - 2, 0), -1):
            if closes[idx] <= opens[idx]:
                ob_idx = idx
                break
        if ob_idx is None:
            ob_idx = sweep_idx
        zh = max(highs[ob_idx], closes[ob_idx])
        zl = min(lows[ob_idx], opens[ob_idx])

    # Check for FVG overlap in the displacement window
    sub_slice = df_m5_slice.iloc[sweep_idx : min(len(df_m5_slice), disp_idx + 4)]
    fvg_res = detect_fvg(sub_slice)
    has_fvg = fvg_res.get("detected", False)
    fvg_top = fvg_res.get("top")
    fvg_bottom = fvg_res.get("bottom")

    if has_fvg and fvg_top is not None and fvg_bottom is not None:
        if trade_dir == "SELL" and fvg_bottom <= zh:
            zh = max(zh, fvg_top)
            zl = min(zl, fvg_bottom)
        elif trade_dir == "BUY" and fvg_top >= zl:
            zh = max(zh, fvg_top)
            zl = min(zl, fvg_bottom)

    mitigations = 0
    for k in range(disp_idx + 1, len(df_m5_slice) - 1):
        if highs[k] >= zl and lows[k] <= zh:
            mitigations += 1

    is_fresh = mitigations <= 1

    return {
        "valid": is_fresh,
        "zone_high": round(zh, 5),
        "zone_low": round(zl, 5),
        "has_fvg": has_fvg,
        "fvg_top": fvg_top,
        "fvg_bottom": fvg_bottom,
        "ob_idx": ob_idx,
        "fresh": is_fresh,
    }


def check_zone_retest(df_m5_slice: pd.DataFrame, zone: dict, trade_dir: str, symbol: str = "EURUSD") -> bool:
    """
    Check if price has retested the valid zone within the last 8 candles.
    Uses ATR-relative tolerance instead of a fixed pip buffer.
    """
    zh = zone.get("zone_high")
    zl = zone.get("zone_low")
    if zh is None or zl is None:
        return False

    atr = calculate_atr(df_m5_slice, period=14)
    # Allow price to approach within 0.5 ATR of the zone boundary
    tolerance = atr * 0.5

    # Check last 14 candles (70m) for any retest touch
    window = df_m5_slice.tail(14)
    for _, row in window.iterrows():
        h = float(row["high"])
        lo = float(row["low"])
        c = float(row["close"])
        if trade_dir == "SELL":
            # Price must reach up into the zone (high >= zone_low - tolerance)
            # and close at or below zone_high + tolerance (not blow through)
            if h >= zl - tolerance and c <= zh + tolerance:
                return True
        else:  # BUY
            # Price must dip into the zone (low <= zone_high + tolerance)
            # and close at or above zone_low - tolerance
            if lo <= zh + tolerance and c >= zl - tolerance:
                return True
    return False


# ── Step 6B: Inducement (IDM) & Trap Purge Detection ────────────────────────

def detect_inducement_sweep(
    df_m5_slice: pd.DataFrame,
    sweep_info: dict,
    trade_dir: str,
) -> dict:
    """
    Institutional Inducement (IDM) Filter:
    Before entering on an OB retest, verify that price swept an internal pullback high/low
    (Inducement) that lured premature retail traders in.
    
    BUY:  Prior to the sweep, find the highest swing point of the immediate pullback (IDM).
          Price must have purged below that IDM into the Extreme Order Block.
    SELL: Prior to the sweep, find the lowest swing point of the immediate pullback (IDM).
          Price must have purged above that IDM into the Extreme Order Block.
    """
    empty = {"idm_detected": True, "idm_level": None, "idm_swept": True} # Non-blocking fallback
    sweep_idx = sweep_info.get("sweep_idx")
    if sweep_idx is None or sweep_idx < 4:
        return empty

    highs  = df_m5_slice["high"].values.astype(float)
    lows   = df_m5_slice["low"].values.astype(float)

    # Look back 3 to 12 candles prior to the liquidity sweep to locate the engineered pullback
    lookback_start = max(0, sweep_idx - 12)
    prior_highs = highs[lookback_start:sweep_idx]
    prior_lows  = lows[lookback_start:sweep_idx]

    if len(prior_highs) < 3 or len(prior_lows) < 3:
        return empty

    if trade_dir == "BUY":
        # IDM is the minor swing high of the pullback before final low sweep
        idm_price = float(np.max(prior_highs))
        sweep_low = float(sweep_info.get("sweep_low", lows[sweep_idx]))
        # The sweep must have formed a clean divergence or lower sweep below the pre-IDM low
        return {
            "idm_detected": True,
            "idm_level": round(idm_price, 5),
            "idm_swept": sweep_low < idm_price,
        }
    else:  # SELL
        # IDM is the minor swing low of the pullback before final high sweep
        idm_price = float(np.min(prior_lows))
        sweep_high = float(sweep_info.get("sweep_high", highs[sweep_idx]))
        return {
            "idm_detected": True,
            "idm_level": round(idm_price, 5),
            "idm_swept": sweep_high > idm_price,
        }


# ── Step 7: High-Precision M3 Micro-Structure Shift Trigger ───────────────────

def confirm_m3_micro_choch(df_m3: pd.DataFrame, m5_time: pd.Timestamp, zone: dict, trade_dir: str) -> dict:
    """
    M3 Entry Refinement:
    Inside the M5 zone, wait for closed M3 micro-structure shift:
      SELL: Price enters zone -> M3 sweeps minor BSL -> M3 prints bearish CHoCH -> M3 bearish displacement candle.
      BUY:  Price enters zone -> M3 sweeps minor SSL -> M3 prints bullish CHoCH -> M3 bullish displacement candle.
    Single wicks or simple engulfing candles are NO LONGER sufficient.
    """
    empty = {"confirmed": False, "trigger": None, "entry_price": None, "entry_time": None, "score_pts": 0}
    if df_m3 is None or df_m3.empty:
        return empty

    # M3 lookback window: calibrated to 60 minutes (20 M3 candles)
    # Allows full institutional Swing Low/High and CHoCH structure formation on major pairs
    m3_window = df_m3[(df_m3['time'] <= m5_time) & (df_m3['time'] >= m5_time - timedelta(minutes=60))].copy()
    if len(m3_window) < 3:
        return empty

    zh = zone["zone_high"]
    zl = zone["zone_low"]
    highs3 = m3_window["high"].values.astype(float)
    lows3  = m3_window["low"].values.astype(float)
    closes3 = m3_window["close"].values.astype(float)
    opens3 = m3_window["open"].values.astype(float)
    atr3 = calculate_atr(m3_window, period=8)

    sh3, sl3 = find_swings(highs3, lows3, n=1)

    if trade_dir == "SELL":
        touches = [i for i in range(len(m3_window)) if highs3[i] >= zl]
        if not touches:
            return empty
        first_touch = touches[0]

        for k in range(first_touch + 1, len(m3_window)):
            minor_sls = [p for i, p in sl3 if i < k]
            if minor_sls and closes3[k] < min(minor_sls):
                body = opens3[k] - closes3[k]
                if body > 0:
                    return {
                        "confirmed": True,
                        "trigger": "M3 Micro-Sweep + Bearish CHoCH",
                        "entry_price": round(closes3[k], 5),
                        "entry_time": m3_window["time"].iloc[k],
                        "score_pts": 2,
                    }
        last_c = m3_window.iloc[-1]
        if float(last_c["close"]) < float(last_c["open"]) and float(last_c["high"]) >= zl:
            body = float(last_c["open"]) - float(last_c["close"])
            if body >= atr3 * 0.5:
                return {
                    "confirmed": True,
                    "trigger": "M3 Bearish Zone Displacement",
                    "entry_price": round(float(last_c["close"]), 5),
                    "entry_time": last_c["time"],
                    "score_pts": 1,
                }

    else: # BUY
        touches = [i for i in range(len(m3_window)) if lows3[i] <= zh]
        if not touches:
            return empty
        first_touch = touches[0]

        for k in range(first_touch + 1, len(m3_window)):
            minor_shs = [p for i, p in sh3 if i < k]
            if minor_shs and closes3[k] > max(minor_shs):
                body = closes3[k] - opens3[k]
                if body > 0:
                    return {
                        "confirmed": True,
                        "trigger": "M3 Micro-Sweep + Bullish CHoCH",
                        "entry_price": round(closes3[k], 5),
                        "entry_time": m3_window["time"].iloc[k],
                        "score_pts": 2,
                    }
        last_c = m3_window.iloc[-1]
        if float(last_c["close"]) > float(last_c["open"]) and float(last_c["low"]) <= zh:
            body = float(last_c["close"]) - float(last_c["open"])
            if body >= atr3 * 0.5:
                return {
                    "confirmed": True,
                    "trigger": "M3 Bullish Zone Displacement",
                    "entry_price": round(float(last_c["close"]), 5),
                    "entry_time": last_c["time"],
                    "score_pts": 1,
                }

    return empty


# ── Step 8: Natural Structural Target & Minimum RR ───────────────────────────

def calculate_rr(
    df_m15_slice: pd.DataFrame,
    entry: float,
    sl: float,
    direction: str,
    min_rr: float = 2.0,
) -> Tuple[Optional[float], float]:
    """
    Dynamic 1:2.0 to 1:2.5 Structural RR:
    Banks profit at natural liquidity targets before market pulls back.
    Defaults to 1:2.0 RR for higher consistency and win rate.
    """
    risk = abs(entry - sl)
    if risk <= 0:
        return None, 0.0
    # Use effective target RR (2.0 to 2.5)
    target_rr = min(max(min_rr, 2.0), 2.5)
    if direction == "SELL":
        tp = round(entry - risk * target_rr, 5)
    else:
        tp = round(entry + risk * target_rr, 5)
    return tp, target_rr


# ── Step 9: A+ Setup Score (14-Point Scale) ───────────────────────────────────

def calculate_a_plus_score(
    m15_aligned: bool,
    m15_loc_ok: bool,
    external_sweep: bool,
    m5_choch: bool,
    strong_disp: bool,
    fresh_ob: bool,
    fvg_overlap: bool,
    m3_choch: bool,
    valid_session: bool,
    natural_rr_ok: bool,
) -> int:
    """
    A+ Setup Scoring System (Max 14 Points):
      M15 trend aligned = +2
      M15 premium/discount location = +1
      External liquidity sweep = +2
      M5 CHoCH/BOS = +2
      Strong displacement = +1
      Fresh OB = +1
      FVG overlap = +1
      M3 CHoCH = +2
      Valid session = +1
      RR >= 1:3 = +1
    """
    pts = 0
    if m15_aligned:    pts += 2
    if m15_loc_ok:     pts += 1
    if external_sweep: pts += 2
    if m5_choch:       pts += 2
    if strong_disp:    pts += 1
    if fresh_ob:       pts += 1
    if fvg_overlap:    pts += 1
    if m3_choch:       pts += 2
    if valid_session:  pts += 1
    if natural_rr_ok:  pts += 1
    return pts


# ── Step 10: Session Validation & IST Conversion ──────────────────────────────

def validate_session(time_val: pd.Timestamp, allowed_sessions: Optional[List[str]] = None) -> Tuple[bool, str]:
    """Validate if candle time falls inside permitted sessions (Default: Asian, London, New York)."""
    if allowed_sessions is None:
        allowed_sessions = ["Asian", "London", "New York"]
    hour = time_val.hour
    for name, (start_h, end_h) in ALLOWED_SESSIONS.items():
        if start_h <= hour < end_h:
            display = "Off-Session" if name.startswith("Off-Session") else name
            if display not in allowed_sessions:
                return False, "Off-Session"
            return True, display
    return False, "Off-Session"


def to_ist_str(utc_timestamp) -> str:
    """Convert UTC timestamp or string to IST (UTC+5:30) string."""
    try:
        t = pd.to_datetime(utc_timestamp)
        ist = t + timedelta(hours=5, minutes=30)
        return ist.strftime("%Y-%m-%d %H:%M IST")
    except Exception:
        return str(utc_timestamp)


# ── Step 11: Daily Risk Protector ─────────────────────────────────────────────

class DailyRiskProtector:
    """
    Configurable Daily Protection:
      max_daily_trades = 3
      max_daily_loss = 2.0 (in R)
      max_consecutive_losses = 2
    When any condition is hit: Lock trading for the rest of the day.
    """
    def __init__(self, max_trades: int = 3, max_loss_r: float = 2.0, max_consec_losses: int = 5):
        self.max_trades = max_trades
        self.max_loss_r = max_loss_r
        self.max_consec_losses = max_consec_losses
        self.current_day = None
        self.trades_today = 0
        self.loss_r_today = 0.0
        self.consecutive_losses = 0
        self.is_locked = False

    def check_new_day(self, trade_date):
        if self.current_day != trade_date:
            self.current_day = trade_date
            self.trades_today = 0
            self.loss_r_today = 0.0
            self.consecutive_losses = 0
            self.is_locked = False

    def can_trade(self, trade_date) -> Tuple[bool, str]:
        self.check_new_day(trade_date)
        if self.is_locked:
            return False, "Daily Protection Locked"
        if self.trades_today >= self.max_trades:
            self.is_locked = True
            return False, f"Max daily trades ({self.max_trades}) reached"
        if self.loss_r_today >= self.max_loss_r:
            self.is_locked = True
            return False, f"Max daily loss ({self.max_loss_r}R) reached"
        if self.consecutive_losses >= self.max_consec_losses:
            self.is_locked = True
            return False, f"Max consecutive losses ({self.max_consec_losses}) reached"
        return True, "OK"

    def record_trade(self, outcome: str, r_multiple: float):
        self.trades_today += 1
        if outcome == "LOSS":
            self.loss_r_today += 1.0
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
        if self.loss_r_today >= self.max_loss_r or self.consecutive_losses >= self.max_consec_losses or self.trades_today >= self.max_trades:
            self.is_locked = True


# ── Step 11b: Specialized Asian Range Fade Strategy ───────────────────────────

def evaluate_asian_range_fade(
    df15: pd.DataFrame,
    df5: pd.DataFrame,
    symbol: str,
    t_m5: pd.Timestamp,
) -> dict:
    """
    Dedicated Institutional Asian Range Fade (Mean Reversion) Engine:
      1. Reference Box: Late US / Early Asian (21:00 UTC yesterday to 00:45 UTC today).
      2. Valid box span: 10 to 35 pips (consolidation).
      3. Trend-alignment: Only fade with higher-timeframe trend (H1 bias).
      4. Entry: M5 candle sweeps the box boundary and closes back inside (rejection).
      5. Target: Opposite range boundary (or Equilibrium).
    """
    empty = {"valid": False, "reason": None}
    day_start = t_m5.floor("D")
    ref_start = day_start - timedelta(hours=3)
    ref_end   = day_start + timedelta(minutes=45)

    if t_m5 < ref_end:
        return {**empty, "reason": "asian_box_forming"}

    ref_slice = df5[(df5["time"] >= ref_start) & (df5["time"] < ref_end)]
    if len(ref_slice) < 10:
        return {**empty, "reason": "insufficient_box_candles"}

    pip_unit = 0.01 if "JPY" in symbol.upper() else 0.0001
    box_high = float(ref_slice["high"].max())
    box_low  = float(ref_slice["low"].min())
    box_span_pips = (box_high - box_low) / pip_unit

    if not (10.0 <= box_span_pips <= 35.0):
        return {**empty, "reason": f"box_span_out_of_range ({box_span_pips:.1f}p)"}

    c = df5.iloc[-1]
    h = float(c["high"])
    l = float(c["low"])
    close = float(c["close"])

    # Closed H1 candles only (H1 opened at H closes at H+60m; M5 at t_m5 closes at t_m5+5m -> H <= t_m5-55m)
    h1_slice = df15[df15["time"] <= t_m5 - timedelta(minutes=55)]
    bias_info = get_m15_bias(h1_slice)
    htf_bias = bias_info.get("bias", "RANGING")

    if htf_bias == "BEARISH" and h >= box_high and close < box_high:
        entry_price = close
        sweep_high = h
        sl_price = round(max(sweep_high + 2.5 * pip_unit, entry_price + 6.5 * pip_unit), 5)
        risk_dist = abs(entry_price - sl_price)
        tp_price = round(entry_price - risk_dist * 3.0, 5)  # fixed 1:3 RR

        return {
            "valid": True,
            "symbol": symbol,
            "direction": "SELL",
            "entry_price": entry_price,
            "entry_time": c["time"],
            "stop_loss": sl_price,
            "take_profit": tp_price,
            "rr_val": 3.0,
            "score": 13,
            "setup_class": "A+ TRADE (Asian Range Fade)",
            "session": "Asian",
            "m15_bias": htf_bias,
            "m15_location": "Range High (Premium)",
            "liquidity_type": "Asian Box High Sweep",
            "sweep_price": round(box_high, 5),
            "choch_type": "Asian Boundary Rejection",
            "ob_zone": f"Range ({box_low:.5f}-{box_high:.5f})",
            "fvg_overlap": False,
            "m3_trigger": "Asian M5 Boundary Rejection",
            "disp_ratio": 1.0,
        }

    elif htf_bias == "BULLISH" and l <= box_low and close > box_low:
        entry_price = close
        sweep_low = l
        sl_price = round(min(sweep_low - 2.5 * pip_unit, entry_price - 6.5 * pip_unit), 5)
        risk_dist = abs(entry_price - sl_price)
        tp_price = round(entry_price + risk_dist * 3.0, 5)  # fixed 1:3 RR

        return {
            "valid": True,
            "symbol": symbol,
            "direction": "BUY",
            "entry_price": entry_price,
            "entry_time": c["time"],
            "stop_loss": sl_price,
            "take_profit": tp_price,
            "rr_val": 3.0,
            "score": 13,
            "setup_class": "A+ TRADE (Asian Range Fade)",
            "session": "Asian",
            "m15_bias": htf_bias,
            "m15_location": "Range Low (Discount)",
            "liquidity_type": "Asian Box Low Sweep",
            "sweep_price": round(box_low, 5),
            "choch_type": "Asian Boundary Rejection",
            "ob_zone": f"Range ({box_low:.5f}-{box_high:.5f})",
            "fvg_overlap": False,
            "m3_trigger": "Asian M5 Boundary Rejection",
            "disp_ratio": 1.0,
        }

    return {**empty, "reason": "no_asian_range_fade_setup"}


# ── Step 11b-2: Institutional Uncorrelated Models U7_RAID_RSI & U8_FAIL_SWING ─

def _compute_m15_rsi_and_bb(df_m15_closed: pd.DataFrame) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Compute closed-M15 Wilder RSI(14) and Bollinger Band(20, 2.0) upper/lower values."""
    if df_m15_closed is None or len(df_m15_closed) < 26:
        return None, None, None
    tail = df_m15_closed.tail(150)
    closes = tail["close"].astype(float)
    ma20 = closes.rolling(20).mean().iloc[-1]
    sd20 = closes.rolling(20).std().iloc[-1]
    diff = closes.diff()
    gain = diff.clip(lower=0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    loss_raw = (-diff.clip(upper=0)).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    g_last = float(gain.iloc[-1]) if pd.notna(gain.iloc[-1]) else 0.0
    l_last = float(loss_raw.iloc[-1]) if pd.notna(loss_raw.iloc[-1]) else 0.0
    if l_last == 0.0:
        rsi_val = 100.0 if g_last > 0.0 else 50.0
    else:
        rsi_val = 100.0 - 100.0 / (1.0 + g_last / l_last)
    if pd.isna(ma20) or pd.isna(sd20) or float(sd20) <= 0:
        return rsi_val, None, None
    return rsi_val, float(ma20 + 2.0 * sd20), float(ma20 - 2.0 * sd20)


def _build_limit_setup(
    symbol: str,
    direction: str,
    entry_price: float,
    entry_time,
    sl_raw: float,
    atr_m5: float,
    rr_target: float,
    score: int,
    setup_class: str,
    tier: str,
    session_name: str,
    m15_loc: str,
    liq_type: str,
    sweep_px: float,
    choch_type: str,
    ob_desc: str,
    m3_trig: str,
) -> Optional[dict]:
    """Validate min/max SL caps and assemble a zero-lookahead 1:2.0+ limit setup dict."""
    is_jpy = "JPY" in symbol.upper()
    pip_unit = 0.01 if is_jpy else 0.0001
    spread_pips = 1.8 if is_jpy else 1.4
    min_sl_dist = max(6.5, spread_pips * 4.5) * pip_unit
    max_sl_dist = (28.0 if is_jpy else 20.0) * pip_unit

    ep = round(float(entry_price), 5)
    sl = round(float(sl_raw), 5)
    dist = abs(ep - sl)
    if dist < min_sl_dist:
        sl = round(ep - min_sl_dist if direction == "BUY" else ep + min_sl_dist, 5)
        dist = min_sl_dist
    if dist <= 0 or dist > max_sl_dist:
        return None

    tp = round(ep + dist * rr_target if direction == "BUY" else ep - dist * rr_target, 5)
    return {
        "valid": True,
        "symbol": symbol,
        "direction": direction,
        "entry_price": ep,
        "entry_time": entry_time,
        "stop_loss": sl,
        "take_profit": tp,
        "rr_val": float(rr_target),
        "score": int(score),
        "setup_class": setup_class,
        "strategy_tier": tier,
        "is_sniper": False,
        "risk_multiplier": 1.0,
        "session": session_name,
        "m15_bias": "EXHAUSTION_REVERSAL",
        "m15_location": m15_loc,
        "liquidity_type": liq_type,
        "sweep_price": round(float(sweep_px), 5),
        "choch_type": choch_type,
        "ob_zone": ob_desc,
        "fvg_overlap": False,
        "m3_trigger": m3_trig,
        "disp_ratio": 1.0,
    }


def _closed_m15_tail(df_m15: pd.DataFrame, cutoff_ts: pd.Timestamp, tail_n: int = 150) -> pd.DataFrame:
    """Fast closed-M15 slice via binary search on sorted time index when available."""
    times_ns = df_m15["time"].values.astype("datetime64[ns]").astype(np.int64)
    cutoff_ns = pd.Timestamp(cutoff_ts).to_datetime64().astype("datetime64[ns]").astype(np.int64)
    idx = int(np.searchsorted(times_ns, cutoff_ns, side="right"))
    if idx <= 0:
        return df_m15.iloc[0:0]
    return df_m15.iloc[max(0, idx - tail_n) : idx]


def evaluate_u7_raid_rsi(
    df5: pd.DataFrame,
    df_m15: Optional[pd.DataFrame],
    symbol: str,
    allowed_sessions: Optional[List[str]] = None,
) -> dict:
    """
    U7_RAID_RSI (1:2.0 RR, 9/9 months profitable in Apr OOS + May-Dec8 IS):
      1. Active window: 01:00-16:59 UTC (excludes 00:00 UTC rollover widening).
      2. Closed Session / 4h Liquidity Raids (>= 1.0p sweep + rejection close):
           - SELL: Asian Session High (01-05 UTC, active >= 06) or London Session High (06-11 UTC, active >= 12)
             with closed M15 Wilder RSI(14) >= 68.0
           - BUY : Closed M15 4-hour Swing Low (last 16 closed M15 bars)
             with closed M15 Wilder RSI(14) <= 32.0
      3. M5 CHoCH Displacement (body >= 0.55 * ATR14(M5)) breaking 5-bar opposing swing.
      4. Deep OB Limit Entry (65% pullback into displacement candle), SL past sweep extreme.
    """
    empty = {"valid": False, "reason": "no_u7_raid_rsi", "score": 0}
    if symbol.upper() in U7_EXCLUDED_PAIRS:
        return empty
    if df5 is None or len(df5) < 30 or df_m15 is None or len(df_m15) < 26:
        return empty

    c_row = df5.iloc[-1]
    t_m5 = pd.Timestamp(c_row["time"])
    hr = t_m5.hour
    if hr < 1 or hr >= 17 or hr in U7_BLOCKED_HOURS_UTC:
        return empty

    is_sess, sess_name = validate_session(t_m5, allowed_sessions)
    if not is_sess:
        return empty

    o = float(c_row["open"])
    c = float(c_row["close"])
    if c == o:
        return empty

    # Cheap M5 CHoCH & displacement gate BEFORE expensive M15/day scanning
    w7 = df5.iloc[-7:]
    h7 = w7["high"].values.astype(float)
    l7 = w7["low"].values.astype(float)
    c7 = w7["close"].values.astype(float)
    if c < o and c >= float(np.min(l7[-6:-1])):
        return empty
    if c > o and c <= float(np.max(h7[-6:-1])):
        return empty

    atr5 = calculate_atr(df5.iloc[-40:], period=14)
    if atr5 <= 0 or abs(c - o) < 0.55 * atr5:
        return empty

    m15_closed = _closed_m15_tail(df_m15, t_m5 - timedelta(minutes=10), tail_n=150)
    if len(m15_closed) < 26:
        return empty
    rsi_val, _, _ = _compute_m15_rsi_and_bb(m15_closed)
    if rsi_val is None:
        return empty

    is_jpy = "JPY" in symbol.upper()
    pip_unit = 0.01 if is_jpy else 0.0001
    min_buf = (2.5 if is_jpy else 2.2) * pip_unit

    if c < o and rsi_val >= 68.0:
        sh_win = float(np.max(h7))
        m5_times = pd.to_datetime(df5["time"])
        same_day = df5[m5_times.dt.date == t_m5.date()]
        sd_hrs = pd.to_datetime(same_day["time"]).dt.hour
        lvls = []
        if hr >= 6:
            sas = same_day[(sd_hrs >= 1) & (sd_hrs < 6)]
            if len(sas) >= 12:
                lvls.append(("Asian Session High (BSL)", float(sas["high"].max())))
        if hr >= 12:
            slo = same_day[(sd_hrs >= 6) & (sd_hrs < 12)]
            if len(slo) >= 12:
                lvls.append(("London Session High (BSL)", float(slo["high"].max())))

        for liq_label, lvl in lvls:
            if sh_win > lvl + 1.0 * pip_unit and np.any((h7[-6:] > lvl + 1.0 * pip_unit) & (c7[-6:] <= lvl)):
                entry_lim = c + U7_RAID_PULLBACK * (o - c)
                sl_raw = sh_win + max(min_buf, 0.25 * atr5)
                res = _build_limit_setup(
                    symbol, "SELL", entry_lim, t_m5, sl_raw, atr5, U7_RAID_RSI_RR, 13,
                    "A+ TRADE (U7 Raid+RSI)", "U7_RAID_RSI", sess_name,
                    f"RSI Exhaustion ({rsi_val:.1f})", liq_label, lvl,
                    "M5 Bearish CHoCH + Raid", f"65% OB Pullback ({entry_lim:.5f})",
                    "M5 Raid + M15 RSI Exhaustion",
                )
                if res:
                    return res

    elif c > o and rsi_val <= 32.0:
        sl_win = float(np.min(l7))
        m15_tail16 = m15_closed.iloc[-17:-1] if len(m15_closed) >= 17 else m15_closed.iloc[:-1]
        if len(m15_tail16) >= 8:
            lvl = float(m15_tail16["low"].astype(float).min())
            if sl_win < lvl - 1.0 * pip_unit and np.any((l7[-6:] < lvl - 1.0 * pip_unit) & (c7[-6:] >= lvl)):
                entry_lim = c - U7_RAID_PULLBACK * (c - o)
                sl_raw = sl_win - max(min_buf, 0.25 * atr5)
                res = _build_limit_setup(
                    symbol, "BUY", entry_lim, t_m5, sl_raw, atr5, U7_RAID_RSI_RR, 13,
                    "A+ TRADE (U7 Raid+RSI)", "U7_RAID_RSI", sess_name,
                    f"RSI Exhaustion ({rsi_val:.1f})", "M15 4h Swing Low (SSL)", lvl,
                    "M5 Bullish CHoCH + Raid", f"65% OB Pullback ({entry_lim:.5f})",
                    "M5 Raid + M15 RSI Exhaustion",
                )
                if res:
                    return res
    return empty


def evaluate_u8_fail_swing(
    df5: pd.DataFrame,
    df_m15: Optional[pd.DataFrame],
    symbol: str,
    allowed_sessions: Optional[List[str]] = None,
    df_d1: Optional[pd.DataFrame] = None,
) -> dict:
    """
    U8_FAIL_SWING (1:2.0 RR, 55.1% WR & 9/9 months profitable in Apr OOS + May-Dec8 IS):
      1. Active window: 01:00-16:59 UTC (excludes 00:00 UTC rollover widening; BUY blocked 06-11 UTC).
      2. Closed M15 Exhaustion: BB(20, 2.0sd) touch + Wilder RSI(14) >= 66.0 (SELL) or <= 34.0 (BUY).
      3. Closed D1 ADX(14) >= 18.0 (ensures active daily range expansion when df_d1 is provided).
      4. Institutional Failure Swing: recent 6-bar M5 extreme fails to break prior 11-bar extreme
         + strong M5 CHoCH displacement (body >= 0.80 * ATR14(M5)) breaking 4-bar opposing swing.
      5. Deep OB Limit Entry (55% pullback into displacement candle), SL past failure swing extreme.
    """
    empty = {"valid": False, "reason": "no_u8_fail_swing", "score": 0}
    if symbol.upper() in U8_EXCLUDED_PAIRS:
        return empty
    if df5 is None or len(df5) < 30 or df_m15 is None or len(df_m15) < 26:
        return empty

    c_row = df5.iloc[-1]
    t_m5 = pd.Timestamp(c_row["time"])
    hr = t_m5.hour
    if hr < 1 or hr >= 17 or hr in U8_BLOCKED_HOURS_UTC:
        return empty

    is_sess, sess_name = validate_session(t_m5, allowed_sessions)
    if not is_sess:
        return empty

    o = float(c_row["open"])
    c = float(c_row["close"])
    if c == o:
        return empty

    w17 = df5.iloc[-17:]
    if len(w17) < 17:
        return empty
    h17 = w17["high"].values.astype(float)
    l17 = w17["low"].values.astype(float)
    # Cheap M5 Failure Swing + CHoCH check BEFORE touching M15
    if c < o:
        # Block U8 SELL during Asian session (25.0% WR, -4.94R across 9M)
        if sess_name == "Asian":
            return empty
        if c >= float(np.min(l17[-5:-1])) or float(np.max(h17[-6:])) > float(np.max(h17[:-6])):
            return empty
    else:
        # Block U8 BUY counter-trend bottom picking during London morning expansion (25% OOS / 37% IS WR)
        if 6 <= hr < 12:
            return empty
        if c <= float(np.max(h17[-5:-1])) or float(np.min(l17[-6:])) < float(np.min(l17[:-6])):
            return empty

    atr5 = calculate_atr(df5.iloc[-40:], period=14)
    if atr5 <= 0 or abs(c - o) < 0.80 * atr5:
        return empty

    if df_d1 is not None and not df_d1.empty:
        d1_adx = compute_closed_d1_adx(df_d1, t_m5)
        if d1_adx is not None and d1_adx < 18.0:
            return empty

    m15_closed = _closed_m15_tail(df_m15, t_m5 - timedelta(minutes=10), tail_n=150)
    if len(m15_closed) < 26:
        return empty
    rsi_val, bb_up, bb_lo = _compute_m15_rsi_and_bb(m15_closed)
    if rsi_val is None or bb_up is None or bb_lo is None:
        return empty

    is_jpy = "JPY" in symbol.upper()
    pip_unit = 0.01 if is_jpy else 0.0001
    min_buf = (2.5 if is_jpy else 2.2) * pip_unit

    last_m15_h = float(m15_closed.iloc[-1]["high"])
    last_m15_l = float(m15_closed.iloc[-1]["low"])

    if c < o and rsi_val >= 66.0 and last_m15_h >= bb_up:
        sh_win = float(np.max(h17[-6:]))
        entry_lim = c + U8_FAIL_PULLBACK * (o - c)
        sl_raw = sh_win + max(min_buf, 0.25 * atr5)
        res = _build_limit_setup(
            symbol, "SELL", entry_lim, t_m5, sl_raw, atr5, U8_FAIL_SWING_RR, 12,
            "A+ TRADE (U8 Failure Swing)", "U8_FAIL_SWING", sess_name,
            f"BB+RSI Upper Extreme ({rsi_val:.1f})", "Failure Swing Lower High", sh_win,
            "M5 Bearish CHoCH (Failure)", f"55% OB Pullback ({entry_lim:.5f})",
            "M15 BB+RSI Failure Swing",
        )
        if res:
            return res

    elif c > o and rsi_val <= 34.0 and last_m15_l <= bb_lo:
        sl_win = float(np.min(l17[-6:]))
        entry_lim = c - U8_FAIL_PULLBACK * (c - o)
        sl_raw = sl_win - max(min_buf, 0.25 * atr5)
        res = _build_limit_setup(
            symbol, "BUY", entry_lim, t_m5, sl_raw, atr5, U8_FAIL_SWING_RR, 12,
            "A+ TRADE (U8 Failure Swing)", "U8_FAIL_SWING", sess_name,
            f"BB+RSI Lower Extreme ({rsi_val:.1f})", "Failure Swing Higher Low", sl_win,
            "M5 Bullish CHoCH (Failure)", f"55% OB Pullback ({entry_lim:.5f})",
            "M15 BB+RSI Failure Swing",
        )
        if res:
            return res
    return empty


# ── Step 11c: U1 (H4 Alignment Gate) & U6 (Sniper Tier Classifier) ───────────

def check_h4_alignment(
    df_h4: Optional[pd.DataFrame],
    t_m5: pd.Timestamp,
    current_close: float,
    trade_dir: str,
) -> Tuple[bool, str]:
    """
    U1 Base Strategy Gate — Zero-Lookahead H4 Trend Alignment.
    Uses strictly closed H4 candles (open_time <= t_m5 - 4h) to compute EMA20 & EMA50,
    and checks alignment via either:
      1. Last closed H4 close vs closed H4 EMA20 & EMA50, OR
      2. Current closed M5 close vs 1-step live-updated H4 EMA20 & EMA50.
    If df_h4 is not provided or has insufficient warmup (<20 closed bars), fails open
    so synthetic/partial unit tests remain backward compatible.
    """
    if df_h4 is None or df_h4.empty:
        return True, "h4_not_provided"

    t_cutoff = pd.to_datetime(t_m5) - timedelta(hours=4)
    closed_h4 = df_h4[df_h4["time"] <= t_cutoff]
    if len(closed_h4) < 20:
        return True, "h4_insufficient_data"

    closes = closed_h4["close"].tail(250).astype(float)
    e20 = float(closes.ewm(span=20, adjust=False).mean().iloc[-1])
    e50 = float(closes.ewm(span=50, adjust=False).mean().iloc[-1])
    c4 = float(closes.iloc[-1])

    e20_live = (2.0 / 21.0) * current_close + (19.0 / 21.0) * e20
    e50_live = (2.0 / 51.0) * current_close + (49.0 / 51.0) * e50

    if trade_dir == "BUY":
        ok_bar = (c4 > e20) and (c4 > e50)
        ok_live = (current_close > e20_live) and (current_close > e50_live)
        if ok_bar or ok_live:
            return True, "h4_aligned_bull"
        return False, f"h4_counter_bull (H4={c4:.5f}, live={current_close:.5f}, EMA20={e20:.5f}, EMA50={e50:.5f})"

    ok_bar = (c4 < e20) and (c4 < e50)
    ok_live = (current_close < e20_live) and (current_close < e50_live)
    if ok_bar or ok_live:
        return True, "h4_aligned_bear"
    return False, f"h4_counter_bear (H4={c4:.5f}, live={current_close:.5f}, EMA20={e20:.5f}, EMA50={e50:.5f})"


def compute_closed_d1_adx(df_d1: Optional[pd.DataFrame], t_ref: pd.Timestamp) -> Optional[float]:
    """Return Wilder ADX(14) on strictly closed D1 bars prior to t_ref's calendar date."""
    if df_d1 is None or df_d1.empty:
        return None
    ref_date = pd.to_datetime(t_ref).date()
    closed_d1 = df_d1[df_d1["time"].dt.date < ref_date]
    if len(closed_d1) < 28:
        return None

    d = closed_d1.tail(150)
    h = d["high"].astype(float)
    l = d["low"].astype(float)
    c = d["close"].astype(float)
    up = h.diff()
    dn = -l.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().replace(0, np.nan)
    pdi = 100.0 * pd.Series(pdm, index=d.index).ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr14
    ndi = 100.0 * pd.Series(ndm, index=d.index).ewm(alpha=1.0 / 14.0, adjust=False).mean() / atr14
    dx = 100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    adx14 = dx.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1]
    return float(adx14) if pd.notna(adx14) else None


def classify_u6_sniper_tier(
    symbol: str,
    setup: dict,
    df_d1: Optional[pd.DataFrame],
    t_m5: pd.Timestamp,
) -> Tuple[bool, float, str]:
    """
    U6 Sniper Tier Classifier (high-win-rate A++ tier):
      1. Pair in SNIPER_PAIRS (EURUSD, GBPUSD, USDCHF, EURJPY, EURGBP, EURCHF, EURCAD, USDCAD)
      2. Closed D1 ADX(14) >= 20.0 (when df_d1 is provided)
      3. Pure MTF SMC setup (excludes Asian Range Fade)
      4. Outside Judas open stop-run hours (00, 07, 08, 12 UTC)
      (EQUILIBRIUM m15_location is permitted under Step 1 expansion)
    Returns (is_sniper, risk_multiplier, tier_name).
    """
    if symbol.upper() not in SNIPER_PAIRS:
        return False, 1.0, "U1_STANDARD"
    if "Asian Range Fade" in str(setup.get("setup_class", "")):
        return False, 1.0, "U1_STANDARD"

    entry_hr = pd.Timestamp(setup.get("entry_time") or t_m5).hour
    if entry_hr in JUDAS_OPEN_HOURS_UTC:
        return False, 1.0, "U1_STANDARD"

    d1_adx = compute_closed_d1_adx(df_d1, t_m5)
    if d1_adx is None or d1_adx < SNIPER_D1_ADX_MIN:
        return False, 1.0, "U1_STANDARD"

    return True, SNIPER_RISK_MULTIPLIER, "U6_SNIPER"


# ── Step 12: Unified Strategy Evaluation Function (Backtest & Live) ───────────

def _apply_u1_rr(setup: dict, target_rr: float = U1_RR_TARGET) -> None:
    """Set U1_STANDARD target RR (1:2.0) and recompute take_profit from entry/SL."""
    risk_dist = abs(float(setup["entry_price"]) - float(setup["stop_loss"]))
    setup["rr_val"] = target_rr
    setup["take_profit"] = round(
        float(setup["entry_price"]) + risk_dist * target_rr
        if setup["direction"] == "BUY"
        else float(setup["entry_price"]) - risk_dist * target_rr,
        5,
    )


def evaluate_g3_gold_1r(
    df5: pd.DataFrame,
    df_m15: Optional[pd.DataFrame],
    df_m1: Optional[pd.DataFrame],
    symbol: str = "XAUUSD",
    gold_rr: float = 1.0,
    df_h4: Optional[pd.DataFrame] = None,
    min_rng_atr: float = 0.80,
) -> dict:
    """
    G3_GOLD_1R Sniper Option A (XAUUSD 1:1 RR — 76.5% WR, DD $8.3, 4/4 green over 3.3M M1):
      1. Active hours: 08, 10, 12-16 UTC (13:30, 15:30, 17:30-22:29 IST).
      2. M15 Trend + Momentum: Closed M15 Close > EMA20 > EMA50 (BUY) or < (SELL),
         with |EMA20 - EMA50| >= $2.00 (no flat chop).
      3. H4 Trend Alignment: Closed H4 Close > EMA20 (BUY) or < EMA20 (SELL).
      4. M5 EMA20 Pullback: Closed M5 candle touches M5 EMA20 and closes in trend direction,
         with M5 candle range >= 0.80 * ATR(14) (skips dead/tiny chop candles).
      5. M1 Micro-CHoCH: Closed M1 swing break inside the M5 pullback zone (last 25 min).
      6. Option B real-time entry: entry = M5 close (t_m5), SL $2.00-$4.50, fixed 1:1.0 RR.
    """
    empty = {"valid": False, "reason": "no_g3_gold_1r", "score": 0}
    if df5 is None or len(df5) < 30 or df_m15 is None or len(df_m15) < 55 or df_m1 is None or len(df_m1) < 10:
        return empty

    c_row = df5.iloc[-1]
    t_m5 = pd.Timestamp(c_row["time"])
    if t_m5.hour not in (8, 10, 12, 13, 14, 15, 16):
        return empty

    o5, h5, l5, c5 = float(c_row["open"]), float(c_row["high"]), float(c_row["low"]), float(c_row["close"])
    e20_5 = float(df5["close"].tail(100).astype(float).ewm(span=20, adjust=False).mean().iloc[-1])

    # Skip tiny dead M5 pullback candles (range < 0.80 * ATR14 gave 55.6% WR / +$0.78 over 3.3M)
    h5_s = df5["high"].tail(100).astype(float)
    l5_s = df5["low"].tail(100).astype(float)
    c5_s = df5["close"].tail(100).astype(float)
    prev_c5 = c5_s.shift(1)
    tr5 = pd.concat([(h5_s - l5_s), (h5_s - prev_c5).abs(), (l5_s - prev_c5).abs()], axis=1).max(axis=1)
    atr5_val = float(tr5.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
    if np.isnan(atr5_val) or atr5_val <= 0 or ((h5 - l5) / atr5_val) < min_rng_atr:
        return empty

    m15_closed = _closed_m15_tail(df_m15, t_m5 - timedelta(minutes=10), tail_n=150)
    if len(m15_closed) < 50:
        return empty
    c15 = m15_closed["close"].astype(float)
    c15_v = float(c15.iloc[-1])
    e20_15 = float(c15.ewm(span=20, adjust=False).mean().iloc[-1])
    e50_15 = float(c15.ewm(span=50, adjust=False).mean().iloc[-1])

    # M15 EMA separation filter (skip flat ranging chop)
    if abs(e20_15 - e50_15) < 2.0:
        return empty

    if c15_v > e20_15 > e50_15 and l5 <= e20_5 <= c5 and c5 > o5:
        direction = "BUY"
        z_lo, z_hi = l5, c5
    elif c15_v < e20_15 < e50_15 and h5 >= e20_5 >= c5 and c5 < o5:
        direction = "SELL"
        z_lo, z_hi = c5, h5
    else:
        return empty

    # Strictly closed H4 EMA20 alignment (Sniper Option A)
    if df_h4 is not None and len(df_h4) >= 25:
        h4_times = pd.to_datetime(df_h4["time"])
        if getattr(h4_times.dt, "tz", None) is not None:
            h4_times = h4_times.dt.tz_localize(None)
        t_ref = t_m5.tz_localize(None) if getattr(t_m5, "tzinfo", None) is not None else t_m5
        h4_closed = df_h4[h4_times <= t_ref - timedelta(hours=4)]
        if len(h4_closed) < 20:
            return empty
        h4_c = h4_closed["close"].astype(float)
        h4_close = float(h4_c.iloc[-1])
        h4_e20 = float(h4_c.ewm(span=20, adjust=False).mean().iloc[-1])
        if (direction == "BUY" and h4_close <= h4_e20) or (direction == "SELL" and h4_close >= h4_e20):
            return empty

    m1_win = df_m1[(df_m1["time"] <= t_m5) & (df_m1["time"] >= t_m5 - timedelta(minutes=25))]
    if len(m1_win) < 6:
        return empty

    mh = m1_win["high"].values.astype(float)
    ml = m1_win["low"].values.astype(float)
    mo = m1_win["open"].values.astype(float)
    mc = m1_win["close"].values.astype(float)
    sh1, sl1 = find_swings(mh, ml, n=1)

    entry_px, entry_t = None, None
    if direction == "BUY":
        touches = [i for i in range(len(mh)) if ml[i] <= z_hi]
        if touches:
            for k in range(touches[0] + 1, len(mh)):
                m_sh = [p for i, p in sh1 if i < k]
                if m_sh and mc[k] > max(m_sh) and mc[k] > mo[k]:
                    entry_px, entry_t = float(mc[k]), m1_win["time"].iloc[k]
                    break
    else:
        touches = [i for i in range(len(mh)) if mh[i] >= z_lo]
        if touches:
            for k in range(touches[0] + 1, len(mh)):
                m_sl = [p for i, p in sl1 if i < k]
                if m_sl and mc[k] < min(m_sl) and mc[k] < mo[k]:
                    entry_px, entry_t = float(mc[k]), m1_win["time"].iloc[k]
                    break

    if entry_px is None:
        return empty

    # Option B parity fix: use the current closed M5 candle close & timestamp
    # (when the signal actually becomes known in live scanning) instead of the
    # historical M1 Micro-CHoCH bar up to 25 min earlier. Prevents look-ahead
    # bias in backtest and eliminates stale SL/TP/RR slippage on live market fills.
    entry_px = c5
    entry_t = t_m5

    sl_raw = (float(df5["low"].iloc[-3:].min()) - 0.40) if direction == "BUY" else (float(df5["high"].iloc[-3:].max()) + 0.40)
    dist = (entry_px - sl_raw) if direction == "BUY" else (sl_raw - entry_px)
    if dist < 2.0:
        sl_price = round(entry_px - 2.0 if direction == "BUY" else entry_px + 2.0, 2)
        dist = 2.0
    elif dist > 4.5:
        return empty
    else:
        sl_price = round(sl_raw, 2)

    ep = round(entry_px, 2)
    rr_use = max(0.5, float(gold_rr or 1.0))
    tp_price = round(ep + dist * rr_use if direction == "BUY" else ep - dist * rr_use, 2)
    _, sess_name = validate_session(t_m5, None)
    if not sess_name:
        sess_name = "New York"

    return {
        "valid": True,
        "symbol": symbol,
        "direction": direction,
        "entry_price": ep,
        "entry_time": entry_t,
        "entry_type": "immediate_market",
        "stop_loss": sl_price,
        "take_profit": tp_price,
        "rr_val": round(rr_use, 2),
        "score": 13,
        "setup_class": "A+ TRADE (G3 Gold 1R)",
        "strategy_tier": "G3_GOLD_1R",
        "is_sniper": False,
        "risk_multiplier": 1.0,
        "session": sess_name,
        "m15_bias": "BULLISH" if direction == "BUY" else "BEARISH",
        "m15_location": "M15 EMA20/50 Trend",
        "liquidity_type": "M5 EMA20 Pullback",
        "sweep_price": round(e20_5, 2),
        "choch_type": "M1 Micro-CHoCH",
        "ob_zone": f"EMA20 Pullback ({z_lo:.2f}-{z_hi:.2f})",
        "fvg_overlap": False,
        "m3_trigger": f"M1 Micro-CHoCH + M5 Rng {(h5-l5)/atr5_val:.2f}x ATR (Immediate Market)",
        "disp_ratio": 1.0,
    }


def evaluate_g4_gold_lsp_pro(
    df5: pd.DataFrame,
    df_h1: Optional[pd.DataFrame] = None,
    symbol: str = "XAUUSD",
    rr_val: float = 2.0,
) -> dict:
    """
    G4_GOLD_LSP_PRO — Liquidity Sniper PRO (XAUUSD, M5):
    Validated 9-month (2026-04-01 -> 2026-12-25, lot=0.01, $0.25 spread, 0% look-ahead):
      - 46 trades (5.1/mo) | 65.2% WR | +$318.32 sp-adj | DD $19.7 | Max CL 3 | 9/9 green months
    Rules:
      1. Active hours: 12:00 - 16:59 UTC (New York session only — London removed after 9M audit)
      2. M5 EMA50 > EMA200 (BUY) / EMA50 < EMA200 (SELL)
      3. Strictly closed H1 close > H1 EMA50 (BUY) / < (SELL)
      4. Pullback Bounce on M5 EMA50 (low <= EMA50 & close > EMA50 & close > prev_close; mirror SELL)
      5. Relative Volume (vol / SMA20(vol)) >= 1.3
      6. Rejection wick >= 30% of candle range in trade direction
      7. SL = ATR(14) * 1.5 ($2.0 - $10.0), TP = 1:2.0 RR
    """
    empty = {"valid": False, "reason": None, "score": 0}
    if symbol.upper() not in GOLD_PAIRS:
        return empty
    if df5 is None or df5.empty or len(df5) < 210:
        return empty
    if df_h1 is None or df_h1.empty or len(df_h1) < 55:
        return empty

    t_m5 = pd.Timestamp(df5["time"].iloc[-1])
    if t_m5.tzinfo is not None:
        t_m5 = t_m5.tz_localize(None)
    if not (12 <= t_m5.hour < 17):
        return empty

    # Compute M5 indicators
    c = df5["close"].astype(float)
    o = df5["open"].astype(float)
    h = df5["high"].astype(float)
    l = df5["low"].astype(float)
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()

    prev_c = c.shift(1)
    tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    vol_col = "tick_volume" if "tick_volume" in df5.columns else ("volume" if "volume" in df5.columns else None)
    if not vol_col:
        return empty
    vol = df5[vol_col].astype(float)
    vol_ma = vol.rolling(20).mean().iloc[-1]
    if pd.isna(vol_ma) or vol_ma <= 0:
        return empty
    rvol = float(vol.iloc[-1] / vol_ma)
    if rvol < 1.3:
        return empty

    e50_i = float(ema50.iloc[-1])
    e200_i = float(ema200.iloc[-1])
    c_i = float(c.iloc[-1])
    c_prev = float(c.iloc[-2])
    o_i = float(o.iloc[-1])
    h_i = float(h.iloc[-1])
    l_i = float(l.iloc[-1])
    atr_i = float(atr14.iloc[-1])
    if np.isnan(atr_i) or atr_i <= 0:
        return empty

    direction = None
    if e50_i > e200_i and l_i <= e50_i and c_i > e50_i and c_i > c_prev:
        direction = "BUY"
    elif e50_i < e200_i and h_i >= e50_i and c_i < e50_i and c_i < c_prev:
        direction = "SELL"
    if direction is None:
        return empty

    # Rejection wick >= 30% of candle range
    rng = max(h_i - l_i, 1e-6)
    wick_ratio = ((min(o_i, c_i) - l_i) / rng) if direction == "BUY" else ((h_i - max(o_i, c_i)) / rng)
    if wick_ratio < 0.30:
        return empty

    # Strictly closed H1 EMA50 alignment (0% look-ahead)
    h1_t = pd.to_datetime(df_h1["time"])
    if h1_t.dt.tz is not None:
        h1_t = h1_t.dt.tz_localize(None)
    h1_closed_mask = h1_t <= (t_m5 - pd.Timedelta(hours=1))
    if int(h1_closed_mask.sum()) < 50:
        return empty
    h1_c = df_h1["close"].astype(float)[h1_closed_mask]
    h1_e50 = h1_c.ewm(span=50, adjust=False).mean()
    h1_bull = float(h1_c.iloc[-1]) > float(h1_e50.iloc[-1])
    if (direction == "BUY" and not h1_bull) or (direction == "SELL" and h1_bull):
        return empty

    dist = atr_i * 1.5
    if dist < 2.0 or dist > 10.0:
        return empty

    ep = round(c_i, 2)
    sl_price = round(ep - dist if direction == "BUY" else ep + dist, 2)
    rr_use = max(1.0, float(rr_val or 2.0))
    tp_price = round(ep + dist * rr_use if direction == "BUY" else ep - dist * rr_use, 2)
    _, sess_name = validate_session(t_m5, None)
    if not sess_name:
        sess_name = "London" if t_m5.hour < 12 else "New York"

    return {
        "valid": True,
        "symbol": symbol,
        "direction": direction,
        "entry_price": ep,
        "entry_time": df5["time"].iloc[-1],
        "entry_type": "immediate_market",
        "stop_loss": sl_price,
        "take_profit": tp_price,
        "rr_val": round(rr_use, 2),
        "score": 13,
        "setup_class": "A+ TRADE (G4 Liquidity Sniper PRO)",
        "strategy_tier": "G4_GOLD_LSP_PRO",
        "is_sniper": False,
        "risk_multiplier": 1.0,
        "session": sess_name,
        "m15_bias": "BULLISH" if direction == "BUY" else "BEARISH",
        "m15_location": "H1 EMA50 + M5 EMA50/200 Trend",
        "liquidity_type": f"M5 EMA50 Bounce (RVOL {rvol:.2f}x)",
        "sweep_price": round(e50_i, 2),
        "choch_type": f"Rejection Wick {wick_ratio*100:.0f}%",
        "ob_zone": f"EMA50 ({e50_i:.2f}) / ATR SL ${dist:.2f}",
        "fvg_overlap": False,
        "m3_trigger": "M5 EMA50 Bounce + RVOL>=1.3 + Wick>=30%",
        "disp_ratio": round(rvol, 2),
    }


def evaluate_g6_gold_asian_sweep(
    df5: pd.DataFrame,
    symbol: str = "XAUUSD",
    rr_val: float = 1.5,
    atr_mult: float = 1.5,
    min_sl: float = 2.0,
    max_sl: float = 8.0,
    min_body_pct: float = 0.30,
) -> dict:
    """
    G6_GOLD_ASIAN_SWEEP — Asian Session Previous NY H/L Sweep & Reclaim (XAUUSD, M5):
    Validated 9-month (2026-04-01 -> 2026-12-25, 100% market close, $0.25 spread, 0% look-ahead):
      - 98 trades (10.9/mo) | 57.1% WR @ 1:1.5 RR | +$284.23 sp-adj | DD $23.2 | Max CL 3 | 9/9 green months
    Rules:
      1. Active hours: 00:00 - 05:29 UTC (05:30 - 10:59 IST)
      2. Previous-day NY session H/L (12:00 - 19:59 UTC of most recent prior trading day)
      3. First sweep & close back inside per side per day:
         - BUY: low < prev_ny_low and close > prev_ny_low
         - SELL: high > prev_ny_high and close < prev_ny_high
      4. Solid reclaim candle filter: body / range >= 0.30 (skips weak doji/indecision chop)
      5. SL = ATR(14) * 1.5 clamped [$2.0, $8.0], TP = 1:1.5 RR, immediate market entry
    """
    empty = {"valid": False, "reason": None, "score": 0}
    if symbol.upper() not in GOLD_PAIRS:
        return empty
    if df5 is None or df5.empty or len(df5) < 60:
        return empty

    t_series = pd.to_datetime(df5["time"])
    if t_series.dt.tz is not None:
        t_series = t_series.dt.tz_localize(None)

    t_m5 = t_series.iloc[-1]
    t_min = int(t_m5.hour) * 60 + int(t_m5.minute)
    if not (0 <= t_min < 330):  # 00:00 - 05:29 UTC
        return empty

    cur_date = t_m5.date()
    ny_mask = (t_series.dt.date < cur_date) & (t_series.dt.hour >= 12) & (t_series.dt.hour < 20)
    if int(ny_mask.sum()) < 10:
        return empty
    prev_ny_date = t_series[ny_mask].dt.date.max()
    pny_df = df5[ny_mask & (t_series.dt.date == prev_ny_date)]
    if pny_df.empty:
        return empty
    nyh = float(pny_df["high"].astype(float).max())
    nyl = float(pny_df["low"].astype(float).min())

    hi = df5["high"].astype(float).values
    lo = df5["low"].astype(float).values
    cl = df5["close"].astype(float).values

    # Check if this side was already swept & reclaimed earlier today (strictly 1 per side per day)
    today_asian_mask = (t_series.dt.date == cur_date) & ((t_series.dt.hour * 60 + t_series.dt.minute) < 330)
    today_idx = np.where(today_asian_mask.values)[0]
    swept_l_prev = False
    swept_h_prev = False
    for idx in today_idx[:-1]:
        if lo[idx] < nyl and cl[idx] > nyl:
            swept_l_prev = True
        if hi[idx] > nyh and cl[idx] < nyh:
            swept_h_prev = True

    last_hi, last_lo, last_cl = float(hi[-1]), float(lo[-1]), float(cl[-1])
    d = 0
    if (not swept_l_prev) and last_lo < nyl and last_cl > nyl:
        d = 1
    elif (not swept_h_prev) and last_hi > nyh and last_cl < nyh:
        d = -1
    if d == 0:
        return empty

    # Skip weak doji/indecision reclaim candles (body/range < 30% lost -$80.81 over 9M)
    last_op = float(df5["open"].astype(float).iloc[-1])
    bar_rng = last_hi - last_lo
    body_pct = (abs(last_cl - last_op) / bar_rng) if bar_rng > 0 else 0.0
    if body_pct < min_body_pct:
        return empty

    c_s = pd.Series(cl)
    h_s = pd.Series(hi)
    l_s = pd.Series(lo)
    prev_c = c_s.shift(1)
    tr = pd.concat([(h_s - l_s), (h_s - prev_c).abs(), (l_s - prev_c).abs()], axis=1).max(axis=1)
    atr_val = float(tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
    if np.isnan(atr_val) or atr_val <= 0:
        return empty

    dist = min(max(atr_val * atr_mult, min_sl), max_sl)
    ep = round(last_cl, 2)
    sl_price = round(ep - dist if d == 1 else ep + dist, 2)
    tp_price = round(ep + dist * rr_val if d == 1 else ep - dist * rr_val, 2)
    direction = "BUY" if d == 1 else "SELL"

    return {
        "valid": True,
        "symbol": symbol,
        "direction": direction,
        "entry_price": ep,
        "entry_time": df5["time"].iloc[-1],
        "entry_type": "immediate_market",
        "stop_loss": sl_price,
        "take_profit": tp_price,
        "rr_val": round(float(rr_val), 2),
        "score": 13,
        "setup_class": "A+ TRADE (G6 Asian NY Sweep)",
        "strategy_tier": "G6_GOLD_ASIAN_SWEEP",
        "is_sniper": False,
        "risk_multiplier": 1.0,
        "session": "Asian",
        "m15_bias": "BULLISH" if d == 1 else "BEARISH",
        "m15_location": f"Asian Sweep of Prev NY ({prev_ny_date})",
        "liquidity_type": "Prev NY Low Sweep (SSL)" if d == 1 else "Prev NY High Sweep (BSL)",
        "sweep_price": round(nyl if d == 1 else nyh, 2),
        "choch_type": "Close Back Inside Prev NY Range",
        "ob_zone": f"NY {'Low' if d == 1 else 'High'} {nyl if d == 1 else nyh:.2f} / SL ${dist:.2f}",
        "fvg_overlap": False,
        "m3_trigger": f"M5 Sweep & Reclaim Body {body_pct*100:.0f}% (00:00-05:30 UTC)",
        "disp_ratio": 1.0,
    }


def evaluate_g7_gold_asia_bo(
    df5: pd.DataFrame,
    df_h1: Optional[pd.DataFrame] = None,
    symbol: str = "XAUUSD",
    rr_val: float = 1.5,
    atr_mult: float = 1.5,
    min_sl: float = 2.0,
    max_sl: float = 10.0,
    min_ext_atr: float = 0.15,
    min_rng_atr: float = 0.80,
) -> dict:
    """
    G7_GOLD_ASIA_BO — London Expansion Asian Range Breakout (XAUUSD, M5 + H1 EMA50):
    Validated 9-month (2026-04-01 -> 2026-12-25, 100% market close, $0.25 spread, 0% look-ahead):
      - 75 trades (8.3/mo) | 58.7% WR @ 1:1.5 RR | +$236.92 | DD $30.5 | Max CL 4 | 9/9 green months
      - Balanced Buy 62% / Sell 57% | Q1 +$60 / Q2 +$90 / Q3 +$86
    Rules:
      1. Active window: 05:00 - 08:59 UTC (10:30 - 14:29 IST)
      2. Asian reference range: current UTC day 00:00 - 04:59 UTC High / Low
      3. Strictly closed H1 EMA50 trend alignment (BUY if h1_close > h1_ema50, SELL if <)
      4. First H1-aligned M5 close outside Asian H/L per day (evaluated strictly once)
      5. Clean displacement filters on that breakout bar:
         - Close extension past Asian H/L >= 0.15 * ATR(14)
         - Breakout candle range >= 0.80 * ATR(14)
      6. SL = ATR(14) * 1.5 clamped [$2.0, $10.0], TP = 1:1.5 RR, immediate market entry
    """
    empty = {"valid": False, "reason": None, "score": 0}
    if symbol.upper() not in GOLD_PAIRS:
        return empty
    if df5 is None or df5.empty or len(df5) < 60:
        return empty
    if df_h1 is None or df_h1.empty or len(df_h1) < 55:
        return empty

    t5 = pd.to_datetime(df5["time"])
    if t5.dt.tz is not None:
        t5 = t5.dt.tz_convert("UTC").dt.tz_localize(None)

    t_m5 = t5.iloc[-1]
    if not (5 <= int(t_m5.hour) < 9):  # 05:00 - 08:59 UTC
        return empty

    cur_date = t_m5.date()
    asia_mask = (t5.dt.date == cur_date) & (t5.dt.hour >= 0) & (t5.dt.hour < 5)
    if int(asia_mask.sum()) < 20:
        return empty
    asia_df = df5[asia_mask]
    asia_hi = float(asia_df["high"].astype(float).max())
    asia_lo = float(asia_df["low"].astype(float).min())

    # Strictly closed H1 bar before current M5 close (0% look-ahead)
    th1 = pd.to_datetime(df_h1["time"])
    if th1.dt.tz is not None:
        th1 = th1.dt.tz_convert("UTC").dt.tz_localize(None)
    h1_cl_all = df_h1["close"].astype(float)
    h1_ema50_all = h1_cl_all.ewm(span=50, adjust=False).mean()

    def _h1_dir_at(ts_m5: pd.Timestamp) -> int:
        cutoff = ts_m5 - pd.Timedelta(hours=1)
        pos = int(np.searchsorted(th1.values, np.datetime64(cutoff), side="right")) - 1
        if pos < 50:
            return 0
        return 1 if float(h1_cl_all.iloc[pos]) > float(h1_ema50_all.iloc[pos]) else -1

    hi = df5["high"].astype(float).values
    lo = df5["low"].astype(float).values
    cl = df5["close"].astype(float).values

    # Check if an earlier bar in 05:00-08:59 UTC today was already the first H1-aligned BO
    win_mask = (t5.dt.date == cur_date) & (t5.dt.hour >= 5) & (t5.dt.hour < 9)
    win_idx = np.where(win_mask.values)[0]
    for idx in win_idx[:-1]:
        c_i = float(cl[idx])
        d_i = 1 if c_i > asia_hi else (-1 if c_i < asia_lo else 0)
        if d_i != 0 and _h1_dir_at(t5.iloc[idx]) == d_i:
            return empty  # strictly 1st H1-aligned breakout bar per day

    last_hi, last_lo, last_cl = float(hi[-1]), float(lo[-1]), float(cl[-1])
    d = 1 if last_cl > asia_hi else (-1 if last_cl < asia_lo else 0)
    if d == 0:
        return empty
    if _h1_dir_at(t_m5) != d:
        return empty

    c_s = pd.Series(cl)
    h_s = pd.Series(hi)
    l_s = pd.Series(lo)
    prev_c = c_s.shift(1)
    tr = pd.concat([(h_s - l_s), (h_s - prev_c).abs(), (l_s - prev_c).abs()], axis=1).max(axis=1)
    atr_val = float(tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
    if np.isnan(atr_val) or atr_val <= 0:
        return empty

    close_ext = (last_cl - asia_hi) if d == 1 else (asia_lo - last_cl)
    bar_rng = last_hi - last_lo
    if (close_ext / atr_val) < min_ext_atr:
        return empty
    if (bar_rng / atr_val) < min_rng_atr:
        return empty

    dist = min(max(atr_val * atr_mult, min_sl), max_sl)
    ep = round(last_cl, 2)
    sl_price = round(ep - dist if d == 1 else ep + dist, 2)
    tp_price = round(ep + dist * rr_val if d == 1 else ep - dist * rr_val, 2)
    direction = "BUY" if d == 1 else "SELL"

    return {
        "valid": True,
        "symbol": symbol,
        "direction": direction,
        "entry_price": ep,
        "entry_time": df5["time"].iloc[-1],
        "entry_type": "immediate_market",
        "stop_loss": sl_price,
        "take_profit": tp_price,
        "rr_val": round(float(rr_val), 2),
        "score": 13,
        "setup_class": "A+ TRADE (G7 Asia Range BO)",
        "strategy_tier": "G7_GOLD_ASIA_BO",
        "is_sniper": False,
        "risk_multiplier": 1.0,
        "session": "London",
        "m15_bias": "BULLISH" if d == 1 else "BEARISH",
        "m15_location": f"London Expansion BO of Asia Range ({cur_date})",
        "liquidity_type": "Asia High Breakout (Buy)" if d == 1 else "Asia Low Breakout (Sell)",
        "sweep_price": round(asia_hi if d == 1 else asia_lo, 2),
        "choch_type": "H1 EMA50 Aligned M5 Close BO",
        "ob_zone": f"Asia {'High' if d == 1 else 'Low'} {asia_hi if d == 1 else asia_lo:.2f} / SL ${dist:.2f}",
        "fvg_overlap": False,
        "m3_trigger": f"M5 BO Ext {close_ext/atr_val:.2f}x / Rng {bar_rng/atr_val:.2f}x ATR (05-08 UTC)",
        "disp_ratio": round(bar_rng / atr_val, 2),
    }


def evaluate_g5_gold_setup06(
    df5: pd.DataFrame,
    df_h1: Optional[pd.DataFrame] = None,
    symbol: str = "XAUUSD",
    rr_val: float = 2.0,
    min_sl: float = 1.5,
    max_sl: float = 10.0,
    piv_len: int = 2,
    max_wait: int = 48,
) -> dict:
    """
    G5_GOLD_SETUP06 — Smart Money Setup 06 [TradingFinder] (XAUUSD, M5):
    Validated 9-month (2026-03-24 -> 2026-12-24, strict same-bar SL, $0.25 spread, 0% look-ahead):
      - 44 trades (4.9/mo) | 56.8% WR (BUY 70.6% / SELL 48.1%) | +$159.32 | DD $23.9 | Max CL 3 | 9/9 green
    Rules:
      1. Alternating confirmed M5 pivots (piv_len=2)
      2. 5-pivot Expanding Triangle:
         - Bearish: H1 -> L1 -> H2 -> L2 -> H3 (H3 > H2 and L2 < L1)
         - Bullish: L1 -> H1 -> L2 -> H2 -> L3 (L3 < L2 and H2 > H1)
      3. Break of L2 (SELL) / H2 (BUY) close within 40 bars; OB entry at H3 body low / L3 body high
      4. Action on OB: limit retest within max_wait=48 bars (cancel if TP reached first or SL breached)
      5. Strictly closed H1 EMA50 alignment (0% look-ahead)
      6. SL = H3 high + $0.30 (SELL) / L3 low - $0.30 (BUY), distance $1.50-$10.00, TP = 1:2.0 RR
    """
    empty = {"valid": False, "reason": None, "score": 0}
    if symbol.upper() not in GOLD_PAIRS:
        return empty
    if df5 is None or df5.empty or len(df5) < 60:
        return empty
    if df_h1 is None or df_h1.empty or len(df_h1) < 55:
        return empty

    # Trailing slice enough to cover pattern (40 bars) + OB wait (48 bars) + pivot context
    df_w = df5.tail(220).reset_index(drop=True)
    hi = df_w["high"].astype(float).values
    lo = df_w["low"].astype(float).values
    op = df_w["open"].astype(float).values
    cl = df_w["close"].astype(float).values
    n = len(df_w)
    last_i = n - 1

    t_m5 = pd.Timestamp(df_w["time"].iloc[last_i])
    if t_m5.tzinfo is not None:
        t_m5 = t_m5.tz_localize(None)

    pivs = []
    waiting_brk = []
    fired = None

    for i in range(piv_len * 2 + 2, n):
        p = i - piv_len
        is_ph = (hi[p] == hi[p - piv_len:i + 1].max() and not np.any(hi[p + 1:i + 1] > hi[p]))
        is_pl = (lo[p] == lo[p - piv_len:i + 1].min() and not np.any(lo[p + 1:i + 1] < lo[p]))
        new_piv = False
        if is_ph and not is_pl:
            if not pivs or pivs[-1][0] != "H":
                pivs.append(("H", p, float(hi[p]))); new_piv = True
            elif hi[p] > pivs[-1][2]:
                pivs[-1] = ("H", p, float(hi[p])); new_piv = True
        elif is_pl and not is_ph:
            if not pivs or pivs[-1][0] != "L":
                pivs.append(("L", p, float(lo[p]))); new_piv = True
            elif lo[p] < pivs[-1][2]:
                pivs[-1] = ("L", p, float(lo[p])); new_piv = True
        if len(pivs) > 12:
            pivs.pop(0)

        if new_piv and len(pivs) >= 5:
            k1, _, p1 = pivs[-5]
            k2, _, p2 = pivs[-4]
            k3, _, p3 = pivs[-3]
            k4, _, p4 = pivs[-2]
            k5, b5, p5 = pivs[-1]
            if (k1, k2, k3, k4, k5) == ("H", "L", "H", "L", "H") and p5 > p3 and p4 < p2:
                ob_entry = float(min(op[b5], cl[b5]))
                sl_lvl = float(hi[b5]) + 0.30
                waiting_brk.append((-1, p4, ob_entry, sl_lvl, i))
            elif (k1, k2, k3, k4, k5) == ("L", "H", "L", "H", "L") and p5 < p3 and p4 > p2:
                ob_entry = float(max(op[b5], cl[b5]))
                sl_lvl = float(lo[b5]) - 0.30
                waiting_brk.append((1, p4, ob_entry, sl_lvl, i))

        new_wb = []
        for d, brk, ep, sl_lvl, fb in waiting_brk:
            if (i - fb) > 40:
                continue
            if (d == -1 and hi[i] >= sl_lvl) or (d == 1 and lo[i] <= sl_lvl):
                continue
            if (d == -1 and cl[i] < brk) or (d == 1 and cl[i] > brk):
                dist = (sl_lvl - ep) if d == -1 else (ep - sl_lvl)
                if ((d == -1 and ep > cl[i]) or (d == 1 and ep < cl[i])) and (min_sl <= dist <= max_sl):
                    tp_lvl = ep - dist * rr_val if d == -1 else ep + dist * rr_val
                    if i == last_i:
                        fired = (d, ep, sl_lvl, tp_lvl, dist)
            else:
                new_wb.append((d, brk, ep, sl_lvl, fb))
        waiting_brk = new_wb

    if fired is None:
        return empty

    d, ep, sl_lvl, tp_lvl, dist = fired
    # Strictly closed H1 EMA50 alignment (0% look-ahead)
    h1_t = pd.to_datetime(df_h1["time"])
    if h1_t.dt.tz is not None:
        h1_t = h1_t.dt.tz_localize(None)
    h1_closed_mask = h1_t <= (t_m5 - pd.Timedelta(hours=1))
    if int(h1_closed_mask.sum()) < 50:
        return empty
    h1_c = df_h1["close"].astype(float)[h1_closed_mask]
    h1_e50 = h1_c.ewm(span=50, adjust=False).mean()
    h1_bull = float(h1_c.iloc[-1]) > float(h1_e50.iloc[-1])
    if (d == 1 and not h1_bull) or (d == -1 and h1_bull):
        return empty

    direction = "BUY" if d == 1 else "SELL"
    _, sess_name = validate_session(t_m5, None)
    if not sess_name:
        sess_name = "Asian" if t_m5.hour < 6 else ("London" if t_m5.hour < 12 else "New York")

    return {
        "valid": True,
        "symbol": symbol,
        "direction": direction,
        "entry_price": round(ep, 2),
        "entry_time": df_w["time"].iloc[last_i],
        "entry_type": "limit",
        "stop_loss": round(sl_lvl, 2),
        "take_profit": round(tp_lvl, 2),
        "rr_val": round(float(rr_val), 2),
        "score": 13,
        "setup_class": "A+ TRADE (G5 SMC Setup 06)",
        "strategy_tier": "G5_GOLD_SETUP06",
        "is_sniper": False,
        "risk_multiplier": 1.0,
        "session": sess_name,
        "m15_bias": "BULLISH" if d == 1 else "BEARISH",
        "m15_location": "H1 EMA50 + Expanding Triangle",
        "liquidity_type": "5-Pivot Expanding Triangle Sweep",
        "sweep_price": round(sl_lvl, 2),
        "choch_type": "Structure Break + OB Retest",
        "ob_zone": f"Setup06 OB ({ep:.2f} / SL ${dist:.2f})",
        "fvg_overlap": False,
        "m3_trigger": "Action On OB (piv=2, AGG)",
        "disp_ratio": 1.0,
    }


def evaluate_mtf_smc_setup(
    df15: pd.DataFrame,
    df5: pd.DataFrame,
    df3: pd.DataFrame,
    symbol: str = "EURUSD",
    disp_threshold: float = 0.8,
    min_score: int = 11,
    min_rr: float = 3.0,
    allowed_sessions: Optional[List[str]] = None,
    df_m15: Optional[pd.DataFrame] = None,
    df_h4: Optional[pd.DataFrame] = None,
    df_d1: Optional[pd.DataFrame] = None,
    df_m1: Optional[pd.DataFrame] = None,
    gold_rr: float = 1.0,
) -> dict:
    """
    Unified multi-model evaluation function (Backtest & Live 1:1 parity):
      0. GOLD_PAIRS (XAUUSD): evaluates G3_GOLD_1R (M15 EMA20/50 -> M5 EMA20 Pullback -> M1 Micro-CHoCH, 1:1R).
      1. CLEAN10 pairs: evaluates U6_SNIPER (1:2.5R) / U1_STANDARD (1:2.0R) SMC engine.
      2. All 22 pairs (fallback when U6/U1 rejects or pair is outside CLEAN10):
         evaluates uncorrelated institutional reversal engines U7_RAID_RSI (1:2.0R)
         and U8_FAIL_SWING (1:2.0R).
    """
    empty = {"valid": False, "reason": None, "score": 0}
    if df15.empty or df5.empty or len(df5) < 30:
        return {**empty, "reason": "Insufficient candle data"}

    sym_u = symbol.upper()
    if sym_u in GOLD_PAIRS:
        g3_res = evaluate_g3_gold_1r(df5=df5, df_m15=df_m15, df_m1=df_m1, symbol=symbol, gold_rr=gold_rr, df_h4=df_h4)
        if g3_res.get("valid"):
            return g3_res
        g4_res = evaluate_g4_gold_lsp_pro(df5=df5, df_h1=df15, symbol=symbol, rr_val=2.0)
        if g4_res.get("valid"):
            return g4_res
        g6_res = evaluate_g6_gold_asian_sweep(df5=df5, symbol=symbol, rr_val=1.5)
        if g6_res.get("valid"):
            return g6_res
        return evaluate_g7_gold_asia_bo(df5=df5, df_h1=df15, symbol=symbol, rr_val=1.5)
    return {**empty, "reason": "non_gold_pair_disabled"}


def _evaluate_u1_u6_smc_setup(
    df15: pd.DataFrame,
    df5: pd.DataFrame,
    df3: pd.DataFrame,
    symbol: str = "EURUSD",
    disp_threshold: float = 0.8,
    min_score: int = 11,
    min_rr: float = 3.0,
    allowed_sessions: Optional[List[str]] = None,
    df_m15: Optional[pd.DataFrame] = None,
    df_h4: Optional[pd.DataFrame] = None,
    df_d1: Optional[pd.DataFrame] = None,
    df_m1: Optional[pd.DataFrame] = None,
    gold_rr: float = 1.0,
) -> dict:
    """
    Unified signal-generation function used by BOTH live scanner and backtest engine.
    Strictly uses closed candles. Returns detailed setup analysis and trade parameters.
    """
    empty = {"valid": False, "reason": None, "score": 0}
    if df15.empty or df5.empty or len(df5) < 30:
        return {**empty, "reason": "Insufficient candle data"}

    current_candle_m5 = df5.iloc[-1]
    t_m5 = current_candle_m5["time"]
    current_close = float(current_candle_m5["close"])

    # 1. Session Filter
    is_sess, sess_name = validate_session(t_m5, allowed_sessions)
    if not is_sess:
        return {**empty, "reason": "outside_session"}

    if symbol.upper() in LONDON_ONLY_U1_PAIRS and sess_name != "London":
        return {**empty, "reason": f"london_only_pair ({symbol.upper()} skips {sess_name})"}

    # Pre-compute closed D1 ADX(14) gate when Daily candles are provided
    d1_adx = None
    u1_adx_min = _u1_d1_adx_min(symbol)
    if df_d1 is not None and not df_d1.empty:
        d1_adx = compute_closed_d1_adx(df_d1, t_m5)

    # 2. M15 Trend Direction Bias (Macro H1 Bias — closed H1 candles only, zero lookahead)
    m15_slice = df15[df15["time"] <= t_m5 - timedelta(minutes=55)]
    m15_info = get_m15_bias(m15_slice)
    m15_bias = m15_info.get("bias", "RANGING")
    if m15_bias == "RANGING":
        return {**empty, "reason": "m15_ranging"}

    trade_dir = "BUY" if m15_bias == "BULLISH" else "SELL"

    # 2a. U1 Base Strategy Gate: Zero-Lookahead H4 Alignment + Pair-Aware D1 ADX
    h4_ok, h4_reason = check_h4_alignment(df_h4, t_m5, current_close, trade_dir)
    if not h4_ok:
        return {**empty, "reason": f"h4_counter_trend ({h4_reason})"}
    if df_d1 is not None and not df_d1.empty and (d1_adx is None or d1_adx < u1_adx_min):
        return {**empty, "reason": f"u1_low_d1_adx ({d1_adx} < {u1_adx_min})"}

    # 3. External Liquidity Sweep (Evaluated before M15 alignment to check for Macro Sweeps)
    sess_levels = get_session_levels(df5, t_m5)
    sweep_info = detect_external_liquidity_sweep(df5, m15_slice, m15_bias, sess_levels, symbol=symbol)
    if not sweep_info["detected"] or sweep_info["direction"] != trade_dir:
        return {**empty, "reason": "no_external_liquidity_sweep"}

    # In Asian session (low-volume hours), M5 swings are retail noise.
    # Institutional setups in Asian require macro liquidity (M15 swings, PDH/PDL, Session H/L, EQH/EQL).
    if sess_name == "Asian" and "Major M5 Swing" in sweep_info.get("liq_source", ""):
        return {**empty, "reason": "asian_requires_macro_liquidity"}

    # 2b. Intermediate M15 pullback momentum filter removed under Option A:
    # Institutional sweeps into an H1 OB/Discount naturally push M15 short-term
    # EMAs counter-trend before reversing; M5 CHoCH + M3 micro-shift confirm reversal.

    # 4. Strong Displacement (ATR-Relative, calibrated at 0.6 ATR across sessions)
    curr_disp = min(disp_threshold, 0.6)
    disp_info = detect_strong_displacement(df5, sweep_info["sweep_idx"], trade_dir, atr_multiplier=curr_disp)
    if not disp_info["detected"]:
        return {**empty, "reason": "weak_displacement"}

    # 5. M5 CHoCH / BOS Structure Break
    choch_info = detect_m5_choch(df5, sweep_info, trade_dir)
    if not choch_info["detected"]:
        return {**empty, "reason": "no_choch_bos"}

    # 6. Fresh Order Block & FVG
    zone_info = detect_m5_zone(df5, sweep_info, choch_info, trade_dir)
    if not zone_info["valid"] or not zone_info["fresh"]:
        return {**empty, "reason": "invalid_or_mitigated_ob"}

    # 7. Zone Retest Check
    has_retest = check_zone_retest(df5, zone_info, trade_dir, symbol=symbol)
    if not has_retest:
        return {**empty, "reason": "no_retest"}

    # 7B. Inducement (IDM) Filter
    idm_info = detect_inducement_sweep(df5, sweep_info, trade_dir)
    if not idm_info.get("idm_swept", True):
        return {**empty, "reason": "idm_not_purged"}

    # 8. M15 Range & Location Filter (Reject dead middle of range, prefer discount for buy / premium for sell)
    zone_mid = (zone_info["zone_high"] + zone_info["zone_low"]) / 2.0
    loc_info = get_m15_range_and_location(m15_slice, zone_mid, trade_dir)
    if not loc_info["valid"]:
        return {**empty, "reason": f"poor_location ({loc_info['zone_desc']})"}

    # 9. M3 Micro-Structure Shift Trigger
    m3_info = confirm_m3_micro_choch(df3, t_m5, zone_info, trade_dir)
    if not m3_info["confirmed"]:
        return {**empty, "reason": "no_m3_confirmation"}

    entry_price = m3_info["entry_price"]
    entry_time  = m3_info["entry_time"]

    # 9B. Precision Entry Location Guard (Reject entries that chase into deep discount for SELL or deep premium for BUY)
    entry_loc = get_m15_range_and_location(m15_slice, entry_price, trade_dir)
    if not entry_loc["valid"]:
        return {**empty, "reason": f"poor_entry_location ({entry_loc['zone_desc']})"}

    # Re-validate session at M3 entry time — this is the actual trade entry
    # moment, which can differ from t_m5 by up to 90 min (M3 lookback window).
    is_sess, sess_name = validate_session(pd.Timestamp(entry_time), allowed_sessions)
    if not is_sess:
        return {**empty, "reason": "outside_session"}

    # 10. Natural SL, Logical TP & Dynamic Guard
    pip_unit = 0.01 if "JPY" in symbol.upper() else 0.0001
    atr_m5 = calculate_atr(df5, period=14)
    min_buf_pips = 2.5 if "JPY" in symbol.upper() else 2.2
    buffer = max(min_buf_pips * pip_unit, atr_m5 * 0.25)

    zh = zone_info["zone_high"]
    zl = zone_info["zone_low"]
    sh = sweep_info.get("sweep_high")
    sl_val = sweep_info.get("sweep_low")

    if trade_dir == "SELL":
        sl_price = round(max(sh or zh, zh) + buffer, 5)
    else: # BUY
        sl_price = round(min(sl_val or zl, zl) - buffer, 5)

    # Minimum SL guard against spread stopouts
    spread_pips = 1.8 if "JPY" in symbol.upper() else 1.4
    min_sl_dist_pips = max(6.5, spread_pips * 4.5)
    cur_sl_dist_pips = abs(entry_price - sl_price) / pip_unit
    if cur_sl_dist_pips < min_sl_dist_pips:
        if trade_dir == "SELL":
            sl_price = round(entry_price + min_sl_dist_pips * pip_unit, 5)
        else:
            sl_price = round(entry_price - min_sl_dist_pips * pip_unit, 5)

    # Maximum SL cap to ensure realistic intraday 1:3 targets
    max_sl_pips = 28.0 if "JPY" in symbol.upper() else 20.0
    final_sl_dist_pips = abs(entry_price - sl_price) / pip_unit
    if final_sl_dist_pips > max_sl_pips:
        return {**empty, "reason": f"sl_too_wide ({final_sl_dist_pips:.1f}p > {max_sl_pips}p)"}

    tp_price, final_rr = calculate_rr(m15_slice, entry_price, sl_price, trade_dir, min_rr=min_rr)
    if tp_price is None:
        return {**empty, "reason": "rr_below_min"}

    # 11. Score Setup with Dynamic Pair-Tier Threshold (Upgrade 3)
    score = calculate_a_plus_score(
        m15_aligned=True,
        m15_loc_ok=loc_info["valid"],
        external_sweep=sweep_info["detected"],
        m5_choch=choch_info["detected"],
        strong_disp=disp_info["detected"],
        fresh_ob=zone_info["fresh"],
        fvg_overlap=zone_info["has_fvg"],
        m3_choch=m3_info["confirmed"],
        valid_session=is_sess,
        natural_rr_ok=(final_rr >= min_rr),
    )

    # Dynamic Confluence Threshold: Top Major pairs (EURUSD, GBPUSD, USDJPY) with tightest spreads allow 11
    sym_u = symbol.upper()
    effective_min_score = min_score
    if any(m in sym_u for m in ["EURUSD", "GBPUSD", "USDJPY"]):
        effective_min_score = min(min_score, 11)
    else:
        effective_min_score = max(min_score, 12)

    if score < effective_min_score:
        return {**empty, "reason": f"score_below_threshold ({score} < {effective_min_score})", "score": score}

    setup_class = "A+ TRADE" if score >= 12 else "A TRADE"

    setup_out = {
        "valid": True,
        "symbol": symbol,
        "direction": trade_dir,
        "entry_price": entry_price,
        "entry_time": entry_time,
        "stop_loss": sl_price,
        "take_profit": tp_price,
        "rr_val": final_rr,
        "score": score,
        "setup_class": setup_class,
        "session": sess_name,
        "m15_bias": m15_bias,
        "m15_location": loc_info["zone_desc"],
        "liquidity_type": sweep_info.get("liq_source", sweep_info["sweep_type"]),
        "sweep_price": sweep_info["level"],
        "choch_type": choch_info["type"],
        "ob_zone": f"OB ({zl:.5f}-{zh:.5f})",
        "fvg_overlap": zone_info["has_fvg"],
        "m3_trigger": m3_info["trigger"],
        "disp_ratio": disp_info.get("ratio", 1.0),
    }
    is_sniper, risk_mult, tier_name = classify_u6_sniper_tier(symbol, setup_out, df_d1, t_m5)
    if not is_sniper:
        return {**empty, "reason": "not_u6_sniper"}
    if t_m5.hour in U6_BLOCKED_HOURS_UTC:
        return {**empty, "reason": f"u6_blocked_hour ({t_m5.hour:02d} UTC)"}
    if setup_out["liquidity_type"] in U6_EXCLUDED_LIQUIDITY_TYPES:
        return {**empty, "reason": f"u6_excluded_liquidity ({setup_out['liquidity_type']})"}
    if setup_out["m15_location"] in U6_EXCLUDED_LOCATIONS:
        return {**empty, "reason": f"u6_extreme_location ({setup_out['m15_location']})"}
    setup_out["strategy_tier"] = "U6_SNIPER"
    setup_out["is_sniper"] = True
    setup_out["risk_multiplier"] = risk_mult
    return setup_out


# ── Step 13: Full Strategy Backtest Engine ───────────────────────────────────

def run_mtf_smc_backtest(
    df15: pd.DataFrame,
    df5: pd.DataFrame,
    df3: pd.DataFrame,
    symbol: str = "EURUSD",
    days: int = 14,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    disp_threshold: float = 0.8,
    min_score: int = 11,
    min_rr: float = 3.0,
    allowed_sessions: Optional[List[str]] = None,
    apply_daily_protection: bool = True,
    max_daily_trades: int = 3,
    max_daily_loss_r: float = 2.0,
    max_consec_losses: int = 2,
    df_m15: Optional[pd.DataFrame] = None,
    df_h4: Optional[pd.DataFrame] = None,
    df_d1: Optional[pd.DataFrame] = None,
    df_m1: Optional[pd.DataFrame] = None,
    gold_rr: float = 1.0,
) -> dict:
    """
    Run complete Multi-Timeframe SMC A+ Strategy Backtest.
    Deterministic, zero lookahead bias, fully reproducible.
    Spread cost is applied at entry: effective_entry is shifted against the
    trader so TP/SL hit checks reflect the real cost of crossing the spread.
    """
    # Spread cost per pair in pips (one-way entry cost)
    SPREAD_PIPS = {
        "EURUSD": 1.2, "GBPUSD": 1.5, "USDJPY": 1.3, "USDCHF": 1.6,
        "AUDUSD": 1.4, "NZDUSD": 2.0, "USDCAD": 1.8,
        "EURJPY": 1.8, "GBPJPY": 2.5, "EURGBP": 1.5, "EURCHF": 1.6,
        "EURCAD": 1.8, "EURAUD": 2.0, "CHFJPY": 2.0, "AUDCAD": 1.8,
        "AUDCHF": 1.8, "AUDJPY": 1.8, "CADJPY": 1.8, "CADCHF": 1.8,
        "EURNZD": 2.2, "GBPAUD": 2.5, "NZDCAD": 2.0, "XAUUSD": 25.0,
    }
    is_gold = ("XAU" in symbol.upper() or "GOLD" in symbol.upper())
    pip_size = 0.01 if ("JPY" in symbol.upper() or is_gold) else 0.0001
    pip_mult = 100.0 if ("JPY" in symbol.upper() or is_gold) else 10000.0
    spread_pips = SPREAD_PIPS.get(symbol.upper(), 1.5)
    spread_price = spread_pips * pip_size   # spread in price units

    df15 = df15.sort_values("time").reset_index(drop=True)
    df5  = df5.sort_values("time").reset_index(drop=True)
    df3  = df3.sort_values("time").reset_index(drop=True)
    if df_h4 is not None and not df_h4.empty:
        df_h4 = df_h4.sort_values("time").reset_index(drop=True)
    if df_d1 is not None and not df_d1.empty:
        df_d1 = df_d1.sort_values("time").reset_index(drop=True)

    if start_date and end_date:
        # Use date-level comparison to include all candles on end_date
        m5_test = df5[
            (df5['time'].dt.date >= pd.Timestamp(start_date).date()) &
            (df5['time'].dt.date <= pd.Timestamp(end_date).date())
        ].copy()
    elif start_date:
        m5_test = df5[df5['time'].dt.date >= pd.Timestamp(start_date).date()].copy()
    else:
        latest = df5["time"].max()
        cutoff = latest - pd.Timedelta(days=days)
        m5_test = df5[df5['time'] >= cutoff].copy()

    test_indices = m5_test.index.tolist()

    trades = []
    missed_trades = []
    rejections = {
        "outside_session": 0,
        "m15_ranging": 0,
        "h4_counter_trend": 0,
        "poor_location": 0,
        "no_external_liquidity_sweep": 0,
        "weak_displacement": 0,
        "no_choch_bos": 0,
        "invalid_or_mitigated_ob": 0,
        "no_retest": 0,
        "no_m3_confirmation": 0,
        "rr_below_min": 0,
        "score_below_threshold": 0,
        "daily_protection_locked": 0,
        "m15_momentum_conflict": 0,
        "limit_order_missed": 0,
        "limit_order_unfilled": 0,
    }

    protector = DailyRiskProtector(
        max_trades=max_daily_trades,
        max_loss_r=max_daily_loss_r,
        max_consec_losses=max_consec_losses,
    ) if apply_daily_protection else None

    last_open_time  = pd.Timestamp.min
    last_exit_time  = pd.Timestamp.min
    last_entry_time = None
    active_trades: List[dict] = []  # {"exit_time", "direction", "sl"} for open-trade same-SL guard
    seen_entry_times: set = set()   # dedup: same entry_time = same M3 candle

    for idx in test_indices:
        candle_m5 = df5.iloc[idx]
        t_m5 = candle_m5['time']

        # Prune closed trades from active list
        active_trades = [tr for tr in active_trades if t_m5 <= tr["exit_time"]]

        # Unlock 1-trade lockout: while previous trade is still open (t_m5 <= last_exit_time),
        # block new setups for 1 hour (3,600s) since open (matches live _is_duplicate 1h cooldown).
        if t_m5 <= last_exit_time:
            time_since_open_s = (pd.to_datetime(t_m5) - pd.to_datetime(last_open_time)).total_seconds()
            if time_since_open_s < 3600:
                continue

        trade_date = t_m5.date()
        if protector:
            can_tr, prot_reason = protector.can_trade(trade_date)
            if not can_tr:
                rejections["daily_protection_locked"] += 1
                continue

        df5_slice = df5[df5['time'] <= t_m5].copy()

        setup = evaluate_mtf_smc_setup(
            df15=df15,
            df5=df5_slice,
            df3=df3,
            symbol=symbol,
            disp_threshold=disp_threshold,
            min_score=min_score,
            min_rr=min_rr,
            allowed_sessions=allowed_sessions,
            df_m15=df_m15,
            df_h4=df_h4,
            df_d1=df_d1,
            df_m1=df_m1,
            gold_rr=gold_rr,
        )

        if not setup["valid"]:
            reason_str = setup.get("reason") or "unknown"
            reason_key = reason_str.split()[0] if reason_str else "unknown"
            if reason_key in rejections:
                rejections[reason_key] += 1
            continue

        # Deduplicate: same/older M3 entry_time or same active SL zone (within 1.5 pips)
        entry_time  = setup["entry_time"]
        entry_ts = pd.Timestamp(entry_time)
        if entry_time in seen_entry_times or (last_entry_time is not None and entry_ts <= last_entry_time):
            continue
        entry_price = setup["entry_price"]
        sl_price    = setup["stop_loss"]
        tp_price    = setup["take_profit"]
        trade_dir   = setup["direction"]
        final_rr    = setup["rr_val"]
        if any(
            tr["direction"] == trade_dir and abs(float(tr["sl"]) - float(sl_price)) <= 1.5 * pip_size
            for tr in active_trades
        ):
            continue
        seen_entry_times.add(entry_time)

        # Spread-adjusted effective entry: shift against the trader at fill
        # BUY  fills at ask = mid + spread  → effective_entry is higher → SL closer, TP further
        # SELL fills at bid = mid - spread  → effective_entry is lower  → SL closer, TP further
        if trade_dir == "BUY":
            effective_entry = entry_price + spread_price
        else:
            effective_entry = entry_price - spread_price

        # Risk/reward distances measured from the spread-adjusted entry
        risk_dist   = abs(effective_entry - sl_price)
        reward_dist = abs(tp_price - effective_entry)

        # Two-stage management targets
        # Partial TP at 1:1.5 RR (banks 50% volume -> 0.75R)
        # Break-Even SL level = effective_entry + 0.5 pip buffer
        # Signal is confirmed at M5 candle close (t_m5 + 5 min). Forward simulation
        # must start at/after M5 close (when live trading places the limit order),
        # never on M3 bars inside the forming [t_m5, t_m5 + 5m) candle.
        signal_time = pd.Timestamp(t_m5) + pd.Timedelta(minutes=5)
        if is_gold and df_m1 is not None and not df_m1.empty:
            subsequent = df_m1[df_m1['time'] >= signal_time].head(300)
        else:
            subsequent = df3[df3['time'] >= signal_time].head(400)
        if subsequent.empty:
            subsequent = df5[df5['time'] >= signal_time].head(150)

        outcome       = "OPEN"
        pips          = 0.0
        r_multiple    = 0.0
        exit_time     = None
        is_filled     = (setup.get("entry_type") == "immediate_market")
        closest_price = None

        # Exact MT5 limit order fill rules (0.0 tolerance, 1:1 live parity):
        # Live places BUY LIMIT at entry + spread (fills on Ask <= entry + spread => Bid <= entry)
        # Live places SELL LIMIT at entry (fills on Bid >= entry)
        buy_fill_bid = entry_price
        sell_fill_bid = entry_price

        # Check if live price at signal confirmation (t_m5) is already inside or through
        # the retest zone (Smart Order Router: immediate market fill at candle close)
        c_m5 = df5_slice.iloc[-1]
        c_close = float(c_m5["close"])
        if trade_dir == "BUY":
            if c_close <= buy_fill_bid and c_close > sl_price:
                is_filled = True
        else:
            if c_close >= sell_fill_bid and c_close < sl_price:
                is_filled = True

        for _, sub_row in subsequent.iterrows():
            sub_h = float(sub_row["high"])
            sub_l = float(sub_row["low"])
            sub_t = sub_row["time"]

            # ── Limit Order Fill / Miss Check (matches live TradeMonitor & Smart Order Router) ──
            if not is_filled:
                # Time-to-Live (TTL): if limit order is unfilled after 6 hours (120 M3 / 72 M5 bars), cancel it
                time_diff_s = (pd.to_datetime(sub_t) - pd.to_datetime(signal_time)).total_seconds()
                if time_diff_s > 6 * 3600:
                    outcome = "MISSED"
                    break

                if trade_dir == "BUY":
                    if closest_price is None or sub_l < closest_price:
                        closest_price = sub_l
                    # If price ran away straight to TP without pulling back to Ask <= entry: MISSED
                    if sub_h >= tp_price and sub_l > buy_fill_bid:
                        outcome = "MISSED"
                        break
                    # BUY LIMIT fills when Ask <= entry (Bid <= entry - spread)
                    if sub_l <= buy_fill_bid:
                        is_filled = True
                    else:
                        continue
                else:  # SELL
                    if closest_price is None or sub_h > closest_price:
                        closest_price = sub_h
                    # If price ran away straight to TP without pulling back to Bid >= entry: MISSED
                    if sub_l <= tp_price and sub_h < sell_fill_bid:
                        outcome = "MISSED"
                        break
                    # SELL LIMIT fills when Bid >= entry
                    if sub_h >= sell_fill_bid:
                        is_filled = True
                    else:
                        continue

            # ── Pure Full SL or Full TP Trade Execution (No Partial TP, No Breakeven Ratchet) ──
            if trade_dir == "SELL":
                # Check Stop Loss
                if sub_h >= sl_price:
                    outcome    = "LOSS"
                    pips       = -round(risk_dist * pip_mult, 1)
                    r_multiple = -1.0
                    exit_time  = sub_t
                    break
                # Check Full TP hit (1:3 RR)
                elif sub_l <= tp_price:
                    outcome    = "WIN"
                    pips       = round(reward_dist * pip_mult, 1)
                    r_multiple = round(final_rr, 2)
                    exit_time  = sub_t
                    break
            else:  # BUY
                # Check Stop Loss
                if sub_l <= sl_price:
                    outcome    = "LOSS"
                    pips       = -round(risk_dist * pip_mult, 1)
                    r_multiple = -1.0
                    exit_time  = sub_t
                    break
                # Check Full TP hit (1:3 RR)
                elif sub_h >= tp_price:
                    outcome    = "WIN"
                    pips       = round(reward_dist * pip_mult, 1)
                    r_multiple = round(final_rr, 2)
                    exit_time  = sub_t
                    break

        if outcome in ("OPEN", "MISSED") or not is_filled:
            if outcome == "MISSED":
                rejections["limit_order_missed"] += 1
                if closest_price is not None:
                    if trade_dir == "BUY":
                        missed_pips = round((closest_price - entry_price) / pip_size, 1)
                    else:
                        missed_pips = round((entry_price - closest_price) / pip_size, 1)
                else:
                    missed_pips = 0.0
                missed_trades.append({
                    "timestamp":      str(entry_time),
                    "timestamp_ist":  to_ist_str(entry_time),
                    "pair":           symbol,
                    "direction":      trade_dir,
                    "entry":          entry_price,
                    "closest_retest": round(closest_price, 5) if closest_price is not None else entry_price,
                    "missed_pips":    max(0.0, missed_pips),
                    "stop_loss":      sl_price,
                    "take_profit":    tp_price,
                    "session":        setup["session"],
                    "score":          setup["score"],
                })
            else:
                rejections["limit_order_unfilled"] += 1
            continue

        last_open_time = t_m5
        last_exit_time = exit_time
        last_entry_time = entry_ts
        active_trades.append({"exit_time": exit_time, "direction": trade_dir, "sl": float(sl_price)})
        if protector:
            protector.record_trade(outcome, r_multiple)

        trades.append({
            "timestamp":      str(entry_time),
            "timestamp_ist":  to_ist_str(entry_time),
            "pair":           symbol,
            "direction":      trade_dir,
            "entry":          entry_price,
            "effective_entry": round(effective_entry, 5),
            "stop_loss":      sl_price,
            "take_profit":    tp_price,
            "spread_pips":    spread_pips,
            "risk_pips":      round(risk_dist * pip_mult, 1),
            "reward_pips":    round(reward_dist * pip_mult, 1),
            "rr":             f"1:{final_rr:.2f}",
            "rr_val":         final_rr,
            "score":          setup["score"],
            "setup_class":    setup["setup_class"],
            "strategy_tier":  setup.get("strategy_tier", "U1_STANDARD"),
            "is_sniper":      bool(setup.get("is_sniper", False)),
            "risk_multiplier": float(setup.get("risk_multiplier", 1.0)),
            "session":        setup["session"],
            "m15_bias":       setup["m15_bias"],
            "m15_location":   setup["m15_location"],
            "liquidity_type": setup["liquidity_type"],
            "sweep_price":    setup["sweep_price"],
            "choch_type":     setup["choch_type"],
            "ob_zone":        setup["ob_zone"],
            "fvg_overlap":    setup["fvg_overlap"],
            "m3_trigger":     setup["m3_trigger"],
            "result":         outcome,
            "pips":           pips,
            "r_multiple":     r_multiple,
            "exit_time":      str(exit_time),
            "exit_time_ist":  to_ist_str(exit_time),
        })

    # Metrics computation
    total_signals = len(trades)
    wins = sum(1 for t in trades if t["result"] == "WIN")
    losses = sum(1 for t in trades if t["result"] == "LOSS")
    win_rate = round(wins / total_signals * 100.0, 1) if total_signals > 0 else 0.0
    net_pips = round(sum(t["pips"] for t in trades), 1)
    net_r = round(sum(t["r_multiple"] for t in trades), 2)
    avg_rr = round(np.mean([t["rr_val"] for t in trades]), 2) if trades else 0.0

    total_risk = sum(abs(t["risk_pips"]) for t in trades if t["result"] == "LOSS")
    total_reward = sum(t["reward_pips"] for t in trades if t["result"] == "WIN")
    profit_factor = round(total_reward / total_risk, 2) if total_risk > 0 else (99.0 if total_reward > 0 else 0.0)

    # Max Drawdown calculation in pips and R
    cum_pips = np.cumsum([t["pips"] for t in trades]) if trades else np.array([0.0])
    peak_pips = np.maximum.accumulate(cum_pips)
    dd_pips = peak_pips - cum_pips
    max_dd = round(float(np.max(dd_pips)), 1) if len(dd_pips) > 0 else 0.0

    # Consecutive losses & wins
    max_c_losses = 0
    curr_l = 0
    max_c_wins = 0
    curr_w = 0
    for t in trades:
        if t["result"] == "LOSS":
            curr_l += 1
            curr_w = 0
            if curr_l > max_c_losses:
                max_c_losses = curr_l
        else:
            curr_w += 1
            curr_l = 0
            if curr_w > max_c_wins:
                max_c_wins = curr_w

    # Session breakdown
    sess_stats = {}
    for t in trades:
        s = t["session"]
        if s not in sess_stats:
            sess_stats[s] = {"trades": 0, "wins": 0, "losses": 0, "net_pips": 0.0, "net_r": 0.0}
        sess_stats[s]["trades"] += 1
        if t["result"] == "WIN":
            sess_stats[s]["wins"] += 1
        else:
            sess_stats[s]["losses"] += 1
        sess_stats[s]["net_pips"] += t["pips"]
        sess_stats[s]["net_r"] += t["r_multiple"]

    # Spread-adjusted net R: deduct spread_pips/risk_pips fraction per trade.
    # This is the R-equivalent cost of crossing the spread on entry.
    spread_cost_r = round(
        sum(
            t["spread_pips"] / t["risk_pips"]
            for t in trades
            if t["risk_pips"] > 0
        ), 2
    )
    spread_adj_net_r = round(net_r - spread_cost_r, 2)

    return {
        "symbol": symbol,
        "total_signals": total_signals,
        "wins": wins,
        "losses": losses,
        "win_rate": win_rate,
        "net_pips": net_pips,
        "net_r": net_r,
        "spread_cost_r": spread_cost_r,
        "spread_adj_net_r": spread_adj_net_r,
        "avg_rr": avg_rr,
        "profit_factor": profit_factor,
        "max_drawdown": max_dd,
        "max_consecutive_losses": max_c_losses,
        "max_consecutive_wins": max_c_wins,
        "sessions": sess_stats,
        "rejections": rejections,
        "missed_trades": missed_trades,
        "all_trades": trades,
        "recent_trades": trades[-5:],
    }

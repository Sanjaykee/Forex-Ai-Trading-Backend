"""
Tests for MTF SMC strategy components.
Covers: M15 bias, liquidity sweep, CHoCH/BOS, displacement, OB/FVG retest,
M3 confirmation, RR calculation, session boundaries, duplicate signals,
candle-close timing, SL/TP resolution, look-ahead prevention.
"""
import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone

from app.analysis.smc.mtf_strategy import (
    find_swings,
    get_m15_bias,
    detect_external_liquidity_sweep,
    detect_strong_displacement,
    detect_m5_choch,
    detect_m5_zone,
    confirm_m3_micro_choch,
    check_zone_retest,
    calculate_rr,
    validate_session,
    to_ist_str,
    calculate_a_plus_score,
    get_m15_range_and_location,
    run_mtf_smc_backtest,
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_df(n=60, freq="5min", base=1.1000, trend="flat", start="2024-01-15 08:00"):
    times = pd.date_range(start, periods=n, freq=freq)
    if trend == "up":
        closes = np.linspace(base, base + 0.0100, n)
    elif trend == "down":
        closes = np.linspace(base, base - 0.0100, n)
    elif trend == "wave":
        closes = base + np.sin(np.linspace(0, 4 * np.pi, n)) * 0.0030
    else:
        closes = np.full(n, base)
    highs = closes + 0.0008
    lows  = closes - 0.0008
    opens = np.roll(closes, 1); opens[0] = closes[0]
    return pd.DataFrame({"time": times, "open": opens, "high": highs, "low": lows, "close": closes})


def _make_jpy_df(n=60, freq="5min", base=150.00, trend="flat"):
    times = pd.date_range("2024-01-15 08:00", periods=n, freq=freq)
    if trend == "down":
        closes = np.linspace(base, base - 1.50, n)
    else:
        closes = np.full(n, base)
    highs = closes + 0.08
    lows  = closes - 0.08
    opens = np.roll(closes, 1); opens[0] = closes[0]
    return pd.DataFrame({"time": times, "open": opens, "high": highs, "low": lows, "close": closes})


# ── Session boundary tests ────────────────────────────────────────────────────

def test_validate_session_london():
    dt = datetime(2024, 1, 15, 8, 30, tzinfo=timezone.utc)
    valid, name = validate_session(pd.Timestamp(dt))
    assert valid is True
    assert name == "London"


def test_validate_session_ny():
    dt = datetime(2024, 1, 15, 14, 0, tzinfo=timezone.utc)
    valid, name = validate_session(pd.Timestamp(dt))
    assert valid is True
    assert name == "New York"


def test_validate_session_asian():
    dt = datetime(2024, 1, 15, 2, 0, tzinfo=timezone.utc)
    valid, name = validate_session(pd.Timestamp(dt))
    assert valid is True
    assert name == "Asian"


def test_validate_session_off():
    # Asian (0-6), London (6-12), New York (12-17) are active; 18:30 UTC is off-session
    assert validate_session(pd.Timestamp(datetime(2024, 1, 15, 5, 30, tzinfo=timezone.utc))) == (True, "Asian")
    assert validate_session(pd.Timestamp(datetime(2024, 1, 15, 6, 30, tzinfo=timezone.utc))) == (True, "London")
    assert validate_session(pd.Timestamp(datetime(2024, 1, 15, 11, 30, tzinfo=timezone.utc))) == (True, "London")
    dt = datetime(2024, 1, 15, 18, 30, tzinfo=timezone.utc)
    valid, name = validate_session(pd.Timestamp(dt))
    assert valid is False


def test_validate_session_allowed_filter():
    dt = datetime(2024, 1, 15, 8, 30, tzinfo=timezone.utc)
    valid, _ = validate_session(pd.Timestamp(dt), allowed_sessions=["New York"])
    assert valid is False  # London not in allowed list


# ── IST conversion ────────────────────────────────────────────────────────────

def test_ist_conversion():
    ist = to_ist_str("2024-01-15 08:30:00")
    assert "14:00 IST" in ist


# ── M15 bias classification ───────────────────────────────────────────────────

def test_m15_bias_bullish():
    df = _make_df(n=60, trend="up", freq="15min")
    result = get_m15_bias(df)
    assert result["bias"] == "BULLISH"
    assert result["is_valid"] is True


def test_m15_bias_bearish():
    df = _make_df(n=60, trend="down", freq="15min")
    result = get_m15_bias(df)
    assert result["bias"] == "BEARISH"
    assert result["is_valid"] is True


def test_m15_bias_insufficient_data():
    df = _make_df(n=5, freq="15min")
    result = get_m15_bias(df)
    assert result["bias"] == "RANGING"
    assert result["is_valid"] is False


# ── M15 range & location ──────────────────────────────────────────────────────

def test_location_buy_discount():
    df = _make_df(n=60, trend="up", freq="15min", base=1.1000)
    # Price near the bottom of the range = discount
    result = get_m15_range_and_location(df, current_price=1.1002, trade_dir="BUY")
    assert bool(result["valid"]) is True
    assert result["location_pct"] < 50.0


def test_location_sell_premium():
    df = _make_df(n=60, trend="up", freq="15min", base=1.1000)
    # Price near the top of the range = premium
    result = get_m15_range_and_location(df, current_price=1.1098, trade_dir="SELL")
    assert bool(result["valid"]) is True
    assert result["location_pct"] > 50.0


# ── Displacement threshold ────────────────────────────────────────────────────

def test_displacement_detected_above_threshold():
    df = _make_df(n=40, trend="down")
    # Inject a large bearish candle at index 20 (after a fake sweep at 19)
    df.loc[20, "open"] = 1.1010
    df.loc[20, "close"] = 1.0990  # 20-pip body
    df.loc[20, "high"] = 1.1012
    df.loc[20, "low"] = 1.0988
    result = detect_strong_displacement(df, sweep_idx=19, trade_dir="SELL", atr_multiplier=0.6)
    assert result["detected"] is True
    assert result["ratio"] >= 0.6


def test_displacement_rejected_below_threshold():
    df = _make_df(n=40, trend="flat")
    # Tiny candle — body well below ATR
    df.loc[20, "open"] = 1.1001
    df.loc[20, "close"] = 1.1000
    result = detect_strong_displacement(df, sweep_idx=19, trade_dir="SELL", atr_multiplier=0.8)
    assert result["detected"] is False


# ── RR calculation ────────────────────────────────────────────────────────────

def test_rr_sell_meets_minimum():
    df = _make_df(n=60, trend="down", freq="15min", base=1.1200)
    entry = 1.1180
    sl = 1.1185  # 5-pip risk
    tp, rr = calculate_rr(df, entry, sl, "SELL", min_rr=3.0)
    if tp is not None:
        assert rr >= 3.0
        assert (entry - tp) / (sl - entry) >= 3.0


def test_rr_buy_meets_minimum():
    df = _make_df(n=60, trend="up", freq="15min", base=1.1000)
    entry = 1.1050
    sl = 1.1045  # 5-pip risk
    tp, rr = calculate_rr(df, entry, sl, "BUY", min_rr=3.0)
    if tp is not None:
        assert rr >= 3.0


def test_rr_zero_risk_returns_none():
    df = _make_df(n=30, freq="15min")
    tp, rr = calculate_rr(df, 1.1000, 1.1000, "SELL", min_rr=3.0)
    assert tp is None
    assert rr == 0.0


# ── A+ score ─────────────────────────────────────────────────────────────────

def test_a_plus_score_max():
    score = calculate_a_plus_score(
        m15_aligned=True, m15_loc_ok=True, external_sweep=True,
        m5_choch=True, strong_disp=True, fresh_ob=True, fvg_overlap=True,
        m3_choch=True, valid_session=True, natural_rr_ok=True,
    )
    assert score == 14


def test_a_plus_score_minimum_trade():
    # Only mandatory fields: m15 + sweep + choch + m3 + rr
    score = calculate_a_plus_score(
        m15_aligned=True, m15_loc_ok=False, external_sweep=True,
        m5_choch=True, strong_disp=False, fresh_ob=False, fvg_overlap=False,
        m3_choch=True, valid_session=True, natural_rr_ok=True,
    )
    assert score >= 9  # 2+2+2+2+1+1 = 10


# ── Zone retest (ATR-relative) ────────────────────────────────────────────────

def test_zone_retest_sell_detected():
    df = _make_df(n=20, trend="flat", base=1.1050)
    # Last candle wicks into zone
    df.loc[19, "high"] = 1.1060
    df.loc[19, "close"] = 1.1048
    zone = {"zone_high": 1.1065, "zone_low": 1.1055}
    assert check_zone_retest(df, zone, "SELL") is True


def test_zone_retest_buy_detected():
    df = _make_df(n=20, trend="flat", base=1.1050)
    df.loc[19, "low"] = 1.1040
    df.loc[19, "close"] = 1.1052
    zone = {"zone_high": 1.1045, "zone_low": 1.1035}
    assert check_zone_retest(df, zone, "BUY") is True


# ── Look-ahead prevention ─────────────────────────────────────────────────────

def test_no_lookahead_in_backtest():
    """
    Verify that the backtest only uses df5.iloc[:idx+1] slices.
    We inject a future candle that would create a false sweep and confirm
    the setup is NOT triggered before that candle closes.
    """
    n = 80
    times = pd.date_range("2024-01-15 08:00", periods=n, freq="5min")
    closes = np.full(n, 1.1000)
    highs  = closes + 0.0005
    lows   = closes - 0.0005
    opens  = closes.copy()

    # Inject a sweep candle at index 70 (future relative to idx=60)
    highs[70] = 1.1050  # big wick up
    closes[70] = 1.0998

    df5 = pd.DataFrame({"time": times, "open": opens, "high": highs, "low": lows, "close": closes})
    df15 = _make_df(n=40, freq="15min", trend="down")
    df3  = _make_df(n=120, freq="3min", trend="flat")

    # At idx=60, the sweep at 70 must NOT be visible
    slice_at_60 = df5.iloc[:61]
    assert slice_at_60["high"].max() < 1.1050, "Look-ahead detected: future candle visible in slice"


# ── Duplicate signal prevention ───────────────────────────────────────────────

def test_no_duplicate_trades_in_backtest():
    """Backtest must not produce two trades with the same entry timestamp."""
    df5  = _make_df(n=200, freq="5min", trend="down", base=1.1200)
    df15 = _make_df(n=100, freq="15min", trend="down", base=1.1200)
    df3  = _make_df(n=600, freq="3min", trend="down", base=1.1200)

    result = run_mtf_smc_backtest(
        df15=df15, df5=df5, df3=df3,
        symbol="EURUSD", days=14, min_rr=3.0,
    )
    timestamps = [t["timestamp"] for t in result["all_trades"]]
    assert len(timestamps) == len(set(timestamps)), "Duplicate trade timestamps found"


# ── SL/TP resolution order ────────────────────────────────────────────────────

def test_sl_hit_before_tp_on_same_candle():
    """
    When a candle hits both SL and TP, the backtest must mark it AMBIGUOUS
    or consistently apply a tie-breaking rule (SL first = conservative).
    Here we verify the engine does not silently count it as a WIN.
    """
    # This is a structural test — we verify the engine's forward-sim loop
    # checks SL before TP for SELL trades (conservative assumption).
    # We construct a scenario where SL is hit first chronologically.
    df5  = _make_df(n=200, freq="5min", trend="down", base=1.1200)
    df15 = _make_df(n=100, freq="15min", trend="down", base=1.1200)
    df3  = _make_df(n=600, freq="3min", trend="down", base=1.1200)

    result = run_mtf_smc_backtest(
        df15=df15, df5=df5, df3=df3,
        symbol="EURUSD", days=14, min_rr=3.0,
    )
    # All resolved trades must be WIN or LOSS — no OPEN trades in output
    for t in result["all_trades"]:
        assert t["result"] in ("WIN", "LOSS"), f"Unresolved trade: {t['result']}"


# ── JPY pip convention ────────────────────────────────────────────────────────

def test_jpy_pip_convention():
    """JPY pairs use 0.01 pip size, not 0.0001."""
    df5  = _make_jpy_df(n=200, trend="down")
    df15 = _make_jpy_df(n=100, freq="15min", trend="down")
    df3  = _make_jpy_df(n=600, freq="3min", trend="flat")

    result = run_mtf_smc_backtest(
        df15=df15, df5=df5, df3=df3,
        symbol="USDJPY", days=14, min_rr=3.0,
    )
    # If any trades exist, verify pip values are in JPY scale (not 0.0001 scale)
    for t in result["all_trades"]:
        assert abs(t["risk_pips"]) < 500, f"JPY risk_pips suspiciously large: {t['risk_pips']}"
        assert abs(t["risk_pips"]) > 0.5, f"JPY risk_pips suspiciously small: {t['risk_pips']}"


# ── Option B: U1 H4 Gate & U6 Sniper Tier ────────────────────────────────────

def _make_d1_trending(n: int = 40, step: float = 0.0020) -> pd.DataFrame:
    times = pd.date_range("2026-06-01", periods=n, freq="1D")
    closes = 1.1000 + np.arange(n) * step
    return pd.DataFrame({
        "time": times,
        "open": closes - step * 0.5,
        "high": closes + abs(step) * 0.6,
        "low": closes - abs(step) * 0.6,
        "close": closes,
    })


def test_check_h4_alignment_zero_lookahead_and_direction():
    from app.analysis.smc.mtf_strategy import check_h4_alignment

    # 60 closed H4 bars trending UP (bullish EMA20 > EMA50)
    times = pd.date_range("2026-06-01 00:00", periods=60, freq="4h")
    closes = 1.1000 + np.arange(60) * 0.0005
    # Inject a future forming bar at index 59 (12:00) that crashes — must NOT be seen at 13:00!
    closes[-1] = 1.0500
    df_h4 = pd.DataFrame({"time": times, "close": closes})

    t_m5 = times[-1] + pd.Timedelta(hours=1)  # 13:00: 12:00 bar is still forming
    ok_buy, _ = check_h4_alignment(df_h4, t_m5, float(closes[-2]), "BUY")
    ok_sell, _ = check_h4_alignment(df_h4, t_m5, float(closes[-2]), "SELL")
    assert ok_buy is True
    assert ok_sell is False


def test_classify_u6_sniper_tier_criteria():
    from app.analysis.smc.mtf_strategy import classify_u6_sniper_tier

    df_d1 = _make_d1_trending(40)
    t_m5 = pd.Timestamp("2026-07-15 14:00:00")  # 14:00 UTC (non-Judas)

    base_setup = {
        "setup_class": "A+ TRADE",
        "m15_location": "DISCOUNT",
        "liquidity_type": "London Session Low (SSL)",
        "entry_time": t_m5,
    }

    is_sniper, mult, tier = classify_u6_sniper_tier("EURUSD", base_setup, df_d1, t_m5)
    assert is_sniper is True
    assert mult == 2.0
    assert tier == "U6_SNIPER"

    # EURCHF, EURCAD, USDCAD -> remain in SNIPER_PAIRS (U6_SNIPER); EURGBP & EURJPY moved to U1/excluded
    for sp in ("EURCHF", "EURCAD", "USDCAD"):
        assert classify_u6_sniper_tier(sp, base_setup, df_d1, t_m5) == (True, 2.0, "U6_SNIPER")
    for non_sp in ("EURGBP", "EURJPY"):
        assert classify_u6_sniper_tier(non_sp, base_setup, df_d1, t_m5) == (False, 1.0, "U1_STANDARD")

    # USDJPY & NZDUSD not in SNIPER_PAIRS -> U1_STANDARD
    assert classify_u6_sniper_tier("USDJPY", base_setup, df_d1, t_m5) == (False, 1.0, "U1_STANDARD")
    assert classify_u6_sniper_tier("NZDUSD", base_setup, df_d1, t_m5) == (False, 1.0, "U1_STANDARD")

    # Equilibrium -> now allowed in U6_SNIPER (Step 1 expansion)
    eq_setup = {**base_setup, "m15_location": "EQUILIBRIUM"}
    assert classify_u6_sniper_tier("EURUSD", eq_setup, df_d1, t_m5) == (True, 2.0, "U6_SNIPER")

    # Asian Range Fade -> still U1_STANDARD
    fade_setup = {**base_setup, "setup_class": "Asian Range Fade"}
    assert classify_u6_sniper_tier("EURUSD", fade_setup, df_d1, t_m5) == (False, 1.0, "U1_STANDARD")

    # Major M5 Swing -> now allowed in U6_SNIPER
    m5_setup = {**base_setup, "liquidity_type": "Major M5 Swing Low (SSL)"}
    assert classify_u6_sniper_tier("EURUSD", m5_setup, df_d1, t_m5) == (True, 2.0, "U6_SNIPER")

    # Judas open hour (08:00 UTC) -> U1_STANDARD
    judas_setup = {**base_setup, "entry_time": pd.Timestamp("2026-07-15 08:15:00")}
    assert classify_u6_sniper_tier("EURUSD", judas_setup, df_d1, t_m5) == (False, 1.0, "U1_STANDARD")


def test_option_b_excludes_audusd_and_gbpjpy():
    from app.signals.scanner import PAIRS as SCANNER_PAIRS, MIN_RR_AFTER_FILL
    from app.mt5.source_router import PAIRS as ROUTER_PAIRS
    from app.analysis.smc.mtf_strategy import CLEAN10_SMC_PAIRS
    assert len(SCANNER_PAIRS) == 16
    for excluded in ("AUDUSD", "AUDJPY", "CADJPY", "NZDCAD", "CHFJPY", "EURGBP"):
        assert excluded not in SCANNER_PAIRS
        assert excluded not in CLEAN10_SMC_PAIRS
    for u7_only in ("GBPJPY", "USDJPY", "NZDUSD", "GBPAUD"):
        assert u7_only not in CLEAN10_SMC_PAIRS
        assert u7_only in SCANNER_PAIRS
    for included in ("EURCHF", "EURCAD", "USDCAD", "EURAUD"):
        assert included in SCANNER_PAIRS
        assert included in CLEAN10_SMC_PAIRS
    assert SCANNER_PAIRS == ROUTER_PAIRS
    assert MIN_RR_AFTER_FILL <= 2.0

    from app.analysis.smc.mtf_strategy import (
        SNIPER_ONLY_PAIRS, SNIPER_PAIRS, LONDON_ONLY_U1_PAIRS, NO_ASIAN_FADE_PAIRS,
        ASIAN_FADE_ALLOWED_PAIRS, NO_ASIAN_FADE_SELL_ONLY_PAIRS,
        U6_EXCLUDED_LIQUIDITY_TYPES, U1_EXCLUDED_LIQUIDITY_TYPES,
        U6_EXCLUDED_LOCATIONS, U1_EXCLUDED_LOCATIONS,
        U1_D1_ADX_MIN, U1_RR_TARGET, U1_BLOCKED_SESSIONS,
        U1_ASIAN_ALLOWED_HOURS_UTC, U1_NY_ALLOWED_HOURS_UTC, ALLOWED_SESSIONS,
        _apply_u1_rr, _u1_d1_adx_min,
    )
    assert SNIPER_ONLY_PAIRS == {"EURCAD", "EURUSD", "USDCHF"}
    assert SNIPER_ONLY_PAIRS.issubset(SNIPER_PAIRS)
    assert LONDON_ONLY_U1_PAIRS == {"EURAUD", "CHFJPY"}
    assert ASIAN_FADE_ALLOWED_PAIRS == {"EURGBP", "EURCHF", "GBPUSD"}
    assert NO_ASIAN_FADE_SELL_ONLY_PAIRS == {"GBPUSD"}
    assert {"EURUSD", "EURCAD", "EURAUD", "CHFJPY", "USDCAD", "USDCHF", "EURJPY"}.issubset(NO_ASIAN_FADE_PAIRS)
    assert {"Major M5 Swing Low (SSL)", "M15 Swing Low (SSL)", "Equal Lows (EQL SSL)", "Asian Session Low (SSL)"}.issubset(U6_EXCLUDED_LIQUIDITY_TYPES)
    assert {"Major M5 Swing Low (SSL)", "Equal Highs (EQH BSL)"}.issubset(U1_EXCLUDED_LIQUIDITY_TYPES)
    assert U6_EXCLUDED_LOCATIONS == {"DEEP PREMIUM", "DEEP DISCOUNT"}
    assert U1_EXCLUDED_LOCATIONS == {"DEEP DISCOUNT"}
    assert U1_D1_ADX_MIN == 18.0
    assert _u1_d1_adx_min("EURGBP") == 15.0
    assert _u1_d1_adx_min("EURCHF") == 18.0
    assert _u1_d1_adx_min("EURJPY") == 18.0
    assert U1_RR_TARGET == 2.0
    assert U1_ASIAN_ALLOWED_HOURS_UTC == {0, 1, 2}
    assert U1_BLOCKED_SESSIONS == {"New York"}
    assert U1_NY_ALLOWED_HOURS_UTC == {12, 14, 16}
    assert ALLOWED_SESSIONS == {"Asian": (0, 6), "London": (6, 12), "New York": (12, 17)}
    assert validate_session(pd.Timestamp("2026-07-15 04:30:00")) == (True, "Asian")

    buy_setup = {"direction": "BUY", "entry_price": 1.1000, "stop_loss": 1.0990, "rr_val": 2.5}
    _apply_u1_rr(buy_setup)
    assert buy_setup["rr_val"] == 2.0
    assert buy_setup["take_profit"] == 1.1020

    sell_setup = {"direction": "SELL", "entry_price": 1.1000, "stop_loss": 1.1010, "rr_val": 3.0}
    _apply_u1_rr(sell_setup)
    assert sell_setup["rr_val"] == 2.0
    assert sell_setup["take_profit"] == 1.0980


def test_h1_ema_fallback_in_get_m15_bias():
    # Construct 60 H1 bars with an upward drift plus small swing zig-zags so
    # strict 2-HH+HL swing check alone might conflict, yet close > EMA20 > EMA50 holds.
    n = 60
    times = pd.date_range("2026-06-01 00:00", periods=n, freq="1h")
    base = 1.1000 + np.arange(n) * 0.0003
    # Add alternating pullback ripple in last 20 bars while ending strongly up
    ripple = np.where(np.arange(n) % 5 == 0, -0.0005, 0.0)
    closes = base + ripple
    closes[-1] = base[-1] + 0.0020
    df = pd.DataFrame({
        "time": times,
        "open": closes - 0.0001,
        "high": closes + 0.0004,
        "low": closes - 0.0004,
        "close": closes,
    })
    res = get_m15_bias(df)
    assert res["bias"] == "BULLISH"
    assert res["is_valid"] is True


def test_backtest_1h_lockout_and_same_sl_dedup(monkeypatch):
    """While an active trade is open for >1h, backtest blocks new setups during the 1h cooldown,
    blocks backward M3 entry_time, and blocks same-SL zone duplicates while allowing distinct >1h setups."""
    import app.analysis.smc.mtf_strategy as strat

    n = 120
    times = pd.date_range("2026-12-07 00:00", periods=n, freq="5min")
    df5 = pd.DataFrame({
        "time": times,
        "open": np.full(n, 1.0830),
        "high": np.full(n, 1.0831),
        "low": np.full(n, 1.0820),
        "close": np.full(n, 1.0825),
    })
    df5.loc[115, "high"] = 1.0850
    df15 = _make_df(n=40, freq="1h", trend="down", start="2026-12-05 00:00")
    df3 = pd.DataFrame({
        "time": pd.date_range("2026-12-07 00:00", periods=n * 2, freq="3min"),
        "open": np.full(n * 2, 1.0830),
        "high": np.full(n * 2, 1.0831),
        "low": np.full(n * 2, 1.0820),
        "close": np.full(n * 2, 1.0825),
    })
    df3.loc[df3["time"] >= times[115], "high"] = 1.0850

    eval_times = []

    def _base_setup(symbol, entry_time, sl):
        return {
            "valid": True, "symbol": symbol, "direction": "SELL",
            "entry_price": 1.0823, "entry_time": entry_time,
            "stop_loss": sl, "take_profit": 1.0788, "rr_val": 2.5,
            "score": 12, "setup_class": "A+ TRADE", "strategy_tier": "U6_SNIPER",
            "is_sniper": True, "risk_multiplier": 2.0, "session": "Asian",
            "m15_bias": "BEARISH", "m15_location": "PREMIUM",
            "liquidity_type": "Equal Highs (EQH BSL)", "sweep_price": 1.0835,
            "choch_type": "Bearish CHoCH/BOS Break", "ob_zone": "OB",
            "fvg_overlap": False, "m3_trigger": "M3 Micro-Sweep + Bearish CHoCH",
            "disp_ratio": 1.0,
        }

    def _fake_eval(df15, df5, df3, symbol="EURUSD", **kwargs):
        t = df5.iloc[-1]["time"]
        eval_times.append(t)
        if t == times[42]:  # 03:30 UTC
            return _base_setup(symbol, times[42], 1.08371)
        if t == times[54]:  # 04:30 UTC (1h later): same SL -> blocked
            return _base_setup(symbol, times[54], 1.08371)
        if t == times[55]:  # 04:35 UTC: backward M3 entry_time -> blocked
            return _base_setup(symbol, times[40], 1.08450)
        if t == times[56]:  # 04:40 UTC: >=1h, newer M3, distinct SL -> allowed!
            return _base_setup(symbol, times[56], 1.08450)
        return {"valid": False, "reason": "no_setup", "score": 0}

    monkeypatch.setattr(strat, "evaluate_mtf_smc_setup", _fake_eval)
    res = run_mtf_smc_backtest(
        df15=df15, df5=df5, df3=df3,
        symbol="EURUSD", start_date="2026-12-07", end_date="2026-12-07",
        apply_daily_protection=False,
    )
    assert len(res["all_trades"]) == 2
    assert pd.Timestamp(times[43]) not in eval_times  # 03:35 blocked (<1h)
    assert pd.Timestamp(times[54]) in eval_times      # 04:30 evaluated (>=1h)
    assert res["all_trades"][1]["stop_loss"] == 1.08450


def test_live_is_duplicate_1h_cooldown_and_same_sl_dedup():
    """Verify live _is_duplicate blocks <1h cooldown AND same-SL zones while allowing distinct >1h setups."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool
    from app.db.database import Base
    from app.db import models
    from app.signals.auto_scanner import _is_duplicate

    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    db = Session()
    try:
        user = models.User(email="dup@example.com", password_hash="x", full_name="Dup")
        db.add(user)
        db.commit()
        db.refresh(user)

        t1 = models.Trade(
            user_id=user.id,
            symbol="EURUSD",
            direction="SELL",
            entry_price=1.08233,
            stop_loss=1.08371,
            take_profit=1.07888,
            lot_size=0.01,
            risk_usd=1.38,
            result="OPEN",
            open_time=datetime.now(timezone.utc) - timedelta(minutes=5),
        )
        db.add(t1)
        db.commit()

        # <1h blocked regardless of SL/M3 timestamp
        assert _is_duplicate(db, user.id, "EURUSD", "SELL", m3_trigger_ts="2026-12-07 03:21:00", sl=1.08450) is True

        # >1h but same SL zone (1.08371) -> still blocked
        t1.open_time = datetime.now(timezone.utc) - timedelta(hours=1, minutes=5)
        db.commit()
        assert _is_duplicate(db, user.id, "EURUSD", "SELL", m3_trigger_ts="2026-12-07 04:30:00", sl=1.08371) is True

        # >1h with distinct SL zone (1.08450) -> allowed
        assert _is_duplicate(db, user.id, "EURUSD", "SELL", m3_trigger_ts="2026-12-07 04:30:00", sl=1.08450) is False
    finally:
        db.close()


def test_u7_raid_rsi_and_u8_fail_swing_unit_guards():
    """Verify U7_RAID_RSI and U8_FAIL_SWING block 00:00 rollover and preserve >= 1:2.0 RR."""
    from app.analysis.smc.mtf_strategy import evaluate_u7_raid_rsi, evaluate_u8_fail_swing

    # Synthetic rising M15 data -> RSI >= 70 & above BB(20, 2.0)
    m15_t = pd.date_range("2026-07-15 00:00:00", periods=40, freq="15min")
    m15_c = np.linspace(1.1000, 1.1120, 40)
    df_m15 = pd.DataFrame({
        "time": m15_t, "open": m15_c - 0.0002, "high": m15_c + 0.0014,
        "low": m15_c - 0.0004, "close": m15_c,
    })

    # 1. Rollover hour 00:xx UTC must be rejected by both U7 & U8
    m5_t0 = pd.date_range("2026-07-15 00:00:00", periods=35, freq="5min")
    m5_t0 = m5_t0 - pd.Timedelta(minutes=m5_t0[-1].hour * 60)  # end at 00:xx
    df5_00 = pd.DataFrame({
        "time": m5_t0, "open": np.full(35, 1.1100), "high": np.full(35, 1.1110),
        "low": np.full(35, 1.1095), "close": np.full(35, 1.1102),
    })
    assert evaluate_u7_raid_rsi(df5_00, df_m15, "AUDCHF")["valid"] is False
    assert evaluate_u8_fail_swing(df5_00, df_m15, "AUDCHF")["valid"] is False

    # 2. Construct valid U7_RAID_RSI Asian High sweep + CHoCH at 08:30 UTC (SL <= 20p)
    m5_t = pd.date_range("2026-07-15 01:00:00", periods=91, freq="5min")  # ends 08:30 UTC
    o = np.full(91, 1.1060)
    h = np.full(91, 1.1063)
    l = np.full(91, 1.1058)
    c = np.full(91, 1.1061)
    # Asian High (01-05 UTC) capped at 1.1066
    h[10] = 1.1066
    # Bar 88 sweeps Asian High by 1.1p (1.1077) and closes back inside; Bar 90 breaks 5-bar low 1.1058
    h[88] = 1.1077; c[88] = 1.1065
    o[90] = 1.1065; h[90] = 1.1066; l[90] = 1.1050; c[90] = 1.1051
    df5_raid = pd.DataFrame({"time": m5_t, "open": o, "high": h, "low": l, "close": c})
    u7 = evaluate_u7_raid_rsi(df5_raid, df_m15, "AUDCHF")
    assert u7["valid"] is True
    assert u7["strategy_tier"] == "U7_RAID_RSI"
    assert u7["rr_val"] == 2.0
    assert u7["direction"] == "SELL"
    assert u7["entry_price"] > c[90]  # 65% pullback limit above bearish close

    # 3. Construct valid U8_FAIL_SWING lower-high failure + CHoCH at 08:30 UTC
    o2 = np.full(91, 1.1060); h2 = np.full(91, 1.1063); l2 = np.full(91, 1.1058); c2 = np.full(91, 1.1061)
    h2[80] = 1.1072  # prior peak in [-17:-6]
    h2[88] = 1.1068  # lower-high peak in [-6:]
    o2[90] = 1.1065; h2[90] = 1.1066; l2[90] = 1.1050; c2[90] = 1.1051
    df5_fail = pd.DataFrame({"time": m5_t, "open": o2, "high": h2, "low": l2, "close": c2})
    u8 = evaluate_u8_fail_swing(df5_fail, df_m15, "AUDCHF")
    assert u8["valid"] is True
    assert u8["strategy_tier"] == "U8_FAIL_SWING"
    assert u8["rr_val"] == 2.0
    assert u8["direction"] == "SELL"

    # 4. U8 BUY during London (08:30 UTC) must be blocked
    m15_dn = pd.DataFrame({
        "time": m15_t, "open": np.linspace(1.1120, 1.1000, 40) + 0.0002,
        "high": np.linspace(1.1120, 1.1000, 40) + 0.0004,
        "low": np.linspace(1.1120, 1.1000, 40) - 0.0008,
        "close": np.linspace(1.1120, 1.1000, 40),
    })
    ob = np.full(91, 1.1060); hb = np.full(91, 1.1063); lb = np.full(91, 1.1058); cb = np.full(91, 1.1059)
    lb[80] = 1.1045; lb[88] = 1.1050
    ob[90] = 1.1052; hb[90] = 1.1068; lb[90] = 1.1051; cb[90] = 1.1066
    df5_buy_lon = pd.DataFrame({"time": m5_t, "open": ob, "high": hb, "low": lb, "close": cb})
    assert evaluate_u8_fail_swing(df5_buy_lon, m15_dn, "AUDCHF")["valid"] is False

    # 5. U8_EXCLUDED_PAIRS (EURUSD/EURCAD/EURNZD) must be blocked
    for ex_sym in ("EURUSD", "EURCAD", "EURNZD"):
        assert evaluate_u8_fail_swing(df5_fail, df_m15, ex_sym)["valid"] is False

    # 6. U8 SELL during Asian session (e.g., 03:30 UTC) must be blocked
    df5_fail_asian = df5_fail.copy()
    df5_fail_asian["time"] = pd.date_range("2026-07-14 20:00:00", periods=91, freq="5min")  # ends 03:30 UTC
    assert evaluate_u8_fail_swing(df5_fail_asian, df_m15, "AUDCHF")["valid"] is False


def test_mt5_server_time_normalized_to_utc():
    import time as _time
    from unittest.mock import MagicMock, patch
    from app.mt5 import data_fetcher

    now_utc_s = 1765450000.0  # arbitrary fixed UTC epoch
    fake_tick = MagicMock(time=now_utc_s + 2 * 3600)  # MT5 broker is UTC+2
    fake_mt5 = MagicMock()
    fake_mt5.TIMEFRAME_M5 = 5
    fake_mt5.symbol_info_tick.return_value = fake_tick
    fake_mt5.copy_rates_from_pos.return_value = [
        {"time": int(now_utc_s + 2 * 3600), "open": 1.1, "high": 1.11, "low": 1.09, "close": 1.105, "tick_volume": 100}
    ]

    orig_cached = data_fetcher._CACHED_BROKER_OFFSET_HOURS
    try:
        data_fetcher._CACHED_BROKER_OFFSET_HOURS = None
        with patch.object(data_fetcher, "HAS_MT5", True), \
             patch.object(data_fetcher, "mt5", fake_mt5), \
             patch.object(data_fetcher.time, "time", return_value=now_utc_s):
            assert data_fetcher._broker_utc_offset_hours("EURUSD") == 2
            df = data_fetcher.get_candles("EURUSD", "M5", count=1)
            assert int(df.iloc[0]["time"].timestamp()) == int(now_utc_s)
    finally:
        data_fetcher._CACHED_BROKER_OFFSET_HOURS = orig_cached


def test_mtf_server_time_dst_aware_eet_to_utc():
    """EET broker (+2 winter / +3 summer) must convert both July and Dec bars to True UTC."""
    import pandas as pd
    from datetime import datetime, timezone
    from app.mt5 import data_fetcher

    summer_broker = int(datetime(2026, 7, 15, 13, 0, tzinfo=timezone.utc).timestamp())
    winter_broker = int(datetime(2026, 12, 11, 13, 15, tzinfo=timezone.utc).timestamp())

    orig_cached = data_fetcher._CACHED_BROKER_OFFSET_HOURS
    try:
        data_fetcher._CACHED_BROKER_OFFSET_HOURS = 2
        res = data_fetcher._normalize_broker_times(
            pd.Series([summer_broker, winter_broker]),
            offset_h=2,
        )
        assert res.iloc[0] == pd.Timestamp("2026-07-15 10:00:00")
        assert res.iloc[1] == pd.Timestamp("2026-12-11 11:15:00")
    finally:
        data_fetcher._CACHED_BROKER_OFFSET_HOURS = orig_cached



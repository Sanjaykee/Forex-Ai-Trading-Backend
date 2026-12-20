"""
Variant C Backtest — Live Data (dynamic source)
Full live-scenario display: SL pips, risk $, target $, lot size per trade.
Usage: python run_yesterday_backtest.py [START_DATE] [END_DATE]
       Dates in YYYY-MM-DD format. Defaults: today
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from datetime import date, datetime, timezone
import pandas as pd
from app.analysis.smc.mtf_strategy import run_mtf_smc_backtest
from app.risk.position_sizer import (
    calculate_lot_size, actual_risk_usd, _get_instrument_params
)
PAIRS = [
    "EURCHF", "CADCHF", "EURAUD", "GBPUSD", "EURCAD",
    "USDCHF", "GBPAUD", "EURNZD", "AUDCHF", "USDJPY",
    "XAUUSD",
]

TODAY      = str(date.today())
_cli_args  = [a for a in sys.argv[1:] if not a.startswith("--")]
_cli_flags = {a.lower() for a in sys.argv[1:] if a.startswith("--")}
START_DATE = _cli_args[0] if len(_cli_args) > 0 else TODAY
# If only one date arg given, END_DATE = same day (single-day backtest)
END_DATE   = _cli_args[1] if len(_cli_args) > 1 else START_DATE
if "--no-gold" in _cli_flags:
    PAIRS = [p for p in PAIRS if "XAU" not in p.upper()]
elif "--gold-only" in _cli_flags:
    PAIRS = [p for p in PAIRS if "XAU" in p.upper()]
MIN_SCORE  = 11
MIN_RR     = 3.0
RISK_USD   = 1.0
MODEL_POLICIES: dict = {}
SYM_INFO   = {"volume_min": 0.01, "volume_step": 0.01, "volume_max": 100.0}

# ── Default risk limits (used when no user settings found in DB) ──────────────
# These match the Settings page defaults shown in the UI.
DEFAULT_MAX_TRADES_DAY  = 10
DEFAULT_MAX_LOSSES_DAY  = 5
DEFAULT_MAX_CONSEC_LOSS = 2   # Max 2 consecutive losses per pair protects against trending breakout traps


def _load_user_risk_settings(target_email: str = "sanjaykee79@gmail.com") -> tuple:
    """
    Read max_trades_day, max_losses_day, max_risk_usd, and rr_ratio from the specified user's DB settings.
    Defaults to checking sanjaykee79@gmail.com.
    Falls back to DEFAULT_* values if DB is unavailable or settings not saved.
    Returns (max_trades_day, max_losses_day, max_consec_loss, risk_usd, rr_ratio, user_email).
    """
    try:
        from app.db.database import SessionLocal
        from app.db.models import User, Settings
        from app.db import crud
        db = SessionLocal()

        # 1. First look up directly by user email
        user_obj = db.query(User).filter(User.email.ilike(target_email)).first()
        
        # 2. Fallback to user who has configured settings
        if not user_obj:
            setting_row = db.query(Settings.user_id).filter(Settings.key == "max_trades_day").order_by(Settings.id.desc()).first()
            if setting_row:
                user_obj = db.query(User).filter(User.id == setting_row[0]).first()
            else:
                user_obj = db.query(User).order_by(User.id.desc()).first()

        user_email = user_obj.email if user_obj else "default"
        model_policies = {}
        if user_obj:
            target_uid = user_obj.id
            raw_trades = crud.get_setting(db, target_uid, "max_trades_day")
            raw_losses = crud.get_setting(db, target_uid, "max_losses_day")
            raw_consec = crud.get_setting(db, target_uid, "max_consec_losses")
            raw_risk   = crud.get_setting(db, target_uid, "max_risk_usd")
            raw_rr     = crud.get_setting(db, target_uid, "rr_ratio")

            max_trades = int(raw_trades) if raw_trades else DEFAULT_MAX_TRADES_DAY
            max_losses = int(raw_losses) if raw_losses is not None else DEFAULT_MAX_LOSSES_DAY
            max_consec = int(raw_consec) if raw_consec else DEFAULT_MAX_CONSEC_LOSS
            risk_usd   = float(raw_risk) if raw_risk else 1.0
            rr_ratio   = float(raw_rr) if raw_rr else 3.0
            for s_name, s_key, s_def in (("Asian", "asian_max_losses", 1), ("London", "london_max_losses", 2), ("New York", "newyork_max_losses", 3)):
                raw_sl = crud.get_setting(db, target_uid, s_key)
                _SESSION_LOSS_LIMITS[s_name] = int(raw_sl) if raw_sl is not None else s_def

            # Independent Gold (XAUUSD) settings
            def _gi(k, d):
                v = crud.get_setting(db, target_uid, k)
                return int(v) if v is not None else d
            def _gf(k, d):
                v = crud.get_setting(db, target_uid, k)
                return float(v) if v is not None else d
            _GOLD_SETTINGS["max_trades_day"]    = _gi("gold_max_trades_day", 10)
            _GOLD_SETTINGS["max_losses_day"]    = _gi("gold_max_losses_day", 3)
            _GOLD_SETTINGS["max_consec_losses"] = _gi("gold_max_consec_losses", 2)
            _GOLD_SETTINGS["risk_usd"]          = _gf("gold_max_risk_usd", 1.0)
            _GOLD_SETTINGS["rr_ratio"]          = _gf("gold_rr_ratio", 1.0)
            for s_name, s_key, s_def in (("Asian", "gold_asian_max_losses", 2), ("London", "gold_london_max_losses", 2), ("New York", "gold_newyork_max_losses", 2)):
                _GOLD_SESSION_LOSS_LIMITS[s_name] = _gi(s_key, s_def)

            for m in crud.get_user_strategy_models(db, target_uid):
                model_policies[m.model_code.upper()] = {
                    "model_code":   m.model_code.upper(),
                    "display_name": m.display_name,
                    "is_enabled":   bool(m.is_enabled),
                    "risk_usd":     float(m.risk_usd),
                    "rr_ratio":     float(m.rr_ratio) if m.rr_ratio is not None else None,
                }
        else:
            max_trades, max_losses, max_consec = DEFAULT_MAX_TRADES_DAY, DEFAULT_MAX_LOSSES_DAY, DEFAULT_MAX_CONSEC_LOSS
            risk_usd, rr_ratio = 1.0, 3.0

        db.close()
        return max_trades, max_losses, max_consec, risk_usd, rr_ratio, user_email, model_policies
    except Exception as e:
        return DEFAULT_MAX_TRADES_DAY, DEFAULT_MAX_LOSSES_DAY, DEFAULT_MAX_CONSEC_LOSS, 1.0, 3.0, f"error: {e}", {}


from app.mt5.source_router import get_candles_range_fetcher
from app.signals.signal_logger import load_signals
from datetime import timedelta

_SESSION_LOSS_LIMITS = {"Asian": 1, "London": 2, "New York": 3}
_GOLD_SESSION_LOSS_LIMITS = {"Asian": 2, "London": 2, "New York": 2}
_GOLD_SETTINGS = {
    "max_trades_day": 10,
    "max_losses_day": 3,
    "max_consec_losses": 2,
    "risk_usd": 1.0,
    "rr_ratio": 1.0,
}

try:
    import MetaTrader5 as mt5
    mt5.initialize()
except Exception:
    pass

# Context lookback needed before start_date so the strategy has enough history
_CONTEXT = {"D1": timedelta(days=90), "H4": timedelta(days=60), "H1": timedelta(days=120), "M15": timedelta(days=60), "M5": timedelta(days=30), "M3": timedelta(days=20)}

_range_fetcher = get_candles_range_fetcher()
_candle_cache: dict = {}


def load_candles(symbol: str, tf: str) -> pd.DataFrame:
    """Always fetch by date range: (START_DATE - context) → (END_DATE + 1 day)."""
    key = f"{symbol}_{tf}"
    if key in _candle_cache:
        return _candle_cache[key]
    try:
        from_dt = datetime.strptime(START_DATE, "%Y-%m-%d") - _CONTEXT.get(tf, timedelta(days=30))
        to_dt   = datetime.strptime(END_DATE,   "%Y-%m-%d") + timedelta(days=1)
        df = _range_fetcher(symbol, tf, from_dt, to_dt)
        if df.empty:
            _candle_cache[key] = pd.DataFrame()
            return pd.DataFrame()
        if df["time"].dt.tz is not None:
            df["time"] = df["time"].dt.tz_convert("UTC").dt.tz_localize(None)
        df = df.sort_values("time").reset_index(drop=True)
        df = df[["time", "open", "high", "low", "close", "volume"]].copy()
    except Exception as e:
        print(f"  [WARN] MT5 fetch failed for {symbol} {tf}: {e}")
        df = pd.DataFrame()
    _candle_cache[key] = df
    return df


def trade_financials(t):
    """
    Compute lot, actual risk $, target reward $, and actual P&L $
    for a single trade dict from the backtest engine.
    """
    symbol    = t["pair"]
    entry     = float(t["entry"])
    sl        = float(t["stop_loss"])
    tp        = float(t["take_profit"])
    direction = t["direction"]

    pip_size, pip_val = _get_instrument_params(symbol, entry)

    sl_dist   = abs(entry - sl)
    tp_dist   = abs(tp - entry)
    sl_pips   = round(sl_dist / pip_size, 1)
    tp_pips   = round(tp_dist / pip_size, 1)

    is_gold_sym = ("XAU" in symbol.upper() or "GOLD" in symbol.upper())
    base_risk   = _GOLD_SETTINGS["risk_usd"] if is_gold_sym else RISK_USD
    model_code  = str(t.get("strategy_tier", "U1_STANDARD")).upper()
    if model_code in MODEL_POLICIES:
        scaled_risk = float(MODEL_POLICIES[model_code]["risk_usd"])
        risk_mult   = round(scaled_risk / max(base_risk, 0.01), 2)
    else:
        risk_mult   = float(t.get("risk_multiplier", 1.0))
        scaled_risk = base_risk * risk_mult

    if t.get("lot") and float(t["lot"]) > 0:
        lot = float(t["lot"])
    else:
        lot = calculate_lot_size(scaled_risk, entry, sl, SYM_INFO, symbol)
        if not lot or lot <= 0:
            lot = SYM_INFO["volume_min"]

    risk_amt  = actual_risk_usd(lot, entry, sl, symbol)
    reward_amt = round(lot * (tp_pips * pip_val), 2)
    spread_pips = float(t.get("spread_pips", 1.5))
    spread_cost_usd = round(lot * (spread_pips * pip_val), 2)

    if t["result"] == "WIN":
        pnl = reward_amt
    else:
        pnl = -risk_amt

    return {
        "lot":             lot,
        "sl_pips":         sl_pips,
        "tp_pips":         tp_pips,
        "risk_amt":        risk_amt,
        "reward_amt":      reward_amt,
        "pnl":             pnl,
        "spread_cost_usd": spread_cost_usd,
        "spread_adj_pnl":  round(pnl - spread_cost_usd, 2),
        "risk_multiplier": risk_mult,
        "target_risk":     round(scaled_risk, 2),
    }


def print_trade(idx, t, fin):
    result  = t["result"]
    tag     = "[WIN] " if result == "WIN" else "[LOSS]"
    tier_code = t.get("strategy_tier") or ("U6_SNIPER" if t.get("is_sniper") else "U1_STANDARD")
    tier    = "%s ($%.2f)" % (tier_code, fin["target_risk"])
    pnl_str = "+$%.2f" % fin["pnl"] if fin["pnl"] >= 0 else "-$%.2f" % abs(fin["pnl"])

    print("")
    print("  Trade #%d  %s  %s %s  [%s]" % (idx, tag, t["pair"], t["direction"], tier))
    print("  %-18s %s" % ("Entry Price:",    t["entry"]))
    print("  %-18s %s  (%.1f pips)" % ("Stop Loss:",  t["stop_loss"],  fin["sl_pips"]))
    print("  %-18s %s  (%.1f pips)" % ("Take Profit:", t["take_profit"], fin["tp_pips"]))
    print("  %-18s %.2f lots" % ("Lot Size:",   fin["lot"]))
    print("  %-18s $%.4f  (if SL hit)" % ("Risk Amount:",   fin["risk_amt"]))
    print("  %-18s $%.4f  (if TP hit)" % ("Target Reward:", fin["reward_amt"]))
    print("  %-18s %s  (RR %s | Score %d/14)" % ("Outcome:", pnl_str, t["rr"], t["score"]))
    print("  %-18s %s" % ("Session:",    t["session"]))
    print("  %-18s %s  ->  %s" % ("Time (IST):", t["timestamp_ist"], t["exit_time_ist"]))


def run():
    global RISK_USD, MIN_RR, MODEL_POLICIES
    all_trades   = []
    all_missed   = []
    pair_results = []
    trade_idx    = 0

    # Backtest evaluates 100% independently from raw MT5 candle data (NO signal_log bypass)
    using_log    = False
    source_label = "mt5"

    max_trades_day, max_losses_day, max_consec_loss, db_risk_usd, db_rr, user_email, MODEL_POLICIES = _load_user_risk_settings()
    RISK_USD = db_risk_usd
    MIN_RR   = db_rr

    print("=" * 65)
    print("  VARIANT C BACKTEST  %s to %s" % (START_DATE, END_DATE))
    print("  Strategy : MTF SMC A+  |  RR 1:%.1f  |  Score >= %d/14" % (MIN_RR, MIN_SCORE))
    print("  Source   : %s  |  Fallback Risk: $%.2f  |  Lot step: 0.01" % (source_label, RISK_USD))
    print("  User Profile : %s (Settings Loaded from Database)" % user_email)
    if MODEL_POLICIES:
        m_summary = " | ".join(
            "%s=%s ($%.2f)" % (code, "ON" if p["is_enabled"] else "OFF", p["risk_usd"])
            for code, p in MODEL_POLICIES.items()
        )
        print("  Models       : %s" % m_summary)
    if using_log:
        print("  Signal log found — using exact live entry prices for %s" % START_DATE)
    print("=" * 65)
    print("  Forex Limits: Max %d trades/day (pair) | Max %dR loss/day | Max %d consec | Risk $%.2f | RR 1:%.1f" % (
        max_trades_day, max_losses_day, max_consec_loss, RISK_USD, MIN_RR))
    print("  Forex Sess  : Asian=%d | London=%d | New York=%d losses/session" % (
        _SESSION_LOSS_LIMITS["Asian"], _SESSION_LOSS_LIMITS["London"], _SESSION_LOSS_LIMITS["New York"]))
    if any("XAU" in p.upper() for p in PAIRS):
        print("  Gold Limits : Max %d trades/day | Max %dR loss/day | Max %d consec | Risk $%.2f | RR 1:%.1f" % (
            _GOLD_SETTINGS["max_trades_day"], _GOLD_SETTINGS["max_losses_day"],
            _GOLD_SETTINGS["max_consec_losses"], _GOLD_SETTINGS["risk_usd"], _GOLD_SETTINGS["rr_ratio"]))
        print("  Gold Sess   : Asian=%d | London=%d | New York=%d losses/session" % (
            _GOLD_SESSION_LOSS_LIMITS["Asian"], _GOLD_SESSION_LOSS_LIMITS["London"], _GOLD_SESSION_LOSS_LIMITS["New York"]))
    print("=" * 65)

    for symbol in PAIRS:
        print("  Fetching %s..." % symbol, end=" ", flush=True)
        df_d1  = load_candles(symbol, "D1")
        df_h4  = load_candles(symbol, "H4")
        df15   = load_candles(symbol, "H1")
        df_m15 = load_candles(symbol, "M15")
        df5    = load_candles(symbol, "M5")
        df3    = load_candles(symbol, "M3")
        df_m1  = load_candles(symbol, "M1") if "XAU" in symbol.upper() else None
        print("D1=%d H4=%d H1=%d M15=%d M5=%d M3=%d" % (len(df_d1), len(df_h4), len(df15), len(df_m15), len(df5), len(df3)), flush=True)

        if df15.empty or df5.empty or df3.empty:
            print("\n[%s] SKIPPED - no data from active source" % symbol)
            continue

        # ── If signal log exists for this date, replay from logged prices ──
        if using_log and symbol in signal_log:
            log_records = signal_log[symbol]
            trades = []
            seen_log = set()   # dedup existing log records by (entry, sl, tp, direction)
            for rec in log_records:
                entry     = float(rec["entry"])
                sl_price  = float(rec["sl"])
                tp_price  = float(rec["tp"])
                direction = rec["direction"]

                sig_key = (entry, sl_price, tp_price, direction)
                if sig_key in seen_log:
                    continue
                seen_log.add(sig_key)

                time_ist  = rec.get("time_ist", "?")
                session   = rec.get("session", "?")
                score     = rec.get("score", 0)
                pip_size  = 0.01 if "JPY" in symbol else 0.0001
                pip_mult  = 100.0 if "JPY" in symbol else 10000.0

                # Forward simulate from M3 candles after signal time
                # Parse signal time to find candles after it
                try:
                    sig_date = pd.Timestamp(START_DATE)
                    sig_time_str = time_ist.replace(" IST", "")
                    sig_ist = pd.Timestamp("%s %s" % (START_DATE, sig_time_str))
                    sig_utc = sig_ist - pd.Timedelta(hours=5, minutes=30)
                except Exception:
                    sig_utc = pd.Timestamp(START_DATE)

                # Re-validate session from actual UTC signal time
                # (stored session label may be wrong if M3 entry was in different session)
                from app.analysis.smc.mtf_strategy import validate_session as _vs
                _sess_valid, session = _vs(sig_utc)

                subsequent = df3[df3["time"] > sig_utc].head(400)
                if subsequent.empty:
                    subsequent = df5[df5["time"] > sig_utc].head(150)

                outcome   = "OPEN"
                exit_time = None
                is_filled = False
                for _, row in subsequent.iterrows():
                    h, l, t = float(row["high"]), float(row["low"]), row["time"]

                    # ── Limit Order Fill / Miss Check (matches live TradeMonitor) ──
                    if not is_filled:
                        if direction == "BUY":
                            if h >= tp_price and l > entry:
                                outcome = "MISSED"
                                break
                            if l <= entry:
                                is_filled = True
                            else:
                                continue
                        else:  # SELL
                            if l <= tp_price and h < entry:
                                outcome = "MISSED"
                                break
                            if h >= entry:
                                is_filled = True
                            else:
                                continue

                    if direction == "SELL":
                        if h >= sl_price:  outcome = "LOSS"; exit_time = t; break
                        if l <= tp_price:  outcome = "WIN";  exit_time = t; break
                    else:
                        if l <= sl_price:  outcome = "LOSS"; exit_time = t; break
                        if h >= tp_price:  outcome = "WIN";  exit_time = t; break

                if outcome in ("OPEN", "MISSED") or not is_filled:
                    continue

                exit_ist = (exit_time + pd.Timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M IST") if exit_time is not None else "?"

                trades.append({
                    "timestamp":     str(sig_utc),
                    "timestamp_ist": "%s %s" % (START_DATE, time_ist),
                    "pair":          symbol,
                    "direction":     direction,
                    "entry":         entry,
                    "stop_loss":     sl_price,
                    "take_profit":   tp_price,
                    "lot":           float(rec.get("lot", 0.01)),
                    "rr":            "1:3.00",
                    "rr_val":        3.0,
                    "score":         score,
                    "session":       session,   # re-validated from sig_utc
                    "result":        outcome,
                    "exit_time_ist": exit_ist,
                    "risk_pips":     round(abs(entry - sl_price) / pip_size, 1),
                    "spread_pips":   1.5,
                })

            total = len(trades)
            wins   = sum(1 for t in trades if t["result"] == "WIN")
            losses = sum(1 for t in trades if t["result"] == "LOSS")
            wr     = round(wins / total * 100, 1) if total else 0.0
            spread_adj_net_r = 0.0

        else:
            # No signal log — use MT5 backtest engine
            is_gold_sym = ("XAU" in symbol.upper())
            g3_policy_rr = (MODEL_POLICIES.get("G3_GOLD_1R") or {}).get("rr_ratio")
            eff_gold_rr  = float(g3_policy_rr if g3_policy_rr is not None else _GOLD_SETTINGS["rr_ratio"])
            result = run_mtf_smc_backtest(
                df15=df15, df5=df5, df3=df3,
                symbol=symbol,
                start_date=START_DATE,
                end_date=END_DATE,
                min_score=MIN_SCORE,
                min_rr=MIN_RR,
                allowed_sessions=["Asian", "London", "New York"],
                apply_daily_protection=True,
                max_daily_trades=_GOLD_SETTINGS["max_trades_day"] if is_gold_sym else max_trades_day,
                max_daily_loss_r=float(_GOLD_SETTINGS["max_losses_day"] if is_gold_sym else max_losses_day),
                max_consec_losses=_GOLD_SETTINGS["max_consec_losses"] if is_gold_sym else max_consec_loss,
                df_m15=df_m15,
                df_h4=df_h4,
                df_d1=df_d1,
                df_m1=df_m1,
                gold_rr=eff_gold_rr,
            )
            trades = result["all_trades"]
            if MODEL_POLICIES:
                trades = [
                    t for t in trades
                    if MODEL_POLICIES.get(str(t.get("strategy_tier", "U1_STANDARD")).upper(), {"is_enabled": True, "risk_usd": RISK_USD})["is_enabled"]
                    and MODEL_POLICIES.get(str(t.get("strategy_tier", "U1_STANDARD")).upper(), {"risk_usd": RISK_USD})["risk_usd"] > 0
                ]
            total  = len(trades)
            wins   = sum(1 for t in trades if t["result"] == "WIN")
            losses = total - wins
            wr     = round(wins / total * 100, 1) if total else 0.0
            spread_adj_net_r = result.get("spread_adj_net_r", 0.0)
            missed = result.get("rejections", {}).get("limit_order_missed", 0)
            pair_missed_list = result.get("missed_trades", [])
            all_missed.extend(pair_missed_list)

        # compute financials per trade (pre-overall-cap)
        fin_list = []
        kept_trades = []
        for t in trades:
            fin = trade_financials(t)
            if fin["lot"] <= 0:          # skip zero-lot trades
                continue
            kept_trades.append(t)
            fin_list.append(fin)

        pair_results.append({
            "symbol": symbol, "signals": len(kept_trades),
            "wins": 0, "losses": 0,
            "win_rate": 0.0, "net_pnl": 0.0,
            "spread_adj_net_r": spread_adj_net_r if not using_log else 0.0,
            "missed": missed if not using_log else 0,
        })
        all_trades.extend(zip(kept_trades, fin_list))

    # ── Enforce independent max_losses_day & session caps for Forex vs Gold ──
    def _parse_ist_to_utc(ist_str):
        s = str(ist_str or "").replace(" IST", "").strip()
        try:
            return pd.Timestamp(s) - pd.Timedelta(hours=5, minutes=30)
        except Exception:
            return pd.Timestamp.min

    def _apply_group_risk_guard(group_trades, g_max_losses, g_sess_limits, label):
        has_cap = any(v > 0 for v in g_sess_limits.values())
        if not ((g_max_losses > 0 or has_cap) and group_trades):
            for t, _ in group_trades:
                t["_accepted"] = True
            return 0
        indexed = []
        for t, fin in group_trades:
            entry_utc = _parse_ist_to_utc(t.get("timestamp_ist"))
            exit_utc  = _parse_ist_to_utc(t.get("exit_time_ist"))
            if exit_utc < entry_utc:
                exit_utc = entry_utc
            indexed.append((entry_utc, t.get("pair", ""), exit_utc, t, fin))
        indexed.sort(key=lambda x: (x[0], x[1]))

        accepted = []
        capped_out = 0
        for entry_utc, _sym, exit_utc, t, fin in indexed:
            d = entry_utc.date()
            sess = t.get("session", "")
            if g_max_losses > 0:
                closed_losses_today = sum(
                    1 for a_d, _a_s, a_exit, a_res in accepted
                    if a_d == d and a_exit <= entry_utc and a_res == "LOSS"
                )
                open_today = sum(
                    1 for a_d, _a_s, a_exit, _a_res in accepted
                    if a_d == d and a_exit > entry_utc
                )
                if (closed_losses_today + open_today) >= g_max_losses:
                    capped_out += 1
                    continue
            sess_cap = g_sess_limits.get(sess, 0)
            if sess_cap > 0:
                closed_sess_losses = sum(
                    1 for a_d, a_s, a_exit, a_res in accepted
                    if a_d == d and a_s == sess and a_exit <= entry_utc and a_res == "LOSS"
                )
                if closed_sess_losses >= sess_cap:
                    capped_out += 1
                    continue
            accepted.append((d, sess, exit_utc, t.get("result")))
            t["_accepted"] = True
        if capped_out > 0:
            print("\n  [%s Risk Guard] Blocked %d trade(s) after daily/session loss limits reached." % (label, capped_out))
        return capped_out

    if all_trades:
        forex_trades = [(t, fin) for (t, fin) in all_trades if "XAU" not in str(t.get("pair", "")).upper()]
        gold_trades  = [(t, fin) for (t, fin) in all_trades if "XAU" in str(t.get("pair", "")).upper()]
        _apply_group_risk_guard(forex_trades, max_losses_day, _SESSION_LOSS_LIMITS, "Forex")
        _apply_group_risk_guard(gold_trades, _GOLD_SETTINGS["max_losses_day"], _GOLD_SESSION_LOSS_LIMITS, "Gold")
        all_trades = [(t, fin) for (t, fin) in all_trades if t.pop("_accepted", False)]

    # Recompute pair_results and print per-pair breakdown after overall cap
    pair_map = {p["symbol"]: p for p in pair_results}
    for symbol in PAIRS:
        p = pair_map.get(symbol)
        if not p:
            continue
        sym_pairs = [(t, fin) for (t, fin) in all_trades if t.get("pair") == symbol]
        total = len(sym_pairs)
        wins = sum(1 for t, _ in sym_pairs if t["result"] == "WIN")
        losses = total - wins
        wr = round(wins / total * 100, 1) if total else 0.0
        pair_pnl = sum(fin["pnl"] for _, fin in sym_pairs)
        p["signals"] = total
        p["wins"] = wins
        p["losses"] = losses
        p["win_rate"] = wr
        p["net_pnl"] = round(pair_pnl, 2)

        if total == 0:
            print("\n[%s]  No signals this period." % symbol)
            continue

        print("\n" + "-" * 65)
        print("  [%s]  Signals=%d  W=%d  L=%d  WR=%.1f%%  Net P&L=%s$%.2f" % (
            symbol, total, wins, losses, wr,
            "+" if pair_pnl >= 0 else "-", abs(pair_pnl)
        ))
        print("-" * 65)

        for t, fin in sym_pairs:
            trade_idx += 1
            print_trade(trade_idx, t, fin)

    # ── Overall Summary ───────────────────────────────────────────────────────
    total_signals = len(all_trades)
    total_wins    = sum(1 for t, _ in all_trades if t["result"] == "WIN")
    total_losses  = sum(1 for t, _ in all_trades if t["result"] == "LOSS")
    win_rate      = round(total_wins / total_signals * 100, 1) if total_signals else 0.0
    total_pnl     = round(sum(fin["pnl"]        for _, fin in all_trades), 2)
    total_risked  = round(sum(fin["risk_amt"]    for _, fin in all_trades), 2)
    total_target  = round(sum(fin["reward_amt"]     for t, fin in all_trades if t["result"] == "WIN"), 2)
    total_lost    = round(sum(fin["risk_amt"]       for t, fin in all_trades if t["result"] == "LOSS"), 2)
    spread_adj_pnl = round(sum(fin["spread_adj_pnl"] for _, fin in all_trades), 2)

    print("\n" + "=" * 65)
    print("  FINAL SUMMARY  %s to %s" % (START_DATE, END_DATE))
    print("=" * 65)
    print("  Total Trades    : %d" % total_signals)
    print("  Wins            : %d" % total_wins)
    print("  Losses          : %d" % total_losses)
    print("  Win Rate        : %.1f%%" % win_rate)
    total_missed  = sum(p.get("missed", 0) for p in pair_results)
    if total_missed > 0:
        print("  Missed Orders   : %d  (limit orders cancelled — reached TP before entry fill)" % total_missed)
    print("  Total Risked    : $%.2f  (across all trades)" % total_risked)
    print("  Total Won       : +$%.2f  (from %d winning trades)" % (total_target, total_wins))
    print("  Total Lost      : -$%.2f  (from %d losing trades)"  % (total_lost,   total_losses))
    print("  Net P&L         : %s$%.2f" % ("+" if total_pnl >= 0 else "-", abs(total_pnl)))
    print("  Spread-adjusted : %s$%.2f  (after entry spread cost)" % ("+" if spread_adj_pnl >= 0 else "-", abs(spread_adj_pnl)))
    print("=" * 65)

    active = [p for p in pair_results if p["signals"] > 0 or p.get("missed", 0) > 0]
    if active:
        print("\n  Per-Pair Summary:")
        print("  %-10s %7s %4s %4s %6s %7s %10s" % (
            "Pair", "Signals", "W", "L", "WR%", "Missed", "Net P&L"))
        print("  " + "-" * 58)
        for p in active:
            sign = "+" if p["net_pnl"] >= 0 else ""
            print("  %-10s %7d %4d %4d %5.1f%% %7d  %s$%.2f" % (
                p["symbol"], p["signals"], p["wins"], p["losses"],
                p["win_rate"], p.get("missed", 0), sign, p["net_pnl"]
            ))

    # ── Per-Session Summary ───────────────────────────────────────────────────
    sess_map: dict = {}
    for t, fin in all_trades:
        s = t.get("session", "Unknown")
        if s not in sess_map:
            sess_map[s] = {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0}
        sess_map[s]["trades"] += 1
        if t["result"] == "WIN":
            sess_map[s]["wins"] += 1
        else:
            sess_map[s]["losses"] += 1
        sess_map[s]["pnl"] += fin["pnl"]

    if sess_map:
        print("\n  Per-Session Summary:")
        print("  %-14s %7s %4s %4s %6s %10s" % (
            "Session", "Trades", "W", "L", "WR%", "Net P&L"))
        print("  " + "-" * 54)
        for sess in ["Asian", "London", "New York", "Off-Session"]:
            if sess not in sess_map:
                continue
            d = sess_map[sess]
            wr = round(d["wins"] / d["trades"] * 100, 1) if d["trades"] else 0.0
            sign = "+" if d["pnl"] >= 0 else ""
            print("  %-14s %7d %4d %4d %5.1f%%  %s$%.2f" % (
                sess, d["trades"], d["wins"], d["losses"], wr, sign, abs(d["pnl"])
            ))

    # ── Per-Tier Summary (Option B: U1 Standard vs U6 Sniper) ───────────────
    tier_map: dict = {}
    for t, fin in all_trades:
        tr = t.get("strategy_tier", "U1_STANDARD")
        if tr not in tier_map:
            tier_map[tr] = {"trades": 0, "wins": 0, "losses": 0, "pnl": 0.0}
        tier_map[tr]["trades"] += 1
        if t["result"] == "WIN":
            tier_map[tr]["wins"] += 1
        else:
            tier_map[tr]["losses"] += 1
        tier_map[tr]["pnl"] += fin["pnl"]
    if tier_map:
        print("\n  Per-Tier Summary (Option B):")
        print("  %-14s %7s %4s %4s %6s %10s" % (
            "Tier", "Trades", "W", "L", "WR%", "Net P&L"))
        print("  " + "-" * 54)
        ordered_tiers = [tr for tr in ["U6_SNIPER", "U1_STANDARD", "U7_RAID_RSI", "U8_FAIL_SWING"] if tr in tier_map] + [
            tr for tr in tier_map if tr not in ("U6_SNIPER", "U1_STANDARD", "U7_RAID_RSI", "U8_FAIL_SWING")
        ]
        for tr in ordered_tiers:
            if tr not in tier_map:
                continue
            d = tier_map[tr]
            wr = round(d["wins"] / d["trades"] * 100, 1) if d["trades"] else 0.0
            sign = "+" if d["pnl"] >= 0 else "-"
            print("  %-14s %7d %4d %4d %5.1f%%  %s$%.2f" % (
                tr, d["trades"], d["wins"], d["losses"], wr, sign, abs(d["pnl"])
            ))

    # ── Missed Orders Detailed Breakdown ──────────────────────────────────────
    if all_missed:
        print("\n" + "=" * 65)
        print("  MISSED ORDERS DETAILED BREAKDOWN (%d Total Missed)" % len(all_missed))
        print("  (Price retested close to entry, then reached 1:3 TP without fill)")
        print("=" * 65)

        # 1. Distance Distribution
        le_1 = sum(1 for m in all_missed if m["missed_pips"] <= 1.0)
        le_2 = sum(1 for m in all_missed if 1.0 < m["missed_pips"] <= 2.0)
        le_3 = sum(1 for m in all_missed if 2.0 < m["missed_pips"] <= 3.0)
        le_5 = sum(1 for m in all_missed if 3.0 < m["missed_pips"] <= 5.0)
        gt_5 = sum(1 for m in all_missed if m["missed_pips"] > 5.0)

        print("\n  Missed Distance Distribution:")
        print("    Within <= 1.0 pip  : %2d setups  (Nearly filled! Retest was <= 1 pip away)" % le_1)
        print("    Within 1.1 - 2.0 p : %2d setups" % le_2)
        print("    Within 2.1 - 3.0 p : %2d setups" % le_3)
        print("    Within 3.1 - 5.0 p : %2d setups" % le_5)
        print("    Farther > 5.0 p    : %2d setups" % gt_5)

        # 2. Individual Missed Setups List
        print("\n  List of All Missed Setups:")
        print("  %-3s %-7s %-4s %-16s %-9s %-12s %-10s %-9s" % (
            "#", "Pair", "Dir", "Time (IST)", "Limit", "Retested To", "Missed By", "TP Target"
        ))
        print("  " + "-" * 78)
        for idx, m in enumerate(all_missed, 1):
            print("  %-3d %-7s %-4s %-16s %-9s %-12s %-10s %-9s" % (
                idx, m["pair"], m["direction"], m["timestamp_ist"],
                m["entry"], m["closest_retest"],
                "%.1f pips" % m["missed_pips"], m["take_profit"]
            ))


if __name__ == "__main__":
    run()

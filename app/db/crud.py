from sqlalchemy import func
from sqlalchemy.orm import Session
from app.db import models
import bcrypt
from passlib.context import CryptContext
from datetime import datetime

DEFAULT_ADMIN_EMAIL = "sanjaykee79@gmail.com"
DEFAULT_ADMIN_NAME = "Sanjay (Admin)"

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

def hash_password(password: str) -> str:
    try:
        pwd_bytes = password[:72].encode("utf-8")
        salt = bcrypt.gensalt()
        return bcrypt.hashpw(pwd_bytes, salt).decode("utf-8")
    except Exception:
        return pwd_context.hash(password[:72])

# --- Users ---
def get_user_by_email(db: Session, email: str):
    clean = (email or "").strip().lower()
    return db.query(models.User).filter(func.lower(models.User.email) == clean).first()

def get_user_by_id(db: Session, user_id: int):
    return db.query(models.User).filter(models.User.id == user_id).first()

def get_all_users(db: Session):
    return db.query(models.User).order_by(models.User.id.asc()).all()

def create_user(db: Session, email: str, password: str, full_name: str, role: str = "user", mobile_number: str = None):
    user = models.User(
        email=(email or "").strip().lower(),
        password_hash=hash_password(password),
        full_name=full_name,
        mobile_number=mobile_number,
        role=role,
        is_password_set=True,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    sub = models.Subscription(user_id=user.id, plan="free", status="active")
    db.add(sub)
    db.commit()
    return user

def create_invited_user(db: Session, email: str, full_name: str, mobile_number: str = None, role: str = "user"):
    """Create a pre-approved user without a password so they can set it on first login."""
    user = models.User(
        email=(email or "").strip().lower(),
        password_hash="",
        full_name=(full_name or "").strip(),
        mobile_number=(mobile_number or "").strip() or None,
        role=role,
        is_password_set=False,
        is_active=True,
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    sub = models.Subscription(user_id=user.id, plan="free", status="active")
    db.add(sub)
    db.commit()
    return user

def set_user_password(db: Session, user: models.User, password: str):
    user.password_hash = hash_password(password)
    user.is_password_set = True
    db.commit()
    db.refresh(user)
    return user

def reset_user_password(db: Session, user: models.User):
    user.password_hash = ""
    user.is_password_set = False
    db.commit()
    db.refresh(user)
    return user

def toggle_user_active(db: Session, user: models.User, is_active: bool):
    user.is_active = bool(is_active)
    db.commit()
    db.refresh(user)
    return user

def update_user_details(db: Session, user: models.User, email: str, full_name: str, mobile_number: str | None = None):
    user.email = (email or "").strip().lower()
    user.full_name = (full_name or "").strip()
    user.mobile_number = (mobile_number or "").strip() or None
    db.commit()
    db.refresh(user)
    return user

def hard_delete_user(db: Session, user: models.User):
    uid = user.id
    for model_cls in (
        models.Trade,
        models.PaperTrade,
        models.Signal,
        models.Performance,
        models.Settings,
        models.Payment,
        models.Subscription,
        models.UserStrategyModel,
    ):
        db.query(model_cls).filter(model_cls.user_id == uid).delete(synchronize_session=False)
    db.delete(user)
    db.commit()

def seed_default_admin(db: Session):
    """Backfill legacy users and ensure DEFAULT_ADMIN_EMAIL exists as admin."""
    for u in db.query(models.User).filter(models.User.is_password_set.is_(None)).all():
        u.is_password_set = bool(u.password_hash)
        if not u.role:
            u.role = "user"
    db.commit()

    admin = get_user_by_email(db, DEFAULT_ADMIN_EMAIL)
    if not admin:
        admin = create_invited_user(
            db,
            email=DEFAULT_ADMIN_EMAIL,
            full_name=DEFAULT_ADMIN_NAME,
            mobile_number=None,
            role="admin",
        )
    elif admin.role != "admin":
        admin.role = "admin"
        db.commit()
    return admin

def verify_password(plain: str, hashed: str) -> bool:
    try:
        plain_bytes = plain[:72].encode("utf-8")
        hashed_bytes = hashed.encode("utf-8")
        return bcrypt.checkpw(plain_bytes, hashed_bytes)
    except Exception:
        try:
            return pwd_context.verify(plain[:72], hashed)
        except Exception:
            return False

def update_mt5_credentials(db: Session, user_id: int, login: str, password: str, server: str):
    from app.db.crypto import encrypt_password
    user = get_user_by_id(db, user_id)
    user.mt5_login    = login
    user.mt5_password = encrypt_password(password)
    user.mt5_server   = server
    db.commit()
    return user


def get_mt5_password(user) -> str:
    """Decrypt MT5 password from user object."""
    from app.db.crypto import decrypt_password
    return decrypt_password(user.mt5_password or "")

# --- Signals ---
def create_signal(db: Session, signal_data: dict):
    signal = models.Signal(**signal_data)
    db.add(signal)
    db.commit()
    db.refresh(signal)
    return signal

def get_signals_by_user(db: Session, user_id: int, limit: int = 20):
    return db.query(models.Signal).filter(
        models.Signal.user_id == user_id
    ).order_by(models.Signal.created_at.desc()).limit(limit).all()

def update_signal_status(db: Session, signal_id: int, status: str):
    signal = db.query(models.Signal).filter(models.Signal.id == signal_id).first()
    signal.status = status
    db.commit()
    return signal

# --- Trades ---
def create_trade(db: Session, trade_data: dict):
    trade = models.Trade(**trade_data)
    db.add(trade)
    db.commit()
    db.refresh(trade)
    return trade

def get_trades_by_user(db: Session, user_id: int, limit: int = 50):
    return db.query(models.Trade).filter(
        models.Trade.user_id == user_id
    ).order_by(models.Trade.open_time.desc()).limit(limit).all()

def close_trade(db: Session, trade_id: int, close_price: float, profit_usd: float, result: str, actual_rr: float):
    trade = db.query(models.Trade).filter(models.Trade.id == trade_id).first()
    trade.close_price = close_price
    trade.close_time = datetime.utcnow()
    trade.profit_usd = profit_usd
    trade.result = result
    trade.actual_rr = actual_rr
    db.commit()
    return trade

# --- Performance ---
def get_performance_by_user(db: Session, user_id: int):
    trades = db.query(models.Trade).filter(models.Trade.user_id == user_id).all()
    closed_trades = [t for t in trades if t.result in ("WIN", "LOSS")]
    if not closed_trades:
        return {"total_trades": 0, "wins": 0, "losses": 0, "win_rate": 0, "net_pnl_usd": 0}
    wins   = [t for t in closed_trades if t.result == "WIN"]
    losses = [t for t in closed_trades if t.result == "LOSS"]
    net    = sum(t.profit_usd for t in closed_trades if t.profit_usd)
    return {
        "total_trades":     len(closed_trades),
        "wins":             len(wins),
        "losses":           len(losses),
        "win_rate":         round(len(wins) / len(closed_trades) * 100, 1),
        "net_pnl_usd":      round(net, 2),
        "total_profit_usd": round(sum(t.profit_usd for t in wins if t.profit_usd), 2),
        "total_loss_usd":   round(sum(t.profit_usd for t in losses if t.profit_usd), 2),
    }

# --- Settings ---
def get_setting(db: Session, user_id: int, key: str):
    s = db.query(models.Settings).filter(
        models.Settings.user_id == user_id,
        models.Settings.key == key
    ).first()
    return s.value if s else None

def upsert_setting(db: Session, user_id: int, key: str, value: str):
    s = db.query(models.Settings).filter(
        models.Settings.user_id == user_id,
        models.Settings.key == key
    ).first()
    if s:
        s.value = value
    else:
        s = models.Settings(user_id=user_id, key=key, value=value)
        db.add(s)
    db.commit()
    return s


# --- Scalable Strategy Models ---
# Add any new model/tier here in the future; rows are auto-seeded per user
# with zero database schema migrations needed.
DEFAULT_STRATEGY_MODELS = [
    {
        "model_code": "G3_GOLD_1R",
        "display_name": "G3 Gold 1R",
        "description": "XAUUSD Only: M15 EMA20/50 Trend -> M5 EMA20 Pullback -> M1 Micro-CHoCH Immediate Market (1:1.0 RR)",
        "is_enabled": True,
        "risk_usd": 3.0,
        "rr_ratio": 1.0,
        "sort_order": 1,
    },
    {
        "model_code": "G4_GOLD_LSP_PRO",
        "display_name": "G4 Liquidity Sniper PRO",
        "description": "XAUUSD Only: M5 EMA50/200 + H1 EMA50 + RVOL >= 1.4 Pullback Bounce (NY 12-16 UTC, 1:2.0 RR)",
        "is_enabled": True,
        "risk_usd": 5.0,
        "rr_ratio": 2.0,
        "sort_order": 2,
    },
    {
        "model_code": "G6_GOLD_ASIAN_SWEEP",
        "display_name": "G6 Asian NY Sweep",
        "description": "XAUUSD Only: Prev NY H/L Sweep & Reclaim + Body>=30% during Asian 00:00-05:30 UTC (1:1.5 RR)",
        "is_enabled": True,
        "risk_usd": 5.0,
        "rr_ratio": 1.5,
        "sort_order": 3,
    },
    {
        "model_code": "G7_GOLD_ASIA_BO",
        "display_name": "G7 Asia Range BO",
        "description": "XAUUSD Only: Asian 00-05 UTC Range Breakout + H1 EMA50 + Ext>=0.15/Rng>=0.8 ATR (05-08 UTC, 1:1.5 RR)",
        "is_enabled": True,
        "risk_usd": 5.0,
        "rr_ratio": 1.5,
        "sort_order": 4,
    },
]

_REMOVED_STRATEGY_MODELS = {
    "U1_STANDARD",
    "U6_SNIPER",
    "U7_RAID_RSI",
    "U8_FAIL_SWING",
    "G5_GOLD_SETUP06",
    "G5_GOLD_VWAP_PB",
    "G5_GOLD_MTF_HYBRID",
}


def ensure_user_strategy_models(db: Session, user_id: int):
    """Ensure registered default strategy models exist and retired models are removed."""
    existing_rows = db.query(models.UserStrategyModel).filter(
        models.UserStrategyModel.user_id == user_id
    ).all()
    changed = False
    for row in existing_rows:
        if row.model_code in _REMOVED_STRATEGY_MODELS:
            db.delete(row)
            changed = True
    existing_codes = {row.model_code for row in existing_rows if row.model_code not in _REMOVED_STRATEGY_MODELS}

    base_risk_raw = get_setting(db, user_id, "max_risk_usd")
    try:
        base_risk = max(0.1, float(base_risk_raw)) if base_risk_raw else 1.0
    except (ValueError, TypeError):
        base_risk = 1.0

    for meta in DEFAULT_STRATEGY_MODELS:
        if meta["model_code"] not in existing_codes:
            db.add(models.UserStrategyModel(
                user_id=user_id,
                model_code=meta["model_code"],
                display_name=meta["display_name"],
                description=meta["description"],
                is_enabled=meta["is_enabled"],
                risk_usd=round(base_risk, 2) if base_risk_raw else meta["risk_usd"],
                rr_ratio=meta.get("rr_ratio"),
                sort_order=meta["sort_order"],
            ))
            changed = True
    if changed:
        db.commit()


def get_user_strategy_models(db: Session, user_id: int):
    """Return ordered list of UserStrategyModel rows for a user."""
    ensure_user_strategy_models(db, user_id)
    return db.query(models.UserStrategyModel).filter(
        models.UserStrategyModel.user_id == user_id
    ).order_by(
        models.UserStrategyModel.sort_order.asc(),
        models.UserStrategyModel.id.asc(),
    ).all()


def upsert_user_strategy_models(db: Session, user_id: int, items: list):
    """Bulk create/update per-model enable flags and dollar risk for a user."""
    ensure_user_strategy_models(db, user_id)
    existing = {
        row.model_code: row
        for row in db.query(models.UserStrategyModel).filter(
            models.UserStrategyModel.user_id == user_id
        ).all()
    }
    defaults_by_code = {m["model_code"]: m for m in DEFAULT_STRATEGY_MODELS}

    for idx, item in enumerate(items, start=1):
        code = str(item.get("model_code", "")).strip().upper()
        if not code:
            continue
        is_enabled = bool(item.get("is_enabled", True))
        try:
            risk_usd = round(max(0.0, float(item.get("risk_usd", 1.0))), 2)
        except (ValueError, TypeError):
            risk_usd = 1.0
        rr_override = item.get("rr_ratio")
        max_trades_override = item.get("max_trades_day")

        row = existing.get(code)
        meta = defaults_by_code.get(code, {})
        if row:
            row.is_enabled = is_enabled
            row.risk_usd = risk_usd
            if item.get("display_name"):
                row.display_name = str(item["display_name"])
            if item.get("description") is not None:
                row.description = str(item["description"])
            if "rr_ratio" in item:
                row.rr_ratio = float(rr_override) if rr_override is not None else None
            if "max_trades_day" in item:
                row.max_trades_day = int(max_trades_override) if max_trades_override is not None else None
        else:
            db.add(models.UserStrategyModel(
                user_id=user_id,
                model_code=code,
                display_name=str(item.get("display_name") or meta.get("display_name") or code),
                description=str(item.get("description") or meta.get("description") or ""),
                is_enabled=is_enabled,
                risk_usd=risk_usd,
                rr_ratio=float(rr_override) if rr_override is not None else None,
                max_trades_day=int(max_trades_override) if max_trades_override is not None else None,
                sort_order=int(meta.get("sort_order") or (len(existing) + idx)),
            ))
    db.commit()
    return get_user_strategy_models(db, user_id)


def resolve_model_execution_policy(
    db: Session,
    user_id: int,
    model_code: str,
    fallback_risk_usd: float = 1.0,
    fallback_rr: float = 3.0,
) -> dict:
    """
    Resolve whether a signal model is enabled for the user and its exact $ risk.
    Single source of truth for auto_scanner, manual scan, and Telegram alerts.
    """
    code = (model_code or "G3_GOLD_1R").strip().upper()
    rows = get_user_strategy_models(db, user_id)
    row = next((r for r in rows if r.model_code.upper() == code), None)
    if row is None:
        return {
            "model_code": code,
            "display_name": code,
            "is_enabled": True,
            "risk_usd": float(fallback_risk_usd),
            "rr_ratio": float(fallback_rr),
            "max_trades_day": None,
        }
    return {
        "model_code": row.model_code,
        "display_name": row.display_name,
        "is_enabled": bool(row.is_enabled),
        "risk_usd": float(row.risk_usd if row.risk_usd is not None else fallback_risk_usd),
        "rr_ratio": float(row.rr_ratio) if row.rr_ratio is not None else float(fallback_rr),
        "max_trades_day": row.max_trades_day,
    }

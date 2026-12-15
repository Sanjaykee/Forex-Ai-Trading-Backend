from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.routes.other_routes import get_settings, update_settings
from app.api.schemas.signal_schema import SettingsUpdate
from app.db.database import Base
from app.db import crud, models


def _make_test_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = TestingSession()
    user = models.User(
        email="sniper_test@example.com",
        password_hash="hashed",
        full_name="Test Trader",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return db, user


def test_user_strategy_models_crud_and_extensibility():
    db, user = _make_test_session()
    try:
        # Initial seed creates both default models
        rows = crud.get_user_strategy_models(db, user.id)
        assert [r.model_code for r in rows] == ["U6_SNIPER", "U1_STANDARD", "U7_RAID_RSI", "U8_FAIL_SWING"]
        assert all(r.is_enabled for r in rows)
        u1_default = crud.resolve_model_execution_policy(db, user.id, "U1_STANDARD")
        assert u1_default["rr_ratio"] == 2.0

        # $25 live account configuration: U6 Sniper ONLY @ $1.00, U1 OFF @ $0.50
        crud.upsert_user_strategy_models(
            db,
            user.id,
            [
                {"model_code": "U6_SNIPER", "is_enabled": True, "risk_usd": 1.0},
                {"model_code": "U1_STANDARD", "is_enabled": False, "risk_usd": 0.5},
            ],
        )

        u6_policy = crud.resolve_model_execution_policy(db, user.id, "U6_SNIPER", fallback_risk_usd=2.0)
        u1_policy = crud.resolve_model_execution_policy(db, user.id, "U1_STANDARD", fallback_risk_usd=2.0)
        assert u6_policy["is_enabled"] is True
        assert u6_policy["risk_usd"] == 1.0
        assert u1_policy["is_enabled"] is False
        assert u1_policy["risk_usd"] == 0.5

        # Adding a future 3rd model requires zero schema changes
        updated = crud.upsert_user_strategy_models(
            db,
            user.id,
            [
                {"model_code": "U7_GOLD", "display_name": "U7 Gold", "is_enabled": True, "risk_usd": 1.5},
            ],
        )
        codes = [m.model_code for m in updated]
        assert codes == ["U6_SNIPER", "U1_STANDARD", "U7_RAID_RSI", "U8_FAIL_SWING", "U7_GOLD"]
        u7_policy = crud.resolve_model_execution_policy(db, user.id, "U7_GOLD")
        assert u7_policy["is_enabled"] is True
        assert u7_policy["risk_usd"] == 1.5
    finally:
        db.close()


def test_settings_routes_persist_strategy_models_without_overwriting():
    db, user = _make_test_session()
    try:
        # Initial GET returns auto-seeded strategy_models
        data1 = get_settings(db=db, user=user)
        assert len(data1["strategy_models"]) == 4
        assert {m["model_code"] for m in data1["strategy_models"]} == {"U6_SNIPER", "U1_STANDARD", "U7_RAID_RSI", "U8_FAIL_SWING"}

        # PUT updates strategy_models cleanly
        update_settings(
            data=SettingsUpdate(
                max_risk_usd=1.0,
                max_trades_day=5,
                max_losses_day=3,
                rr_ratio=3.0,
                strategy_models=[
                    {"model_code": "U6_SNIPER", "is_enabled": True, "risk_usd": 1.0},
                    {"model_code": "U1_STANDARD", "is_enabled": False, "risk_usd": 0.5},
                ],
            ),
            db=db,
            user=user,
        )

        # Partial PUT (e.g. Telegram settings save without strategy_models) preserves model config
        update_settings(
            data=SettingsUpdate(telegram_chat_id="123456789", execution_mode="auto"),
            db=db,
            user=user,
        )

        data2 = get_settings(db=db, user=user)
        models_map = {m["model_code"]: m for m in data2["strategy_models"]}
        assert models_map["U6_SNIPER"]["is_enabled"] is True
        assert models_map["U6_SNIPER"]["risk_usd"] == 1.0
        assert models_map["U1_STANDARD"]["is_enabled"] is False
        assert models_map["U1_STANDARD"]["risk_usd"] == 0.5
        assert data2["telegram_chat_id"] == "123456789"
        assert data2["execution_mode"] == "auto"

        # Subsequent Risk/Models PUT omitting execution_mode must NOT reset execution_mode to "manual"
        update_settings(
            data=SettingsUpdate(
                max_risk_usd=1.0,
                max_consec_losses=3,
                strategy_models=[
                    {"model_code": "U6_SNIPER", "is_enabled": True, "risk_usd": 3.0},
                ],
            ),
            db=db,
            user=user,
        )
        data3 = get_settings(db=db, user=user)
        assert data3["execution_mode"] == "auto"
        assert str(data3["max_consec_losses"]) == "3"
        models_map3 = {m["model_code"]: m for m in data3["strategy_models"]}
        assert models_map3["U6_SNIPER"]["risk_usd"] == 3.0
    finally:
        db.close()


def test_backtest_trade_financials_uses_model_policies():
    import run_yesterday_backtest as ryb

    orig_policies = dict(ryb.MODEL_POLICIES)
    orig_risk = ryb.RISK_USD
    try:
        ryb.RISK_USD = 1.0
        ryb.MODEL_POLICIES = {
            "U6_SNIPER": {"model_code": "U6_SNIPER", "display_name": "U6 Sniper", "is_enabled": True, "risk_usd": 3.0},
            "U1_STANDARD": {"model_code": "U1_STANDARD", "display_name": "U1 Standard", "is_enabled": True, "risk_usd": 1.0},
        }
        u6_trade = {
            "pair": "EURUSD", "direction": "BUY", "entry": 1.1000,
            "stop_loss": 1.0990, "take_profit": 1.1030, "result": "WIN",
            "strategy_tier": "U6_SNIPER", "is_sniper": True, "spread_pips": 1.2,
        }
        u1_trade = {**u6_trade, "strategy_tier": "U1_STANDARD", "is_sniper": False}

        fin_u6 = ryb.trade_financials(u6_trade)
        fin_u1 = ryb.trade_financials(u1_trade)

        assert fin_u6["target_risk"] == 3.0
        assert fin_u6["lot"] == 0.03
        assert fin_u1["target_risk"] == 1.0
        assert fin_u1["lot"] == 0.01

        # Wide SL (17p on USDCHF @ $1 risk -> >1.5x over-risk): must fall back to 0.01 lot matching live auto_scanner
        wide_sl = {
            "pair": "USDCHF", "direction": "BUY", "entry": 0.85671,
            "stop_loss": 0.85501, "take_profit": 0.86011, "result": "WIN",
            "strategy_tier": "U7_RAID_RSI", "is_sniper": False, "spread_pips": 1.6,
        }
        fin_wide = ryb.trade_financials(wide_sl)
        assert fin_wide["lot"] == 0.01
    finally:
        ryb.MODEL_POLICIES = orig_policies
        ryb.RISK_USD = orig_risk


def test_overall_max_losses_day_enforced_across_all_pairs():
    from datetime import datetime
    from app.db import crud, models
    from app.signals.auto_scanner import _pair_can_trade

    db, user = _make_test_session()
    try:
        crud.upsert_setting(db, user.id, "max_trades_day", "10")
        crud.upsert_setting(db, user.id, "max_losses_day", "6")
        crud.upsert_setting(db, user.id, "max_consec_losses", "3")

        now = datetime.utcnow()
        # 5 closed losses + 1 OPEN trade across different pairs -> budget 6/6 reached
        for sym, res in [
            ("EURUSD", "LOSS"), ("EURUSD", "LOSS"),
            ("USDCAD", "LOSS"), ("EURAUD", "LOSS"),
            ("GBPJPY", "LOSS"), ("USDJPY", "OPEN"),
        ]:
            db.add(models.Trade(
                user_id=user.id, symbol=sym, direction="BUY",
                lot_size=0.01, entry_price=1.1, stop_loss=1.09, take_profit=1.12,
                result=res, open_time=now,
            ))
        db.commit()

        ok, reason = _pair_can_trade(db, user.id, "NZDUSD")
        assert ok is False
        assert "Overall" in reason
    finally:
        db.close()


def test_per_session_loss_limits_enforced():
    from datetime import datetime
    from unittest.mock import patch
    from app.db import crud, models
    from app.signals import auto_scanner

    db, user = _make_test_session()
    try:
        crud.upsert_setting(db, user.id, "max_trades_day", "10")
        crud.upsert_setting(db, user.id, "max_losses_day", "6")
        crud.upsert_setting(db, user.id, "max_consec_losses", "3")
        crud.upsert_setting(db, user.id, "asian_max_losses", "1")
        crud.upsert_setting(db, user.id, "london_max_losses", "2")
        crud.upsert_setting(db, user.id, "newyork_max_losses", "3")

        asian_time = datetime.utcnow().replace(hour=3, minute=0, second=0, microsecond=0)
        db.add(models.Trade(
            user_id=user.id, symbol="EURUSD", direction="BUY",
            lot_size=0.01, entry_price=1.1, stop_loss=1.09, take_profit=1.12,
            result="LOSS", open_time=asian_time,
        ))
        db.commit()

        with patch.object(auto_scanner, "_get_session", return_value="Asian"):
            ok, reason = auto_scanner._pair_can_trade(db, user.id, "GBPUSD")
            assert ok is False
            assert "Asian" in reason

        with patch.object(auto_scanner, "_get_session", return_value="London"):
            ok, reason = auto_scanner._pair_can_trade(db, user.id, "GBPUSD")
            assert ok is True
            assert reason == "ok"
    finally:
        db.close()

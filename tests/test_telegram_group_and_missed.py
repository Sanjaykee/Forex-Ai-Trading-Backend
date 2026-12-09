from unittest.mock import MagicMock, patch
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.db import crud
from app.notifications import telegram_bot
from app.signals import auto_scanner


def _make_db():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)()


def test_group_signal_no_buttons_and_missed_alert():
    db = _make_db()
    admin = crud.seed_default_admin(db)
    crud.upsert_setting(db, admin.id, "telegram_group_chat_id", "-10099887766")

    assert telegram_bot.resolve_group_chat_id(db) == "-10099887766"

    sent_payloads = []
    mock_resp = MagicMock(status_code=200)

    def fake_post(url, json=None, timeout=6):
        sent_payloads.append(json)
        return mock_resp

    auto_scanner._group_sent_signals.clear()
    with patch.object(telegram_bot, "_get_token", return_value="dummy-token"), \
         patch.object(telegram_bot.requests, "post", side_effect=fake_post):
        sig = {
            "symbol": "EURGBP",
            "direction": "BUY",
            "score": 13,
            "is_sniper": False,
            "session": "London",
            "m3_ts": "2026-12-06 08:15:00",
        }
        # Called twice (simulating 2 users) -> group must receive ONLY 1 message with no reply_markup
        auto_scanner._broadcast_group_signal(db, sig, 0.8500, 0.8490, 0.8520, 2.0)
        auto_scanner._broadcast_group_signal(db, sig, 0.8500, 0.8490, 0.8520, 2.0)

        assert len(sent_payloads) == 1
        assert sent_payloads[0]["chat_id"] == "-10099887766"
        assert "reply_markup" not in sent_payloads[0]
        assert "FOREXAI SIGNAL ALERT" in sent_payloads[0]["text"]
        assert "*Lot Size:* `0.01`" in sent_payloads[0]["text"]
        assert "$1.00" in sent_payloads[0]["text"]

        ok = telegram_bot.send_missed_trade_alert(
            "-10099887766",
            {"symbol": "EURGBP", "direction": "BUY", "entry": 0.85, "sl": 0.849, "tp": 0.852},
            "price ran past TP without retest",
        )
        assert ok is True
        assert len(sent_payloads) == 2
        assert "MISSED / CANCELLED TRADE" in sent_payloads[1]["text"]
        assert "price ran past TP without retest" in sent_payloads[1]["text"]
    db.close()


def test_pending_limit_hit_tp_without_retest_cancels_mt5_and_alerts():
    from datetime import datetime
    from app.db import models
    from app.signals import trade_monitor

    db = _make_db()
    admin = crud.seed_default_admin(db)
    admin.telegram_chat_id = "111222333"
    db.commit()

    # Pending BUY LIMIT at 1.1000, SL 1.0990, TP 1.1020
    trade = models.Trade(
        user_id=admin.id,
        symbol="EURUSD",
        direction="BUY",
        lot_size=0.01,
        entry_price=1.1000,
        stop_loss=1.0990,
        take_profit=1.1020,
        result="PENDING",
        mt5_ticket="998877",
        open_time=datetime.utcnow(),
    )
    db.add(trade)
    db.commit()
    db.refresh(trade)

    # Price runs straight to TP (bid=1.1021 >= tp=1.1020) without pulling back to 1.1000
    fake_price = lambda sym: {"bid": 1.1021, "ask": 1.1022}
    cancel_calls = []
    alert_calls = []

    def fake_cancel(ticket, symbol=None, direction=None):
        cancel_calls.append((ticket, symbol, direction))
        return {"success": True, "ticket": ticket}

    def fake_alert(chat_id, trade_info, reason=""):
        alert_calls.append((chat_id, trade_info, reason))
        return True

    with patch("app.signals.trade_monitor.SessionLocal", return_value=db), \
         patch("app.signals.trade_monitor.get_fetcher", return_value=(None, fake_price, None, None)), \
         patch("app.mt5.order_manager.cancel_pending_order", side_effect=fake_cancel), \
         patch("app.notifications.telegram_bot.send_missed_trade_alert", side_effect=fake_alert), \
         patch.object(db, "close", lambda: None):
        coro = trade_monitor.check_open_trades()
        try:
            coro.send(None)
        except StopIteration:
            pass

    assert cancel_calls == [("998877", "EURUSD", "BUY")]
    assert len(alert_calls) == 1
    assert alert_calls[0][0] == "111222333"
    assert "without retest" in alert_calls[0][2]
    db.refresh(trade)
    assert trade.result == "MISSED"
    assert trade.profit_usd == 0.0
    db.close()

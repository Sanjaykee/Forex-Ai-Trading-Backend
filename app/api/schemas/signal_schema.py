from pydantic import BaseModel
from typing import Optional, List
from datetime import datetime

class UserRegister(BaseModel):
    email:         str
    password:      str
    full_name:     Optional[str] = ""
    mobile_number: Optional[str] = None

class UserLogin(BaseModel):
    email:    str
    password: str

class EmailCheckRequest(BaseModel):
    email: str

class SetPasswordRequest(BaseModel):
    email:         str
    password:      str
    mobile_number: Optional[str] = None

class AdminCreateUser(BaseModel):
    email:         str
    full_name:     str
    mobile_number: str

class AdminUpdateUser(BaseModel):
    email:         str
    full_name:     str
    mobile_number: Optional[str] = None

class MT5Setup(BaseModel):
    mt5_login:    str
    mt5_password: str
    mt5_server:   str
    telegram_chat_id: Optional[str] = None

class SignalResponse(BaseModel):
    id:            Optional[int]
    symbol:        str
    direction:     str
    strategy:      Optional[str]
    entry_price:   Optional[float]
    stop_loss:     Optional[float]
    take_profit:   Optional[float]
    sl_pips:       Optional[float]
    tp_pips:       Optional[float]
    rr_ratio:      Optional[str]
    lot_size:      Optional[float]
    risk_usd:      Optional[float]
    ml_probability:Optional[float]
    h4_trend:      Optional[str]
    h1_trend:      Optional[str]
    session:       Optional[str]
    status:        Optional[str]
    confirmations: Optional[List[str]]
    created_at:    Optional[datetime]

    class Config:
        from_attributes = True

class TradeResponse(BaseModel):
    id:          int
    symbol:      str
    direction:   str
    entry_price: Optional[float]
    stop_loss:   Optional[float]
    take_profit: Optional[float]
    lot_size:    Optional[float]
    risk_usd:    Optional[float]
    open_time:   Optional[datetime]
    close_time:  Optional[datetime]
    close_price: Optional[float]
    profit_usd:  Optional[float]
    result:      Optional[str]
    actual_rr:   Optional[float]
    strategy:    Optional[str]

    class Config:
        from_attributes = True

class PerformanceResponse(BaseModel):
    total_trades:     int
    wins:             int
    losses:           int
    win_rate:         float
    net_pnl_usd:      float
    total_profit_usd: float
    total_loss_usd:   float

class StrategyModelConfigItem(BaseModel):
    model_code:     str
    display_name:   Optional[str]   = None
    description:    Optional[str]   = None
    is_enabled:     bool            = True
    risk_usd:       float           = 1.0
    rr_ratio:       Optional[float] = None
    max_trades_day: Optional[int]   = None


class SettingsUpdate(BaseModel):
    max_risk_usd:      Optional[float] = None
    max_trades_day:    Optional[int]   = None
    max_losses_day:    Optional[int]   = None
    max_consec_losses: Optional[int]   = None
    asian_max_losses:  Optional[int]   = None
    london_max_losses: Optional[int]   = None
    newyork_max_losses: Optional[int]  = None
    rr_ratio:          Optional[float] = None
    gold_max_risk_usd:       Optional[float] = None
    gold_max_trades_day:     Optional[int]   = None
    gold_max_losses_day:     Optional[int]   = None
    gold_max_consec_losses:  Optional[int]   = None
    gold_asian_max_losses:   Optional[int]   = None
    gold_london_max_losses:  Optional[int]   = None
    gold_newyork_max_losses: Optional[int]   = None
    gold_rr_ratio:           Optional[float] = None
    london_session:    Optional[bool]  = None
    newyork_session:   Optional[bool]  = None
    telegram_alerts:   Optional[bool]  = None
    data_source:       Optional[str]   = None
    execution_mode:    Optional[str]   = None
    gemini_api_key:        Optional[str]   = None
    telegram_chat_id:      Optional[str]   = None
    telegram_group_chat_id: Optional[str]  = None
    pairs:                 Optional[List[str]] = None
    strategy_models:   Optional[List[StrategyModelConfigItem]] = None

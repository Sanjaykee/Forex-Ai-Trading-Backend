from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.db.database import Base, engine, sync_table_columns, SessionLocal
from app.db import crud
from app.api.routes.auth        import router as auth_router
from app.api.routes.admin       import router as admin_router
from app.api.routes.signals     import router as signals_router
from app.api.routes.other_routes import (
    trades_router, performance_router,
    settings_router, pairs_router, backtest_router
)
from app.api.routes.chat import router as chat_router
from app.api.routes.telegram_webhook import router as telegram_router
from app.config import settings
from app.core.logger import get_logger
logger = get_logger(__name__)

# Create tables, sync schema columns, and seed default admin
try:
    Base.metadata.create_all(bind=engine)
    sync_table_columns()
    _db = SessionLocal()
    try:
        crud.seed_default_admin(_db)
    finally:
        _db.close()
    logger.info("Database tables, columns, and default admin synced successfully")
except Exception as e:
    logger.warning(f"Database connection issue on startup: {e}")

app = FastAPI(title="ForexAI API", version="1.0.0", debug=True)

# CORS: Support localhost, custom FRONTEND_URL, and all Vercel domains
cors_origins = [settings.FRONTEND_URL, "http://localhost:5173", "http://localhost:3000"]
if settings.FRONTEND_URL not in cors_origins:
    cors_origins.append(settings.FRONTEND_URL)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(admin_router)
app.include_router(signals_router)
app.include_router(trades_router)
app.include_router(performance_router)
app.include_router(settings_router)
app.include_router(pairs_router)
app.include_router(backtest_router)
app.include_router(chat_router)
app.include_router(telegram_router)

@app.on_event("startup")
async def startup_event():
    import asyncio
    from app.signals.trade_monitor import monitor_open_trades_loop
    from app.signals.auto_scanner import auto_scan_loop, gold_scan_loop, pending_limit_monitor
    asyncio.create_task(monitor_open_trades_loop())
    asyncio.create_task(auto_scan_loop())
    asyncio.create_task(gold_scan_loop())
    asyncio.create_task(pending_limit_monitor())
    logger.info("[Startup] Trade monitor, Forex Auto-Scanner, Gold 1m Scanner & Pending limit monitor started.")

@app.get("/")
def root():
    return {"status": "ForexAI API running", "version": "1.0.0"}

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)

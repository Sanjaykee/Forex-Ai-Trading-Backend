from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.db import crud
from app.api.dependencies import get_current_user
from app.api.schemas.signal_schema import (
    UserRegister,
    UserLogin,
    EmailCheckRequest,
    SetPasswordRequest,
)
from app.config import settings
from jose import jwt
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["auth"])


def create_token(user_id: int) -> str:
    expire = datetime.utcnow() + timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES)
    return jwt.encode({"sub": str(user_id), "exp": expire}, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def _digits_only(val: str | None) -> str:
    return "".join(ch for ch in (val or "") if ch.isdigit())


def _mobile_matches(stored: str | None, provided: str | None) -> bool:
    s_dig = _digits_only(stored)
    p_dig = _digits_only(provided)
    if not s_dig:
        return True
    if not p_dig:
        return False
    return s_dig == p_dig or (len(s_dig) >= 10 and len(p_dig) >= 10 and s_dig[-10:] == p_dig[-10:])


def _auth_payload(user, token: str) -> dict:
    return {
        "access_token": token,
        "token_type": "bearer",
        "user_id": user.id,
        "email": user.email,
        "full_name": user.full_name or "",
        "role": user.role or "user",
    }


@router.post("/check-email")
def check_email(data: EmailCheckRequest, db: Session = Depends(get_db)):
    user = crud.get_user_by_email(db, data.email)
    if not user:
        raise HTTPException(status_code=404, detail="Email not authorized. Please contact admin.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account is disabled. Please contact admin.")
    return {
        "exists": True,
        "email": user.email,
        "full_name": user.full_name or "",
        "role": user.role or "user",
        "is_password_set": bool(user.is_password_set and user.password_hash),
        "requires_mobile_verify": (user.role or "user").lower() != "admin" and bool(user.mobile_number),
    }


@router.post("/set-password")
def set_password(data: SetPasswordRequest, db: Session = Depends(get_db)):
    user = crud.get_user_by_email(db, data.email)
    if not user:
        raise HTTPException(status_code=403, detail="Email not authorized. Please contact admin.")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account is disabled. Please contact admin.")
    if user.is_password_set and user.password_hash:
        raise HTTPException(status_code=400, detail="Password is already set. Please sign in or ask admin to reset.")
    if len((data.password or "").strip()) < 6:
        raise HTTPException(status_code=400, detail="Password must be at least 6 characters.")
    if (user.role or "user").lower() != "admin" and not _mobile_matches(user.mobile_number, data.mobile_number):
        raise HTTPException(status_code=400, detail="Mobile number does not match our records.")

    crud.set_user_password(db, user, data.password)
    token = create_token(user.id)
    return _auth_payload(user, token)


@router.post("/register")
def register(data: UserRegister, db: Session = Depends(get_db)):
    """Public self-registration is disabled. Only admin-invited users without a password can complete setup."""
    user = crud.get_user_by_email(db, data.email)
    if not user:
        raise HTTPException(status_code=403, detail="Public registration is disabled. Contact admin.")
    return set_password(
        SetPasswordRequest(email=data.email, password=data.password, mobile_number=data.mobile_number),
        db=db,
    )


@router.post("/login")
def login(data: UserLogin, db: Session = Depends(get_db)):
    user = crud.get_user_by_email(db, data.email)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid credentials")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="Account is disabled. Please contact admin.")
    if not user.is_password_set or not user.password_hash:
        raise HTTPException(status_code=400, detail="Password not set yet. Please create your password first.")
    if not crud.verify_password(data.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    token = create_token(user.id)
    return _auth_payload(user, token)


@router.get("/me")
def get_me(current_user=Depends(get_current_user)):
    return {
        "id": current_user.id,
        "email": current_user.email,
        "full_name": current_user.full_name or "",
        "mobile_number": current_user.mobile_number or "",
        "role": current_user.role or "user",
        "is_active": bool(current_user.is_active),
    }

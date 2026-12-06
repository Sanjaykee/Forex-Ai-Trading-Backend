from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.db.database import get_db
from app.db import crud
from app.api.dependencies import get_current_admin
from app.api.schemas.signal_schema import AdminCreateUser, AdminUpdateUser

router = APIRouter(prefix="/admin", tags=["admin"])


def _serialize_user(u) -> dict:
    return {
        "id": u.id,
        "email": u.email,
        "full_name": u.full_name or "",
        "mobile_number": u.mobile_number or "",
        "role": u.role or "user",
        "is_active": bool(u.is_active),
        "is_password_set": bool(u.is_password_set and u.password_hash),
        "created_at": u.created_at.isoformat() if u.created_at else None,
    }


def _validate_mobile_10(mobile: str | None, required: bool = True) -> str | None:
    clean = (mobile or "").strip()
    if not clean:
        if required:
            raise HTTPException(status_code=400, detail="Mobile number must be exactly 10 digits")
        return None
    if not clean.isdigit() or len(clean) != 10:
        raise HTTPException(status_code=400, detail="Mobile number must be exactly 10 digits")
    return clean


@router.get("/users")
def list_users(admin=Depends(get_current_admin), db: Session = Depends(get_db)):
    users = crud.get_all_users(db)
    return [_serialize_user(u) for u in users]


@router.post("/users")
def create_user(data: AdminCreateUser, admin=Depends(get_current_admin), db: Session = Depends(get_db)):
    clean_email = (data.email or "").strip().lower()
    if not clean_email or "@" not in clean_email:
        raise HTTPException(status_code=400, detail="Valid email is required")
    if not (data.full_name or "").strip():
        raise HTTPException(status_code=400, detail="Name is required")
    clean_mobile = _validate_mobile_10(data.mobile_number, required=True)
    if crud.get_user_by_email(db, clean_email):
        raise HTTPException(status_code=400, detail="User with this email already exists")

    user = crud.create_invited_user(
        db=db,
        email=clean_email,
        full_name=data.full_name,
        mobile_number=clean_mobile,
        role="user",
    )
    return _serialize_user(user)


@router.post("/users/{user_id}/reset-password")
def reset_password(user_id: int, admin=Depends(get_current_admin), db: Session = Depends(get_db)):
    user = crud.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    crud.reset_user_password(db, user)
    return {
        "message": f"Password reset for {user.email}. They can now set a new password on the login page.",
        "user": _serialize_user(user),
    }


@router.post("/users/{user_id}/toggle-active")
def toggle_active(user_id: int, admin=Depends(get_current_admin), db: Session = Depends(get_db)):
    user = crud.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user.id == admin.id:
        raise HTTPException(status_code=400, detail="Cannot disable your own admin account")
    crud.toggle_user_active(db, user, not bool(user.is_active))
    return _serialize_user(user)


@router.put("/users/{user_id}")
def update_user(user_id: int, data: AdminUpdateUser, admin=Depends(get_current_admin), db: Session = Depends(get_db)):
    user = crud.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    clean_email = (data.email or "").strip().lower()
    if not clean_email or "@" not in clean_email:
        raise HTTPException(status_code=400, detail="Valid email is required")
    if not (data.full_name or "").strip():
        raise HTTPException(status_code=400, detail="Name is required")
    is_admin_target = (user.role or "user").lower() == "admin"
    clean_mobile = _validate_mobile_10(data.mobile_number, required=not is_admin_target)
    existing = crud.get_user_by_email(db, clean_email)
    if existing and existing.id != user.id:
        raise HTTPException(status_code=400, detail="Another user with this email already exists")

    crud.update_user_details(db, user, clean_email, data.full_name, clean_mobile)
    return _serialize_user(user)


@router.delete("/users/{user_id}")
def delete_user(user_id: int, admin=Depends(get_current_admin), db: Session = Depends(get_db)):
    user = crud.get_user_by_id(db, user_id)
    if not user:
        raise HTTPException(status_code=404, detail="User not found")
    if user.id == admin.id or (user.role or "").lower() == "admin":
        raise HTTPException(status_code=400, detail="Cannot delete admin account")
    email = user.email
    crud.hard_delete_user(db, user)
    return {"message": f"User {email} permanently deleted", "deleted_id": user_id}

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.db.database import Base
from app.db import crud
from app.api.dependencies import get_current_user, get_current_admin
from app.api.routes import auth as auth_routes
from app.api.routes import admin as admin_routes
from app.api.schemas.signal_schema import (
    EmailCheckRequest,
    SetPasswordRequest,
    UserRegister,
    UserLogin,
    AdminCreateUser,
    AdminUpdateUser,
)


@pytest.fixture()
def db_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    db = TestingSessionLocal()
    crud.seed_default_admin(db)
    try:
        yield db
    finally:
        db.close()


def test_admin_seeded_and_public_register_blocked(db_session):
    with pytest.raises(HTTPException) as exc1:
        auth_routes.check_email(EmailCheckRequest(email="stranger@example.com"), db=db_session)
    assert exc1.value.status_code == 404

    with pytest.raises(HTTPException) as exc2:
        auth_routes.register(
            UserRegister(email="stranger@example.com", password="secret123", full_name="Stranger"),
            db=db_session,
        )
    assert exc2.value.status_code == 403

    adm_chk = auth_routes.check_email(EmailCheckRequest(email="sanjaykee79@gmail.com"), db=db_session)
    assert adm_chk["role"] == "admin"
    assert adm_chk["is_password_set"] is False
    assert adm_chk["requires_mobile_verify"] is False

    adm_set = auth_routes.set_password(
        SetPasswordRequest(email="sanjaykee79@gmail.com", password="AdminPass123"),
        db=db_session,
    )
    assert adm_set["role"] == "admin"
    admin_token = adm_set["access_token"]

    with pytest.raises(HTTPException) as exc3:
        auth_routes.set_password(
            SetPasswordRequest(email="sanjaykee79@gmail.com", password="HackPass123"),
            db=db_session,
        )
    assert exc3.value.status_code == 400

    adm_login = auth_routes.login(UserLogin(email="sanjaykee79@gmail.com", password="AdminPass123"), db=db_session)
    assert adm_login["access_token"]

    admin_user = get_current_admin(get_current_user(token=admin_token, db=db_session))

    # Reject non-10-digit mobile numbers on create
    with pytest.raises(HTTPException) as exc_mob:
        admin_routes.create_user(
            AdminCreateUser(email="badmob@example.com", full_name="Bad", mobile_number="123456789012"),
            admin=admin_user,
            db=db_session,
        )
    assert exc_mob.value.status_code == 400

    invited = admin_routes.create_user(
        AdminCreateUser(email="friend@example.com", full_name="Karthik", mobile_number="9876543210"),
        admin=admin_user,
        db=db_session,
    )
    friend_id = invited["id"]
    assert invited["is_password_set"] is False

    f_chk = auth_routes.check_email(EmailCheckRequest(email="friend@example.com"), db=db_session)
    assert f_chk["is_password_set"] is False
    assert f_chk["requires_mobile_verify"] is True

    with pytest.raises(HTTPException) as exc4:
        auth_routes.set_password(
            SetPasswordRequest(email="friend@example.com", password="Friend123", mobile_number="1111111111"),
            db=db_session,
        )
    assert exc4.value.status_code == 400

    f_set = auth_routes.set_password(
        SetPasswordRequest(email="friend@example.com", password="Friend123", mobile_number="9876543210"),
        db=db_session,
    )
    friend_token = f_set["access_token"]

    friend_user = get_current_user(token=friend_token, db=db_session)
    with pytest.raises(HTTPException) as exc5:
        get_current_admin(friend_user)
    assert exc5.value.status_code == 403

    # Forgot password: admin resets friend's password
    rst = admin_routes.reset_password(user_id=friend_id, admin=admin_user, db=db_session)
    assert rst["user"]["is_password_set"] is False

    with pytest.raises(HTTPException) as exc6:
        auth_routes.login(UserLogin(email="friend@example.com", password="Friend123"), db=db_session)
    assert exc6.value.status_code == 400

    auth_routes.set_password(
        SetPasswordRequest(email="friend@example.com", password="NewFriend456", mobile_number="9876543210"),
        db=db_session,
    )
    f_login2 = auth_routes.login(UserLogin(email="friend@example.com", password="NewFriend456"), db=db_session)
    assert f_login2["access_token"]

    # Admin disables friend -> login & token blocked
    dis = admin_routes.toggle_active(user_id=friend_id, admin=admin_user, db=db_session)
    assert dis["is_active"] is False

    with pytest.raises(HTTPException) as exc7:
        auth_routes.login(UserLogin(email="friend@example.com", password="NewFriend456"), db=db_session)
    assert exc7.value.status_code == 403

    with pytest.raises(HTTPException) as exc8:
        get_current_user(token=f_login2["access_token"], db=db_session)
    assert exc8.value.status_code == 403

    # Admin edits friend's name, email, and mobile
    upd = admin_routes.update_user(
        user_id=friend_id,
        data=AdminUpdateUser(email="karthik.new@example.com", full_name="Karthik R", mobile_number="9998887776"),
        admin=admin_user,
        db=db_session,
    )
    assert upd["email"] == "karthik.new@example.com"
    assert upd["full_name"] == "Karthik R"
    assert upd["mobile_number"] == "9998887776"

    # Cannot hard-delete admin account
    with pytest.raises(HTTPException) as exc9:
        admin_routes.delete_user(user_id=admin_user.id, admin=admin_user, db=db_session)
    assert exc9.value.status_code == 400

    # Admin hard-deletes friend -> removed from DB completely
    dlt = admin_routes.delete_user(user_id=friend_id, admin=admin_user, db=db_session)
    assert dlt["deleted_id"] == friend_id
    assert crud.get_user_by_id(db_session, friend_id) is None

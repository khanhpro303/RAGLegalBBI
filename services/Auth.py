"""Đăng nhập HTTP Basic cho bản dùng nội bộ. Tài khoản khai báo ở biến môi trường APP_USERS."""
import os
import secrets
from typing import Dict

from dotenv import load_dotenv
from fastapi import Depends, HTTPException
from fastapi.security import HTTPBasic, HTTPBasicCredentials

load_dotenv()

_basic = HTTPBasic(realm="Tro ly phap luat", auto_error=False)


def auth_disabled() -> bool:
    return os.getenv("APP_AUTH", "on").strip().lower() == "off"


def load_users() -> Dict[str, str]:
    """Đọc APP_USERS dạng "lan:matkhau1,minh:matkhau2"."""
    users = {}
    for pair in os.getenv("APP_USERS", "").split(","):
        if not pair.strip():
            continue
        name, sep, password = pair.strip().partition(":")
        if not (name and sep and password):
            raise RuntimeError("APP_USERS sai định dạng, cần: ten1:matkhau1,ten2:matkhau2")
        users[name] = password
    return users


USERS = load_users()
if not USERS and not auth_disabled():
    raise RuntimeError(
        "Chưa khai báo APP_USERS trong .env nên máy chủ không khởi động. "
        "Đặt APP_USERS=ten:matkhau, hoặc APP_AUTH=off nếu chỉ chạy thử trên máy cá nhân."
    )


def require_user(credentials: HTTPBasicCredentials = Depends(_basic)) -> str:
    if auth_disabled():
        return "local"
    if credentials:
        expected = USERS.get(credentials.username)
        # Luôn so sánh, kể cả khi sai tên, để thời gian phản hồi không lộ tên tài khoản
        matched = secrets.compare_digest(
            credentials.password.encode(), (expected or "\0").encode()
        )
        if expected and matched:
            return credentials.username
    raise HTTPException(
        status_code=401,
        detail="Sai tên đăng nhập hoặc mật khẩu.",
        headers={"WWW-Authenticate": 'Basic realm="Tro ly phap luat", charset="UTF-8"'},
    )

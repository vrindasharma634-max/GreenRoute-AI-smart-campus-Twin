"""
GreenRoute AI - Authentication Service & Route Guards
"""

from functools import wraps
from flask import jsonify, redirect, request, session, url_for
from werkzeug.security import check_password_hash

from backend.database.db import get_db
from config import Config


def authenticate_user(username: str, password: str) -> dict | None:
    db = get_db()
    row = db.execute(
        "SELECT id, username, full_name, role, password_hash FROM users WHERE username = ?",
        (username.strip(),),
    ).fetchone()
    if row is None:
        return None
    if not check_password_hash(row["password_hash"], password):
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "full_name": row["full_name"],
        "role": row["role"],
    }


def get_current_user() -> dict | None:
    user = session.get("user")
    return user if isinstance(user, dict) else None


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if Config.AUTH_REQUIRED and not get_current_user():
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required", "code": "UNAUTHORIZED"}), 401
            return redirect(url_for("auth_pages.login_page"))
        return fn(*args, **kwargs)

    return wrapper

"""
GreenRoute AI - Authentication & Page Routes
"""

from flask import Blueprint, jsonify, redirect, render_template, request, session, url_for
from backend.services.auth_service import authenticate_user, get_current_user, login_required
from backend.utils.validators import ValidationError, require_json
from config import Config

auth_pages_bp = Blueprint("auth_pages", __name__)
auth_api_bp = Blueprint("auth_api", __name__, url_prefix="/api/auth")


@auth_pages_bp.route("/login")
def login_page():
    if get_current_user():
        return redirect(url_for("auth_pages.index_page"))
    return render_template("login.html", app_name=Config.APP_NAME)


@auth_pages_bp.route("/")
@login_required
def index_page():
    return render_template(
        "index.html",
        app_name=Config.APP_NAME,
        user=get_current_user(),
        demo_network_label=Config.DEMO_NETWORK_LABEL,
        dataset_disclosure=Config.DATASET_DISCLOSURE,
        google_maps_api_key=Config.GOOGLE_MAPS_API_KEY,
    )


@auth_api_bp.route("/login", methods=["POST"])
def api_login():
    try:
        data = require_json(request.get_json(silent=True))
    except ValidationError as exc:
        return jsonify({"error": str(exc)}), 400

    username = str(data.get("username", "")).strip()
    password = str(data.get("password", ""))
    if not username or not password:
        return jsonify({"error": "Username and password are required."}), 400

    user = authenticate_user(username, password)
    if not user:
        return jsonify({"error": "Invalid username or password."}), 401

    session["user"] = user
    return jsonify({"message": "Login successful", "user": user})


@auth_api_bp.route("/logout", methods=["POST"])
def api_logout():
    session.pop("user", None)
    return jsonify({"message": "Logged out successfully"})


@auth_api_bp.route("/me", methods=["GET"])
def api_me():
    user = get_current_user()
    if not user:
        return jsonify({"authenticated": False, "user": None}), 401
    return jsonify({"authenticated": True, "user": user})

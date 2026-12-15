"""
GreenRoute AI - Main Flask Application Entry Point
"""

from pathlib import Path
from flask import Flask, jsonify, request
from flask_cors import CORS

from config import Config
from backend.database.db import close_db, init_and_seed_db
from backend.routes.analytics_routes import analytics_bp
from backend.routes.anomaly_routes import anomaly_bp
from backend.routes.auth_routes import auth_api_bp, auth_pages_bp
from backend.routes.campus_routes import campus_bp
from backend.routes.dashboard_routes import dashboard_bp
from backend.routes.parking_routes import parking_bp
from backend.routes.prediction_routes import prediction_bp
from backend.routes.routing_routes import routing_bp
from backend.routes.settings_routes import settings_bp
from backend.services.ml_service import get_predictor


def create_app(test_config: dict | None = None) -> Flask:
    template_dir = str(Path(__file__).resolve().parent / "frontend" / "templates")
    static_dir = str(Path(__file__).resolve().parent / "frontend" / "static")

    app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
    app.config.from_object(Config)
    app.config["TEMPLATES_AUTO_RELOAD"] = True
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    if test_config:
        app.config.update(test_config)

    CORS(app, supports_credentials=True)

    @app.after_request
    def _no_stale_frontend_cache(response):
        mimetype = (response.mimetype or "").lower()
        if mimetype in ("text/html", "application/javascript", "text/javascript"):
            response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
            response.headers["Pragma"] = "no-cache"
        return response

    # Ensure database exists and is seeded
    db_path = Path(app.config["DATABASE_PATH"])
    if not db_path.exists():
        init_and_seed_db(db_path=db_path)

    # Pre-load trained ML models once at app creation
    get_predictor()

    app.teardown_appcontext(close_db)

    # Register blueprints
    app.register_blueprint(auth_pages_bp)
    app.register_blueprint(auth_api_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(prediction_bp)
    app.register_blueprint(routing_bp)
    app.register_blueprint(anomaly_bp)
    app.register_blueprint(parking_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(settings_bp)
    app.register_blueprint(campus_bp)

    @app.route("/api/health", methods=["GET"])
    def health():
        return jsonify({"status": "ok", "app": app.config["APP_NAME"], "version": app.config["APP_VERSION"]})

    @app.errorhandler(404)
    def not_found(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Endpoint not found"}), 404
        return err

    @app.errorhandler(500)
    def server_error(err):
        if request.path.startswith("/api/"):
            return jsonify({"error": "Internal server error"}), 500
        return err

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)

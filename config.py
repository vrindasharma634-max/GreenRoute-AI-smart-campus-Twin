"""
GreenRoute AI - Central Application Configuration
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv(env_path: Path) -> None:
    """Lightweight .env loader (avoids extra python-dotenv dependency)."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_dotenv(BASE_DIR / ".env")


class Config:
    APP_NAME = "GreenRoute AI"
    APP_VERSION = "1.0.0"
    DEMO_NETWORK_LABEL = "Demonstration Campus Road Network (Simulated)"
    DATASET_DISCLOSURE = (
        "Models are trained on a documented, reproducible synthetic campus mobility dataset "
        "(seed=42) simulating realistic temporal, weather, pedestrian, and geometric interactions."
    )

    SECRET_KEY = os.environ.get("GREENROUTE_SECRET_KEY", "greenroute-ai-mca-dev-secret-key-2026")
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"

    INSTANCE_DIR = BASE_DIR / "instance" / "database"
    DATABASE_PATH = Path(os.environ.get("GREENROUTE_DB_PATH", str(INSTANCE_DIR / "greenroute.db")))

    ML_DIR = BASE_DIR / "ml"
    DATA_DIR = ML_DIR / "data"
    MODEL_DIR = ML_DIR / "models"

    RANDOM_SEED = 42

    DEFAULT_ROUTE_WEIGHTS = {
        "distance": 0.25,
        "congestion": 0.30,
        "risk": 0.30,
        "pedestrian_conflict": 0.15,
    }

    AUTH_REQUIRED = True

    GOOGLE_MAPS_API_KEY = os.environ.get(
        "GOOGLE_MAPS_API_KEY",
        "AIzaSyBnTcG9g1dUPSYv6yd4UC077XSD0i9XwTI",
    )

"""
GreenRoute AI - Request Validation Helpers
"""

from typing import Any


class ValidationError(ValueError):
    """Raised when an API payload fails schema or range checks."""


ALLOWED_WEATHER = {"Clear", "Cloudy", "Light Rain", "Heavy Rain", "Fog"}


def require_json(payload: Any) -> dict:
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a valid JSON object.")
    return payload


def parse_float(data: dict, key: str, default: float | None = None, min_val: float | None = None, max_val: float | None = None) -> float:
    raw = data.get(key, default)
    if raw is None or raw == "":
        raise ValidationError(f"Missing required numeric field: '{key}'.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Field '{key}' must be a valid number.") from exc
    if min_val is not None and val < min_val:
        raise ValidationError(f"Field '{key}' must be >= {min_val}.")
    if max_val is not None and val > max_val:
        raise ValidationError(f"Field '{key}' must be <= {max_val}.")
    return val


def parse_int(data: dict, key: str, default: int | None = None, min_val: int | None = None, max_val: int | None = None) -> int:
    raw = data.get(key, default)
    if raw is None or raw == "":
        raise ValidationError(f"Missing required integer field: '{key}'.")
    try:
        val = int(float(raw))
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"Field '{key}' must be an integer.") from exc
    if min_val is not None and val < min_val:
        raise ValidationError(f"Field '{key}' must be >= {min_val}.")
    if max_val is not None and val > max_val:
        raise ValidationError(f"Field '{key}' must be <= {max_val}.")
    return val


def parse_weather(data: dict, key: str = "weather", default: str = "Clear") -> str:
    val = str(data.get(key, default)).strip()
    if val not in ALLOWED_WEATHER:
        raise ValidationError(f"Field '{key}' must be one of {sorted(ALLOWED_WEATHER)}.")
    return val

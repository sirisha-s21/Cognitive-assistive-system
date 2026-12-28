import os
import secrets
import warnings

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def _parse_bool(value: str, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _parse_origins(raw: str) -> list:
    if not raw or not raw.strip():
        return ["http://127.0.0.1:8000", "http://localhost:8000"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def _resolve_secret_key() -> str:
    env_key = os.getenv("SECRET_KEY")
    if env_key and env_key.strip():
        return env_key.strip()
    if os.getenv("APP_ENV", "development").strip().lower() == "production":
        raise RuntimeError(
            "SECRET_KEY environment variable must be set when APP_ENV=production."
        )
    warnings.warn(
        "SECRET_KEY is not set; using an ephemeral development secret key. "
        "Set SECRET_KEY in .env to keep JWT tokens valid across restarts.",
        RuntimeWarning,
        stacklevel=2,
    )
    return secrets.token_hex(32)


def _parse_optional_float(value: str):
    if value is None or not str(value).strip():
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None


class Config:
    """Flask, Database, and Security Configuration (environment-driven)."""

    APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
    SECRET_KEY = _resolve_secret_key()

    # CORS Origins (restricted to explicit allowlist)
    CORS_ALLOWED_ORIGINS = _parse_origins(
        os.getenv("CORS_ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000")
    )

    # Startup initialization flags (disabled by default on module import for safe testing)
    AUTO_INIT_DB = _parse_bool(os.getenv("AUTO_INIT_DB"), default=False)
    AUTO_SEED_DB = _parse_bool(os.getenv("AUTO_SEED_DB"), default=False)

    # Authentication behavior
    ALLOW_LEGACY_PREFIX_LOGIN = _parse_bool(os.getenv("ALLOW_LEGACY_PREFIX_LOGIN"), default=False)

    # MySQL Environment Variables (no hardcoded production credentials)
    MYSQL_USER = os.getenv("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
    MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
    MYSQL_PORT = os.getenv("MYSQL_PORT", "3306")
    MYSQL_DB = os.getenv("MYSQL_DB", "cognitive_db")

    # Default MySQL Connection URI
    MYSQL_DATABASE_URI = (
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DB}"
    )

    # Explicit DATABASE_URL overrides default MySQL->SQLite fallback behavior
    EXPLICIT_DATABASE_URL = os.getenv("DATABASE_URL")
    SQLALCHEMY_DATABASE_URI = EXPLICIT_DATABASE_URL or MYSQL_DATABASE_URI
    SQLALCHEMY_TRACK_MODIFICATIONS = False

    # Voice Assistant ML Configuration
    VOICE_ENGINE = os.getenv("VOICE_ENGINE", "ml").strip().lower()
    VOICE_CONFIDENCE_THRESHOLD = _parse_optional_float(os.getenv("VOICE_CONFIDENCE_THRESHOLD"))
    VOICE_MODEL_DIR = os.getenv("VOICE_MODEL_DIR", "").strip() or None
    VOICE_ALLOW_KEYWORD_FALLBACK = _parse_bool(
        os.getenv("VOICE_ALLOW_KEYWORD_FALLBACK"), default=False
    )


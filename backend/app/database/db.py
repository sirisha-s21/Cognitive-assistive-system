import os
import pymysql
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, declarative_base
from app.config import Config

Base = declarative_base()


def _create_sqlite_engine(sqlite_url: str):
    """Creates a SQLite engine with foreign key enforcement and parent dir creation."""
    if sqlite_url.startswith("sqlite:///") and sqlite_url != "sqlite:///:memory:":
        file_path = sqlite_url[len("sqlite:///"):]
        parent_dir = os.path.dirname(os.path.abspath(file_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
    eng = create_engine(sqlite_url, connect_args={"check_same_thread": False})

    @event.listens_for(eng, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    return eng


def create_engine_from_url(database_url: str):
    """Creates an engine directly from an explicit URL without MySQL probing."""
    if database_url.startswith("sqlite:"):
        return _create_sqlite_engine(database_url), "SQLite (Configured)"
    return create_engine(database_url, pool_pre_ping=True), "Configured DB"


def get_engine_and_url():
    """
    Honors an explicit DATABASE_URL (including sqlite:///) without attempting MySQL first.
    When DATABASE_URL is unset, attempts MySQL and falls back gracefully to local SQLite.
    """
    explicit_url = os.getenv("DATABASE_URL") or Config.EXPLICIT_DATABASE_URL
    if explicit_url and explicit_url.strip():
        clean_url = explicit_url.strip()
        if clean_url.startswith("sqlite:"):
            return _create_sqlite_engine(clean_url), "SQLite (Configured)"
        return create_engine(clean_url, pool_pre_ping=True), "MySQL" if "mysql" in clean_url else "Configured DB"

    mysql_url = Config.MYSQL_DATABASE_URI

    # Attempt to create MySQL database if missing
    try:
        connection = pymysql.connect(
            host=Config.MYSQL_HOST,
            user=Config.MYSQL_USER,
            password=Config.MYSQL_PASSWORD,
            port=int(Config.MYSQL_PORT),
            connect_timeout=1
        )
        with connection.cursor() as cursor:
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS `{Config.MYSQL_DB}`;")
        connection.close()
        print(f"[DATABASE] Connected to MySQL database '{Config.MYSQL_DB}' at {Config.MYSQL_HOST}:{Config.MYSQL_PORT}")
        engine = create_engine(mysql_url, pool_pre_ping=True)
        return engine, "MySQL"
    except Exception as e:
        print(f"[DATABASE WARNING] Unable to connect to MySQL ({e}). Falling back to SQLite for local development.")
        BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        DATA_DIR = os.path.join(BASE_DIR, "data")
        os.makedirs(DATA_DIR, exist_ok=True)
        sqlite_url = f"sqlite:///{os.path.join(DATA_DIR, 'app.db')}"
        return _create_sqlite_engine(sqlite_url), "SQLite (Fallback)"


engine, DB_TYPE = get_engine_and_url()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db_session():
    """Helper method to obtain a database session in Flask route handlers."""
    return SessionLocal()

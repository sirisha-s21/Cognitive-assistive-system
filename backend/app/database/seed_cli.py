"""
Explicit CLI entry point for initializing schema and seeding development demo data.

Usage (from project root):
    python -m backend.app.database.seed_cli
or (from backend/):
    python -m app.database.seed_cli
"""
import os
import sys

BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.config import Config
from app.database.db import Base, engine, get_db_session
from app.database.migrations import apply_database_migrations
from app.database.seeder import seed_database


def main():
    if Config.APP_ENV == "production":
        raise RuntimeError(
            "Refusing to seed demo accounts when APP_ENV=production. "
            "Use proper user registration instead."
        )
    Base.metadata.create_all(bind=engine)
    apply_database_migrations(engine)
    db = get_db_session()
    try:
        seed_database(db)
    finally:
        db.close()
    print("[SEED CLI] Database initialized and development seed complete.")


if __name__ == "__main__":
    main()

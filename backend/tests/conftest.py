"""
Shared pytest configuration for isolated backend test execution.

Configures a temporary SQLite database via DATABASE_URL BEFORE any application
module is imported so that the existing development database (data/app.db) is
never modified by automated tests.
"""
import os
import sys
import tempfile

# Create an isolated temporary directory for the test database
_TEST_TMP_DIR = tempfile.mkdtemp(prefix="cog_assist_test_")
_TEST_DB_PATH = os.path.join(_TEST_TMP_DIR, "test_isolated.db")

os.environ["DATABASE_URL"] = f"sqlite:///{_TEST_DB_PATH}"
os.environ["APP_ENV"] = "testing"
os.environ["SECRET_KEY"] = "pytest-ephemeral-secret-key-not-for-production"
os.environ["AUTO_INIT_DB"] = "false"
os.environ["AUTO_SEED_DB"] = "false"

# Ensure backend root is on Python path
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import shutil
import pytest


def pytest_sessionfinish(session, exitstatus):
    """Dispose SQLAlchemy engine and remove temporary isolated test DB."""
    try:
        from app.database.db import engine
        engine.dispose()
    except Exception:
        pass
    try:
        shutil.rmtree(_TEST_TMP_DIR, ignore_errors=True)
    except Exception:
        pass

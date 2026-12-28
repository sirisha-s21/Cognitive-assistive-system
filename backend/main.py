import os
from flask import Flask, send_from_directory
from flask_cors import CORS

from app.config import Config
from app.database.db import engine, get_db_session, Base, DB_TYPE
from app.database.migrations import apply_database_migrations
from app.database.seeder import seed_database
from app.api.routes import bp as api_blueprint


def init_database(seed: bool = False):
    """Initializes database tables, applies idempotent migrations, and optionally seeds dev data."""
    Base.metadata.create_all(bind=engine)
    apply_database_migrations(engine)
    if seed:
        if Config.APP_ENV == "production":
            print("[SEEDER WARNING] Skipping demo seed because APP_ENV=production.")
            return
        db = get_db_session()
        try:
            seed_database(db)
        finally:
            db.close()


# Only initialize or seed on import when explicitly requested via environment variables.
if Config.AUTO_INIT_DB or Config.AUTO_SEED_DB:
    init_database(seed=Config.AUTO_SEED_DB)

# Create Flask Application
app = Flask(__name__)
app.config.from_object(Config)

# Enable CORS restricted to configured origins
CORS(app, resources={r"/api/*": {"origins": Config.CORS_ALLOWED_ORIGINS}})

# Register API blueprint under /api
app.register_blueprint(api_blueprint, url_prefix="/api")

# Determine Frontend static folder path
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))


@app.route("/")
def serve_frontend():
    """Serves the Patient Dashboard index.html."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/css/<path:filename>")
def serve_css(filename):
    """Serves CSS static assets."""
    return send_from_directory(os.path.join(FRONTEND_DIR, "css"), filename)


@app.route("/js/<path:filename>")
def serve_js(filename):
    """Serves JavaScript static assets."""
    return send_from_directory(os.path.join(FRONTEND_DIR, "js"), filename)


if __name__ == "__main__":
    should_seed = os.getenv("AUTO_SEED_DB", "true").strip().lower() in ("1", "true", "yes", "on")
    init_database(seed=should_seed and Config.APP_ENV != "production")
    print(f"[SERVER] Starting Flask Server on http://127.0.0.1:8000 (Database: {DB_TYPE})")
    app.run(host="127.0.0.1", port=8000, debug=False, use_reloader=False)


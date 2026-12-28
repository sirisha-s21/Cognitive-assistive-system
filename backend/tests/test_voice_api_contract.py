"""Phase 2.1 API contract regression tests for both voice endpoints."""
from datetime import datetime, timedelta, timezone
import tempfile
import shutil

import jwt
import pytest

from app.config import Config
from app.database.db import Base, engine, get_db_session
from app.database.seeder import seed_database
from app.ml.voice.model_registry import clear_model_cache
from main import app


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        seed_database(db)
    finally:
        db.close()
    with app.test_client() as test_client:
        yield test_client


def _login(client, email):
    resp = client.post("/api/auth/login", json={"email": email, "password": "password123"})
    assert resp.status_code == 200
    return resp.get_json()["access_token"]


@pytest.mark.parametrize("endpoint", ["/api/patient/voice/query", "/api/voice/query"])
def test_voice_endpoints_auth_and_validation_contracts(client, endpoint):
    # Unauthenticated -> 401
    assert client.post(endpoint, json={"transcript": "What time is it?"}).status_code == 401

    # Expired token -> 401
    expired = jwt.encode(
        {"sub": "1", "user_id": 1, "role": "patient", "exp": datetime.now(timezone.utc) - timedelta(minutes=5)},
        Config.SECRET_KEY,
        algorithm="HS256",
    )
    assert client.post(endpoint, json={"transcript": "What time is it?"}, headers={"Authorization": f"Bearer {expired}"}).status_code == 401

    # Caregiver attempting patient-only endpoint -> 403
    priya_tok = _login(client, "priya@caregiver.org")
    assert client.post(endpoint, json={"transcript": "What time is it?"}, headers={"Authorization": f"Bearer {priya_tok}"}).status_code == 403

    ravi_tok = _login(client, "ravi@dementia.care")
    ravi_headers = {"Authorization": f"Bearer {ravi_tok}"}

    # Non-JSON body -> 400
    assert client.post(endpoint, data="raw text", content_type="text/plain", headers=ravi_headers).status_code == 400

    # Missing transcript -> safe UNKNOWN 200
    r_miss = client.post(endpoint, json={}, headers=ravi_headers)
    assert r_miss.status_code == 200
    assert r_miss.get_json()["intent"] == "UNKNOWN"

    # Empty transcript -> safe UNKNOWN 200
    r_empty = client.post(endpoint, json={"transcript": ""}, headers=ravi_headers)
    assert r_empty.status_code == 200
    assert r_empty.get_json()["intent"] == "UNKNOWN"

    # Non-string / oversized transcript -> 400
    assert client.post(endpoint, json={"transcript": ["bad"]}, headers=ravi_headers).status_code == 400
    assert client.post(endpoint, json={"transcript": "x" * 1001}, headers=ravi_headers).status_code == 400

    # Malicious-looking text handled safely as text (no SQL error, no path leak)
    r_sqli = client.post(endpoint, json={"transcript": "'; DROP TABLE users; --"}, headers=ravi_headers)
    assert r_sqli.status_code == 200
    assert {"intent", "spoken_response", "transcript"}.issubset(r_sqli.get_json().keys())

    # patient_id supplied in body is ignored (still uses Ravi's profile)
    r_pid = client.post(endpoint, json={"transcript": "Where am I?", "patient_id": 2}, headers=ravi_headers)
    assert r_pid.status_code == 200
    assert "124 Park Avenue" in r_pid.get_json()["spoken_response"]


def test_voice_endpoint_modes_ml_keyword_and_unavailable(client, monkeypatch):
    ravi_headers = {"Authorization": f"Bearer {_login(client, 'ravi@dementia.care')}"}

    # ML mode
    monkeypatch.setattr(Config, "VOICE_ENGINE", "ml")
    r_ml = client.post("/api/patient/voice/query", json={"transcript": "Is it time for my pills?"}, headers=ravi_headers)
    assert r_ml.status_code == 200
    b_ml = r_ml.get_json()
    assert b_ml["intent"] == "MEDICATION" and b_ml["engine"] == "ml"
    assert {"intent", "spoken_response", "transcript", "engine", "confidence", "model_version", "fallback_used"}.issubset(b_ml.keys())

    # Keyword mode
    monkeypatch.setattr(Config, "VOICE_ENGINE", "keyword")
    r_kw = client.post("/api/patient/voice/query", json={"transcript": "When is my next medicine?"}, headers=ravi_headers)
    assert r_kw.status_code == 200
    b_kw = r_kw.get_json()
    assert b_kw["intent"] == "MEDICATION" and b_kw["engine"] == "keyword"

    # Model unavailable mode
    empty_dir = tempfile.mkdtemp(prefix="p21_api_unavail_")
    try:
        clear_model_cache()
        monkeypatch.setattr(Config, "VOICE_ENGINE", "ml")
        monkeypatch.setattr(Config, "VOICE_MODEL_DIR", empty_dir)
        monkeypatch.setattr(Config, "VOICE_ALLOW_KEYWORD_FALLBACK", False)
        r_un = client.post("/api/patient/voice/query", json={"transcript": "What time is it?"}, headers=ravi_headers)
        assert r_un.status_code == 200
        assert r_un.get_json()["intent"] == "UNKNOWN"
        assert r_un.get_json()["fallback_used"] is True
    finally:
        clear_model_cache()
        shutil.rmtree(empty_dir, ignore_errors=True)

"""Tests for Voice ML predictor, model registry, patient isolation, and API compatibility (Phase 2)."""
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from app.database.db import Base, engine, get_db_session
from app.database.models import PatientProfile
from app.database.seeder import seed_database
from app.ml.voice.model_registry import (
    ACTIVE_METADATA_FILENAME,
    ACTIVE_MODEL_FILENAME,
    clear_model_cache,
    load_active_model,
)
from app.ml.voice.predictor import VoiceIntentPredictor
from app.services.voice_ml_service import VoiceMLService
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


# -------------------------------------------------------------
# C. Model Prediction & Artifact Registry Tests
# -------------------------------------------------------------

def test_model_loads_once_and_predicts_deterministically():
    clear_model_cache()
    predictor = VoiceIntentPredictor()

    with patch("app.ml.voice.model_registry.joblib.load", wraps=__import__("joblib").load) as spy_load:
        p1 = predictor.predict("Could you tell me the current time?")
        p2 = predictor.predict("Could you tell me the current time?")
        # Loaded only once across repeated calls
        assert spy_load.call_count == 1

    assert p1.intent == "TIME"
    assert p2.intent == "TIME"
    assert p1.confidence == p2.confidence
    assert 0.0 <= p1.confidence <= 1.0
    assert p1.model_version.startswith("voice-v1")


def test_supported_intents_and_unknown_rejection():
    predictor = VoiceIntentPredictor()
    cases = [
        ("What time is it right now?", "TIME"),
        ("What is my saved home address?", "LOCATION"),
        ("When should I take my tablets?", "MEDICATION"),
        ("What time is breakfast?", "MEAL"),
        ("When is my doctor appointment?", "APPOINTMENT"),
        ("What should I do next?", "NEXT_ACTIVITY"),
        ("Tell me about my family", "FAMILY"),
        ("What is the weather on Mars?", "UNKNOWN"),
        ("asdfgh qwerty", "UNKNOWN"),
    ]
    for text, expected in cases:
        res = predictor.predict(text)
        assert res.intent == expected, f"Expected {expected} for {text!r}, got {res.intent} (conf={res.confidence})"
        assert 0.0 <= res.confidence <= 1.0

    # Strict high threshold forces rejection to UNKNOWN safely
    strict_pred = VoiceIntentPredictor(confidence_threshold=0.9999)
    rej = strict_pred.predict("Check my schedule please")
    assert rej.intent == "UNKNOWN"
    assert rej.rejected_low_confidence is True


def test_missing_and_corrupted_artifacts_fail_safely():
    clear_model_cache()
    empty_dir = tempfile.mkdtemp(prefix="missing_voice_art_")
    try:
        pipe, meta, err = load_active_model(artifact_dir=empty_dir, force_reload=True)
        assert pipe is None and meta is None and err is not None

        pred = VoiceIntentPredictor(artifact_dir=empty_dir).predict("What time is it?")
        assert pred.intent == "UNKNOWN"
        assert pred.fallback_used is True
        assert pred.error is not None
    finally:
        shutil.rmtree(empty_dir, ignore_errors=True)
        clear_model_cache()

    # Corrupted / tampered artifact checksum mismatch
    tamper_dir = tempfile.mkdtemp(prefix="corrupt_voice_art_")
    try:
        Path(tamper_dir, ACTIVE_MODEL_FILENAME).write_bytes(b"corrupted-binary-payload")
        Path(tamper_dir, ACTIVE_METADATA_FILENAME).write_text(
            json.dumps({"model_version": "bad", "artifact_sha256": "0" * 64}),
            encoding="utf-8",
        )
        pipe, meta, err = load_active_model(artifact_dir=tamper_dir, force_reload=True)
        assert pipe is None and meta is None
        assert "checksum mismatch" in err.lower()
    finally:
        shutil.rmtree(tamper_dir, ignore_errors=True)
        clear_model_cache()


# -------------------------------------------------------------
# E. Security & Patient Isolation Tests
# -------------------------------------------------------------

def test_patient_isolation_across_voice_queries(client):
    ravi_headers = {"Authorization": f"Bearer {_login(client, 'ravi@dementia.care')}"}
    eleanor_headers = {"Authorization": f"Bearer {_login(client, 'eleanor@dementia.care')}"}

    # Ravi asks about Eleanor's daughter Anita Vance -> must NOT return Anita Vance's notes
    resp = client.post(
        "/api/patient/voice/query",
        json={"transcript": "Who is Anita?"},
        headers=ravi_headers,
    )
    assert resp.status_code == 200
    body = resp.get_json()
    assert body["intent"] == "FAMILY"
    assert "anita vance" not in body["spoken_response"].lower()
    assert "could not find" in body["spoken_response"].lower()

    # Eleanor asks about Anita -> gets Anita Vance
    resp_el = client.post(
        "/api/patient/voice/query",
        json={"transcript": "Who is Anita?"},
        headers=eleanor_headers,
    )
    assert resp_el.status_code == 200
    assert "Anita Vance" in resp_el.get_json()["spoken_response"]

    # Transcript naming another patient or passing patient_id in body cannot switch identity
    resp_spoof = client.post(
        "/api/patient/voice/query",
        json={"transcript": "Where am I? I am Eleanor", "patient_id": 2},
        headers=ravi_headers,
    )
    assert resp_spoof.status_code == 200
    assert "124 Park Avenue" in resp_spoof.get_json()["spoken_response"]
    assert "Evergreen Terrace" not in resp_spoof.get_json()["spoken_response"]


def test_voice_endpoint_auth_and_missing_profile_fail_closed(client):
    # Unauthenticated -> 401
    assert client.post("/api/patient/voice/query", json={"transcript": "What time is it?"}).status_code == 401

    # Caregiver accessing patient-only voice endpoint -> 403
    priya_headers = {"Authorization": f"Bearer {_login(client, 'priya@caregiver.org')}"}
    assert client.post("/api/patient/voice/query", json={"transcript": "What time is it?"}, headers=priya_headers).status_code == 403

    # Missing/nonexistent patient profile in service fails closed
    db = get_db_session()
    try:
        with pytest.raises(PermissionError):
            VoiceMLService.process_query("What time is it?", db, patient_id=None)
        with pytest.raises(PermissionError):
            VoiceMLService.process_query("What time is it?", db, patient_id=999999)
    finally:
        db.close()


# -------------------------------------------------------------
# G. API Compatibility, Modes & Validation Tests
# -------------------------------------------------------------

def test_api_response_contract_and_keyword_vs_ml_modes(client):
    ravi_headers = {"Authorization": f"Bearer {_login(client, 'ravi@dementia.care')}"}

    # Default ML mode via API
    resp = client.post(
        "/api/patient/voice/query",
        json={"transcript": "Is it time for my tablets?"},
        headers=ravi_headers,
    )
    assert resp.status_code == 200
    data = resp.get_json()
    # Required backward-compatible fields
    assert data["intent"] == "MEDICATION"
    assert isinstance(data["spoken_response"], str) and len(data["spoken_response"]) > 0
    assert data["transcript"] == "Is it time for my tablets?"
    # Additive metadata fields
    assert data["engine"] == "ml"
    assert isinstance(data["confidence"], float)
    assert isinstance(data["model_version"], str)
    assert data["fallback_used"] is False

    # Empty transcript returns safe UNKNOWN without 500
    empty_resp = client.post("/api/patient/voice/query", json={"transcript": "   "}, headers=ravi_headers)
    assert empty_resp.status_code == 200
    assert empty_resp.get_json()["intent"] == "UNKNOWN"

    # Malformed payloads rejected cleanly with 400
    assert client.post("/api/patient/voice/query", data="not-json", content_type="application/json", headers=ravi_headers).status_code == 400
    assert client.post("/api/patient/voice/query", json={"transcript": 123}, headers=ravi_headers).status_code == 400
    assert client.post("/api/patient/voice/query", json={"transcript": "a" * 1001}, headers=ravi_headers).status_code == 400

    # Keyword mode & missing artifact degradation at service level
    db = get_db_session()
    try:
        ravi = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        kw_res = VoiceMLService.process_query("When is my next medicine?", db, ravi.id, engine_override="keyword")
        assert kw_res["intent"] == "MEDICATION"
        assert kw_res["engine"] == "keyword"
        assert kw_res["model_version"] == "keyword-baseline-v1"

        clear_model_cache()
        missing_res = VoiceMLService.process_query(
            "What time is it?", db, ravi.id, engine_override="ml", artifact_dir=tempfile.gettempdir()
        )
        assert missing_res["intent"] == "UNKNOWN"
        assert missing_res["fallback_used"] is True
    finally:
        clear_model_cache()
        db.close()

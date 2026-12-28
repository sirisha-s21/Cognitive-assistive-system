"""Tests for deterministic emergency & help safety layer (Phase 2)."""
import pytest

from app.database.db import Base, engine, get_db_session
from app.database.models import EmergencyAlert, PatientProfile
from app.database.seeder import seed_database
from app.ml.voice.preprocessing import normalize_text
from app.ml.voice.safety import evaluate_post_ml_safety, evaluate_pre_ml_safety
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


def test_pre_ml_safety_distinguishes_help_negation_info_and_emergency():
    # Generic bare help -> HELP clarification (never EMERGENCY)
    ambig = evaluate_pre_ml_safety(normalize_text("help"))
    assert ambig.override_intent == "HELP"
    assert ambig.requires_clarification is True

    # App help -> HELP
    app_help = evaluate_pre_ml_safety(normalize_text("I need help using this application"))
    assert app_help.override_intent == "HELP"

    # Info question about emergency button -> HELP
    info_q = evaluate_pre_ml_safety(normalize_text("What happens if I press SOS?"))
    assert info_q.override_intent == "HELP"

    info_q2 = evaluate_pre_ml_safety(normalize_text("Can you explain how the emergency button works?"))
    assert info_q2.override_intent == "HELP"

    # Negated / reassurance -> HELP
    neg1 = evaluate_pre_ml_safety(normalize_text("I do not need emergency help"))
    assert neg1.override_intent == "HELP"

    neg2 = evaluate_pre_ml_safety(normalize_text("I am safe now, false alarm"))
    assert neg2.override_intent == "HELP"

    # Explicit emergency -> EMERGENCY
    emg1 = evaluate_pre_ml_safety(normalize_text("I am in danger"))
    assert emg1.override_intent == "EMERGENCY"

    emg2 = evaluate_pre_ml_safety(normalize_text("I am not safe and need immediate help"))
    assert emg2.override_intent == "EMERGENCY"

    emg3 = evaluate_pre_ml_safety(normalize_text("Call for help immediately, I fell down"))
    assert emg3.override_intent == "EMERGENCY"

    # Technical out-of-scope help -> UNKNOWN
    wifi = evaluate_pre_ml_safety(normalize_text("My phone needs help connecting to Wi-Fi"))
    assert wifi.override_intent == "UNKNOWN"


def test_post_ml_safety_blocks_low_confidence_emergency():
    dec = evaluate_post_ml_safety("EMERGENCY", 0.42, "something unclear", emergency_min_confidence=0.70)
    assert dec.override_intent == "UNKNOWN"
    assert dec.requires_clarification is True

    ok = evaluate_post_ml_safety("EMERGENCY", 0.85, "urgent trouble", emergency_min_confidence=0.70)
    assert ok.override_intent is None


def test_voice_emergency_never_auto_creates_sos_alert_and_manual_sos_still_works(client):
    ravi_headers = {"Authorization": f"Bearer {_login(client, 'ravi@dementia.care')}"}
    db = get_db_session()
    try:
        ravi = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        alerts_before = db.query(EmergencyAlert).filter(EmergencyAlert.patient_id == ravi.id).count()
    finally:
        db.close()

    # Voice query with explicit emergency phrase must return EMERGENCY guidance WITHOUT creating DB alert
    res = client.post(
        "/api/patient/voice/query",
        json={"transcript": "I am in danger, trigger emergency alert"},
        headers=ravi_headers,
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["intent"] == "EMERGENCY"
    assert "Emergency button" in body["spoken_response"]

    # Ambiguous / negated / info queries must never escalate to EMERGENCY
    for phrase, expected_intent in [
        ("help", "HELP"),
        ("What happens if I press SOS?", "HELP"),
        ("I do not need emergency help", "HELP"),
        ("I am safe now", "HELP"),
    ]:
        r = client.post("/api/patient/voice/query", json={"transcript": phrase}, headers=ravi_headers)
        assert r.status_code == 200
        assert r.get_json()["intent"] == expected_intent

    db = get_db_session()
    try:
        alerts_after_voice = db.query(EmergencyAlert).filter(EmergencyAlert.patient_id == ravi.id).count()
        assert alerts_after_voice == alerts_before
    finally:
        db.close()

    # Explicit manual web SOS button endpoint still creates an EmergencyAlert
    sos_resp = client.post("/api/patient/emergency/trigger", json={"notes": "Manual SOS button test"}, headers=ravi_headers)
    assert sos_resp.status_code == 201
    alert_id = sos_resp.get_json()["id"]

    # Clean up active alert via Priya
    priya_headers = {"Authorization": f"Bearer {_login(client, 'priya@caregiver.org')}"}
    res_resolve = client.post(f"/api/caregiver/patients/{ravi.id}/emergency/resolve/{alert_id}", json={"notes": "Test cleanup"}, headers=priya_headers)
    assert res_resolve.status_code == 200

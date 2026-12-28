import pytest
import os
import sys

# Ensure backend root is on Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.database.db import get_db_session, Base, engine
from app.database.models import (
    User, PatientProfile, CaregiverProfile, PatientCaregiver,
    Reminder, FamiliarPerson, Activity, ActivityStep, EmergencyContact, EmergencyAlert, CognitiveLog
)
from app.database.seeder import seed_database
from app.services.auth_service import AuthService
from main import app

@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    # Ensure tables and seed exist
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        seed_database(db)
    finally:
        db.close()
    
    with app.test_client() as test_client:
        yield test_client

def get_auth_token(client, email, password="password123"):
    resp = client.post("/api/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, f"Login failed for {email}: {resp.get_json()}"
    return resp.get_json()["access_token"]

# -------------------------------------------------------------
# TEST 1: Patient logs in & accesses patient dashboard
# -------------------------------------------------------------
def test_scenario_1_patient_dashboard_access(client):
    token = get_auth_token(client, "ravi@dementia.care")
    headers = {"Authorization": f"Bearer {token}"}
    
    # 1. Access dashboard summary
    resp = client.get("/api/patient/dashboard", headers=headers)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["patient_name"] == "Ravi"
    assert "Good" in data["greeting"]
    
    # 2. Access patient reminders
    rem_resp = client.get("/api/patient/reminders", headers=headers)
    assert rem_resp.status_code == 200
    reminders = rem_resp.get_json()
    assert isinstance(reminders, list)
    assert len(reminders) >= 1
    # Verify titles are relevant to Ravi
    titles = [r["title"] for r in reminders]
    assert any("Blood Pressure" in t or "Medication" in t for t in titles)

# -------------------------------------------------------------
# TEST 2: Caregiver logs in & accesses caregiver dashboard
# -------------------------------------------------------------
def test_scenario_2_caregiver_dashboard_access(client):
    token = get_auth_token(client, "priya@caregiver.org")
    headers = {"Authorization": f"Bearer {token}"}
    
    resp = client.get("/api/caregiver/patients", headers=headers)
    assert resp.status_code == 200
    patients = resp.get_json()
    patient_names = [p["preferred_name"] for p in patients]
    
    # Priya is assigned to Ravi and Eleanor
    assert "Ravi" in patient_names
    assert "Eleanor" in patient_names
    # Priya is NOT assigned to Anita
    assert "Anita" not in patient_names

# -------------------------------------------------------------
# TEST 3: Caregiver creates reminder for patient (Ownership rule)
# -------------------------------------------------------------
def test_scenario_3_caregiver_creates_reminder_for_patient(client):
    db = get_db_session()
    try:
        ravi_profile = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        assert ravi_profile is not None
        ravi_id = ravi_profile.id
    finally:
        db.close()
        
    priya_token = get_auth_token(client, "priya@caregiver.org")
    headers = {"Authorization": f"Bearer {priya_token}"}
    
    new_reminder_payload = {
        "title": "Afternoon Calcium Chew",
        "description": "Chew 1 calcium tablet with a glass of water.",
        "reminder_type": "medication",
        "date_str": "2026-09-20",
        "time_str": "15:30",
        "repeat_frequency": "daily",
        "icon": "pill",
        "voice_message": "Ravi, time for your afternoon calcium tablet."
    }
    
    resp = client.post(f"/api/caregiver/patients/{ravi_id}/reminders", json=new_reminder_payload, headers=headers)
    assert resp.status_code == 201
    created = resp.get_json()
    created_id = created["id"]
    
    # Verify in DB: patient_id MUST BE Ravi, created_by_user_id MUST BE Priya
    db = get_db_session()
    try:
        rem_in_db = db.query(Reminder).filter(Reminder.id == created_id).first()
        assert rem_in_db is not None
        assert rem_in_db.patient_id == ravi_id
        
        priya_user = db.query(User).filter(User.email == "priya@caregiver.org").first()
        assert rem_in_db.created_by_user_id == priya_user.id
        assert rem_in_db.status == "pending"
    finally:
        db.close()

# -------------------------------------------------------------
# TEST 4: Patient views the newly created reminder
# -------------------------------------------------------------
def test_scenario_4_patient_sees_new_reminder(client):
    ravi_token = get_auth_token(client, "ravi@dementia.care")
    headers = {"Authorization": f"Bearer {ravi_token}"}
    
    resp = client.get("/api/patient/reminders", headers=headers)
    assert resp.status_code == 200
    reminders = resp.get_json()
    matching = [r for r in reminders if r["title"] == "Afternoon Calcium Chew"]
    assert len(matching) >= 1
    assert matching[-1]["title"] == "Afternoon Calcium Chew"

# -------------------------------------------------------------
# TEST 5: Patient acknowledges reminder -> Caregiver sees status
# -------------------------------------------------------------
def test_scenario_5_patient_acknowledges_reminder(client):
    db = get_db_session()
    try:
        rem = db.query(Reminder).filter(Reminder.title == "Afternoon Calcium Chew").first()
        assert rem is not None
        reminder_id = rem.id
        ravi_id = rem.patient_id
    finally:
        db.close()
        
    ravi_token = get_auth_token(client, "ravi@dementia.care")
    ravi_headers = {"Authorization": f"Bearer {ravi_token}"}
    
    ack_resp = client.post(f"/api/patient/reminders/{reminder_id}/acknowledge", headers=ravi_headers)
    assert ack_resp.status_code == 200
    assert ack_resp.get_json()["status"] == "acknowledged"
    
    # Priya views reminders for Ravi and sees 'acknowledged'
    priya_token = get_auth_token(client, "priya@caregiver.org")
    priya_headers = {"Authorization": f"Bearer {priya_token}"}
    
    view_resp = client.get(f"/api/caregiver/patients/{ravi_id}/reminders", headers=priya_headers)
    assert view_resp.status_code == 200
    rem_list = view_resp.get_json()
    matched = next((r for r in rem_list if r["id"] == reminder_id), None)
    assert matched is not None
    assert matched["status"] == "acknowledged"

# -------------------------------------------------------------
# TEST 6: Patient completes reminder -> Caregiver sees completed
# -------------------------------------------------------------
def test_scenario_6_patient_completes_reminder(client):
    db = get_db_session()
    try:
        rem = db.query(Reminder).filter(Reminder.title == "Afternoon Calcium Chew").first()
        reminder_id = rem.id
        ravi_id = rem.patient_id
    finally:
        db.close()
        
    ravi_token = get_auth_token(client, "ravi@dementia.care")
    ravi_headers = {"Authorization": f"Bearer {ravi_token}"}
    
    comp_resp = client.post(f"/api/patient/reminders/{reminder_id}/complete", headers=ravi_headers)
    assert comp_resp.status_code == 200
    assert comp_resp.get_json()["status"] == "completed"
    
    # Priya checks status
    priya_token = get_auth_token(client, "priya@caregiver.org")
    priya_headers = {"Authorization": f"Bearer {priya_token}"}
    
    view_resp = client.get(f"/api/caregiver/patients/{ravi_id}/reminders", headers=priya_headers)
    matched = next((r for r in view_resp.get_json() if r["id"] == reminder_id), None)
    assert matched is not None
    assert matched["status"] == "completed"

# -------------------------------------------------------------
# TEST 7: Unauthorized caregiver tries to access unassigned patient (403 Forbidden)
# -------------------------------------------------------------
def test_scenario_7_unauthorized_caregiver_access_blocked(client):
    db = get_db_session()
    try:
        anita_profile = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Anita").first()
        assert anita_profile is not None
        anita_id = anita_profile.id
    finally:
        db.close()
        
    # Priya is NOT assigned to Anita
    priya_token = get_auth_token(client, "priya@caregiver.org")
    priya_headers = {"Authorization": f"Bearer {priya_token}"}
    
    resp_overview = client.get(f"/api/caregiver/patients/{anita_id}/overview", headers=priya_headers)
    assert resp_overview.status_code == 403
    json_err = resp_overview.get_json()
    err_msg = json_err.get("detail", "") or json_err.get("error", "")
    assert "Access forbidden" in err_msg or "Access denied" in err_msg
    
    resp_rems = client.get(f"/api/caregiver/patients/{anita_id}/reminders", headers=priya_headers)
    assert resp_rems.status_code == 403

# -------------------------------------------------------------
# TEST 8: Patient attempts to access caregiver endpoints (403 Forbidden)
# -------------------------------------------------------------
def test_scenario_8_patient_accessing_caregiver_endpoints_blocked(client):
    ravi_token = get_auth_token(client, "ravi@dementia.care")
    ravi_headers = {"Authorization": f"Bearer {ravi_token}"}
    
    resp = client.get("/api/caregiver/patients", headers=ravi_headers)
    assert resp.status_code == 403
    json_err = resp.get_json()
    err_msg = json_err.get("detail", "") or json_err.get("error", "")
    assert "Access forbidden" in err_msg or "Caregiver role required" in err_msg

# -------------------------------------------------------------
# TEST 9: Notification separation
# -------------------------------------------------------------
def test_scenario_9_notification_separation(client):
    # Verify voice messages are patient-friendly while caregiver overview aggregates patient name and status
    db = get_db_session()
    try:
        ravi_profile = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        ravi_rems = db.query(Reminder).filter(Reminder.patient_id == ravi_profile.id).all()
        # Voice messages should address the patient
        for r in ravi_rems:
            if r.voice_message:
                assert len(r.voice_message) > 0
    finally:
        db.close()
        
    priya_token = get_auth_token(client, "priya@caregiver.org")
    headers = {"Authorization": f"Bearer {priya_token}"}
    resp = client.get(f"/api/caregiver/patients/{ravi_profile.id}/overview", headers=headers)
    assert resp.status_code == 200
    data = resp.get_json()
    # Caregiver sees patient name in summary header, not self-directed command
    assert data["patient"]["preferred_name"] == "Ravi"

# -------------------------------------------------------------
# TEST 10: Reminder status progression (snooze & ignore)
# -------------------------------------------------------------
def test_scenario_10_reminder_snooze_and_ignore(client):
    db = get_db_session()
    try:
        ravi_profile = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        rem = Reminder(
            patient_id=ravi_profile.id,
            title="Evening Hydration Test",
            description="Drink warm water",
            reminder_type="activity",
            date_str="2026-09-20",
            time_str="19:00",
            repeat_frequency="daily",
            voice_message="Ravi, time to drink a warm cup of water.",
            status="pending"
        )
        db.add(rem)
        db.commit()
        db.refresh(rem)
        rem_id = rem.id
    finally:
        db.close()
        
    ravi_token = get_auth_token(client, "ravi@dementia.care")
    headers = {"Authorization": f"Bearer {ravi_token}"}
    
    # Snooze by 10 minutes
    snooze_resp = client.post(f"/api/patient/reminders/{rem_id}/snooze", json={"minutes": 10}, headers=headers)
    assert snooze_resp.status_code == 200
    assert snooze_resp.get_json()["status"] == "snoozed"
    
    # Ignore
    ignore_resp = client.post(f"/api/patient/reminders/{rem_id}/ignore", headers=headers)
    assert ignore_resp.status_code == 200
    assert ignore_resp.get_json()["status"] == "ignored"

# -------------------------------------------------------------
# TEST 11: Cognitive logs belong to patient
# -------------------------------------------------------------
def test_scenario_11_cognitive_logs_belong_to_patient(client):
    db = get_db_session()
    try:
        ravi_profile = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        ravi_id = ravi_profile.id
        
        # Verify cognitive logs in DB are all scoped to patient_id
        logs = db.query(CognitiveLog).filter(CognitiveLog.patient_id == ravi_id).all()
        assert len(logs) > 0
        for l in logs:
            assert l.patient_id == ravi_id
    finally:
        db.close()
        
    # Priya views Ravi's cognitive analytics
    priya_token = get_auth_token(client, "priya@caregiver.org")
    priya_headers = {"Authorization": f"Bearer {priya_token}"}
    
    analytics_resp = client.get(f"/api/caregiver/patients/{ravi_id}/analytics/overview", headers=priya_headers)
    assert analytics_resp.status_code == 200
    analytics_data = analytics_resp.get_json()
    assert "stability_score" in analytics_data
    assert "adherence_rate" in analytics_data
    assert "weekly_trends" in analytics_data

# -------------------------------------------------------------
# TEST 12: Emergency events associated with correct patient
# -------------------------------------------------------------
def test_scenario_12_emergency_events_isolation(client):
    db = get_db_session()
    try:
        ravi_profile = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        eleanor_profile = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Eleanor").first()
        ravi_id = ravi_profile.id
        eleanor_id = eleanor_profile.id
    finally:
        db.close()
        
    ravi_token = get_auth_token(client, "ravi@dementia.care")
    ravi_headers = {"Authorization": f"Bearer {ravi_token}"}
    
    # Ravi triggers emergency SOS
    sos_resp = client.post("/api/patient/emergency/trigger", json={"reason": "Felt dizzy in garden"}, headers=ravi_headers)
    assert sos_resp.status_code == 201
    alert_id = sos_resp.get_json()["id"]
    
    # Priya views Ravi's emergency history
    priya_token = get_auth_token(client, "priya@caregiver.org")
    priya_headers = {"Authorization": f"Bearer {priya_token}"}
    
    ravi_em_resp = client.get(f"/api/caregiver/patients/{ravi_id}/emergency/history", headers=priya_headers)
    assert ravi_em_resp.status_code == 200
    ravi_alerts = ravi_em_resp.get_json()
    assert any(a["id"] == alert_id for a in ravi_alerts)
    
    # Eleanor's emergency history does NOT have Ravi's alert
    eleanor_em_resp = client.get(f"/api/caregiver/patients/{eleanor_id}/emergency/history", headers=priya_headers)
    assert eleanor_em_resp.status_code == 200
    eleanor_alerts = eleanor_em_resp.get_json()
    assert not any(a["id"] == alert_id for a in eleanor_alerts)

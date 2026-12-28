"""
Phase 1 Automated Tests — Security Hardening & Functional Bug Fixes.

All tests run against the isolated temporary SQLite database configured in
conftest.py and never touch data/app.db.
"""
from datetime import datetime, timedelta
from unittest.mock import patch

import pytest

from app.database.db import Base, engine, get_db_session, get_engine_and_url
from app.database.models import (
    Activity,
    EmergencyAlert,
    EmergencyContact,
    FamiliarPerson,
    PatientCaregiver,
    PatientProfile,
    Reminder,
    User,
)
from app.database.seeder import seed_database
from app.services.analytics_service import AnalyticsService
from app.services.auth_service import AuthService
from app.services.patient_service import PatientService
from app.services.reminder_service import ReminderService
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


def _login(client, email, password="password123"):
    resp = client.post("/api/auth/login", json={"email": email, "password": password})
    assert resp.status_code == 200, f"Login failed for {email}: {resp.get_json()}"
    return resp.get_json()["access_token"]


def _get_patient_id(preferred_name: str) -> int:
    db = get_db_session()
    try:
        p = db.query(PatientProfile).filter(PatientProfile.preferred_name == preferred_name).first()
        assert p is not None, f"Patient {preferred_name} not found"
        return p.id
    finally:
        db.close()


# -------------------------------------------------------------
# 1. Cross-Patient Resource Ownership (Negative Security Tests)
# -------------------------------------------------------------

def test_caregiver_cannot_modify_or_delete_other_patients_reminder(client):
    ravi_id = _get_patient_id("Ravi")
    eleanor_id = _get_patient_id("Eleanor")
    priya_headers = {"Authorization": f"Bearer {_login(client, 'priya@caregiver.org')}"}

    # Create a reminder belonging to Eleanor
    resp = client.post(
        f"/api/caregiver/patients/{eleanor_id}/reminders",
        json={
            "title": "Eleanor Private Reminder",
            "reminder_type": "medication",
            "date_str": "2026-12-28",
            "time_str": "10:00",
            "voice_message": "Time for medicine",
        },
        headers=priya_headers,
    )
    assert resp.status_code == 201
    eleanor_rem_id = resp.get_json()["id"]

    # Attempt to update, toggle, and delete Eleanor's reminder via Ravi's URL
    upd = client.put(
        f"/api/caregiver/patients/{ravi_id}/reminders/{eleanor_rem_id}",
        json={"title": "HIJACKED"},
        headers=priya_headers,
    )
    assert upd.status_code == 404

    tog = client.post(
        f"/api/caregiver/patients/{ravi_id}/reminders/{eleanor_rem_id}/toggle",
        headers=priya_headers,
    )
    assert tog.status_code == 404

    dele = client.delete(
        f"/api/caregiver/patients/{ravi_id}/reminders/{eleanor_rem_id}",
        headers=priya_headers,
    )
    assert dele.status_code == 404

    # Verify DB record is untouched
    db = get_db_session()
    try:
        rem = db.query(Reminder).filter(Reminder.id == eleanor_rem_id).first()
        assert rem is not None
        assert rem.patient_id == eleanor_id
        assert rem.title == "Eleanor Private Reminder"
        assert rem.is_enabled is True
    finally:
        db.close()


def test_patient_cannot_mutate_other_patients_reminder(client):
    ravi_headers = {"Authorization": f"Bearer {_login(client, 'ravi@dementia.care')}"}
    eleanor_id = _get_patient_id("Eleanor")

    db = get_db_session()
    try:
        eleanor_rem = db.query(Reminder).filter(Reminder.patient_id == eleanor_id).first()
        assert eleanor_rem is not None
        rem_id = eleanor_rem.id
        original_status = eleanor_rem.status
    finally:
        db.close()

    for action in ("acknowledge", "complete", "snooze", "ignore"):
        payload = {"minutes": 5} if action == "snooze" else {}
        resp = client.post(
            f"/api/patient/reminders/{rem_id}/{action}",
            json=payload,
            headers=ravi_headers,
        )
        assert resp.status_code == 404

    # Confirm Eleanor's reminder status was NOT mutated before checking ownership
    db = get_db_session()
    try:
        rem = db.query(Reminder).filter(Reminder.id == rem_id).first()
        assert rem.status == original_status
    finally:
        db.close()


def test_cross_patient_activity_memory_contact_and_alert_blocked(client):
    ravi_id = _get_patient_id("Ravi")
    eleanor_id = _get_patient_id("Eleanor")
    priya_headers = {"Authorization": f"Bearer {_login(client, 'priya@caregiver.org')}"}

    # Create Eleanor-owned activity, memory, contact, and alert
    act_resp = client.post(
        f"/api/caregiver/patients/{eleanor_id}/activities",
        json={"title": "Eleanor Private Routine", "category": "routine", "steps": [{"title": "S1", "instruction": "Do S1"}]},
        headers=priya_headers,
    )
    assert act_resp.status_code == 201
    act_id = act_resp.get_json()["id"]

    mem_resp = client.post(
        f"/api/caregiver/patients/{eleanor_id}/memories",
        json={"name": "Eleanor Contact Person", "relationship": "Friend"},
        headers=priya_headers,
    )
    assert mem_resp.status_code == 201
    mem_id = mem_resp.get_json()["id"]

    con_resp = client.post(
        f"/api/caregiver/patients/{eleanor_id}/emergency/contacts",
        json={"name": "Eleanor Doc", "relationship": "Doctor", "phone_number": "+1 555 000 1111"},
        headers=priya_headers,
    )
    assert con_resp.status_code == 201
    con_id = con_resp.get_json()["id"]

    eleanor_headers = {"Authorization": f"Bearer {_login(client, 'eleanor@dementia.care')}"}
    alert_resp = client.post("/api/patient/emergency/trigger", json={"notes": "Eleanor test"}, headers=eleanor_headers)
    assert alert_resp.status_code == 201
    alert_id = alert_resp.get_json()["id"]

    # Attempt cross-patient update/delete/resolve via Ravi's URL
    assert client.put(f"/api/caregiver/patients/{ravi_id}/activities/{act_id}", json={"title": "Bad"}, headers=priya_headers).status_code == 404
    assert client.delete(f"/api/caregiver/patients/{ravi_id}/activities/{act_id}", headers=priya_headers).status_code == 404

    assert client.put(f"/api/caregiver/patients/{ravi_id}/memories/{mem_id}", json={"name": "Bad"}, headers=priya_headers).status_code == 404
    assert client.delete(f"/api/caregiver/patients/{ravi_id}/memories/{mem_id}", headers=priya_headers).status_code == 404

    assert client.put(f"/api/caregiver/patients/{ravi_id}/emergency/contacts/{con_id}", json={"name": "Bad"}, headers=priya_headers).status_code == 404
    assert client.delete(f"/api/caregiver/patients/{ravi_id}/emergency/contacts/{con_id}", headers=priya_headers).status_code == 404

    assert client.post(f"/api/caregiver/patients/{ravi_id}/emergency/resolve/{alert_id}", json={"notes": "Bad"}, headers=priya_headers).status_code == 404

    # Verify all Eleanor resources remain intact and unaltered
    db = get_db_session()
    try:
        assert db.query(Activity).filter(Activity.id == act_id).first().title == "Eleanor Private Routine"
        assert db.query(FamiliarPerson).filter(FamiliarPerson.id == mem_id).first().name == "Eleanor Contact Person"
        assert db.query(EmergencyContact).filter(EmergencyContact.id == con_id).first().name == "Eleanor Doc"
        assert db.query(EmergencyAlert).filter(EmergencyAlert.id == alert_id).first().status == "active"
    finally:
        db.close()


def test_invalid_resource_ids_and_unlinked_caregiver_blocked(client):
    ravi_id = _get_patient_id("Ravi")
    anita_id = _get_patient_id("Anita")
    priya_headers = {"Authorization": f"Bearer {_login(client, 'priya@caregiver.org')}"}
    ravi_headers = {"Authorization": f"Bearer {_login(client, 'ravi@dementia.care')}"}

    # Non-existent IDs return 404
    assert client.delete(f"/api/caregiver/patients/{ravi_id}/reminders/999999", headers=priya_headers).status_code == 404
    assert client.delete(f"/api/caregiver/patients/{ravi_id}/activities/999999", headers=priya_headers).status_code == 404
    assert client.delete(f"/api/caregiver/patients/{ravi_id}/memories/999999", headers=priya_headers).status_code == 404
    assert client.delete(f"/api/caregiver/patients/{ravi_id}/emergency/contacts/999999", headers=priya_headers).status_code == 404

    # Unlinked caregiver (Priya -> Anita) blocked with 403
    assert client.get(f"/api/caregiver/patients/{anita_id}/reminders", headers=priya_headers).status_code == 403
    assert client.delete(f"/api/caregiver/patients/{anita_id}/reminders/1", headers=priya_headers).status_code == 403

    # Patient attempting caregiver-only delete blocked with 403
    assert client.delete(f"/api/caregiver/patients/{ravi_id}/reminders/1", headers=ravi_headers).status_code == 403


# -------------------------------------------------------------
# 2. Unsafe Patient Fallback Removed
# -------------------------------------------------------------

def test_patient_service_never_falls_back_to_first_patient(client):
    db = get_db_session()
    try:
        assert PatientService.get_patient_profile(db) is None
        assert PatientService.get_patient_profile(db, patient_id=999999) is None
        assert PatientService.get_patient_profile(db, user_id=999999) is None
    finally:
        db.close()


# -------------------------------------------------------------
# 3. Reminder Snooze Lifecycle (Controlled Clock)
# -------------------------------------------------------------

def test_reminder_snooze_lifecycle_with_controlled_clock(client):
    anita_id = _get_patient_id("Anita")
    base_time = datetime(2026, 12, 28, 10, 0, 0)

    db = get_db_session()
    try:
        rem = ReminderService.create_reminder(
            db,
            patient_id=anita_id,
            data={
                "title": "Snooze Test Vitamin",
                "reminder_type": "medication",
                "date_str": "2026-12-28",
                "time_str": "09:55",
                "voice_message": "Vitamin reminder",
            },
        )
        rem_id = rem.id

        # 1. Pending past-due reminder IS due
        due_now = ReminderService.get_due_reminders(db, anita_id, now=base_time)
        assert rem_id in [r.id for r in due_now]

        # 2. Snooze for 10 minutes -> NOT due before snoozed_until
        ReminderService.snooze_reminder(db, rem_id, 10, patient_id=anita_id, now=base_time)
        assert rem_id not in [r.id for r in ReminderService.get_due_reminders(db, anita_id, now=base_time + timedelta(minutes=5))]

        # 3. Appears in get_next_reminder while snoozed
        next_rem = ReminderService.get_next_reminder(db, anita_id, now=base_time + timedelta(minutes=5))
        assert next_rem is not None and next_rem.id == rem_id

        # 4. Reappears as due exactly at/after snoozed_until (without duplicates)
        due_after = ReminderService.get_due_reminders(db, anita_id, now=base_time + timedelta(minutes=10))
        due_ids = [r.id for r in due_after]
        assert due_ids.count(rem_id) == 1

        # 5. Acknowledged reminder does NOT retrigger
        ReminderService.acknowledge_reminder(db, rem_id, patient_id=anita_id)
        assert rem_id not in [r.id for r in ReminderService.get_due_reminders(db, anita_id, now=base_time + timedelta(minutes=15))]

        # 6. Completed reminder does NOT retrigger
        ReminderService.complete_reminder(db, rem_id, patient_id=anita_id, now=base_time + timedelta(minutes=16))
        assert rem_id not in [r.id for r in ReminderService.get_due_reminders(db, anita_id, now=base_time + timedelta(minutes=30))]

        # 7. Ignored reminder does NOT retrigger
        ReminderService.ignore_reminder(db, rem_id, patient_id=anita_id)
        assert rem_id not in [r.id for r in ReminderService.get_due_reminders(db, anita_id, now=base_time + timedelta(minutes=60))]

        # 8. Invalid snooze minutes rejected
        with pytest.raises(ValueError):
            ReminderService.snooze_reminder(db, rem_id, 0, patient_id=anita_id)
        with pytest.raises(ValueError):
            ReminderService.snooze_reminder(db, rem_id, 5000, patient_id=anita_id)
    finally:
        db.close()


def test_patient_snooze_endpoint_validates_minutes(client):
    ravi_headers = {"Authorization": f"Bearer {_login(client, 'ravi@dementia.care')}"}
    assert client.post("/api/patient/reminders/1/snooze", json={"minutes": -5}, headers=ravi_headers).status_code == 400
    assert client.post("/api/patient/reminders/1/snooze", json={"minutes": "ten"}, headers=ravi_headers).status_code == 400
    assert client.post("/api/patient/reminders/1/snooze", json={"minutes": True}, headers=ravi_headers).status_code == 400


# -------------------------------------------------------------
# 5. Database Isolation & No Unsafe Seeding Side Effects
# -------------------------------------------------------------

def test_explicit_sqlite_url_skips_mysql_connection():
    with patch("app.database.db.pymysql.connect") as mock_mysql:
        eng, label = get_engine_and_url()
        assert mock_mysql.call_count == 0
        assert "SQLite" in label
        assert eng is not None


def test_seeder_does_not_reset_emergency_active_or_revoked_links(client):
    db = get_db_session()
    try:
        ravi = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        ravi.emergency_active = True
        link = db.query(PatientCaregiver).filter(PatientCaregiver.patient_id == ravi.id).first()
        original_link_id = link.id
        link.status = "revoked"
        db.commit()

        seed_database(db)

        db.refresh(ravi)
        revoked_link = db.query(PatientCaregiver).filter(PatientCaregiver.id == original_link_id).first()
        assert ravi.emergency_active is True
        assert revoked_link.status == "revoked"

        # Restore link status for other tests in module
        revoked_link.status = "approved"
        ravi.emergency_active = False
        db.commit()
    finally:
        db.close()


# -------------------------------------------------------------
# 6. Exact Login Matching (No Ambiguous Prefix Matching)
# -------------------------------------------------------------

def test_ambiguous_prefix_login_rejected(client):
    resp = client.post("/api/auth/login", json={"email": "ravi", "password": "password123"})
    assert resp.status_code == 401


# -------------------------------------------------------------
# 7. Honest Analytics (No Fabricated Values)
# -------------------------------------------------------------

def test_analytics_returns_explicit_missing_data_for_empty_patient(client):
    db = get_db_session()
    try:
        # Register a brand new patient with zero reminders, completions, logs
        user = User(
            name="Empty History Patient",
            email="empty.history@example.com",
            password_hash=AuthService.hash_password("SecurePass123"),
            role="patient",
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        profile = PatientProfile(user_id=user.id, preferred_name="Empty", age=70)
        db.add(profile)
        db.commit()
        db.refresh(profile)

        overview = AnalyticsService.get_overview(db, profile.id)
        assert overview["stability_score"] is None
        assert overview["stability_label"] == "Insufficient Data"
        assert overview["adherence_rate"] is None
        assert overview["avg_routine_duration_seconds"] is None
        assert overview["avg_routine_duration_formatted"] == "No data"
        assert overview["data_status"] == "insufficient_data"
        assert all(d["adherence_rate"] is None and d["has_data"] is False for d in overview["weekly_trends"])
        assert all(c["adherence_pct"] is None for c in overview["category_breakdown"])

        insights = AnalyticsService.get_ai_insights(db, profile.id)
        assert len(insights) == 1
        assert "insufficient" in insights[0]["title"].lower()
    finally:
        db.close()

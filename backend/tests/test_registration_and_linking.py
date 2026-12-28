import pytest
import os
import sys

# Ensure backend root is on Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.database.db import get_db_session, Base, engine
from app.database.models import (
    User, PatientProfile, CaregiverProfile, PatientCaregiver, EmergencyContact
)
from app.database.seeder import seed_database
from app.database.migrations import apply_database_migrations
from app.services.auth_service import AuthService
from main import app

TEST_EMAILS = [
    "martha.patient@example.com",
    "david.caregiver@example.com",
    "sarah.cg@example.com",
    "mismatch@example.com",
    "shortpw@example.com",
    "hacker@example.com"
]

def cleanup_test_accounts():
    db = get_db_session()
    try:
        test_users = db.query(User).filter(User.email.in_(TEST_EMAILS)).all()
        for u in test_users:
            db.delete(u)
        db.commit()
    except Exception:
        pass
    finally:
        db.close()

@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    Base.metadata.create_all(bind=engine)
    apply_database_migrations(engine)
    cleanup_test_accounts()
    db = get_db_session()
    try:
        seed_database(db)
    finally:
        db.close()
    
    with app.test_client() as test_client:
        yield test_client

    cleanup_test_accounts()

# -------------------------------------------------------------
# 1. NEW PATIENT REGISTRATION
# -------------------------------------------------------------
def test_patient_registration_success(client):
    payload = {
        "name": "Martha Stewart",
        "email": "martha.patient@example.com",
        "password": "SecurePassword123",
        "confirm_password": "SecurePassword123",
        "role": "patient",
        "preferred_name": "Martha",
        "date_of_birth": "1948-08-03",
        "gender": "Female",
        "phone": "+1 (555) 234-5678",
        "home_address": "88 Lily Pond Lane",
        "emergency_contact_name": "Alexis Stewart",
        "emergency_contact_phone": "+1 (555) 987-1234",
        "emergency_contact_relationship": "Daughter"
    }

    resp = client.post("/api/auth/register", json=payload)
    assert resp.status_code == 201, f"Failed registration: {resp.get_json()}"
    data = resp.get_json()

    assert "access_token" in data
    assert data["role"] == "patient"
    assert data["user"]["email"] == "martha.patient@example.com"
    assert data["patient_profile"]["preferred_name"] == "Martha"
    assert data["patient_profile"]["date_of_birth"] == "1948-08-03"

    # Verify emergency contact was created
    db = get_db_session()
    try:
        user = db.query(User).filter(User.email == "martha.patient@example.com").first()
        assert user is not None
        # Verify password is not plaintext
        assert user.password_hash != "SecurePassword123"
        assert AuthService.verify_password("SecurePassword123", user.password_hash)

        # Check emergency contact
        pat_profile = user.patient_profile
        assert pat_profile is not None
        em_contact = db.query(EmergencyContact).filter(EmergencyContact.patient_id == pat_profile.id).first()
        assert em_contact is not None
        assert em_contact.name == "Alexis Stewart"
        assert em_contact.phone_number == "+1 (555) 987-1234"
    finally:
        db.close()

# -------------------------------------------------------------
# 2. DUPLICATE EMAIL REJECTION
# -------------------------------------------------------------
def test_duplicate_email_rejected(client):
    payload = {
        "name": "Duplicate Martha",
        "email": "martha.patient@example.com",
        "password": "AnotherPassword123",
        "confirm_password": "AnotherPassword123",
        "role": "patient"
    }
    resp = client.post("/api/auth/register", json=payload)
    assert resp.status_code == 400
    assert "already exists" in resp.get_json()["detail"].lower()

# -------------------------------------------------------------
# 3. PASSWORD MISMATCH & VALIDATION
# -------------------------------------------------------------
def test_password_mismatch_rejected(client):
    payload = {
        "name": "Mismatch User",
        "email": "mismatch@example.com",
        "password": "Password123",
        "confirm_password": "DifferentPassword123",
        "role": "patient"
    }
    resp = client.post("/api/auth/register", json=payload)
    assert resp.status_code == 400
    assert "match" in resp.get_json()["detail"].lower()

def test_short_password_rejected(client):
    payload = {
        "name": "Short Password",
        "email": "shortpw@example.com",
        "password": "123",
        "confirm_password": "123",
        "role": "patient"
    }
    resp = client.post("/api/auth/register", json=payload)
    assert resp.status_code == 400
    assert "at least 6 characters" in resp.get_json()["detail"].lower()

# -------------------------------------------------------------
# 4. PRIVILEGE ESCALATION / INVALID ROLE PREVENTION
# -------------------------------------------------------------
def test_invalid_role_escalation_rejected(client):
    payload = {
        "name": "Hacker Admin",
        "email": "hacker@example.com",
        "password": "Password123",
        "confirm_password": "Password123",
        "role": "administrator"
    }
    resp = client.post("/api/auth/register", json=payload)
    assert resp.status_code == 400
    assert "role" in resp.get_json()["detail"].lower()

# -------------------------------------------------------------
# 5. NEW CAREGIVER REGISTRATION (WITHOUT INITIAL LINK)
# -------------------------------------------------------------
def test_caregiver_registration_unlinked_success(client):
    payload = {
        "name": "David Clark",
        "email": "david.caregiver@example.com",
        "password": "CaregiverPass123",
        "confirm_password": "CaregiverPass123",
        "role": "caregiver",
        "phone": "+1 (555) 777-8888",
        "address": "456 Oak Hospital Drive"
    }
    resp = client.post("/api/auth/register", json=payload)
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["role"] == "caregiver"
    assert data["user"]["email"] == "david.caregiver@example.com"
    assert data["caregiver_profile"]["address"] == "456 Oak Hospital Drive"

    token = data["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Caregiver has 0 linked patients
    p_resp = client.get("/api/caregiver/patients", headers=headers)
    assert p_resp.status_code == 200
    assert len(p_resp.get_json()) == 0

# -------------------------------------------------------------
# 6. CAREGIVER REGISTRATION WITH LINKING REQUEST (PENDING APPROVAL)
# -------------------------------------------------------------
def test_caregiver_registration_with_linking_request(client):
    payload = {
        "name": "Sarah Connor",
        "email": "sarah.cg@example.com",
        "password": "CaregiverPass123",
        "confirm_password": "CaregiverPass123",
        "role": "caregiver",
        "phone": "+1 (555) 123-4567",
        "relationship_type": "Primary Nurse",
        "link_patient_identifier": "martha.patient@example.com"
    }
    resp = client.post("/api/auth/register", json=payload)
    assert resp.status_code == 201
    data = resp.get_json()
    assert data["link_info"]["status"] == "pending"

    token = data["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # IMPORTANT: Access to Martha's patient overview must be FORBIDDEN because link is PENDING
    db = get_db_session()
    try:
        martha_user = db.query(User).filter(User.email == "martha.patient@example.com").first()
        martha_id = martha_user.patient_profile.id
    finally:
        db.close()

    # Sarah Connor should NOT see Martha in active approved patients
    patients_resp = client.get("/api/caregiver/patients", headers=headers)
    assert patients_resp.status_code == 200
    active_ids = [p["patient_id"] for p in patients_resp.get_json()]
    assert martha_id not in active_ids

    # Direct access to Martha's overview must be BLOCKED with 403 Forbidden
    overview_resp = client.get(f"/api/caregiver/patients/{martha_id}/overview", headers=headers)
    assert overview_resp.status_code == 403

# -------------------------------------------------------------
# 7. PATIENT REVIEWS & APPROVES CAREGIVER LINK REQUEST
# -------------------------------------------------------------
def test_patient_review_and_approve_caregiver_link(client):
    # Log in as Martha (Patient)
    login_resp = client.post("/api/auth/login", json={"email": "martha.patient@example.com", "password": "SecurePassword123"})
    assert login_resp.status_code == 200
    martha_token = login_resp.get_json()["access_token"]
    martha_headers = {"Authorization": f"Bearer {martha_token}"}

    # Get Martha's caregiver requests
    cg_reqs_resp = client.get("/api/patient/caregivers", headers=martha_headers)
    assert cg_reqs_resp.status_code == 200
    reqs = cg_reqs_resp.get_json()
    assert len(reqs) >= 1
    sarah_req = next((r for r in reqs if r["caregiver_email"] == "sarah.cg@example.com"), None)
    assert sarah_req is not None
    assert sarah_req["status"] == "pending"

    link_id = sarah_req["id"]

    # Martha APPROVES Sarah's request
    approve_resp = client.post(f"/api/patient/caregivers/{link_id}/respond", json={"action": "approve"}, headers=martha_headers)
    assert approve_resp.status_code == 200
    assert approve_resp.get_json()["link"]["status"] == "approved"

    # Now Sarah Connor logs in and SHOULD have access to Martha
    sarah_login = client.post("/api/auth/login", json={"email": "sarah.cg@example.com", "password": "CaregiverPass123"})
    sarah_token = sarah_login.get_json()["access_token"]
    sarah_headers = {"Authorization": f"Bearer {sarah_token}"}

    # Check that Martha now appears in Sarah's active patients
    sarah_patients = client.get("/api/caregiver/patients", headers=sarah_headers).get_json()
    sarah_patient_ids = [p["patient_id"] for p in sarah_patients]

    db = get_db_session()
    try:
        martha = db.query(User).filter(User.email == "martha.patient@example.com").first().patient_profile
        martha_id = martha.id
    finally:
        db.close()

    assert martha_id in sarah_patient_ids

    # Check Sarah CAN NOW access Martha's overview
    overview_resp = client.get(f"/api/caregiver/patients/{martha_id}/overview", headers=sarah_headers)
    assert overview_resp.status_code == 200
    assert overview_resp.get_json()["patient"]["preferred_name"] == "Martha"

# -------------------------------------------------------------
# 8. PATIENT REVOKES CAREGIVER ACCESS
# -------------------------------------------------------------
def test_patient_revokes_caregiver_access(client):
    # Log in as Martha
    login_resp = client.post("/api/auth/login", json={"email": "martha.patient@example.com", "password": "SecurePassword123"})
    martha_token = login_resp.get_json()["access_token"]
    martha_headers = {"Authorization": f"Bearer {martha_token}"}

    reqs = client.get("/api/patient/caregivers", headers=martha_headers).get_json()
    sarah_req = next(r for r in reqs if r["caregiver_email"] == "sarah.cg@example.com")
    link_id = sarah_req["id"]

    # Revoke access
    revoke_resp = client.post(f"/api/patient/caregivers/{link_id}/revoke", headers=martha_headers)
    assert revoke_resp.status_code == 200
    assert revoke_resp.get_json()["link"]["status"] == "revoked"

    # Sarah Connor can no longer access Martha
    sarah_login = client.post("/api/auth/login", json={"email": "sarah.cg@example.com", "password": "CaregiverPass123"})
    sarah_token = sarah_login.get_json()["access_token"]
    sarah_headers = {"Authorization": f"Bearer {sarah_token}"}

    db = get_db_session()
    try:
        martha_id = db.query(User).filter(User.email == "martha.patient@example.com").first().patient_profile.id
    finally:
        db.close()

    forbidden_resp = client.get(f"/api/caregiver/patients/{martha_id}/overview", headers=sarah_headers)
    assert forbidden_resp.status_code == 403

# -------------------------------------------------------------
# 9. EXISTING ACCOUNTS STILL FUNCTION
# -------------------------------------------------------------
def test_existing_accounts_still_function(client):
    # Ravi (Patient)
    ravi_login = client.post("/api/auth/login", json={"email": "ravi@dementia.care", "password": "password123"})
    assert ravi_login.status_code == 200
    assert ravi_login.get_json()["role"] == "patient"

    # Priya (Caregiver)
    priya_login = client.post("/api/auth/login", json={"email": "priya@caregiver.org", "password": "password123"})
    assert priya_login.status_code == 200
    assert priya_login.get_json()["role"] == "caregiver"

    priya_token = priya_login.get_json()["access_token"]
    priya_headers = {"Authorization": f"Bearer {priya_token}"}
    pts = client.get("/api/caregiver/patients", headers=priya_headers).get_json()
    pt_names = [p["preferred_name"] for p in pts]
    assert "Ravi" in pt_names
    assert "Eleanor" in pt_names

# -------------------------------------------------------------
# 10. UNLINKED CAREGIVER CANNOT ACCESS UNLINKED PATIENT
# -------------------------------------------------------------
def test_unlinked_caregiver_cannot_access_unlinked_patient(client):
    # Priya is NOT linked to Anita
    priya_login = client.post("/api/auth/login", json={"email": "priya@caregiver.org", "password": "password123"})
    priya_token = priya_login.get_json()["access_token"]
    priya_headers = {"Authorization": f"Bearer {priya_token}"}

    db = get_db_session()
    try:
        anita_id = db.query(User).filter(User.email == "anita@dementia.care").first().patient_profile.id
    finally:
        db.close()

    resp = client.get(f"/api/caregiver/patients/{anita_id}/overview", headers=priya_headers)
    assert resp.status_code == 403

# -------------------------------------------------------------
# 11. PATIENT CANNOT ACCESS CAREGIVER ROUTES
# -------------------------------------------------------------
def test_patient_cannot_access_caregiver_routes(client):
    martha_login = client.post("/api/auth/login", json={"email": "martha.patient@example.com", "password": "SecurePassword123"})
    martha_token = martha_login.get_json()["access_token"]
    martha_headers = {"Authorization": f"Bearer {martha_token}"}

    resp = client.get("/api/caregiver/patients", headers=martha_headers)
    assert resp.status_code == 403

# -------------------------------------------------------------
# 12. UNAUTHENTICATED REQUESTS REJECTED
# -------------------------------------------------------------
def test_unauthenticated_requests_rejected(client):
    resp = client.get("/api/patient/dashboard")
    assert resp.status_code == 401
    resp2 = client.get("/api/caregiver/patients")
    assert resp2.status_code == 401

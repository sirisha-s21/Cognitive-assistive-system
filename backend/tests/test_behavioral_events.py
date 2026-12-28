"""Phase 3 tests for patient-scoped behavioral event collection and transition deduplication."""
from datetime import datetime, timedelta

import pytest

from app.database.db import Base, engine, get_db_session
from app.database.models import (
    Activity,
    ActivityCompletion,
    EmergencyAlert,
    PatientProfile,
    Reminder,
    ReminderEvent,
    User,
    VoiceInteractionEvent,
)
from app.database.seeder import seed_database
from app.ml.behavioral.event_collector import collect_patient_events
from app.ml.behavioral.event_normalizer import normalize_patient_events
from app.services.activity_service import ActivityService
from app.services.auth_service import AuthService
from app.services.behavioral_feature_service import BehavioralFeatureService
from app.services.reminder_service import ReminderService
from app.services.voice_ml_service import VoiceMLService


def _setup_patients():
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    seed_database(db)
    return db


def test_event_collection_patient_isolation_and_empty_history():
    db = _setup_patients()
    try:
        ravi = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        eleanor = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Eleanor").first()
        anita = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Anita").first()

        # Create a reminder and event strictly for Eleanor
        rem_e = ReminderService.create_reminder(
            db,
            patient_id=eleanor.id,
            data={
                "title": "Eleanor Isolated Event",
                "reminder_type": "medication",
                "date_str": "2026-12-20",
                "time_str": "09:00",
                "voice_message": "Med",
            },
        )
        ReminderService.acknowledge_reminder(db, rem_e.id, patient_id=eleanor.id, now=datetime(2026, 12, 20, 9, 5))
        ReminderService.complete_reminder(db, rem_e.id, patient_id=eleanor.id, now=datetime(2026, 12, 20, 9, 10))

        # Collect for Ravi -> must NOT include Eleanor's reminder or events
        raw_ravi = collect_patient_events(db, patient_id=ravi.id, as_of=datetime(2026, 12, 28, 12, 0))
        assert all(r.patient_id == ravi.id for r in raw_ravi.reminders)
        assert all(ev.patient_id == ravi.id for ev in raw_ravi.reminder_events)
        assert rem_e.id not in [r.id for r in raw_ravi.reminders]

        # Collect for Anita (empty history) -> empty lists without error
        raw_anita = collect_patient_events(db, patient_id=anita.id, as_of=datetime(2026, 12, 28, 12, 0))
        assert raw_anita.reminders == []
        assert raw_anita.activity_completions == []
        assert raw_anita.emergency_alerts == []

        # Missing/None/invalid patient_id fails closed
        with pytest.raises(PermissionError):
            collect_patient_events(db, patient_id=None)
        with pytest.raises(PermissionError):
            collect_patient_events(db, patient_id=999999)
    finally:
        db.close()


def test_caregiver_authorization_enforced_on_behavioral_features():
    db = _setup_patients()
    try:
        priya_user = db.query(User).filter(User.email == "priya@caregiver.org").first()
        ravi = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        anita = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Anita").first()

        # Priya IS approved for Ravi
        res = BehavioralFeatureService.get_patient_features(db, priya_user, ravi.id, window_days=7)
        assert res["patient_id"] == ravi.id
        assert len(res["daily_features"]) == 7

        # Priya is NOT linked to Anita -> PermissionError
        with pytest.raises(PermissionError):
            BehavioralFeatureService.get_patient_features(db, priya_user, anita.id, window_days=7)
    finally:
        db.close()


def test_reminder_transitions_logged_and_not_double_counted():
    db = _setup_patients()
    try:
        user = User(
            name="Transition Test Patient",
            email="trans.p3@example.com",
            password_hash=AuthService.hash_password("Pass1234"),
            role="patient",
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        pat = PatientProfile(user_id=user.id, preferred_name="TransPat", age=70)
        db.add(pat)
        db.commit()
        db.refresh(pat)

        rem = ReminderService.create_reminder(
            db,
            patient_id=pat.id,
            data={
                "title": "Single Med Multi-Transition",
                "reminder_type": "medication",
                "date_str": "2026-12-21",
                "time_str": "08:00",
                "voice_message": "Take med",
            },
            now=datetime(2026, 12, 21, 7, 50),
        )
        ReminderService.snooze_reminder(db, rem.id, 10, patient_id=pat.id, now=datetime(2026, 12, 21, 8, 2))
        ReminderService.snooze_reminder(db, rem.id, 10, patient_id=pat.id, now=datetime(2026, 12, 21, 8, 12))
        ReminderService.acknowledge_reminder(db, rem.id, patient_id=pat.id, now=datetime(2026, 12, 21, 8, 15))
        ReminderService.complete_reminder(db, rem.id, patient_id=pat.id, now=datetime(2026, 12, 21, 8, 25))

        raw = collect_patient_events(db, pat.id, as_of=datetime(2026, 12, 21, 23, 59))
        assert len(raw.reminder_events) == 5  # created + 2 snoozes + ack + complete
        norm = normalize_patient_events(raw)
        # Only 1 normalized reminder record despite 5 lifecycle events
        assert len(norm.reminders) == 1
        nr = norm.reminders[0]
        assert nr.effective_status == "completed"
        assert nr.snooze_count == 2
        assert nr.ack_delay_seconds == 15 * 60
        assert nr.completion_delay_seconds == 25 * 60
    finally:
        db.close()


def test_voice_interaction_metadata_stores_no_raw_transcripts():
    db = _setup_patients()
    try:
        ravi = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first()
        secret_query = "When should I take my private_token_abc_999 tablets?"
        VoiceMLService.process_query(secret_query, db, ravi.id)

        events = db.query(VoiceInteractionEvent).filter(VoiceInteractionEvent.patient_id == ravi.id).all()
        assert len(events) >= 1
        ev = events[-1]
        assert ev.predicted_intent == "MEDICATION"
        assert not hasattr(ev, "transcript")
        assert not hasattr(ev, "audio")
        assert "private_token_abc_999" not in str(ev.to_dict())
    finally:
        db.close()

"""Phase 3 tests for daily/weekly/rolling features, baselines, data quality, temporal leakage, and API isolation."""
from datetime import date, datetime, timedelta

from app.database.db import Base, engine, get_db_session
from app.database.models import (
    Activity,
    ActivityCompletion,
    EmergencyAlert,
    PatientProfile,
    Reminder,
    ReminderEvent,
    User,
)
from app.database.seeder import seed_database
from app.ml.behavioral.baseline import compute_patient_baseline
from app.ml.behavioral.daily_features import build_daily_features
from app.ml.behavioral.feature_extractor import BehavioralFeaturePipeline
from app.services.auth_service import AuthService
from app.services.reminder_service import ReminderService
from main import app


def _create_isolated_patient(db, email: str, name: str) -> PatientProfile:
    u = User(
        name=name,
        email=email,
        password_hash=AuthService.hash_password("SecurePass123"),
        role="patient",
    )
    db.add(u)
    db.commit()
    db.refresh(u)
    p = PatientProfile(user_id=u.id, preferred_name=name.split()[0], age=74)
    db.add(p)
    db.commit()
    db.refresh(p)
    return p


def test_reminder_daily_features_and_upcoming_not_missed():
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _create_isolated_patient(db, "rem.feat@example.com", "Rem Feature")

        # Day 1 (2026-12-20): 2 reminders: 1 completed (10m delay), 1 ignored
        r1 = ReminderService.create_reminder(
            db, pat.id,
            {"title": "M1", "reminder_type": "medication", "date_str": "2026-12-20", "time_str": "08:00", "voice_message": "m1"},
        )
        ReminderService.acknowledge_reminder(db, r1.id, pat.id, now=datetime(2026, 12, 20, 8, 5))
        ReminderService.complete_reminder(db, r1.id, pat.id, now=datetime(2026, 12, 20, 8, 10))

        r2 = ReminderService.create_reminder(
            db, pat.id,
            {"title": "M2", "reminder_type": "meal", "date_str": "2026-12-20", "time_str": "12:00", "voice_message": "m2"},
        )
        ReminderService.ignore_reminder(db, r2.id, pat.id, now=datetime(2026, 12, 20, 12, 30))

        # Day 2 (2026-12-21): 1 past-due pending at 08:00 AND 1 upcoming pending at 18:00
        # Cutoff is 2026-12-21 10:00 -> upcoming 18:00 must NOT be counted as scheduled or missed!
        ReminderService.create_reminder(
            db, pat.id,
            {"title": "M3", "reminder_type": "medication", "date_str": "2026-12-21", "time_str": "08:00", "voice_message": "m3"},
        )
        ReminderService.create_reminder(
            db, pat.id,
            {"title": "M4 Future", "reminder_type": "medication", "date_str": "2026-12-21", "time_str": "18:00", "voice_message": "m4"},
        )

        out = BehavioralFeaturePipeline.run_for_patient(
            db, pat.id, window_days=2, end_date=date(2026, 12, 21), as_of=datetime(2026, 12, 21, 10, 0)
        )
        d1, d2 = out["daily_features"]

        assert d1["date_str"] == "2026-12-20"
        assert d1["scheduled_reminders"] == 2
        assert d1["completed_reminders"] == 1
        assert d1["ignored_reminders"] == 1
        assert d1["missed_reminders"] == 1
        assert d1["reminder_completion_rate"] == 0.5
        assert d1["reminder_acknowledgement_rate"] == 0.5
        assert d1["medication_completion_rate"] == 1.0
        assert d1["meal_completion_rate"] == 0.0
        assert d1["average_ack_delay_seconds"] == 300.0
        assert d1["average_completion_delay_seconds"] == 600.0

        assert d2["date_str"] == "2026-12-21"
        assert d2["scheduled_reminders"] == 1  # M4 Future excluded
        assert d2["missed_reminders"] == 1       # M3 past-due pending counted, M4 excluded
        assert d2["reminder_completion_rate"] == 0.0
    finally:
        db.close()


def test_temporal_leakage_prevention_and_causal_rolling_and_weekly_partial_flags():
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _create_isolated_patient(db, "leak.p3@example.com", "Leak Guard")

        # Seed 10 days (2026-12-07 Mon .. 2026-12-16 Wed)
        # Days 1..8 all completed (100%); Day 9..10 ignored (0%)
        start = date(2026, 12, 7)
        for offset in range(10):
            d = start + timedelta(days=offset)
            rem = ReminderService.create_reminder(
                db, pat.id,
                {"title": f"Med {offset}", "reminder_type": "medication", "date_str": d.isoformat(), "time_str": "09:00", "voice_message": "m"},
            )
            if offset < 8:
                ReminderService.complete_reminder(db, rem.id, pat.id, now=datetime.combine(d, datetime.min.time()) + timedelta(hours=9, minutes=5))
            else:
                ReminderService.ignore_reminder(db, rem.id, pat.id, now=datetime.combine(d, datetime.min.time()) + timedelta(hours=10))

        # Run as_of Dec 14 (day 8): Dec 15-16 future ignored records MUST NOT leak into rolling/baseline
        res_early = BehavioralFeaturePipeline.run_for_patient(
            db, pat.id, window_days=8, end_date=date(2026, 12, 14), as_of=datetime(2026, 12, 14, 23, 59)
        )
        assert res_early["baseline"]["median_daily_reminder_completion_rate"] == 1.0
        assert res_early["daily_features"][-1]["rolling_7d_reminder_completion_rate"] == 1.0

        # Run full 10 days up to Dec 16
        res_full = BehavioralFeaturePipeline.run_for_patient(
            db, pat.id, window_days=10, end_date=date(2026, 12, 16), as_of=datetime(2026, 12, 16, 23, 59)
        )
        # Earlier days (Dec 7..14) must remain untouched by Dec 15-16 drops
        dec14_row = next(r for r in res_full["daily_features"] if r["date_str"] == "2026-12-14")
        assert dec14_row["rolling_7d_reminder_completion_rate"] == 1.0
        assert dec14_row["prior_30d_median_completion_rate"] == 1.0

        # Weekly ISO Monday-Sunday grouping + partial week marking
        weeks = res_full["weekly_features"]
        assert len(weeks) == 2
        assert weeks[0]["week_start"] == "2026-12-07"
        assert weeks[0]["is_partial_week"] is False
        assert weeks[0]["weekly_reminder_completion_rate"] == 1.0
        assert weeks[1]["week_start"] == "2026-12-14"
        assert weeks[1]["calendar_days_in_window"] == 3
        assert weeks[1]["is_partial_week"] is True
        assert round(weeks[1]["weekly_reminder_completion_rate"], 4) == round(1 / 3, 4)
    finally:
        db.close()


def test_baseline_insufficient_limited_ready_and_zero_vs_missing():
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        # 1. Empty patient -> insufficient_data, medians None
        p_empty = _create_isolated_patient(db, "base.empty@example.com", "Base Empty")
        res_empty = BehavioralFeaturePipeline.run_for_patient(
            db, p_empty.id, window_days=14, end_date=date(2026, 12, 20), as_of=datetime(2026, 12, 20, 23, 59)
        )
        assert res_empty["baseline"]["baseline_status"] == "insufficient_data"
        assert res_empty["baseline"]["median_daily_reminder_completion_rate"] is None
        assert res_empty["data_quality"]["quality_status"] == "no_data"

        # 2. Sparse patient (3 days) -> limited_data (< 7 min_history_days)
        p_sparse = _create_isolated_patient(db, "base.sparse@example.com", "Base Sparse")
        for off in range(3):
            d = date(2026, 12, 18) + timedelta(days=off)
            rem = ReminderService.create_reminder(
                db, p_sparse.id,
                {"title": "S", "reminder_type": "medication", "date_str": d.isoformat(), "time_str": "09:00", "voice_message": "m"},
            )
            if off == 0:
                # Zero activity day WITH scheduled reminder (distinguished from unscheduled missing days)
                ReminderService.ignore_reminder(db, rem.id, p_sparse.id, now=datetime.combine(d, datetime.min.time()) + timedelta(hours=10))
            else:
                ReminderService.complete_reminder(db, rem.id, p_sparse.id, now=datetime.combine(d, datetime.min.time()) + timedelta(hours=9, minutes=5))

        res_sparse = BehavioralFeaturePipeline.run_for_patient(
            db, p_sparse.id, window_days=14, end_date=date(2026, 12, 20), as_of=datetime(2026, 12, 20, 23, 59)
        )
        assert res_sparse["baseline"]["baseline_status"] == "limited_data"
        assert res_sparse["baseline"]["available_reminder_days"] == 3
        assert res_sparse["baseline"]["zero_activity_days_with_schedule"] == 1
        # Unscheduled days have reminder_completion_rate=None (not 0)
        unscheduled = [r for r in res_sparse["daily_features"] if not r["has_reminder_data"]]
        assert len(unscheduled) == 11
        assert all(r["reminder_completion_rate"] is None for r in unscheduled)
    finally:
        db.close()


def test_data_quality_detects_duplicates_invalid_ts_negative_duration_and_bad_status():
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _create_isolated_patient(db, "dq.p3@example.com", "DQ Patient")

        # Invalid scheduled timestamp + unknown category + weird status
        r_bad = Reminder(
            patient_id=pat.id,
            title="Corrupt Reminder",
            reminder_type="unknown_cat",
            date_str="not-a-date",
            time_str="99:99",
            voice_message="bad",
            status="weird_status",
        )
        db.add(r_bad)

        # Valid reminder with duplicate transition events & completion before scheduled
        r_early = Reminder(
            patient_id=pat.id,
            title="Early Completion",
            reminder_type="medication",
            date_str="2026-12-20",
            time_str="10:00",
            voice_message="med",
            status="completed",
            completed_at=datetime(2026, 12, 20, 9, 45),
        )
        db.add(r_early)
        db.flush()

        ts = datetime(2026, 12, 20, 9, 45)
        # Duplicate identical events + duplicate status transition
        db.add(ReminderEvent(reminder_id=r_early.id, patient_id=pat.id, event_type="acknowledged", previous_status="pending", new_status="acknowledged", event_timestamp=datetime(2026, 12, 20, 9, 40)))
        db.add(ReminderEvent(reminder_id=r_early.id, patient_id=pat.id, event_type="acknowledged", previous_status="pending", new_status="acknowledged", event_timestamp=datetime(2026, 12, 20, 9, 40)))
        db.add(ReminderEvent(reminder_id=r_early.id, patient_id=pat.id, event_type="completed", previous_status="acknowledged", new_status="completed", event_timestamp=ts))

        # Activity with negative duration & missing completed_at
        act = Activity(patient_id=pat.id, title="Tea", category="routine")
        db.add(act)
        db.flush()
        db.add(ActivityCompletion(activity_id=act.id, completed_at=datetime(2026, 12, 20, 11, 0), duration_seconds=-45))
        ac_null = ActivityCompletion(activity_id=act.id, completed_at=datetime(2026, 12, 20, 11, 5), duration_seconds=120)
        db.add(ac_null)
        db.flush()
        # Explicitly store NULL (bypassing SQLAlchemy column insert default=datetime.now)
        db.query(ActivityCompletion).filter(ActivityCompletion.id == ac_null.id).update(
            {ActivityCompletion.completed_at: None}, synchronize_session="fetch"
        )
        db.commit()

        res = BehavioralFeaturePipeline.run_for_patient(
            db, pat.id, window_days=7, end_date=date(2026, 12, 20), as_of=datetime(2026, 12, 20, 23, 59)
        )
        cats = res["data_quality"]["issue_summary"]["by_category"]
        assert cats.get("invalid_timestamp", 0) >= 1
        assert cats.get("missing_or_invalid_category", 0) >= 1
        assert cats.get("inconsistent_status", 0) >= 1
        assert cats.get("duplicate_event_record", 0) >= 1
        assert cats.get("completion_before_scheduled", 0) >= 1
        assert cats.get("negative_duration", 0) >= 1
        assert cats.get("missing_timestamp", 0) >= 1
        assert res["data_quality"]["quality_status"] == "insufficient_history"
        res_min1 = BehavioralFeaturePipeline.run_for_patient(
            db,
            pat.id,
            window_days=7,
            end_date=date(2026, 12, 20),
            as_of=datetime(2026, 12, 20, 23, 59),
            min_history_days=1,
        )
        assert res_min1["data_quality"]["quality_status"] == "usable_with_warnings"
        # Original records preserved in DB
        assert db.query(Reminder).filter(Reminder.patient_id == pat.id).count() == 2
        assert db.query(ActivityCompletion).filter(ActivityCompletion.activity_id == act.id).count() == 2
    finally:
        db.close()


def test_caregiver_behavioral_features_http_endpoint_isolation():
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        seed_database(db)
        ravi_id = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first().id
        anita_id = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Anita").first().id
    finally:
        db.close()

    app.config["TESTING"] = True
    with app.test_client() as client:
        priya_tok = client.post("/api/auth/login", json={"email": "priya@caregiver.org", "password": "password123"}).get_json()["access_token"]
        ravi_tok = client.post("/api/auth/login", json={"email": "ravi@dementia.care", "password": "password123"}).get_json()["access_token"]

        # Authorized caregiver -> 200
        ok = client.get(f"/api/caregiver/patients/{ravi_id}/behavioral/features?window_days=7", headers={"Authorization": f"Bearer {priya_tok}"})
        assert ok.status_code == 200
        body = ok.get_json()
        assert body["patient_id"] == ravi_id
        assert len(body["daily_features"]) == 7

        # Unauthorized patient (Priya -> Anita) -> 403
        forb = client.get(f"/api/caregiver/patients/{anita_id}/behavioral/features", headers={"Authorization": f"Bearer {priya_tok}"})
        assert forb.status_code == 403

        # Patient calling caregiver endpoint -> 403
        pat_forb = client.get(f"/api/caregiver/patients/{ravi_id}/behavioral/features", headers={"Authorization": f"Bearer {ravi_tok}"})
        assert pat_forb.status_code == 403

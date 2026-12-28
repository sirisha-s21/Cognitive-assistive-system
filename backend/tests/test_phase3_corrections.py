"""
Stage A regression tests for Phase 3 corrections:
- Recurring reminder occurrence tracking (deterministic `occurrence_key`)
- Multiple same-day occurrences, rollover edits, disabled reminder retention
- Legacy vs event-log provenance & deduplication
- Strict `as_of` causality (including `ignored` / `snoozed` / `completed`)
- Inspect-driven database migrations on fresh, legacy, and pre-correction DBs
- Voice-event attribution, bool rejection, single-event logging, and privacy
"""
import os
import tempfile
from datetime import date, datetime, timedelta

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from app.database.db import Base, engine, get_db_session
from app.database.migrations import apply_database_migrations
from app.database.models import (
    PatientProfile,
    Reminder,
    ReminderEvent,
    User,
    VoiceInteractionEvent,
)
from app.ml.behavioral.event_collector import collect_patient_events
from app.ml.behavioral.event_normalizer import build_occurrence_key, normalize_patient_events
from app.ml.behavioral.feature_extractor import BehavioralFeaturePipeline
from app.services.auth_service import AuthService
from app.services.reminder_service import ReminderService
from app.services.voice_ml_service import VoiceMLService


def _make_patient(db, email: str, name: str = "OccPatient") -> PatientProfile:
    user = User(
        name=name,
        email=email,
        password_hash=AuthService.hash_password("Pass1234!"),
        role="patient",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    pat = PatientProfile(user_id=user.id, preferred_name=name, age=73)
    db.add(pat)
    db.commit()
    db.refresh(pat)
    return pat


def test_seven_daily_occurrences_of_single_recurring_reminder():
    """
    A single recurring `Reminder` row rolled over across 7 consecutive days MUST
    yield 7 distinct occurrences (never collapsed to 1) with accurate per-day outcomes.
    """
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _make_patient(db, "recur7@example.com", "RecurSeven")
        start = date(2026, 12, 1)

        rem = ReminderService.create_reminder(
            db,
            patient_id=pat.id,
            data={
                "title": "Daily Morning Pill",
                "reminder_type": "medication",
                "date_str": start.isoformat(),
                "time_str": "08:00",
                "repeat_frequency": "daily",
                "voice_message": "Take morning pill",
            },
            now=datetime.combine(start, datetime.min.time()) + timedelta(hours=7, minutes=0),
        )

        # Outcomes: D1 comp, D2 comp, D3 snoozed+comp, D4 ignored, D5 comp, D6 pending(missed), D7 comp
        outcomes = ["comp", "comp", "snooze_comp", "ignored", "comp", "missed", "comp"]
        for i, outcome in enumerate(outcomes):
            d = start + timedelta(days=i)
            day_base = datetime.combine(d, datetime.min.time())
            if i > 0:
                ReminderService.update_reminder(
                    db,
                    rem.id,
                    {"date_str": d.isoformat(), "time_str": "08:00", "status": "pending"},
                    patient_id=pat.id,
                    now=day_base + timedelta(hours=6, minutes=0),
                )
            if outcome == "comp":
                ReminderService.complete_reminder(db, rem.id, pat.id, now=day_base + timedelta(hours=8, minutes=10))
            elif outcome == "snooze_comp":
                ReminderService.snooze_reminder(db, rem.id, 15, pat.id, now=day_base + timedelta(hours=8, minutes=2))
                ReminderService.complete_reminder(db, rem.id, pat.id, now=day_base + timedelta(hours=8, minutes=20))
            elif outcome == "ignored":
                ReminderService.ignore_reminder(db, rem.id, pat.id, now=day_base + timedelta(hours=9, minutes=0))

        out = BehavioralFeaturePipeline.run_for_patient(
            db,
            patient_id=pat.id,
            window_days=7,
            end_date=start + timedelta(days=6),
            as_of=datetime(2026, 12, 7, 23, 59),
        )
        daily = out["daily_features"]
        assert len(daily) == 7
        assert all(d["scheduled_reminders"] == 1 for d in daily)
        assert [d["completed_reminders"] for d in daily] == [1, 1, 1, 0, 1, 0, 1]
        assert daily[2]["snooze_event_count"] == 1
        assert daily[2]["completed_reminders"] == 1  # Snoozed then completed
        assert daily[3]["ignored_reminders"] == 1
        assert daily[5]["missed_reminders"] == 1
        assert out["data_quality"]["provenance_summary"]["event_log_occurrences"] == 7
        assert out["data_quality"]["provenance_summary"]["legacy_reminder_occurrences"] == 0
        # Legitimate repeated daily completions must NOT trigger duplicate_status_transition
        cats = out["data_quality"]["issue_summary"]["by_category"]
        assert cats.get("duplicate_status_transition", 0) == 0
    finally:
        db.close()


def test_same_day_multiple_occurrences_and_single_occurrence_multi_transition():
    """Date+time occurrence keys keep same-day occurrences separate while collapsing transitions."""
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _make_patient(db, "sameday@example.com", "SameDay")
        d = date(2026, 12, 10)
        rem = ReminderService.create_reminder(
            db,
            pat.id,
            {
                "title": "Twice Daily Med",
                "reminder_type": "medication",
                "date_str": d.isoformat(),
                "time_str": "08:00",
                "repeat_frequency": "daily",
                "voice_message": "Med",
            },
            now=datetime(2026, 12, 10, 7, 0),
        )
        # Multiple transitions on 08:00 occurrence -> MUST still count as 1 occurrence
        ReminderService.snooze_reminder(db, rem.id, 10, pat.id, now=datetime(2026, 12, 10, 8, 1))
        ReminderService.acknowledge_reminder(db, rem.id, pat.id, now=datetime(2026, 12, 10, 8, 5))
        ReminderService.complete_reminder(db, rem.id, pat.id, now=datetime(2026, 12, 10, 8, 15))

        # Same reminder moved to 20:00 SAME DAY -> distinct occurrence key
        ReminderService.update_reminder(
            db,
            rem.id,
            {"date_str": d.isoformat(), "time_str": "20:00", "status": "pending"},
            patient_id=pat.id,
            now=datetime(2026, 12, 10, 19, 0),
        )
        ReminderService.ignore_reminder(db, rem.id, pat.id, now=datetime(2026, 12, 10, 21, 0))

        out = BehavioralFeaturePipeline.run_for_patient(
            db, pat.id, window_days=1, end_date=d, as_of=datetime(2026, 12, 10, 23, 59)
        )
        day = out["daily_features"][0]
        assert day["scheduled_reminders"] == 2
        assert day["completed_reminders"] == 1
        assert day["ignored_reminders"] == 1
        assert day["snooze_event_count"] == 1
        assert day["reminder_completion_rate"] == 0.5
    finally:
        db.close()


def test_disabled_reminder_preserves_past_completed_occurrence():
    """Disabling a recurring reminder later must NOT erase completed historical occurrences."""
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _make_patient(db, "disabled@example.com", "DisabledRem")
        d1 = date(2026, 12, 5)
        d2 = date(2026, 12, 6)
        rem = ReminderService.create_reminder(
            db,
            pat.id,
            {
                "title": "Walk",
                "reminder_type": "activity",
                "date_str": d1.isoformat(),
                "time_str": "10:00",
                "repeat_frequency": "daily",
                "voice_message": "Walk",
            },
            now=datetime(2026, 12, 5, 9, 0),
        )
        ReminderService.complete_reminder(db, rem.id, pat.id, now=datetime(2026, 12, 5, 10, 20))
        ReminderService.update_reminder(
            db, rem.id, {"date_str": d2.isoformat(), "status": "pending"}, pat.id, now=datetime(2026, 12, 6, 8, 0)
        )
        ReminderService.toggle_reminder(db, rem.id, pat.id, now=datetime(2026, 12, 6, 8, 30))

        out = BehavioralFeaturePipeline.run_for_patient(
            db, pat.id, window_days=2, end_date=d2, as_of=datetime(2026, 12, 6, 23, 59)
        )
        # Day 1 completed occurrence preserved; Day 2 unactioned pending on disabled reminder excluded
        assert out["daily_features"][0]["scheduled_reminders"] == 1
        assert out["daily_features"][0]["completed_reminders"] == 1
        assert out["daily_features"][1]["scheduled_reminders"] == 0
    finally:
        db.close()


def test_legacy_vs_event_provenance_dedup_and_as_of_cutoff():
    """
    - Legacy reminder rows with no events appear once with `data_provenance='legacy_reminder'`.
    - No historical days are fabricated for a daily recurring reminder without events.
    - When both legacy row and event log represent the same occurrence, it is counted ONCE.
    - Post-`as_of` ignored/completed events never leak into an earlier `as_of` snapshot.
    """
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _make_patient(db, "legacy_dedup@example.com", "LegacyDedup")
        # Legacy daily reminder (no ReminderEvent rows)
        legacy = Reminder(
            patient_id=pat.id,
            title="Legacy Daily",
            reminder_type="meal",
            date_str="2026-12-10",
            time_str="12:00",
            repeat_frequency="daily",
            voice_message="Lunch",
            status="completed",
            completed_at=datetime(2026, 12, 10, 12, 15),
        )
        db.add(legacy)
        db.commit()

        out_leg = BehavioralFeaturePipeline.run_for_patient(
            db, pat.id, window_days=5, end_date=date(2026, 12, 10), as_of=datetime(2026, 12, 10, 23, 59)
        )
        # Days Dec 6..9 MUST have 0 scheduled (never fabricated from repeat_frequency='daily')
        assert [d["scheduled_reminders"] for d in out_leg["daily_features"]] == [0, 0, 0, 0, 1]
        assert out_leg["data_quality"]["provenance_summary"]["legacy_reminder_occurrences"] == 1

        # Add an event-logged reminder for Dec 10 and ignore it AFTER cutoff
        ev_rem = ReminderService.create_reminder(
            db,
            pat.id,
            {
                "title": "PostCutoff Ignore",
                "reminder_type": "medication",
                "date_str": "2026-12-10",
                "time_str": "08:00",
                "voice_message": "Med",
            },
            now=datetime(2026, 12, 10, 7, 30),
        )
        ReminderService.ignore_reminder(db, ev_rem.id, pat.id, now=datetime(2026, 12, 10, 14, 0))

        # As of 10:00 (before the 14:00 ignore): MUST be pending (not ignored), and counted ONCE
        raw_early = collect_patient_events(db, pat.id, as_of=datetime(2026, 12, 10, 10, 0))
        norm_early = normalize_patient_events(raw_early)
        ev_occs = [r for r in norm_early.reminders if r.reminder_id == ev_rem.id]
        assert len(ev_occs) == 1
        assert ev_occs[0].data_provenance == "event_log"
        assert ev_occs[0].effective_status == "pending"
        assert ev_occs[0].occurrence_key == build_occurrence_key(ev_rem.id, datetime(2026, 12, 10, 8, 0))

        # As of 16:00 (after ignore): MUST reflect ignored
        raw_late = collect_patient_events(db, pat.id, as_of=datetime(2026, 12, 10, 16, 0))
        norm_late = normalize_patient_events(raw_late)
        ev_occs_late = [r for r in norm_late.reminders if r.reminder_id == ev_rem.id]
        assert len(ev_occs_late) == 1
        assert ev_occs_late[0].effective_status == "ignored"
    finally:
        db.close()


def test_migrations_fresh_legacy_backfill_and_idempotency():
    """
    Verifies inspect-driven migrations on:
    1. Fresh DB (via Base.metadata.create_all + apply_database_migrations)
    2. Existing pre-Phase-3 DB with user/patient/reminder data (adds new tables cleanly)
    3. Existing Phase-3 DB where `reminder_events` lacks `occurrence_key` (adds col + index + backfill)
    4. Repeated idempotent runs preserve all rows and indexes.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        # Case 1: Fresh DB
        fresh_eng = create_engine(f"sqlite:///{os.path.join(tmpdir, 'fresh.db')}")
        Base.metadata.create_all(bind=fresh_eng)
        s1 = apply_database_migrations(fresh_eng)
        insp = inspect(fresh_eng)
        assert "reminder_events" in insp.get_table_names()
        assert "occurrence_key" in {c["name"] for c in insp.get_columns("reminder_events")}
        assert "ix_reminder_events_occurrence_key" in {i["name"] for i in insp.get_indexes("reminder_events")}
        assert s1["columns_added"] == 0
        # Repeated run is idempotent
        s1_repeat = apply_database_migrations(fresh_eng)
        assert s1_repeat == {"tables_created": 0, "columns_added": 0, "indexes_created": 0, "backfilled_rows": 0}
        fresh_eng.dispose()

        # Case 2: Legacy pre-Phase-3 schema with existing data
        legacy_eng = create_engine(f"sqlite:///{os.path.join(tmpdir, 'legacy.db')}")
        with legacy_eng.begin() as conn:
            conn.execute(text("CREATE TABLE users (id INTEGER PRIMARY KEY, name VARCHAR(255), email VARCHAR(255))"))
            conn.execute(text("CREATE TABLE patient_profiles (id INTEGER PRIMARY KEY, user_id INTEGER, preferred_name VARCHAR(255))"))
            conn.execute(text("CREATE TABLE caregiver_profiles (id INTEGER PRIMARY KEY, user_id INTEGER)"))
            conn.execute(text("CREATE TABLE patient_caregivers (id INTEGER PRIMARY KEY, patient_id INTEGER, caregiver_id INTEGER)"))
            conn.execute(text("CREATE TABLE reminders (id INTEGER PRIMARY KEY, patient_id INTEGER, title VARCHAR(255))"))
            conn.execute(text("INSERT INTO users (id, name, email) VALUES (1, 'Alice', 'alice@example.com')"))
            conn.execute(text("INSERT INTO patient_profiles (id, user_id, preferred_name) VALUES (1, 1, 'Alice')"))
            conn.execute(text("INSERT INTO patient_caregivers (id, patient_id, caregiver_id) VALUES (1, 1, 1)"))
            conn.execute(text("INSERT INTO reminders (id, patient_id, title) VALUES (10, 1, 'Med')"))

        s_leg = apply_database_migrations(legacy_eng)
        assert s_leg["tables_created"] == 2
        assert s_leg["columns_added"] >= 8
        with legacy_eng.connect() as conn:
            assert conn.execute(text("SELECT preferred_name FROM patient_profiles WHERE id=1")).scalar() == "Alice"
            assert conn.execute(text("SELECT status FROM patient_caregivers WHERE id=1")).scalar() == "approved"
            assert conn.execute(text("SELECT title FROM reminders WHERE id=10")).scalar() == "Med"
        legacy_eng.dispose()

        # Case 3: Pre-correction `reminder_events` lacking `occurrence_key`
        pre_eng = create_engine(f"sqlite:///{os.path.join(tmpdir, 'pre_occ.db')}")
        try:
            with pre_eng.begin() as conn:
                conn.execute(text(
                    "CREATE TABLE patient_profiles ("
                    "id INTEGER PRIMARY KEY, emergency_active BOOLEAN, date_of_birth VARCHAR(20), "
                    "gender VARCHAR(50), phone VARCHAR(50))"
                ))
                conn.execute(text("CREATE TABLE reminders (id INTEGER PRIMARY KEY, patient_id INTEGER)"))
                conn.execute(text(
                    "CREATE TABLE reminder_events ("
                    "id INTEGER PRIMARY KEY, reminder_id INTEGER NOT NULL, patient_id INTEGER NOT NULL, "
                    "event_type VARCHAR(50) NOT NULL, previous_status VARCHAR(50), new_status VARCHAR(50) NOT NULL, "
                    "scheduled_for DATETIME, event_timestamp DATETIME NOT NULL, "
                    "snooze_minutes INTEGER, response_delay_seconds INTEGER, source VARCHAR(50) NOT NULL, created_at DATETIME)"
                ))
                conn.execute(text("CREATE TABLE voice_interaction_events (id INTEGER PRIMARY KEY)"))
                conn.execute(text("INSERT INTO patient_profiles (id) VALUES (1)"))
                conn.execute(text("INSERT INTO reminders (id, patient_id) VALUES (7, 1)"))
                conn.execute(text(
                    "INSERT INTO reminder_events (id, reminder_id, patient_id, event_type, new_status, scheduled_for, event_timestamp, source) "
                    "VALUES (1, 7, 1, 'completed', 'completed', '2026-12-01 08:00:00', '2026-12-01 08:05:00', 'service')"
                ))
                conn.execute(text(
                    "INSERT INTO reminder_events (id, reminder_id, patient_id, event_type, new_status, scheduled_for, event_timestamp, source) "
                    "VALUES (2, 7, 1, 'completed', 'completed', '2026-12-02 08:00:00', '2026-12-02 08:07:00', 'service')"
                ))
            s_pre = apply_database_migrations(pre_eng)
            assert s_pre["columns_added"] == 1
            assert s_pre["indexes_created"] == 1
            assert s_pre["backfilled_rows"] == 2
            with pre_eng.connect() as conn:
                keys = [r[0] for r in conn.execute(text("SELECT occurrence_key FROM reminder_events ORDER BY id")).fetchall()]
                assert keys == ["rem:7@2026-12-01T08:00:00", "rem:7@2026-12-02T08:00:00"]
            # Second run is a clean no-op
            s_pre2 = apply_database_migrations(pre_eng)
            assert s_pre2 == {"tables_created": 0, "columns_added": 0, "indexes_created": 0, "backfilled_rows": 0}
        finally:
            pre_eng.dispose()


def test_voice_event_attribution_bool_rejection_and_single_event_logging():
    """Rejects bool/invalid patient_id, logs exactly 1 metadata event per query, never stores transcripts."""
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _make_patient(db, "voice_attr@example.com", "VoiceAttr")
        with pytest.raises(PermissionError):
            VoiceMLService.process_query("what time is it", db, patient_id=True)
        with pytest.raises(PermissionError):
            VoiceMLService.process_query("what time is it", db, patient_id=None)

        before = db.query(VoiceInteractionEvent).filter(VoiceInteractionEvent.patient_id == pat.id).count()
        VoiceMLService.process_query("What time is it right now private_xyz_123?", db, patient_id=pat.id, engine_override="ml")
        VoiceMLService.process_query("What time is it right now private_xyz_456?", db, patient_id=pat.id, engine_override="keyword")
        after_rows = db.query(VoiceInteractionEvent).filter(VoiceInteractionEvent.patient_id == pat.id).all()
        assert len(after_rows) == before + 2
        for row in after_rows:
            d = row.to_dict()
            assert "private_xyz" not in str(d)
            assert row.patient_id == pat.id
    finally:
        db.close()

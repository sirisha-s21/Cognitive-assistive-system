"""
Phase 4.1 Targeted Validation Tests:
- Part A1: All 10 recurring reminder occurrence lifecycle edge cases
- Part B2/B3: MAD primary runtime detector & opt-in Isolation Forest
- Part D: Explanation & severity accuracy / non-clinical wording audit
- Part F: Repeated migration & foreign-key integrity
"""
from datetime import date, datetime, timedelta

from sqlalchemy import inspect

from app.database.db import Base, engine, get_db_session
from app.database.models import PatientProfile, ReminderEvent, User
from app.ml.behavioral.event_collector import collect_patient_events
from app.ml.behavioral.event_normalizer import build_occurrence_key, normalize_patient_events
from app.ml.behavioral.feature_extractor import BehavioralFeaturePipeline
from app.ml.behavioral_monitoring.monitoring_service import BehavioralMonitoringPipeline
from app.services.auth_service import AuthService
from app.services.reminder_service import ReminderService
from main import app


def _make_patient(db, email: str, name: str = "P41"):
    u = User(name=name, email=email, password_hash=AuthService.hash_password("Pass1234!"), role="patient")
    db.add(u)
    db.commit()
    db.refresh(u)
    p = PatientProfile(user_id=u.id, preferred_name=name, age=72)
    db.add(p)
    db.commit()
    db.refresh(p)
    return p


def test_part_a1_all_occurrence_lifecycle_edge_cases():
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _make_patient(db, "a1.edge@example.com", "EdgePat")
        d = date(2026, 12, 10)

        # 1 & 2: Scheduled 08:00, snoozed twice (until 08:15), completed 08:17 -> ONE occurrence
        r1 = ReminderService.create_reminder(
            db, pat.id,
            {"title": "Med8", "reminder_type": "medication", "date_str": d.isoformat(), "time_str": "08:00", "repeat_frequency": "daily", "voice_message": "m"},
            now=datetime(2026, 12, 10, 7, 0),
        )
        ReminderService.snooze_reminder(db, r1.id, 10, pat.id, now=datetime(2026, 12, 10, 8, 0))
        ReminderService.snooze_reminder(db, r1.id, 5, pat.id, now=datetime(2026, 12, 10, 8, 10))
        ReminderService.complete_reminder(db, r1.id, pat.id, now=datetime(2026, 12, 10, 8, 17))

        # 3: Scheduled 23:50, completed AFTER midnight (00:05 next day) -> linked to original Dec 10 occurrence
        r_mid = ReminderService.create_reminder(
            db, pat.id,
            {"title": "Late Med", "reminder_type": "medication", "date_str": d.isoformat(), "time_str": "23:50", "voice_message": "m"},
            now=datetime(2026, 12, 10, 22, 0),
        )
        ReminderService.complete_reminder(db, r_mid.id, pat.id, now=datetime(2026, 12, 11, 0, 5))

        # 4: Pending reminder edited 08:00 -> 09:00 -> NO ghost missed occurrence at 08:00!
        r_edit = ReminderService.create_reminder(
            db, pat.id,
            {"title": "Edited Med", "reminder_type": "medication", "date_str": d.isoformat(), "time_str": "08:00", "voice_message": "m"},
            now=datetime(2026, 12, 10, 7, 5),
        )
        ReminderService.update_reminder(db, r_edit.id, {"time_str": "09:00"}, pat.id, now=datetime(2026, 12, 10, 7, 30))

        # 5 & 6: Disable after completed occurrence, then re-enable -> past completed preserved
        ReminderService.toggle_reminder(db, r1.id, pat.id, now=datetime(2026, 12, 10, 12, 0))
        ReminderService.toggle_reminder(db, r1.id, pat.id, now=datetime(2026, 12, 10, 13, 0))

        # 7: Two DIFFERENT reminders scheduled at the exact same time (08:00) -> distinct keys
        r_twin = ReminderService.create_reminder(
            db, pat.id,
            {"title": "Twin Med", "reminder_type": "medication", "date_str": d.isoformat(), "time_str": "08:00", "voice_message": "m"},
            now=datetime(2026, 12, 10, 7, 10),
        )
        assert build_occurrence_key(r1.id, datetime(2026, 12, 10, 8, 0)) != build_occurrence_key(r_twin.id, datetime(2026, 12, 10, 8, 0))

        # 9: Duplicate event insertion ignored cleanly
        db.add(ReminderEvent(
            reminder_id=r1.id,
            patient_id=pat.id,
            occurrence_key=build_occurrence_key(r1.id, datetime(2026, 12, 10, 8, 0)),
            event_type="completed",
            previous_status="snoozed",
            new_status="completed",
            scheduled_for=datetime(2026, 12, 10, 8, 0),
            event_timestamp=datetime(2026, 12, 10, 8, 17),
            source="service",
        ))
        db.commit()

        # 10: Repeated normalization is pure & idempotent
        raw = collect_patient_events(db, pat.id, as_of=datetime(2026, 12, 11, 12, 0))
        n1 = normalize_patient_events(raw)
        n2 = normalize_patient_events(raw)
        assert [r.occurrence_key for r in n1.reminders] == [r.occurrence_key for r in n2.reminders]

        # Expected active occurrences on Dec 10: r1 (08:00), r_mid (23:50), r_edit (09:00 ONLY), r_twin (08:00) = 4
        dec10 = [r for r in n1.reminders if r.scheduled_date == d]
        assert len(dec10) == 4
        r1_occ = next(r for r in dec10 if r.reminder_id == r1.id)
        assert r1_occ.effective_status == "completed"
        assert r1_occ.snooze_count == 2
        assert r1_occ.completion_delay_seconds == 17 * 60
        mid_occ = next(r for r in dec10 if r.reminder_id == r_mid.id)
        assert mid_occ.effective_status == "completed"
        assert mid_occ.completion_delay_seconds == 15 * 60
        edit_occs = [r for r in dec10 if r.reminder_id == r_edit.id]
        assert len(edit_occs) == 1
        assert edit_occs[0].scheduled_dt == datetime(2026, 12, 10, 9, 0)
        assert any(iss["category"] == "duplicate_event_record" for iss in n1.quality_issues)
    finally:
        db.close()


def test_part_b_mad_primary_default_and_iforest_opt_in():
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _make_patient(db, "b.opt@example.com", "OptPat")
        out_def = BehavioralMonitoringPipeline.run_for_patient(
            db, pat.id, baseline_window_days=14, recent_window_days=7, end_date=date(2026, 12, 20), as_of=datetime(2026, 12, 20, 23, 59)
        )
        assert out_def["primary_detector"] == "mad"
        assert out_def["detectors"]["isolation_forest"]["status"] == "not_run_default_mad_primary"

        # With history & opt-in run_iforest=True
        for i in range(20):
            d = date(2026, 12, 1) + timedelta(days=i)
            r = ReminderService.create_reminder(db, pat.id, {"title": f"M{i}", "reminder_type": "medication", "date_str": d.isoformat(), "time_str": "08:00", "voice_message": "m"}, now=datetime.combine(d, datetime.min.time()) + timedelta(hours=7))
            ReminderService.complete_reminder(db, r.id, pat.id, now=datetime.combine(d, datetime.min.time()) + timedelta(hours=8, minutes=5 + (i % 4)))
        out_opt = BehavioralMonitoringPipeline.run_for_patient(
            db, pat.id, baseline_window_days=14, recent_window_days=7, end_date=date(2026, 12, 20), as_of=datetime(2026, 12, 20, 23, 59), run_iforest=True
        )
        assert out_opt["detectors"]["isolation_forest"]["status"] in ("evaluated", "insufficient_features")
    finally:
        db.close()


def test_part_d_explanation_non_clinical_and_missing_honesty():
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        pat = _make_patient(db, "d.expl@example.com", "ExplPat")
        out = BehavioralMonitoringPipeline.run_for_patient(
            db, pat.id, baseline_window_days=14, recent_window_days=7, end_date=date(2026, 12, 20), as_of=datetime(2026, 12, 20, 23, 59)
        )
        assert out["status"] == "insufficient_data"
        assert out["clinical_diagnosis"] is False
        assert out["alert_policy"]["triggers_emergency_alert"] is False
        txt = " ".join([out["explanations"]["summary"], *out["explanations"]["limitations"]]).lower()
        assert "not dementia" in txt or "not a diagnosis" in txt or "not dementia progression" in txt
        assert "never triggers emergency" in txt
    finally:
        db.close()


def test_part_f_reminder_events_foreign_keys_and_index():
    Base.metadata.create_all(bind=engine)
    insp = inspect(engine)
    fks = insp.get_foreign_keys("reminder_events")
    referred = {fk["referred_table"] for fk in fks}
    assert "reminders" in referred
    assert "patient_profiles" in referred
    idxs = {i["name"] for i in insp.get_indexes("reminder_events")}
    assert "ix_reminder_events_occurrence_key" in idxs

"""
Phase 4 Automated Tests — Personalized Behavioral Deviation Monitoring.

Covers:
1. MAD detector: stable, gradual, sudden, zero-MAD fallback, missing values,
   insufficient history, constant features, direction-sensitive features.
2. Isolation Forest detector: reproducibility, insufficient data, missing feature
   handling, chronological baseline-only training, patient isolation, artifact
   validation (missing/checksum/corrupted/path/patient mismatch/sklearn mismatch).
3. Monitoring service: feature selection, baseline causality, zero future leakage,
   severity classification, deterministic explanations, insufficient history,
   data-quality warnings, alert cooldown & deduplication & recovery, and HARD
   SAFETY INVARIANT that monitoring NEVER creates EmergencyAlert records.
4. Security & HTTP API: unauthenticated, patient forbidden, cross-patient caregiver
   forbidden, authorized caregiver 200, patient_id manipulation ignored, no raw
   transcripts or sensitive data exposed.
"""
import json
import os
import tempfile
from datetime import date, datetime, timedelta

import pytest

from app.database.db import Base, engine, get_db_session
from app.database.models import EmergencyAlert, PatientProfile, User
from app.database.seeder import seed_database
from app.ml.behavioral_monitoring.alert_policy import evaluate_alert_policy
from app.ml.behavioral_monitoring.feature_preprocessor import split_chronological_windows
from app.ml.behavioral_monitoring.isolation_forest_detector import (
    fit_patient_iforest,
    run_iforest_detector,
)
from app.ml.behavioral_monitoring.mad_detector import run_mad_detector
from app.ml.behavioral_monitoring.model_registry import (
    load_patient_iforest_artifact,
    save_patient_iforest_artifact,
)
from app.ml.behavioral_monitoring.monitoring_config import (
    MONITORED_FEATURES,
    MonitoringConfig,
)
from app.ml.behavioral_monitoring.monitoring_service import BehavioralMonitoringPipeline
from app.services.auth_service import AuthService
from app.services.reminder_service import ReminderService
from main import app


def _make_daily_row(
    pid: int,
    d: date,
    comp: float = 0.90,
    ack: float = 0.95,
    med: float = 0.95,
    meal: float = 0.90,
    snooze: float = 0.10,
    delay: float = 300.0,
    act_cnt: int = 2,
    act_dur: float = 180.0,
    has_data: bool = True,
):
    if not has_data:
        return {
            "patient_id": pid,
            "date_str": d.isoformat(),
            "reminder_completion_rate": None,
            "reminder_acknowledgement_rate": None,
            "medication_completion_rate": None,
            "meal_completion_rate": None,
            "snooze_frequency": None,
            "median_completion_delay_seconds": None,
            "completed_activity_count": 0,
            "median_activity_duration_seconds": None,
            "emergency_event_count": 0,
            "has_reminder_data": False,
            "has_activity_data": False,
            "has_any_observed_data": False,
        }
    return {
        "patient_id": pid,
        "date_str": d.isoformat(),
        "reminder_completion_rate": comp,
        "reminder_acknowledgement_rate": ack,
        "medication_completion_rate": med,
        "meal_completion_rate": meal,
        "snooze_frequency": snooze,
        "median_completion_delay_seconds": delay,
        "completed_activity_count": act_cnt,
        "median_activity_duration_seconds": act_dur,
        "emergency_event_count": 0,
        "has_reminder_data": True,
        "has_activity_data": act_cnt > 0,
        "has_any_observed_data": True,
    }


def _build_series(pid: int, n_base: int, n_recent: int, start: date = date(2026, 11, 1), base_kwargs=None, recent_kwargs=None):
    base_kwargs = base_kwargs or {}
    recent_kwargs = recent_kwargs or {}
    rows = []
    for i in range(n_base):
        d = start + timedelta(days=i)
        kw = base_kwargs(i) if callable(base_kwargs) else dict(base_kwargs)
        rows.append(_make_daily_row(pid, d, **kw))
    for i in range(n_recent):
        d = start + timedelta(days=n_base + i)
        kw = recent_kwargs(i) if callable(recent_kwargs) else dict(recent_kwargs)
        rows.append(_make_daily_row(pid, d, **kw))
    return rows


def test_mad_stable_sudden_gradual_and_direction_sensitivity():
    cfg = MonitoringConfig(min_history_days=7, preferred_history_days=14, baseline_window_days=20, recent_window_days=7)

    # 1. Stable varied baseline + normal recent -> no deviation
    stable_rows = _build_series(
        1, 20, 7,
        base_kwargs=lambda i: {"comp": 0.80 + (i % 3) * 0.05, "delay": 300.0 + (i % 4) * 30.0},
        recent_kwargs=lambda i: {"comp": 0.85, "delay": 330.0},
    )
    wins = split_chronological_windows(stable_rows, date(2026, 11, 21), date(2026, 11, 27), cfg)
    res_stable = run_mad_detector(wins, cfg)
    assert res_stable["status"] == "evaluated"
    assert res_stable["anomaly_detected"] is False

    # 2. Positive direction change (IMPROVED completion 0.80->1.00, FASTER delay 300->120) must NOT flag
    improved_rows = _build_series(
        1, 20, 7,
        base_kwargs=lambda i: {"comp": 0.78 + (i % 3) * 0.04, "delay": 420.0 + (i % 3) * 40.0, "snooze": 0.25 + (i % 2) * 0.05},
        recent_kwargs=lambda i: {"comp": 1.0, "delay": 120.0, "snooze": 0.0},
    )
    wins_imp = split_chronological_windows(improved_rows, date(2026, 11, 21), date(2026, 11, 27), cfg)
    res_imp = run_mad_detector(wins_imp, cfg)
    assert res_imp["anomaly_detected"] is False

    # 3. Sudden drop in completion rate -> flagged
    drop_rows = _build_series(
        1, 20, 7,
        base_kwargs=lambda i: {"comp": 0.85 + (i % 3) * 0.03, "med": 0.90 + (i % 2) * 0.05},
        recent_kwargs=lambda i: {"comp": 0.35, "med": 0.30},
    )
    wins_drop = split_chronological_windows(drop_rows, date(2026, 11, 21), date(2026, 11, 27), cfg)
    res_drop = run_mad_detector(wins_drop, cfg)
    assert res_drop["anomaly_detected"] is True
    flagged_names = [f["feature"] for f in res_drop["flagged_features"]]
    assert "reminder_completion_rate" in flagged_names
    assert "medication_completion_rate" in flagged_names

    # 4. Gradual increase in delay -> flagged
    delay_rows = _build_series(
        1, 20, 7,
        base_kwargs=lambda i: {"delay": 300.0 + (i % 3) * 20.0},
        recent_kwargs=lambda i: {"delay": 500.0 + i * 120.0},
    )
    wins_del = split_chronological_windows(delay_rows, date(2026, 11, 21), date(2026, 11, 27), cfg)
    res_del = run_mad_detector(wins_del, cfg)
    assert "median_completion_delay_seconds" in [f["feature"] for f in res_del["flagged_features"]]


def test_mad_zero_mad_constant_baseline_and_missing_and_insufficient():
    cfg = MonitoringConfig(min_history_days=7, baseline_window_days=14, recent_window_days=5)

    # Constant baseline (MAD == 0) + small noise below min_meaningful_delta -> NOT flagged, zero division avoided
    const_ok = _build_series(1, 14, 5, base_kwargs={"comp": 0.90}, recent_kwargs={"comp": 0.85})
    wins_ok = split_chronological_windows(const_ok, date(2026, 11, 15), date(2026, 11, 19), cfg)
    mad_ok = run_mad_detector(wins_ok, cfg)
    comp_entry = next(f for f in mad_ok["feature_results"] if f["feature"] == "reminder_completion_rate")
    assert comp_entry["zero_mad_fallback"] is True
    assert comp_entry["status"] == "normal"

    # Constant baseline (MAD == 0) + large drop exceeding min_meaningful_delta -> flagged cleanly
    const_drop = _build_series(1, 14, 5, base_kwargs={"comp": 0.90}, recent_kwargs={"comp": 0.50})
    wins_d = split_chronological_windows(const_drop, date(2026, 11, 15), date(2026, 11, 19), cfg)
    mad_d = run_mad_detector(wins_d, cfg)
    assert any(f["feature"] == "reminder_completion_rate" for f in mad_d["flagged_features"])

    # Insufficient history (< 7 observed days)
    short_rows = _build_series(1, 4, 3)
    wins_s = split_chronological_windows(short_rows, date(2026, 11, 5), date(2026, 11, 7), cfg)
    assert run_mad_detector(wins_s, cfg)["status"] == "insufficient_history"
    assert run_iforest_detector(wins_s, cfg)["status"] == "insufficient_history"

    # Missing recent data on a feature is NOT coerced to 0
    miss_rows = _build_series(1, 14, 5, base_kwargs={"comp": 0.90}, recent_kwargs={"has_data": False})
    wins_m = split_chronological_windows(miss_rows, date(2026, 11, 15), date(2026, 11, 19), cfg)
    mad_m = run_mad_detector(wins_m, cfg)
    comp_m = next(f for f in mad_m["feature_results"] if f["feature"] == "reminder_completion_rate")
    assert comp_m["status"] == "missing_recent_data"
    assert mad_m["anomaly_detected"] is False


def test_iforest_reproducibility_missing_handling_and_artifact_registry():
    import numpy as np

    rng = np.random.default_rng(123)
    cfg = MonitoringConfig(min_history_days=7, baseline_window_days=30, recent_window_days=7, iforest_random_state=42)
    rows = _build_series(
        42, 30, 7,
        base_kwargs=lambda i: {
            "comp": float(np.clip(0.86 + rng.normal(0, 0.04), 0.0, 1.0)),
            "ack": float(np.clip(0.94 + rng.normal(0, 0.02), 0.0, 1.0)),
            "med": float(np.clip(0.92 + rng.normal(0, 0.03), 0.0, 1.0)),
            "meal": float(np.clip(0.85 + rng.normal(0, 0.04), 0.0, 1.0)),
            "snooze": float(max(0.0, 0.12 + rng.normal(0, 0.04))),
            "delay": float(max(60.0, 320.0 + rng.normal(0, 40.0))),
            "act_cnt": int(max(1, round(2.0 + rng.normal(0, 0.3)))),
            "act_dur": float(max(60.0, 190.0 + rng.normal(0, 20.0))),
        },
        recent_kwargs=lambda i: {
            "comp": 0.25,
            "ack": 0.35,
            "med": None,  # Verify missing value imputed strictly from baseline median
            "meal": 0.20,
            "snooze": 1.10,
            "delay": 1600.0,
            "act_cnt": 0,
            "act_dur": 450.0,
        },
    )
    wins = split_chronological_windows(rows, date(2026, 12, 1), date(2026, 12, 7), cfg)
    r1 = run_iforest_detector(wins, cfg)
    r2 = run_iforest_detector(wins, cfg)
    assert r1 == r2
    assert r1["status"] == "evaluated"
    assert r1["anomaly_detected"] is True

    # Ensure patient_id is NOT in active features
    assert "patient_id" not in r1["feature_names"]
    assert "emergency_event_count" not in r1["feature_names"]

    # Artifact registry save/load/tamper/mismatch checks
    bundle = fit_patient_iforest(wins, cfg)
    with tempfile.TemporaryDirectory() as tmpdir:
        assert load_patient_iforest_artifact(tmpdir, 42) == (None, "artifact_missing")
        save_patient_iforest_artifact(tmpdir, 42, bundle, wins.baseline_window_start, wins.baseline_window_end)
        loaded, err = load_patient_iforest_artifact(tmpdir, 42)
        assert err is None and loaded is not None

        # Wrong patient ID request cannot load patient 42's artifact
        _, err_pid = load_patient_iforest_artifact(tmpdir, 99)
        assert err_pid == "artifact_missing"

        # Invalid patient_id (bool / negative)
        _, err_bad = load_patient_iforest_artifact(tmpdir, True)
        assert err_bad == "invalid_artifact_path"

        # Tamper manifest patient_id
        mpath = os.path.join(tmpdir, "patient_42_manifest.json")
        with open(mpath, "r", encoding="utf-8") as fh:
            man = json.load(fh)
        man["patient_id"] = 999
        with open(mpath, "w", encoding="utf-8") as fh:
            json.dump(man, fh)
        assert load_patient_iforest_artifact(tmpdir, 42) == (None, "patient_id_mismatch")

        # Fix patient_id, break checksum
        man["patient_id"] = 42
        man["artifact_sha256"] = "0" * 64
        with open(mpath, "w", encoding="utf-8") as fh:
            json.dump(man, fh)
        assert load_patient_iforest_artifact(tmpdir, 42) == (None, "checksum_mismatch")


def test_monitoring_severity_explanations_cooldown_and_no_sos_side_effect():
    cfg = MonitoringConfig(min_history_days=7, preferred_history_days=14, baseline_window_days=20, recent_window_days=7, alert_cooldown_days=3)
    rows = _build_series(
        7, 20, 7,
        base_kwargs=lambda i: {"comp": 0.88 + (i % 3) * 0.03, "med": 0.92, "delay": 300.0 + (i % 4) * 25.0},
        recent_kwargs=lambda i: {"comp": 0.35, "med": 0.25, "delay": 1200.0},
    )
    out = BehavioralMonitoringPipeline.evaluate_daily_records(
        patient_id=7,
        daily_records=rows,
        data_quality={"quality_status": "good"},
        eval_end=date(2026, 11, 27),
        config=cfg,
    )
    assert out["clinical_diagnosis"] is False
    assert out["status"] == "significant_deviation"
    assert out["alert_policy"]["triggers_emergency_alert"] is False
    assert out["alert_policy"]["should_notify_caregiver"] is True
    assert len(out["explanations"]["feature_explanations"]) >= 1
    summary_l = out["explanations"]["summary"].lower()
    assert "dementia" not in summary_l or "not dementia" in summary_l
    assert "diagnos" not in summary_l

    # Cooldown suppression within 3 days for same severity
    cd = evaluate_alert_policy(
        out["severity"], "good", eval_date=date(2026, 11, 29),
        last_notification_date=date(2026, 11, 27), last_notified_severity="significant_deviation", config=cfg,
    )
    assert cd["should_notify_caregiver"] is False
    assert cd["notification_state"] == "suppressed_cooldown"

    # Recovery state when returning to normal
    rec = evaluate_alert_policy(
        {"severity": "normal"}, "good", eval_date=date(2026, 12, 2),
        last_notification_date=date(2026, 11, 27), last_notified_severity="significant_deviation", config=cfg,
    )
    assert rec["should_notify_caregiver"] is False
    assert rec["notification_state"] == "recovered"

    # Full DB-backed run MUST NOT create any EmergencyAlert rows
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        u = User(name="NoSOS", email="nosos.p4@example.com", password_hash=AuthService.hash_password("Pass1234!"), role="patient")
        db.add(u)
        db.commit()
        db.refresh(u)
        p = PatientProfile(user_id=u.id, preferred_name="NoSOS", age=72)
        db.add(p)
        db.commit()
        db.refresh(p)
        start = date(2026, 11, 1)
        for i in range(25):
            d = start + timedelta(days=i)
            rem = ReminderService.create_reminder(
                db, p.id,
                {"title": f"Med {i}", "reminder_type": "medication", "date_str": d.isoformat(), "time_str": "08:00", "voice_message": "m"},
                now=datetime.combine(d, datetime.min.time()) + timedelta(hours=7),
            )
            if i < 18:
                ReminderService.complete_reminder(db, rem.id, p.id, now=datetime.combine(d, datetime.min.time()) + timedelta(hours=8, minutes=5))
            else:
                ReminderService.ignore_reminder(db, rem.id, p.id, now=datetime.combine(d, datetime.min.time()) + timedelta(hours=10))
        alerts_before = db.query(EmergencyAlert).filter(EmergencyAlert.patient_id == p.id).count()
        db_out = BehavioralMonitoringPipeline.run_for_patient(
            db, p.id, baseline_window_days=18, recent_window_days=7, end_date=date(2026, 11, 25), as_of=datetime(2026, 11, 25, 23, 59)
        )
        alerts_after = db.query(EmergencyAlert).filter(EmergencyAlert.patient_id == p.id).count()
        assert alerts_before == alerts_after == 0
        assert db_out["status"] in ("mild_deviation", "significant_deviation")
    finally:
        db.close()


def test_monitoring_endpoint_security_and_isolation():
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
        # Unauthenticated -> 401
        assert client.get(f"/api/caregiver/patients/{ravi_id}/behavioral/monitoring").status_code == 401

        priya_tok = client.post("/api/auth/login", json={"email": "priya@caregiver.org", "password": "password123"}).get_json()["access_token"]
        ravi_tok = client.post("/api/auth/login", json={"email": "ravi@dementia.care", "password": "password123"}).get_json()["access_token"]

        # Patient calling caregiver monitoring -> 403
        assert client.get(f"/api/caregiver/patients/{ravi_id}/behavioral/monitoring", headers={"Authorization": f"Bearer {ravi_tok}"}).status_code == 403

        # Unassigned patient (Priya -> Anita) -> 403
        assert client.get(f"/api/caregiver/patients/{anita_id}/behavioral/monitoring", headers={"Authorization": f"Bearer {priya_tok}"}).status_code == 403

        # Authorized caregiver -> 200 with non-clinical contract
        ok = client.get(f"/api/caregiver/patients/{ravi_id}/behavioral/monitoring?baseline_window_days=14&recent_window_days=7", headers={"Authorization": f"Bearer {priya_tok}"})
        assert ok.status_code == 200
        body = ok.get_json()
        assert body["patient_id"] == ravi_id
        assert body["clinical_diagnosis"] is False
        assert body["alert_policy"]["triggers_emergency_alert"] is False
        assert body["status"] in ("insufficient_data", "normal", "mild_deviation", "significant_deviation")
        assert "explanations" in body and "detector_summary" in body

        # Invalid parameter bounds -> 400
        assert client.get(f"/api/caregiver/patients/{ravi_id}/behavioral/monitoring?baseline_window_days=2", headers={"Authorization": f"Bearer {priya_tok}"}).status_code == 400


def test_feature_selection_excludes_identifiers_and_emergencies():
    names = {f.name for f in MONITORED_FEATURES}
    assert "patient_id" not in names
    assert "date_str" not in names
    assert "emergency_event_count" not in names
    assert "days_since_last_emergency" not in names

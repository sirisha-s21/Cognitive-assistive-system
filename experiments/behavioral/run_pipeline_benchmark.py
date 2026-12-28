"""
Reproducible Phase 3 Synthetic Behavioral Pipeline Benchmark & Export Script.

Runs entirely against an isolated temporary SQLite database (never touches data/app.db)
with 5 synthetic patients over 45 days (~900 reminder events + activity completions +
voice metadata + alerts), exports sample CSV/JSON outputs to experiments/behavioral/,
and measures stage-by-stage latency and peak traced memory.
"""
import csv
import json
import os
import platform
import random
import shutil
import sys
import tempfile
import time
import tracemalloc
from datetime import date, datetime, timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

_TMP_DIR = tempfile.mkdtemp(prefix="cog_p3_bench_")
_TMP_DB = Path(_TMP_DIR) / "behavioral_bench.db"
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP_DB}"
os.environ["APP_ENV"] = "testing"
os.environ["SECRET_KEY"] = "behavioral-bench-key"
os.environ["AUTO_INIT_DB"] = "false"
os.environ["AUTO_SEED_DB"] = "false"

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
from app.ml.behavioral.feature_extractor import BehavioralFeaturePipeline
from app.ml.behavioral.feature_registry import get_feature_registry
from app.services.auth_service import AuthService

OUT_DIR = PROJECT_ROOT / "experiments" / "behavioral"


def _seed_synthetic_cohort(db, n_patients: int = 5, n_days: int = 45, seed: int = 42):
    rng = random.Random(seed)
    end_day = date(2026, 12, 27)
    start_day = end_day - timedelta(days=n_days - 1)
    pw_hash = AuthService.hash_password("SyntheticBench123")
    patient_ids = []

    for p_idx in range(1, n_patients + 1):
        u = User(
            name=f"Synthetic Patient {p_idx}",
            email=f"synth.p{p_idx}@example.invalid",
            password_hash=pw_hash,
            role="patient",
        )
        db.add(u)
        db.flush()
        pat = PatientProfile(user_id=u.id, preferred_name=f"Synth{p_idx}", age=70 + p_idx)
        db.add(pat)
        db.flush()
        patient_ids.append(pat.id)

        act = Activity(patient_id=pat.id, title="Morning Routine", category="routine")
        db.add(act)
        db.flush()

        for d_off in range(n_days):
            cur_d = start_day + timedelta(days=d_off)
            # 4 scheduled reminders per day
            for rtype, tstr in [("medication", "08:30"), ("meal", "09:00"), ("activity", "16:30"), ("meal", "19:00")]:
                sched_dt = datetime.strptime(f"{cur_d.isoformat()} {tstr}", "%Y-%m-%d %H:%M")
                roll = rng.random()
                if roll < 0.78:
                    status = "completed"
                    ack_dt = sched_dt + timedelta(minutes=rng.randint(1, 10))
                    comp_dt = ack_dt + timedelta(minutes=rng.randint(2, 18))
                elif roll < 0.90:
                    status = "acknowledged"
                    ack_dt = sched_dt + timedelta(minutes=rng.randint(2, 20))
                    comp_dt = None
                else:
                    status = "ignored"
                    ack_dt = None
                    comp_dt = None

                rem = Reminder(
                    patient_id=pat.id,
                    title=f"Synthetic {rtype}",
                    reminder_type=rtype,
                    date_str=cur_d.isoformat(),
                    time_str=tstr,
                    voice_message="Reminder",
                    status=status,
                    created_at=sched_dt - timedelta(hours=1),
                    completed_at=comp_dt,
                )
                db.add(rem)
                db.flush()

                db.add(ReminderEvent(
                    reminder_id=rem.id, patient_id=pat.id, event_type="created",
                    previous_status=None, new_status="pending", scheduled_for=sched_dt,
                    event_timestamp=sched_dt - timedelta(hours=1),
                ))
                if rng.random() < 0.15:
                    db.add(ReminderEvent(
                        reminder_id=rem.id, patient_id=pat.id, event_type="snoozed",
                        previous_status="pending", new_status="snoozed", scheduled_for=sched_dt,
                        event_timestamp=sched_dt + timedelta(minutes=1), snooze_minutes=10,
                        response_delay_seconds=60,
                    ))
                if ack_dt:
                    db.add(ReminderEvent(
                        reminder_id=rem.id, patient_id=pat.id, event_type="acknowledged",
                        previous_status="pending", new_status="acknowledged", scheduled_for=sched_dt,
                        event_timestamp=ack_dt, response_delay_seconds=int((ack_dt - sched_dt).total_seconds()),
                    ))
                if comp_dt:
                    db.add(ReminderEvent(
                        reminder_id=rem.id, patient_id=pat.id, event_type="completed",
                        previous_status="acknowledged", new_status="completed", scheduled_for=sched_dt,
                        event_timestamp=comp_dt, response_delay_seconds=int((comp_dt - sched_dt).total_seconds()),
                    ))
                if status == "ignored":
                    db.add(ReminderEvent(
                        reminder_id=rem.id, patient_id=pat.id, event_type="ignored",
                        previous_status="pending", new_status="ignored", scheduled_for=sched_dt,
                        event_timestamp=sched_dt + timedelta(minutes=30), response_delay_seconds=1800,
                    ))

            if rng.random() < 0.8:
                db.add(ActivityCompletion(
                    activity_id=act.id,
                    completed_at=datetime.combine(cur_d, datetime.min.time()) + timedelta(hours=10),
                    duration_seconds=rng.randint(110, 260),
                ))

            if rng.random() < 0.04:
                db.add(EmergencyAlert(
                    patient_id=pat.id,
                    triggered_at=datetime.combine(cur_d, datetime.min.time()) + timedelta(hours=15),
                    status="resolved",
                    notes="Synthetic benchmark record",
                ))

            for _ in range(rng.randint(0, 3)):
                db.add(VoiceInteractionEvent(
                    patient_id=pat.id,
                    predicted_intent=rng.choice(["TIME", "MEDICATION", "MEAL", "UNKNOWN"]),
                    engine="ml",
                    confidence=round(rng.uniform(0.35, 0.95), 4),
                    fallback_used=False,
                    outcome_category="answered",
                    event_timestamp=datetime.combine(cur_d, datetime.min.time()) + timedelta(hours=rng.randint(8, 20)),
                ))

    db.commit()
    return patient_ids, end_day


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        patient_ids, end_day = _seed_synthetic_cohort(db, n_patients=5, n_days=45, seed=42)
        as_of_dt = datetime.combine(end_day, datetime.max.time()).replace(microsecond=0)

        all_daily, all_weekly, all_baseline, all_quality = [], [], [], []
        stage_totals = {
            "event_collection": [],
            "event_normalization": [],
            "daily_features": [],
            "weekly_features": [],
            "baseline_computation": [],
            "data_quality_report": [],
            "total": [],
        }

        tracemalloc.start()
        t_all0 = time.perf_counter()
        # Run 3 repeats across 5 patients = 15 pipeline runs (30-day window)
        for rep in range(3):
            for pid in patient_ids:
                res = BehavioralFeaturePipeline.run_for_patient(
                    db, patient_id=pid, window_days=30, end_date=end_day, as_of=as_of_dt
                )
                for k in stage_totals:
                    stage_totals[k].append(res["timings_ms"][k])
                if rep == 0:
                    all_daily.extend(res["daily_features"])
                    all_weekly.extend(res["weekly_features"])
                    all_baseline.append(res["baseline"])
                    all_quality.append({k: v for k, v in res["data_quality"].items() if k != "issues"})
        total_elapsed_ms = (time.perf_counter() - t_all0) * 1000.0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        def _write_csv(path: Path, rows: list):
            if not rows:
                return
            with open(path, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        _write_csv(OUT_DIR / "daily_features.csv", all_daily)
        _write_csv(OUT_DIR / "weekly_features.csv", all_weekly)
        _write_csv(OUT_DIR / "baseline_features.csv", all_baseline)

        with open(OUT_DIR / "data_quality_report.json", "w", encoding="utf-8") as f:
            json.dump(all_quality, f, indent=2)

        with open(OUT_DIR / "feature_metadata.json", "w", encoding="utf-8") as f:
            json.dump({
                "provenance": "synthetic_benchmark_cohort",
                "note": "Generated from synthetic non-patient test data over 45 days for 5 synthetic IDs.",
                "feature_count": len(get_feature_registry()),
                "features": get_feature_registry(),
            }, f, indent=2)

        import statistics
        perf = {
            "hardware_environment": {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "processor": platform.processor(),
            },
            "cohort": {"patients": 5, "history_days_seeded": 45, "window_days_extracted": 30, "repeats": 3, "total_runs": 15},
            "total_batch_time_ms": round(total_elapsed_ms, 3),
            "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 4),
            "mean_stage_ms": {k: round(statistics.mean(v), 4) for k, v in stage_totals.items()},
            "p95_stage_ms": {k: round(sorted(v)[int(0.95 * (len(v) - 1))], 4) for k, v in stage_totals.items()},
        }
        with open(OUT_DIR / "performance_benchmarks.json", "w", encoding="utf-8") as f:
            json.dump(perf, f, indent=2)

        print(json.dumps({"benchmarks": perf, "baseline_sample": all_baseline[0]}, indent=2))
    finally:
        db.close()
        engine.dispose()
        shutil.rmtree(_TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()

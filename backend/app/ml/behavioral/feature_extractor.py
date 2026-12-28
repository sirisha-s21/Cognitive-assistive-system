"""
End-to-End Chronological Behavioral Feature Pipeline Orchestrator (Phase 3).

Combines:
1. Patient-scoped event collection (`collect_patient_events`)
2. Normalization & transition deduplication (`normalize_patient_events`)
3. Daily & causal rolling feature extraction (`build_daily_features`)
4. ISO Monday–Sunday weekly aggregation (`build_weekly_features`)
5. Patient-specific causal baseline computation (`compute_patient_baseline`)
6. Data-quality reporting (`build_data_quality_report`)
"""
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.ml.behavioral.baseline import compute_patient_baseline
from app.ml.behavioral.daily_features import build_daily_features
from app.ml.behavioral.data_quality import build_data_quality_report
from app.ml.behavioral.event_collector import collect_patient_events
from app.ml.behavioral.event_normalizer import normalize_patient_events
from app.ml.behavioral.weekly_features import build_weekly_features


class BehavioralFeaturePipeline:
    """Orchestrates deterministic, patient-scoped feature generation."""

    @staticmethod
    def run_for_patient(
        db: Session,
        patient_id: int,
        window_days: int = 30,
        end_date: Optional[date] = None,
        as_of: Optional[datetime] = None,
        min_history_days: int = 7,
    ) -> Dict[str, Any]:
        if window_days < 1 or window_days > 365:
            raise ValueError("window_days must be between 1 and 365.")

        cutoff_dt = as_of or datetime.now()
        target_end = end_date or cutoff_dt.date()
        # Prevent end_date from exceeding cutoff_dt.date() so future days are never synthesized
        if target_end > cutoff_dt.date():
            target_end = cutoff_dt.date()
        target_start = target_end - timedelta(days=window_days - 1)

        t0 = time.perf_counter()
        raw = collect_patient_events(db, patient_id=patient_id, as_of=cutoff_dt)
        t1 = time.perf_counter()

        normalized = normalize_patient_events(raw)
        t2 = time.perf_counter()

        daily = build_daily_features(normalized, start_date=target_start, end_date=target_end)
        t3 = time.perf_counter()

        weekly = build_weekly_features(daily)
        t4 = time.perf_counter()

        baseline = compute_patient_baseline(
            daily_records=daily,
            weekly_records=weekly,
            reference_date=target_end + timedelta(days=1),
            window_days=window_days,
            min_history_days=min_history_days,
        )
        t5 = time.perf_counter()

        quality_report = build_data_quality_report(
            normalized=normalized,
            daily_records=daily,
            start_date=target_start,
            end_date=target_end,
            min_history_days=min_history_days,
        )
        t6 = time.perf_counter()

        return {
            "patient_id": patient_id,
            "window_days": window_days,
            "window_start": target_start.isoformat(),
            "window_end": target_end.isoformat(),
            "as_of": cutoff_dt.isoformat(),
            "daily_features": daily,
            "weekly_features": weekly,
            "baseline": baseline,
            "data_quality": quality_report,
            "timings_ms": {
                "event_collection": round((t1 - t0) * 1000.0, 4),
                "event_normalization": round((t2 - t1) * 1000.0, 4),
                "daily_features": round((t3 - t2) * 1000.0, 4),
                "weekly_features": round((t4 - t3) * 1000.0, 4),
                "baseline_computation": round((t5 - t4) * 1000.0, 4),
                "data_quality_report": round((t6 - t5) * 1000.0, 4),
                "total": round((t6 - t0) * 1000.0, 4),
            },
        }

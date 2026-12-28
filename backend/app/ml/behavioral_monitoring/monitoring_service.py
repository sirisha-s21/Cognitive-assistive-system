"""
Phase 4 Personalized Behavioral Deviation Monitoring Orchestrator.

Data flow:
    Phase 3 BehavioralFeaturePipeline (strictly causal `as_of`)
      -> chronological split (`baseline < eval_start <= recent <= eval_end`)
      -> MAD detector (personalized, direction-sensitive, zero-MAD safe)
      -> Isolation Forest detector (personalized, baseline-only training)
      -> transparent severity classification
      -> deterministic template explanations
      -> conservative caregiver notification policy (never triggers SOS)
"""
import time
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.ml.behavioral.feature_extractor import BehavioralFeaturePipeline
from app.ml.behavioral_monitoring.alert_policy import evaluate_alert_policy
from app.ml.behavioral_monitoring.explanation_engine import generate_explanations
from app.ml.behavioral_monitoring.feature_preprocessor import (
    split_chronological_windows,
)
from app.ml.behavioral_monitoring.isolation_forest_detector import run_iforest_detector
from app.ml.behavioral_monitoring.mad_detector import run_mad_detector
from app.ml.behavioral_monitoring.monitoring_config import MonitoringConfig
from app.ml.behavioral_monitoring.severity_classifier import classify_severity


class BehavioralMonitoringPipeline:
    """Evaluates behavioral deviation strictly per patient against their own history."""

    @staticmethod
    def evaluate_daily_records(
        patient_id: int,
        daily_records: List[Dict[str, Any]],
        data_quality: Dict[str, Any],
        eval_end: date,
        recent_window_days: Optional[int] = None,
        config: MonitoringConfig = MonitoringConfig(),
        last_notification_date: Optional[date] = None,
        last_notified_severity: Optional[str] = None,
        iforest_bundle: Optional[Dict[str, Any]] = None,
        run_iforest: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        eff_recent_days = recent_window_days or config.recent_window_days
        if eff_recent_days < 1 or eff_recent_days > 30:
            raise ValueError("recent_window_days must be between 1 and 30.")
        eval_start = eval_end - timedelta(days=eff_recent_days - 1)

        windows = split_chronological_windows(
            daily_records=daily_records,
            eval_start=eval_start,
            eval_end=eval_end,
            config=config,
        )
        t1 = time.perf_counter()

        mad_result = run_mad_detector(windows, config=config)
        t2 = time.perf_counter()

        if run_iforest or iforest_bundle is not None:
            iforest_result = run_iforest_detector(windows, config=config, bundle=iforest_bundle)
        else:
            iforest_result = {
                "method": "isolation_forest",
                "model_version": config.iforest_model_version,
                "status": "not_run_default_mad_primary",
                "baseline_observed_days": windows.baseline_observed_days,
                "min_history_days_required": config.min_history_days,
                "feature_names": [],
                "recent_evaluated_days": 0,
                "flagged_dates": [],
                "flagged_ratio": 0.0,
                "recent_median_score": None,
                "baseline_score_threshold": None,
                "daily_scores": [],
                "anomaly_detected": False,
            }
        t3 = time.perf_counter()

        dq_status = data_quality.get("quality_status", "unknown")
        severity_result = classify_severity(
            mad_result=mad_result,
            iforest_result=iforest_result,
            data_quality_status=dq_status,
            baseline_observed_days=windows.baseline_observed_days,
            config=config,
        )

        baseline_window_str = (
            f"{windows.baseline_window_start} to {windows.baseline_window_end}"
            if windows.baseline_window_start and windows.baseline_window_end
            else "unavailable"
        )
        recent_window_str = (
            f"{windows.recent_window_start} to {windows.recent_window_end}"
            if windows.recent_window_start and windows.recent_window_end
            else f"{eval_start.isoformat()} to {eval_end.isoformat()}"
        )

        explanations = generate_explanations(
            mad_result=mad_result,
            iforest_result=iforest_result,
            severity_result=severity_result,
            data_quality=data_quality,
            baseline_window=baseline_window_str,
            recent_window=recent_window_str,
        )
        t4 = time.perf_counter()

        alert_decision = evaluate_alert_policy(
            severity_result=severity_result,
            data_quality_status=dq_status,
            eval_date=eval_end,
            last_notification_date=last_notification_date,
            last_notified_severity=last_notified_severity,
            config=config,
        )

        # Emergency events provided strictly as non-scoring context
        recent_emergency_count = sum(
            int(r.get("emergency_event_count", 0)) for r in windows.recent_rows
        )

        return {
            "patient_id": patient_id,
            "model_version": config.model_version,
            "primary_detector": "mad",
            "clinical_diagnosis": False,
            "status": severity_result["severity"],
            "baseline_confidence": severity_result["baseline_confidence"],
            "baseline_window": {
                "start": windows.baseline_window_start,
                "end": windows.baseline_window_end,
                "observed_days": windows.baseline_observed_days,
                "min_history_days_required": config.min_history_days,
                "preferred_history_days": config.preferred_history_days,
            },
            "evaluation_window": {
                "start": eval_start.isoformat(),
                "end": eval_end.isoformat(),
                "observed_days": windows.recent_observed_days,
                "days": eff_recent_days,
            },
            "severity": severity_result,
            "detectors": {
                "mad": mad_result,
                "isolation_forest": iforest_result,
            },
            "explanations": explanations,
            "alert_policy": alert_decision,
            "data_quality": {
                "quality_status": dq_status,
                "provenance_summary": data_quality.get("provenance_summary", {}),
                "timezone_assumption": data_quality.get("timezone_assumption", ""),
            },
            "context": {
                "recent_emergency_events_context_only": recent_emergency_count,
                "note": "Emergency counts are displayed as context only and are excluded from anomaly scoring.",
            },
            "timings_ms": {
                "window_preprocessing": round((t1 - t0) * 1000.0, 4),
                "mad_detection": round((t2 - t1) * 1000.0, 4),
                "iforest_detection": round((t3 - t2) * 1000.0, 4),
                "explanation_generation": round((t4 - t3) * 1000.0, 4),
                "total": round((t4 - t0) * 1000.0, 4),
            },
        }

    @staticmethod
    def run_for_patient(
        db: Session,
        patient_id: int,
        baseline_window_days: int = 30,
        recent_window_days: int = 7,
        end_date: Optional[date] = None,
        as_of: Optional[datetime] = None,
        config: MonitoringConfig = MonitoringConfig(),
        run_iforest: bool = False,
    ) -> Dict[str, Any]:
        if baseline_window_days < 7 or baseline_window_days > 180:
            raise ValueError("baseline_window_days must be between 7 and 180.")
        if recent_window_days < 1 or recent_window_days > 30:
            raise ValueError("recent_window_days must be between 1 and 30.")

        cutoff_dt = as_of or datetime.now()
        target_end = end_date or cutoff_dt.date()
        if target_end > cutoff_dt.date():
            target_end = cutoff_dt.date()

        total_days = baseline_window_days + recent_window_days
        eff_config = MonitoringConfig(
            min_history_days=config.min_history_days,
            preferred_history_days=config.preferred_history_days,
            baseline_window_days=baseline_window_days,
            recent_window_days=recent_window_days,
            mad_consistency_constant=config.mad_consistency_constant,
            min_persistence_days=config.min_persistence_days,
            iforest_n_estimators=config.iforest_n_estimators,
            iforest_random_state=config.iforest_random_state,
            iforest_contamination=config.iforest_contamination,
            iforest_score_quantile=config.iforest_score_quantile,
            iforest_min_features=config.iforest_min_features,
            iforest_min_flagged_days_ratio=config.iforest_min_flagged_days_ratio,
            alert_cooldown_days=config.alert_cooldown_days,
        )

        t_feat0 = time.perf_counter()
        feat_out = BehavioralFeaturePipeline.run_for_patient(
            db=db,
            patient_id=patient_id,
            window_days=total_days,
            end_date=target_end,
            as_of=cutoff_dt,
            min_history_days=config.min_history_days,
        )
        t_feat1 = time.perf_counter()

        mon_out = BehavioralMonitoringPipeline.evaluate_daily_records(
            patient_id=patient_id,
            daily_records=feat_out["daily_features"],
            data_quality=feat_out["data_quality"],
            eval_end=target_end,
            recent_window_days=recent_window_days,
            config=eff_config,
            run_iforest=run_iforest,
        )
        feat_ms = round((t_feat1 - t_feat0) * 1000.0, 4)
        mon_out["timings_ms"]["feature_retrieval"] = feat_ms
        mon_out["timings_ms"]["total_end_to_end"] = round(
            feat_ms + mon_out["timings_ms"]["total"], 4
        )
        return mon_out

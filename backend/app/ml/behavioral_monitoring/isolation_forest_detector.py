"""
Personalized Per-Patient Isolation Forest Detector (Phase 4).

Design rules:
- Trains strictly on the individual patient's historical baseline rows (`< eval_start`).
- Never mixes different patients' behavioral records.
- Never includes the current evaluation observation or future observations in training.
- Uses baseline-fitted median imputation & IQR scaling (`feature_preprocessor.py`).
- Returns `insufficient_history` cleanly when baseline days or usable features fall
  below configured thresholds.
- Never presents raw Isolation Forest decision scores as clinical probabilities.
"""
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.ensemble import IsolationForest

from app.ml.behavioral_monitoring.feature_preprocessor import (
    PreparedPatientWindows,
    fit_robust_matrix_params,
    transform_rows_to_matrix,
)
from app.ml.behavioral_monitoring.monitoring_config import MonitoringConfig


def _has_informative_variance(X: np.ndarray) -> bool:
    """Checks if at least one column in X has non-zero variance."""
    if X.shape[0] < 2 or X.shape[1] == 0:
        return False
    return bool(np.any(np.std(X, axis=0) > 1e-9))


def fit_patient_iforest(
    windows: PreparedPatientWindows,
    config: MonitoringConfig = MonitoringConfig(),
) -> Optional[Dict[str, Any]]:
    """
    Fits a personalized IsolationForest strictly on `windows.baseline_rows`.
    Returns model bundle dict or `None` if history/features are insufficient.
    """
    if windows.baseline_observed_days < config.min_history_days:
        return None
    if len(windows.active_feature_names) < config.iforest_min_features:
        return None

    # Use observed baseline rows only so empty calendar days do not skew trees
    train_rows = [r for r in windows.baseline_rows if r.get("has_any_observed_data", False)]
    if len(train_rows) < config.min_history_days:
        return None

    X_train, medians, scales = fit_robust_matrix_params(train_rows, windows.active_feature_names)
    model = IsolationForest(
        n_estimators=config.iforest_n_estimators,
        contamination=config.iforest_contamination,
        random_state=config.iforest_random_state,
        n_jobs=1,  # Deterministic CPU single-thread execution for tiny per-patient matrices
    )
    model.fit(X_train)
    train_scores = model.decision_function(X_train)
    score_threshold = float(np.quantile(train_scores, config.iforest_score_quantile))
    # Cap threshold slightly below 0 if constant training data yielded identical positive scores
    constant_baseline = not _has_informative_variance(X_train)
    return {
        "model": model,
        "feature_names": list(windows.active_feature_names),
        "medians": medians,
        "scales": scales,
        "train_score_threshold": score_threshold,
        "train_score_median": float(np.median(train_scores)),
        "train_rows_count": len(train_rows),
        "constant_baseline": constant_baseline,
        "model_version": config.iforest_model_version,
    }


def run_iforest_detector(
    windows: PreparedPatientWindows,
    config: MonitoringConfig = MonitoringConfig(),
    bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evaluates recent observed days against the patient's personalized IsolationForest.
    """
    if windows.baseline_observed_days < config.min_history_days:
        return {
            "method": "isolation_forest",
            "model_version": config.iforest_model_version,
            "status": "insufficient_history",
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

    fitted = bundle if bundle is not None else fit_patient_iforest(windows, config=config)
    if fitted is None:
        return {
            "method": "isolation_forest",
            "model_version": config.iforest_model_version,
            "status": "insufficient_features",
            "baseline_observed_days": windows.baseline_observed_days,
            "min_history_days_required": config.min_history_days,
            "feature_names": windows.active_feature_names,
            "recent_evaluated_days": 0,
            "flagged_dates": [],
            "flagged_ratio": 0.0,
            "recent_median_score": None,
            "baseline_score_threshold": None,
            "daily_scores": [],
            "anomaly_detected": False,
        }

    eval_rows = [r for r in windows.recent_rows if r.get("has_any_observed_data", False)]
    if not eval_rows:
        return {
            "method": "isolation_forest",
            "model_version": fitted["model_version"],
            "status": "missing_recent_data",
            "baseline_observed_days": windows.baseline_observed_days,
            "min_history_days_required": config.min_history_days,
            "feature_names": fitted["feature_names"],
            "recent_evaluated_days": 0,
            "flagged_dates": [],
            "flagged_ratio": 0.0,
            "recent_median_score": None,
            "baseline_score_threshold": round(fitted["train_score_threshold"], 4),
            "daily_scores": [],
            "anomaly_detected": False,
        }

    X_eval = transform_rows_to_matrix(
        eval_rows,
        fitted["feature_names"],
        fitted["medians"],
        fitted["scales"],
    )
    scores = fitted["model"].decision_function(X_eval)
    threshold = fitted["train_score_threshold"]

    daily_scores: List[Dict[str, Any]] = []
    flagged_dates: List[str] = []
    for row, sc in zip(eval_rows, scores):
        score_f = float(sc)
        # Constant-baseline guard: if baseline was completely constant, only flag rows
        # that actually moved away from the baseline median vector in scaled space.
        if fitted["constant_baseline"]:
            row_vec = X_eval[len(daily_scores)]
            flagged = bool(np.linalg.norm(row_vec) > 0.15)
        else:
            # Strict tail criterion avoids double-triggering on normal finite-sample scores
            eff_thresh = min(threshold, 0.0)
            flagged = bool(score_f < eff_thresh)
        if flagged:
            flagged_dates.append(row["date_str"])
        daily_scores.append({
            "date_str": row["date_str"],
            "decision_score": round(score_f, 4),
            "flagged": flagged,
        })

    flagged_ratio = len(flagged_dates) / len(eval_rows) if eval_rows else 0.0
    detected = (
        len(flagged_dates) >= config.min_persistence_days
        and flagged_ratio >= config.iforest_min_flagged_days_ratio
    ) or (len(eval_rows) == 1 and len(flagged_dates) == 1)

    return {
        "method": "isolation_forest",
        "model_version": fitted["model_version"],
        "status": "evaluated",
        "baseline_observed_days": windows.baseline_observed_days,
        "min_history_days_required": config.min_history_days,
        "feature_names": fitted["feature_names"],
        "constant_baseline": fitted["constant_baseline"],
        "recent_evaluated_days": len(eval_rows),
        "flagged_dates": flagged_dates,
        "flagged_ratio": round(flagged_ratio, 4),
        "recent_median_score": round(float(np.median(scores)), 4),
        "baseline_score_threshold": round(threshold, 4),
        "daily_scores": daily_scores,
        "anomaly_detected": detected,
    }

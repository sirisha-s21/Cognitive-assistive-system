"""
Feature Preprocessor for Phase 4 Behavioral Deviation Monitoring.

Guarantees:
- Uses strictly curated feature subset (`MONITORED_FEATURES`); never includes
  `patient_id`, dates, names, or emergency counts as ML features.
- Splits chronologically into strictly historical baseline rows (`date < eval_start`)
  and recent evaluation rows (`eval_start <= date <= eval_end`).
- Preserves `None` (missing/unscheduled) distinctly from `0.0` for MAD statistics.
- Fits median imputation & IQR scaling parameters ONLY on historical baseline rows
  for Isolation Forest (zero leakage from evaluation or future rows).
"""
from dataclasses import dataclass
from datetime import date
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.ml.behavioral_monitoring.monitoring_config import (
    MONITORED_FEATURES,
    MonitoringConfig,
)


@dataclass
class PreparedPatientWindows:
    baseline_rows: List[Dict[str, Any]]
    recent_rows: List[Dict[str, Any]]
    baseline_dates: List[str]
    recent_dates: List[str]
    baseline_observed_days: int
    recent_observed_days: int
    baseline_window_start: Optional[str]
    baseline_window_end: Optional[str]
    recent_window_start: Optional[str]
    recent_window_end: Optional[str]
    feature_valid_counts: Dict[str, int]
    active_feature_names: List[str]


def _extract_float(row: Dict[str, Any], key: str) -> Optional[float]:
    val = row.get(key)
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if np.isnan(fval) or np.isinf(fval):
        return None
    return fval


def split_chronological_windows(
    daily_records: List[Dict[str, Any]],
    eval_start: date,
    eval_end: date,
    config: MonitoringConfig,
) -> PreparedPatientWindows:
    """Splits daily records into strictly prior baseline vs recent evaluation windows."""
    ordered = sorted(daily_records, key=lambda r: r["date_str"])

    prior_all = [r for r in ordered if date.fromisoformat(r["date_str"]) < eval_start]
    # Limit baseline window to the most recent `baseline_window_days` prior days
    baseline_rows = prior_all[-config.baseline_window_days:] if config.baseline_window_days > 0 else prior_all

    recent_rows = [
        r for r in ordered
        if eval_start <= date.fromisoformat(r["date_str"]) <= eval_end
    ]

    baseline_observed = [r for r in baseline_rows if r.get("has_any_observed_data", False)]
    recent_observed = [r for r in recent_rows if r.get("has_any_observed_data", False)]

    feature_valid_counts: Dict[str, int] = {}
    active_features: List[str] = []
    for spec in MONITORED_FEATURES:
        cnt = sum(1 for r in baseline_rows if _extract_float(r, spec.name) is not None)
        feature_valid_counts[spec.name] = cnt
        if cnt >= config.min_history_days:
            # Activity counts are only meaningful if patient has at least 1 recorded activity day in baseline
            if spec.name == "completed_activity_count":
                if any((_extract_float(r, spec.name) or 0.0) > 0 for r in baseline_rows):
                    active_features.append(spec.name)
            else:
                active_features.append(spec.name)

    return PreparedPatientWindows(
        baseline_rows=baseline_rows,
        recent_rows=recent_rows,
        baseline_dates=[r["date_str"] for r in baseline_rows],
        recent_dates=[r["date_str"] for r in recent_rows],
        baseline_observed_days=len(baseline_observed),
        recent_observed_days=len(recent_observed),
        baseline_window_start=baseline_rows[0]["date_str"] if baseline_rows else None,
        baseline_window_end=baseline_rows[-1]["date_str"] if baseline_rows else None,
        recent_window_start=recent_rows[0]["date_str"] if recent_rows else None,
        recent_window_end=recent_rows[-1]["date_str"] if recent_rows else None,
        feature_valid_counts=feature_valid_counts,
        active_feature_names=active_features,
    )


def fit_robust_matrix_params(
    baseline_rows: List[Dict[str, Any]],
    feature_names: List[str],
) -> Tuple[np.ndarray, Dict[str, float], Dict[str, float]]:
    """
    Fits median imputation values and IQR scaling factors strictly on baseline_rows.
    Returns `(X_baseline_scaled, medians_by_feature, scales_by_feature)`.
    """
    medians: Dict[str, float] = {}
    scales: Dict[str, float] = {}

    for fname in feature_names:
        vals = [v for r in baseline_rows if (v := _extract_float(r, fname)) is not None]
        if not vals:
            medians[fname] = 0.0
            scales[fname] = 1.0
            continue
        arr = np.asarray(vals, dtype=float)
        med = float(np.median(arr))
        q75, q25 = np.percentile(arr, [75, 25])
        iqr = float(q75 - q25)
        medians[fname] = med
        scales[fname] = iqr if iqr > 1e-9 else 1.0

    X = transform_rows_to_matrix(baseline_rows, feature_names, medians, scales)
    return X, medians, scales


def transform_rows_to_matrix(
    rows: List[Dict[str, Any]],
    feature_names: List[str],
    medians: Dict[str, float],
    scales: Dict[str, float],
) -> np.ndarray:
    """Transforms rows into a centered/scaled numpy matrix using baseline-fitted stats."""
    mat = np.zeros((len(rows), len(feature_names)), dtype=float)
    for i, row in enumerate(rows):
        for j, fname in enumerate(feature_names):
            raw = _extract_float(row, fname)
            val = medians[fname] if raw is None else raw
            mat[i, j] = (val - medians[fname]) / scales[fname]
    return mat


def get_feature_series(rows: List[Dict[str, Any]], feature_name: str) -> List[Tuple[str, float]]:
    """Returns `(date_str, float_value)` pairs excluding missing (`None`) observations."""
    out: List[Tuple[str, float]] = []
    for r in rows:
        val = _extract_float(r, feature_name)
        if val is not None:
            out.append((r["date_str"], val))
    return out

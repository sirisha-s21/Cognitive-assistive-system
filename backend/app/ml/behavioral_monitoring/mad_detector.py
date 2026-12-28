"""
Personalized Median Absolute Deviation (MAD) Detector (Phase 4).

Formula:
    modified_z = 0.6745 * (current_value - historical_median) / MAD

Zero-MAD handling:
- When MAD == 0 (constant historical baseline), never divides by zero.
- Uses a documented feature-specific `min_meaningful_delta` fallback to compute a
  bounded synthetic z-equivalent only when the shift exceeds that delta, explicitly
  recording `zero_mad_fallback=True` for transparency.
- Respects feature-specific directionality (`lower_is_deviation`,
  `higher_is_deviation`, `bidirectional`).
"""
from statistics import median
from typing import Any, Dict, List, Optional

from app.ml.behavioral_monitoring.feature_preprocessor import (
    PreparedPatientWindows,
    get_feature_series,
)
from app.ml.behavioral_monitoring.monitoring_config import (
    FEATURE_SPEC_BY_NAME,
    MONITORED_FEATURES,
    MonitoringConfig,
    MonitoredFeatureSpec,
)


def _compute_mad(values: List[float], med: float) -> float:
    return float(median([abs(v - med) for v in values]))


def _is_directional_deviation(
    spec: MonitoredFeatureSpec,
    delta: float,
    mod_z: float,
    z_threshold: float,
) -> bool:
    if spec.direction == "lower_is_deviation":
        return delta < 0 and (-mod_z) >= z_threshold
    if spec.direction == "higher_is_deviation":
        return delta > 0 and mod_z >= z_threshold
    return abs(mod_z) >= z_threshold


def run_mad_detector(
    windows: PreparedPatientWindows,
    config: MonitoringConfig = MonitoringConfig(),
) -> Dict[str, Any]:
    """
    Runs personalized MAD-based deviation detection across all curated features.
    Returns structured status, per-feature findings, and day-level anomaly flags.
    """
    if windows.baseline_observed_days < config.min_history_days:
        return {
            "method": "mad",
            "model_version": config.mad_model_version,
            "status": "insufficient_history",
            "baseline_observed_days": windows.baseline_observed_days,
            "min_history_days_required": config.min_history_days,
            "feature_results": [],
            "flagged_features": [],
            "daily_flags": {},
            "anomaly_detected": False,
        }

    feature_results: List[Dict[str, Any]] = []
    flagged_features: List[Dict[str, Any]] = []
    daily_flag_map: Dict[str, List[str]] = {d: [] for d in windows.recent_dates}

    for spec in MONITORED_FEATURES:
        # Never treat completely unrecorded days (has_any_observed_data=False) as 0 activities
        if spec.name == "completed_activity_count":
            base_src = [r for r in windows.baseline_rows if r.get("has_any_observed_data", False)]
            rec_src = [r for r in windows.recent_rows if r.get("has_any_observed_data", False)]
        else:
            base_src = windows.baseline_rows
            rec_src = windows.recent_rows
        hist_pairs = get_feature_series(base_src, spec.name)
        recent_pairs = get_feature_series(rec_src, spec.name)

        if len(hist_pairs) < config.min_history_days:
            feature_results.append({
                "feature": spec.name,
                "display_name": spec.display_name,
                "unit": spec.unit,
                "direction": spec.direction,
                "status": "insufficient_data",
                "baseline_valid_days": len(hist_pairs),
                "recent_valid_days": len(recent_pairs),
                "baseline_median": None,
                "mad": None,
                "recent_median": None,
                "modified_z": None,
                "delta": None,
                "zero_mad_fallback": False,
                "flagged_recent_days": 0,
                "flagged_dates": [],
            })
            continue

        if not recent_pairs:
            feature_results.append({
                "feature": spec.name,
                "display_name": spec.display_name,
                "unit": spec.unit,
                "direction": spec.direction,
                "status": "missing_recent_data",
                "baseline_valid_days": len(hist_pairs),
                "recent_valid_days": 0,
                "baseline_median": round(float(median([v for _, v in hist_pairs])), 4),
                "mad": round(_compute_mad([v for _, v in hist_pairs], float(median([v for _, v in hist_pairs]))), 4),
                "recent_median": None,
                "modified_z": None,
                "delta": None,
                "zero_mad_fallback": False,
                "flagged_recent_days": 0,
                "flagged_dates": [],
            })
            continue

        # Activity count guard: do not flag 0 when patient has zero historical activity logs
        if spec.name == "completed_activity_count" and all(v == 0.0 for _, v in hist_pairs):
            feature_results.append({
                "feature": spec.name,
                "display_name": spec.display_name,
                "unit": spec.unit,
                "direction": spec.direction,
                "status": "not_used_in_baseline",
                "baseline_valid_days": len(hist_pairs),
                "recent_valid_days": len(recent_pairs),
                "baseline_median": 0.0,
                "mad": 0.0,
                "recent_median": round(float(median([v for _, v in recent_pairs])), 4),
                "modified_z": None,
                "delta": None,
                "zero_mad_fallback": True,
                "flagged_recent_days": 0,
                "flagged_dates": [],
            })
            continue

        hist_vals = [v for _, v in hist_pairs]
        recent_vals = [v for _, v in recent_pairs]
        hist_med = float(median(hist_vals))
        mad_val = _compute_mad(hist_vals, hist_med)
        recent_med = float(median(recent_vals))
        delta_med = recent_med - hist_med

        zero_mad_fallback = mad_val <= 1e-9

        def _score_value(val: float) -> float:
            d = val - hist_med
            if not zero_mad_fallback:
                return config.mad_consistency_constant * d / mad_val
            # Constant baseline fallback: ratio relative to minimum meaningful delta
            # Only triggers >= mild threshold when |delta| >= min_meaningful_delta
            if abs(d) < spec.min_meaningful_delta:
                return 0.0
            ratio = d / spec.min_meaningful_delta
            # Scale so 1.0 * min_meaningful_delta maps to mild_z_threshold
            return ratio * spec.mild_z_threshold

        window_z = _score_value(recent_med)
        flagged_dates: List[str] = []
        sig_dates: List[str] = []
        for d_str, val in recent_pairs:
            dv = val - hist_med
            zv = _score_value(val)
            if _is_directional_deviation(spec, dv, zv, spec.mild_z_threshold):
                flagged_dates.append(d_str)
                daily_flag_map.setdefault(d_str, []).append(spec.name)
            if _is_directional_deviation(spec, dv, zv, spec.significant_z_threshold):
                sig_dates.append(d_str)

        win_sig = _is_directional_deviation(spec, delta_med, window_z, spec.significant_z_threshold)
        win_mild = _is_directional_deviation(spec, delta_med, window_z, spec.mild_z_threshold)
        persists = len(flagged_dates) >= config.min_persistence_days or len(recent_pairs) == 1
        strong_persist = len(flagged_dates) >= max(3, config.min_persistence_days)

        if (win_sig and persists) or len(sig_dates) >= max(3, config.min_persistence_days):
            f_status = "significant_deviation"
        elif (win_mild and persists) or strong_persist:
            f_status = "mild_deviation"
        elif len(flagged_dates) >= 1 and len(recent_pairs) > 1:
            f_status = "transient_variation"
        else:
            f_status = "normal"

        entry = {
            "feature": spec.name,
            "display_name": spec.display_name,
            "unit": spec.unit,
            "direction": spec.direction,
            "status": f_status,
            "baseline_valid_days": len(hist_pairs),
            "recent_valid_days": len(recent_pairs),
            "baseline_median": round(hist_med, 4),
            "mad": round(mad_val, 4),
            "recent_median": round(recent_med, 4),
            "delta": round(delta_med, 4),
            "modified_z": round(window_z, 4),
            "zero_mad_fallback": zero_mad_fallback,
            "flagged_recent_days": len(flagged_dates),
            "flagged_dates": flagged_dates,
            "significant_dates": sig_dates,
        }
        feature_results.append(entry)
        if f_status in ("mild_deviation", "significant_deviation"):
            flagged_features.append(entry)

    return {
        "method": "mad",
        "model_version": config.mad_model_version,
        "status": "evaluated",
        "baseline_observed_days": windows.baseline_observed_days,
        "min_history_days_required": config.min_history_days,
        "feature_results": feature_results,
        "flagged_features": flagged_features,
        "daily_flags": daily_flag_map,
        "anomaly_detected": len(flagged_features) > 0,
    }

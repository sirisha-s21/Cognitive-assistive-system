"""
Deterministic Template-Based Explanation Engine (Phase 4).

Zero LLM involvement — produces reproducible, factual, non-diagnostic explanations
citing exact observed values, personal baselines, observation windows, valid counts,
data-quality status, detection method, and severity rationale.
"""
from typing import Any, Dict, List


def _format_value(value: float, unit: str) -> str:
    if unit == "rate":
        return f"{round(value * 100)}%"
    if unit == "seconds":
        if abs(value) >= 60:
            mins = round(value / 60.0, 1)
            return f"{mins} min"
        return f"{round(value)} sec"
    if unit == "snoozes_per_reminder":
        return f"{value:.2f} snoozes/reminder"
    if unit == "count":
        return f"{value:.1f}/day"
    return f"{value:.2f}"


def generate_explanations(
    mad_result: Dict[str, Any],
    iforest_result: Dict[str, Any],
    severity_result: Dict[str, Any],
    data_quality: Dict[str, Any],
    baseline_window: str,
    recent_window: str,
) -> Dict[str, Any]:
    severity = severity_result["severity"]
    dq_status = data_quality.get("quality_status", "unknown")

    if severity == "insufficient_data":
        return {
            "summary": severity_result["rationale"],
            "feature_explanations": [],
            "multivariate_note": None,
            "limitations": _standard_limitations(dq_status),
        }

    feature_explanations: List[Dict[str, Any]] = []
    for item in mad_result.get("flagged_features", []):
        unit = item["unit"]
        cur_str = _format_value(item["recent_median"], unit)
        base_str = _format_value(item["baseline_median"], unit)
        delta_val = item["delta"]
        direction_word = "lower than" if delta_val < 0 else "higher than"
        method_note = (
            "MAD (constant-baseline minimum-delta fallback)"
            if item.get("zero_mad_fallback")
            else f"MAD (modified z={item['modified_z']:.2f})"
        )
        text = (
            f"{item['display_name']} was {cur_str} over {recent_window} "
            f"({item['recent_valid_days']} observed day(s)), which is {direction_word} "
            f"the patient's historical median of {base_str} over {baseline_window} "
            f"({item['baseline_valid_days']} valid baseline day(s)). "
            f"This shift appeared on {item['flagged_recent_days']} recent day(s) "
            f"and was flagged as {item['status'].replace('_', ' ')} via {method_note}."
        )
        feature_explanations.append({
            "feature": item["feature"],
            "display_name": item["display_name"],
            "observed_value": item["recent_median"],
            "baseline_median": item["baseline_median"],
            "delta": item["delta"],
            "modified_z": item["modified_z"],
            "unit": unit,
            "direction": "below_baseline" if delta_val < 0 else "above_baseline",
            "status": item["status"],
            "flagged_recent_days": item["flagged_recent_days"],
            "baseline_valid_days": item["baseline_valid_days"],
            "recent_valid_days": item["recent_valid_days"],
            "zero_mad_fallback": item["zero_mad_fallback"],
            "detection_method": "mad",
            "explanation": text,
        })

    multivariate_note = None
    if iforest_result.get("status") == "evaluated":
        if iforest_result.get("anomaly_detected"):
            multivariate_note = (
                f"Isolation Forest flagged {len(iforest_result['flagged_dates'])} of "
                f"{iforest_result['recent_evaluated_days']} recent observed day(s) "
                f"as unusual relative to the patient's own historical routine pattern "
                f"(median decision score {iforest_result['recent_median_score']:.3f} vs "
                f"baseline 2nd-percentile threshold {iforest_result['baseline_score_threshold']:.3f}). "
                "Decision scores are NOT clinical risk probabilities."
            )
        else:
            multivariate_note = (
                f"Isolation Forest evaluated {iforest_result['recent_evaluated_days']} recent "
                "observed day(s) and did not detect a sustained multivariate routine deviation."
            )

    if severity == "normal":
        summary = (
            f"Over {recent_window}, recorded routine interactions stayed within the patient's "
            f"historical baseline ({baseline_window}). Data quality: {dq_status}."
        )
    elif severity == "mild_deviation":
        summary = (
            f"A mild change in recorded routine patterns was observed over {recent_window} "
            f"compared with {baseline_window}. {severity_result['rationale']} "
            f"Caregiver review may be helpful. Data quality: {dq_status}."
        )
    else:
        summary = (
            f"A significant change in recorded routine patterns was observed over {recent_window} "
            f"compared with {baseline_window}. {severity_result['rationale']} "
            f"Caregiver review is suggested. Data quality: {dq_status}."
        )

    return {
        "summary": summary,
        "feature_explanations": feature_explanations,
        "multivariate_note": multivariate_note,
        "limitations": _standard_limitations(dq_status),
    }


def _standard_limitations(dq_status: str) -> List[str]:
    notes = [
        "Statistical deviations describe changes in app-recorded interactions, NOT dementia progression or medical diagnosis.",
        "Missing app events may reflect offline task completion, caregiver assistance, or device availability.",
        "This monitoring system never triggers emergency SOS alerts or contacts emergency services.",
    ]
    if dq_status in ("usable_with_warnings", "insufficient_history", "no_data"):
        notes.append(f"Current data quality status is '{dq_status}'; interpret observations cautiously.")
    return notes

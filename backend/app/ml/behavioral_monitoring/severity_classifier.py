"""
Transparent Deviation Severity Classifier (Phase 4).

Outputs strictly non-clinical categories:
- `insufficient_data`
- `normal`
- `mild_deviation`
- `significant_deviation`

Considers magnitude, directionality, persistence, number of affected features,
multivariate consensus (Isolation Forest), data quality, and baseline sufficiency.
Never emits diagnostic terminology.
"""
from typing import Any, Dict

from app.ml.behavioral_monitoring.monitoring_config import MonitoringConfig


def classify_severity(
    mad_result: Dict[str, Any],
    iforest_result: Dict[str, Any],
    data_quality_status: str,
    baseline_observed_days: int,
    config: MonitoringConfig = MonitoringConfig(),
) -> Dict[str, Any]:
    if (
        baseline_observed_days < config.min_history_days
        or mad_result.get("status") == "insufficient_history"
    ):
        return {
            "severity": "insufficient_data",
            "baseline_confidence": "insufficient",
            "rationale": (
                f"Only {baseline_observed_days} observed historical day(s) available; "
                f"at least {config.min_history_days} days are required before monitoring."
            ),
            "affected_feature_count": 0,
            "significant_feature_count": 0,
            "iforest_flagged": False,
        }

    if baseline_observed_days < config.preferred_history_days:
        baseline_conf = "preliminary"
    elif data_quality_status in ("usable_with_warnings",):
        baseline_conf = "moderate_with_warnings"
    else:
        baseline_conf = "adequate"

    flagged = mad_result.get("flagged_features", [])
    sig_feats = [f for f in flagged if f.get("status") == "significant_deviation"]
    if_flagged = bool(iforest_result.get("anomaly_detected", False))

    # Avoid high-severity conclusions when baseline is still preliminary (< preferred_history_days)
    # unless multiple features strongly agree.
    if len(sig_feats) >= 2 or (len(sig_feats) >= 1 and if_flagged and baseline_conf != "preliminary"):
        severity = "significant_deviation"
        rationale = (
            f"{len(sig_feats)} behavioral indicator(s) showed sustained significant deviation "
            f"from the personal baseline"
            + (" and multivariate Isolation Forest screening agreed." if if_flagged else ".")
        )
    elif len(sig_feats) == 1 and baseline_conf != "preliminary":
        severity = "significant_deviation"
        rationale = (
            f"1 behavioral indicator ({sig_feats[0]['display_name']}) showed a sustained "
            "significant deviation from the personal baseline across the recent window."
        )
    elif len(flagged) >= 1 or if_flagged:
        severity = "mild_deviation"
        if flagged and if_flagged:
            rationale = (
                f"{len(flagged)} behavioral indicator(s) moved outside the personal baseline "
                "with multivariate Isolation Forest agreement."
            )
        elif flagged:
            rationale = (
                f"{len(flagged)} behavioral indicator(s) showed a mild persistent shift "
                "relative to the patient's historical baseline."
            )
        else:
            rationale = (
                "Multivariate Isolation Forest detected an unusual combination of daily "
                "routine features compared with historical patterns; individual feature medians remained within bounds."
            )
    else:
        severity = "normal"
        rationale = (
            "Recent recorded app interactions stayed within the patient's observed historical baseline."
        )

    # Cap preliminary-history severity at mild_deviation unless >=2 features are significantly deviated
    if baseline_conf == "preliminary" and severity == "significant_deviation" and len(sig_feats) < 2:
        severity = "mild_deviation"
        rationale += " (Severity capped at mild_deviation due to preliminary baseline history < 14 days.)"

    return {
        "severity": severity,
        "baseline_confidence": baseline_conf,
        "rationale": rationale,
        "affected_feature_count": len(flagged),
        "significant_feature_count": len(sig_feats),
        "iforest_flagged": if_flagged,
    }

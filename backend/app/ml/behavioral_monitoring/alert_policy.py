"""
Conservative Caregiver Notification Policy (Phase 4).

Hard safety invariant:
- Behavioral deviation monitoring NEVER triggers emergency SOS alerts,
  never creates `EmergencyAlert` records, and never contacts emergency services.
- Supports persistence gating, cooldown deduplication, and recovery detection.
"""
from datetime import date
from typing import Any, Dict, Optional

from app.ml.behavioral_monitoring.monitoring_config import MonitoringConfig


def evaluate_alert_policy(
    severity_result: Dict[str, Any],
    data_quality_status: str,
    eval_date: date,
    last_notification_date: Optional[date] = None,
    last_notified_severity: Optional[str] = None,
    config: MonitoringConfig = MonitoringConfig(),
) -> Dict[str, Any]:
    severity = severity_result["severity"]

    if severity == "insufficient_data":
        return {
            "should_notify_caregiver": False,
            "notification_state": "suppressed_insufficient_data",
            "reason": "Insufficient historical observations to generate a deviation notification.",
            "cooldown_days": config.alert_cooldown_days,
            "triggers_emergency_alert": False,
        }

    if data_quality_status == "no_data":
        return {
            "should_notify_caregiver": False,
            "notification_state": "suppressed_no_data",
            "reason": "No valid observations in the evaluation window.",
            "cooldown_days": config.alert_cooldown_days,
            "triggers_emergency_alert": False,
        }

    if severity == "normal":
        recovered = last_notified_severity in ("mild_deviation", "significant_deviation")
        return {
            "should_notify_caregiver": False,
            "notification_state": "recovered" if recovered else "no_action",
            "reason": (
                "Previously noted deviation has returned within the patient's historical baseline."
                if recovered
                else "Observed behavior is within the patient's historical baseline."
            ),
            "cooldown_days": config.alert_cooldown_days,
            "triggers_emergency_alert": False,
        }

    # Check cooldown deduplication unless severity escalated from mild -> significant
    if last_notification_date is not None:
        days_since = (eval_date - last_notification_date).days
        escalated = (
            last_notified_severity == "mild_deviation"
            and severity == "significant_deviation"
        )
        if days_since < config.alert_cooldown_days and not escalated:
            return {
                "should_notify_caregiver": False,
                "notification_state": "suppressed_cooldown",
                "reason": (
                    f"Caregiver notification already issued {days_since} day(s) ago "
                    f"(cooldown: {config.alert_cooldown_days} days)."
                ),
                "cooldown_days": config.alert_cooldown_days,
                "triggers_emergency_alert": False,
            }

    return {
        "should_notify_caregiver": True,
        "notification_state": "caregiver_review_suggested",
        "reason": (
            f"Persistent {severity.replace('_', ' ')} detected relative to personal baseline; "
            "caregiver review suggested (non-emergency)."
        ),
        "cooldown_days": config.alert_cooldown_days,
        "triggers_emergency_alert": False,
    }

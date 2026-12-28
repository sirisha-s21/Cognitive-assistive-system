"""
Data-Quality Assessment Layer (Phase 3).

Summarizes detected quality issues, missing-data coverage, timezone assumptions,
and readiness status without modifying or fabricating underlying records.
"""
from collections import Counter
from datetime import date
from typing import Any, Dict, List

from app.ml.behavioral.event_normalizer import NormalizedPatientBehavior


def build_data_quality_report(
    normalized: NormalizedPatientBehavior,
    daily_records: List[Dict[str, Any]],
    start_date: date,
    end_date: date,
    min_history_days: int = 7,
) -> Dict[str, Any]:
    issue_counts = Counter(item["category"] for item in normalized.quality_issues)
    severity_counts = Counter(item["severity"] for item in normalized.quality_issues)

    total_days = len(daily_records)
    days_with_reminders = sum(1 for d in daily_records if d["scheduled_reminders"] > 0)
    days_with_activities = sum(1 for d in daily_records if d["completed_activity_count"] > 0)
    days_with_any_data = sum(1 for d in daily_records if d["has_any_observed_data"])
    days_without_data = total_days - days_with_any_data

    if days_with_any_data == 0:
        quality_status = "no_data"
    elif days_with_reminders < min_history_days and days_with_any_data < min_history_days:
        quality_status = "insufficient_history"
    elif issue_counts.get("invalid_timestamp", 0) > 0 or issue_counts.get("negative_duration", 0) > 0:
        quality_status = "usable_with_warnings"
    else:
        quality_status = "good"

    event_log_occ = sum(
        1 for r in normalized.reminders if getattr(r, "data_provenance", "legacy_reminder") == "event_log"
    )
    legacy_occ = sum(
        1 for r in normalized.reminders if getattr(r, "data_provenance", "legacy_reminder") == "legacy_reminder"
    )

    return {
        "patient_id": normalized.patient_id,
        "window_start": start_date.isoformat(),
        "window_end": end_date.isoformat(),
        "as_of": normalized.as_of.isoformat(),
        "timezone_assumption": "Local naive timestamps matching application datetime.now(); DST transitions are not auto-adjusted.",
        "quality_status": quality_status,
        "min_history_days_required": min_history_days,
        "coverage": {
            "total_calendar_days": total_days,
            "days_with_any_observed_data": days_with_any_data,
            "days_without_observed_data": days_without_data,
            "days_with_scheduled_reminders": days_with_reminders,
            "days_with_activity_completions": days_with_activities,
        },
        "record_counts": {
            "eligible_reminders": len(normalized.reminders),
            "activity_completions": len(normalized.activity_completions),
            "emergency_alerts": len(normalized.emergency_alerts),
            "voice_interaction_events": len(normalized.voice_events),
        },
        "provenance_summary": {
            "event_log_occurrences": event_log_occ,
            "legacy_reminder_occurrences": legacy_occ,
        },
        "issue_summary": {
            "total_issues": len(normalized.quality_issues),
            "by_severity": dict(severity_counts),
            "by_category": dict(issue_counts),
        },
        "issues": normalized.quality_issues,
    }

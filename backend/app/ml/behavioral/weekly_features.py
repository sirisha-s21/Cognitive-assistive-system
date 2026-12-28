"""
Weekly Behavioral Feature Aggregation (Phase 3).

Convention: ISO calendar weeks running Monday (`weekday() == 0`) through Sunday (`weekday() == 6`).
Partial weeks (< 7 calendar days inside the observation window) are explicitly flagged
with `is_partial_week = True` and `calendar_days_in_window`.
"""
from collections import defaultdict
from datetime import date, timedelta
from statistics import mean
from typing import Any, Dict, List, Optional


def build_weekly_features(daily_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Aggregates chronological daily records into Monday–Sunday weekly records."""
    if not daily_records:
        return []

    by_week: Dict[date, List[Dict[str, Any]]] = defaultdict(list)
    for row in daily_records:
        d = date.fromisoformat(row["date_str"])
        week_monday = d - timedelta(days=d.weekday())
        by_week[week_monday].append(row)

    weekly_rows: List[Dict[str, Any]] = []
    for week_monday in sorted(by_week.keys()):
        days = sorted(by_week[week_monday], key=lambda r: r["date_str"])
        week_sunday = week_monday + timedelta(days=6)
        cal_days = len(days)
        observed_days = sum(1 for r in days if r["has_any_observed_data"])
        reminder_days = sum(1 for r in days if r["has_reminder_data"])

        sched = sum(r["scheduled_reminders"] for r in days)
        comp = sum(r["completed_reminders"] for r in days)
        ack = sum(r["acknowledged_reminders"] for r in days)
        missed = sum(r["missed_reminders"] for r in days)
        snoozes = sum(r["snooze_event_count"] for r in days)
        acts = sum(r["completed_activity_count"] for r in days)
        emgs = sum(r["emergency_event_count"] for r in days)
        voices = sum(r["voice_interaction_count"] for r in days)

        comp_delays = [
            r["average_completion_delay_seconds"]
            for r in days
            if r["average_completion_delay_seconds"] is not None
        ]
        act_durs = [
            r["avg_activity_duration_seconds"]
            for r in days
            if r["avg_activity_duration_seconds"] is not None
        ]

        active_days = sum(
            1 for r in days
            if r["completed_reminders"] > 0 or r["completed_activity_count"] > 0
        )

        weekly_rows.append({
            "patient_id": days[0]["patient_id"],
            "week_start": week_monday.isoformat(),
            "week_end": week_sunday.isoformat(),
            "calendar_days_in_window": cal_days,
            "is_partial_week": cal_days < 7,
            "observed_days_in_week": observed_days,
            "days_with_reminders": reminder_days,
            "weekly_scheduled_reminders": sched,
            "weekly_completed_reminders": comp,
            "weekly_acknowledged_reminders": ack,
            "weekly_missed_reminders": missed,
            "weekly_snooze_event_count": snoozes,
            "weekly_reminder_completion_rate": round(comp / sched, 4) if sched > 0 else None,
            "weekly_snooze_frequency": round(snoozes / sched, 4) if sched > 0 else None,
            "weekly_avg_completion_delay_seconds": round(float(mean(comp_delays)), 2) if comp_delays else None,
            "weekly_completed_activity_count": acts,
            "weekly_avg_activity_duration_seconds": round(float(mean(act_durs)), 2) if act_durs else None,
            "weekly_emergency_event_count": emgs,
            "weekly_voice_interaction_count": voices,
            "weekly_activity_consistency": round(active_days / cal_days, 4) if cal_days > 0 else None,
        })

    return weekly_rows

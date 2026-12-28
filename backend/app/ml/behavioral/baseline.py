"""
Patient-Specific Historical Baseline Preparation (Phase 3).

Computes personalized reference medians strictly from past observations
(`date < reference_date`) over a configurable historical window.
Never leaks future observations and never treats insufficient history as anomalous.
"""
from datetime import date, timedelta
from statistics import median
from typing import Any, Dict, List, Optional


def _med(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(median(vals)), 4)


def compute_patient_baseline(
    daily_records: List[Dict[str, Any]],
    weekly_records: Optional[List[Dict[str, Any]]] = None,
    reference_date: Optional[date] = None,
    window_days: int = 30,
    min_history_days: int = 7,
) -> Dict[str, Any]:
    """
    Computes a patient-specific baseline from daily records strictly BEFORE `reference_date`.

    If `reference_date` is None, defaults to `max_date + 1 day` if daily_records exist
    (or `date.today()`), so all supplied historical records in the window are strictly prior.
    """
    if window_days < 1:
        raise ValueError("window_days must be >= 1.")
    if min_history_days < 1:
        raise ValueError("min_history_days must be >= 1.")

    if not daily_records:
        ref = reference_date or date.today()
        return {
            "patient_id": None,
            "reference_date": ref.isoformat(),
            "baseline_window_days": window_days,
            "min_history_days_required": min_history_days,
            "baseline_status": "insufficient_data",
            "available_calendar_days": 0,
            "available_observed_days": 0,
            "available_reminder_days": 0,
            "available_activity_days": 0,
            "zero_activity_days_with_schedule": 0,
            "median_daily_reminder_completion_rate": None,
            "median_daily_ack_delay_seconds": None,
            "median_daily_completion_delay_seconds": None,
            "median_daily_snooze_frequency": None,
            "median_daily_activity_count": None,
            "median_daily_activity_duration_seconds": None,
            "median_weekly_activity_consistency": None,
        }

    patient_id = daily_records[0]["patient_id"]
    max_record_date = max(date.fromisoformat(r["date_str"]) for r in daily_records)
    ref_date = reference_date or (max_record_date + timedelta(days=1))
    win_start = ref_date - timedelta(days=window_days)

    # Strictly causal: ONLY records with win_start <= d < ref_date
    prior_days = [
        r for r in daily_records
        if win_start <= date.fromisoformat(r["date_str"]) < ref_date
    ]

    observed_days = [r for r in prior_days if r["has_any_observed_data"]]
    reminder_days = [r for r in prior_days if r["has_reminder_data"]]
    activity_days = [r for r in prior_days if r["has_activity_data"]]
    zero_activity_with_sched = sum(
        1 for r in reminder_days if r["completed_reminders"] == 0 and r["completed_activity_count"] == 0
    )

    if len(reminder_days) >= min_history_days or len(observed_days) >= min_history_days:
        status = "ready"
    elif len(observed_days) > 0:
        status = "limited_data"
    else:
        status = "insufficient_data"

    # When status is insufficient_data, expose counts transparently and keep baseline medians None
    if status == "insufficient_data":
        return {
            "patient_id": patient_id,
            "reference_date": ref_date.isoformat(),
            "baseline_window_start": win_start.isoformat(),
            "baseline_window_end": (ref_date - timedelta(days=1)).isoformat(),
            "baseline_window_days": window_days,
            "min_history_days_required": min_history_days,
            "baseline_status": status,
            "available_calendar_days": len(prior_days),
            "available_observed_days": len(observed_days),
            "available_reminder_days": len(reminder_days),
            "available_activity_days": len(activity_days),
            "zero_activity_days_with_schedule": zero_activity_with_sched,
            "median_daily_reminder_completion_rate": None,
            "median_daily_ack_delay_seconds": None,
            "median_daily_completion_delay_seconds": None,
            "median_daily_snooze_frequency": None,
            "median_daily_activity_count": None,
            "median_daily_activity_duration_seconds": None,
            "median_weekly_activity_consistency": None,
        }

    comp_rates = [r["reminder_completion_rate"] for r in reminder_days if r["reminder_completion_rate"] is not None]
    ack_delays = [r["average_ack_delay_seconds"] for r in reminder_days if r["average_ack_delay_seconds"] is not None]
    comp_delays = [r["median_completion_delay_seconds"] for r in reminder_days if r["median_completion_delay_seconds"] is not None]
    snooze_freqs = [r["snooze_frequency"] for r in reminder_days if r["snooze_frequency"] is not None]
    # Use observed days for activity counts so unrecorded days aren't falsely treated as 0 activity
    act_counts = [float(r["completed_activity_count"]) for r in observed_days]
    act_durs = [r["median_activity_duration_seconds"] for r in activity_days if r["median_activity_duration_seconds"] is not None]

    weekly_cons = []
    if weekly_records:
        for w in weekly_records:
            w_end = date.fromisoformat(w["week_end"])
            if w_end < ref_date and not w["is_partial_week"] and w["weekly_activity_consistency"] is not None:
                weekly_cons.append(w["weekly_activity_consistency"])

    return {
        "patient_id": patient_id,
        "reference_date": ref_date.isoformat(),
        "baseline_window_start": win_start.isoformat(),
        "baseline_window_end": (ref_date - timedelta(days=1)).isoformat(),
        "baseline_window_days": window_days,
        "min_history_days_required": min_history_days,
        "baseline_status": status,
        "available_calendar_days": len(prior_days),
        "available_observed_days": len(observed_days),
        "available_reminder_days": len(reminder_days),
        "available_activity_days": len(activity_days),
        "zero_activity_days_with_schedule": zero_activity_with_sched,
        "median_daily_reminder_completion_rate": _med(comp_rates),
        "median_daily_ack_delay_seconds": _med(ack_delays),
        "median_daily_completion_delay_seconds": _med(comp_delays),
        "median_daily_snooze_frequency": _med(snooze_freqs),
        "median_daily_activity_count": _med(act_counts),
        "median_daily_activity_duration_seconds": _med(act_durs),
        "median_weekly_activity_consistency": _med(weekly_cons),
    }

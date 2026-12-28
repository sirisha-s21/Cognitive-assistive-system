"""
Daily Behavioral Feature Aggregation & Causal Rolling Features (Phase 3).

Generates one chronological record per patient-day over `[start_date, end_date]`.
All rolling features use strictly causal windows `[d - k + 1, d]` (and never look
at days `> d`). Denominators of 0 yield `None` rather than fabricated 0% or 100%.
"""
from datetime import date, datetime, time, timedelta
from statistics import mean, median, stdev
from typing import Any, Dict, List, Optional

from app.ml.behavioral.event_normalizer import NormalizedPatientBehavior


def _safe_rate(num: int, den: int) -> Optional[float]:
    if den <= 0:
        return None
    return round(num / den, 4)


def _safe_mean(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(mean(vals)), 2)


def _safe_median(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(median(vals)), 2)


def _safe_stdev(vals: List[float]) -> Optional[float]:
    if len(vals) < 2:
        return None
    return round(float(stdev(vals)), 4)


def build_daily_features(
    normalized: NormalizedPatientBehavior,
    start_date: date,
    end_date: date,
) -> List[Dict[str, Any]]:
    """
    Computes daily behavioral feature rows chronologically from `start_date` to `end_date`.
    """
    if start_date > end_date:
        raise ValueError("start_date must be <= end_date.")

    cutoff = normalized.as_of
    # Index events by calendar date
    # Retain past actioned occurrences even if the reminder template is later disabled
    rem_by_date: Dict[date, list] = {}
    for r in normalized.reminders:
        if r.scheduled_date is not None and start_date <= r.scheduled_date <= end_date:
            is_actioned = r.effective_status in ("completed", "acknowledged", "ignored") or r.snooze_count > 0
            if r.is_enabled or is_actioned:
                rem_by_date.setdefault(r.scheduled_date, []).append(r)

    act_by_date: Dict[date, list] = {}
    for c in normalized.activity_completions:
        if c.completed_date is not None and start_date <= c.completed_date <= end_date:
            act_by_date.setdefault(c.completed_date, []).append(c)

    emg_dates_all: List[date] = sorted(
        [a.triggered_date for a in normalized.emergency_alerts if a.triggered_date is not None]
    )
    emg_by_date: Dict[date, int] = {}
    for d in emg_dates_all:
        if start_date <= d <= end_date:
            emg_by_date[d] = emg_by_date.get(d, 0) + 1

    voice_by_date: Dict[date, list] = {}
    for v in normalized.voice_events:
        if v.event_date is not None and start_date <= v.event_date <= end_date:
            voice_by_date.setdefault(v.event_date, []).append(v)

    records: List[Dict[str, Any]] = []
    cur_date = start_date
    while cur_date <= end_date:
        day_rems = rem_by_date.get(cur_date, [])
        # Eligible reminders on `cur_date`: scheduled_dt <= cutoff (prevents counting upcoming same-day items as missed)
        eligible_rems = [
            r for r in day_rems
            if r.scheduled_dt is not None and r.scheduled_dt <= cutoff
        ]
        sched_cnt = len(eligible_rems)

        comp_cnt = sum(1 for r in eligible_rems if r.effective_status == "completed")
        ack_only_cnt = sum(1 for r in eligible_rems if r.effective_status == "acknowledged")
        # Unique reminders with an acknowledgement (either via event log or current status)
        ever_ack_cnt = sum(
            1 for r in eligible_rems
            if r.acknowledged_dt is not None or r.effective_status == "acknowledged"
        )
        engaged_cnt = sum(
            1 for r in eligible_rems
            if r.acknowledged_dt is not None or r.effective_status in ("acknowledged", "completed")
        )
        snoozed_unique_cnt = sum(1 for r in eligible_rems if r.snooze_count > 0)
        snooze_event_cnt = sum(r.snooze_count for r in eligible_rems)
        ignored_cnt = sum(1 for r in eligible_rems if r.effective_status == "ignored")

        # Overdue / ignored past cutoff
        missed_cnt = sum(
            1 for r in eligible_rems
            if r.effective_status == "ignored"
            or (r.effective_status in ("pending", "snoozed") and r.scheduled_dt <= cutoff)
        )

        ack_delays = [r.ack_delay_seconds for r in eligible_rems if r.ack_delay_seconds is not None]
        comp_delays = [r.completion_delay_seconds for r in eligible_rems if r.completion_delay_seconds is not None]

        # Category-specific reminder completion rates
        def _cat_rate(rtype: str) -> Optional[float]:
            sub = [r for r in eligible_rems if r.reminder_type == rtype]
            return _safe_rate(sum(1 for r in sub if r.effective_status == "completed"), len(sub))

        # Activity completions
        day_acts = act_by_date.get(cur_date, [])
        act_cnt = len(day_acts)
        act_durs = [a.duration_seconds for a in day_acts if a.duration_seconds is not None]

        # Emergency alerts (causal)
        emg_cnt = emg_by_date.get(cur_date, 0)
        prior_emg = [d for d in emg_dates_all if d <= cur_date]
        days_since_emg = (cur_date - prior_emg[-1]).days if prior_emg else None

        # Voice metadata (non-sensitive only)
        day_voice = voice_by_date.get(cur_date, [])
        voice_cnt = len(day_voice)
        voice_unk_cnt = sum(1 for v in day_voice if v.outcome_category in ("unknown", "clarification"))

        has_any = (sched_cnt > 0) or (act_cnt > 0) or (emg_cnt > 0) or (voice_cnt > 0)

        records.append({
            "patient_id": normalized.patient_id,
            "date_str": cur_date.isoformat(),
            "scheduled_reminders": sched_cnt,
            "completed_reminders": comp_cnt,
            "acknowledged_reminders": ever_ack_cnt,
            "acknowledged_only_reminders": ack_only_cnt,
            "snoozed_reminders": snoozed_unique_cnt,
            "snooze_event_count": snooze_event_cnt,
            "ignored_reminders": ignored_cnt,
            "missed_reminders": missed_cnt,
            "reminder_completion_rate": _safe_rate(comp_cnt, sched_cnt),
            "reminder_acknowledgement_rate": _safe_rate(engaged_cnt, sched_cnt),
            "snooze_frequency": _safe_rate(snooze_event_cnt, sched_cnt),
            "average_ack_delay_seconds": _safe_mean(ack_delays),
            "average_completion_delay_seconds": _safe_mean(comp_delays),
            "median_completion_delay_seconds": _safe_median(comp_delays),
            "medication_completion_rate": _cat_rate("medication"),
            "meal_completion_rate": _cat_rate("meal"),
            "appointment_completion_rate": _cat_rate("appointment"),
            "activity_reminder_completion_rate": _cat_rate("activity"),
            "completed_activity_count": act_cnt,
            "avg_activity_duration_seconds": _safe_mean(act_durs),
            "median_activity_duration_seconds": _safe_median(act_durs),
            "emergency_event_count": emg_cnt,
            "days_since_last_emergency": days_since_emg,
            "voice_interaction_count": voice_cnt,
            "voice_unknown_rate": _safe_rate(voice_unk_cnt, voice_cnt),
            "has_reminder_data": sched_cnt > 0,
            "has_activity_data": act_cnt > 0,
            "has_any_observed_data": has_any,
        })
        cur_date += timedelta(days=1)

    # Append strictly causal rolling-window features (looking ONLY at [idx - w + 1 .. idx])
    _attach_rolling_features(records)
    return records


def _attach_rolling_features(records: List[Dict[str, Any]]) -> None:
    """Computes causal 7d, 14d, and 30d rolling stats strictly over past/current indices <= i."""
    n = len(records)
    for i in range(n):
        def _win_vals(key: str, window: int, inclusive: bool = True) -> List[float]:
            end = i + 1 if inclusive else i
            start = max(0, end - window)
            return [records[j][key] for j in range(start, end) if records[j][key] is not None]

        r7_comp = _win_vals("reminder_completion_rate", 7)
        r14_comp = _win_vals("reminder_completion_rate", 14)
        r30_comp = _win_vals("reminder_completion_rate", 30)
        r7_delay = _win_vals("average_completion_delay_seconds", 7)
        r7_act = _win_vals("completed_activity_count", 7)
        prior_30_comp = _win_vals("reminder_completion_rate", 30, inclusive=False)

        records[i]["rolling_7d_reminder_completion_rate"] = _safe_mean(r7_comp)
        records[i]["rolling_7d_median_completion_rate"] = _safe_median(r7_comp)
        records[i]["rolling_14d_reminder_completion_rate"] = _safe_mean(r14_comp)
        records[i]["rolling_14d_std_completion_rate"] = _safe_stdev(r14_comp)
        records[i]["rolling_30d_reminder_completion_rate"] = _safe_mean(r30_comp)
        records[i]["rolling_7d_avg_completion_delay_seconds"] = _safe_mean(r7_delay)
        records[i]["rolling_7d_avg_activity_count"] = _safe_mean(r7_act)

        prior_median = _safe_median(prior_30_comp)
        cur_comp = records[i]["reminder_completion_rate"]
        records[i]["prior_30d_median_completion_rate"] = prior_median
        records[i]["diff_from_prior_30d_completion_rate"] = (
            round(cur_comp - prior_median, 4)
            if (cur_comp is not None and prior_median is not None)
            else None
        )

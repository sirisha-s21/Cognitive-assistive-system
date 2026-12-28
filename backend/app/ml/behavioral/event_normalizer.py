"""
Behavioral Event Normalizer & Data-Quality Detector (Phase 3 + Stage A Corrections).

Key guarantees:
- Occurrence-level tracking: groups `reminder_events` by deterministic
  `occurrence_key` (`rem:{reminder_id}@{YYYY-MM-DDTHH:MM:SS}`), NEVER collapsing
  separate daily occurrences or same-day occurrences of a recurring reminder into
  a single row.
- Multiple status transitions on the same occurrence are collapsed into ONE
  `NormalizedReminderState` (never inflating scheduled denominators).
- Strictly causal: derives occurrence status solely from `ReminderEvent` rows
  with `event_timestamp <= as_of` when event history exists, preventing future
  status changes (`completed`, `ignored`, `snoozed`, `acknowledged`, or schedule
  rollovers) from leaking into earlier `as_of` snapshots.
- Explicit provenance: marks each occurrence `"event_log"` vs `"legacy_reminder"`,
  deduplicating when both exist for the exact same `occurrence_key`.
- Never fabricates historical occurrences for recurring reminder definitions.
"""
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Dict, List, Optional, Tuple

from app.ml.behavioral.event_collector import RawPatientEvents

VALID_REMINDER_TYPES = {"medication", "meal", "appointment", "activity"}
VALID_REMINDER_STATUSES = {"pending", "acknowledged", "completed", "snoozed", "ignored"}
STATUS_BEARING_EVENTS = {"created", "scheduled", "acknowledged", "completed", "snoozed", "ignored"}


@dataclass
class NormalizedReminderState:
    reminder_id: int
    patient_id: int
    reminder_type: str
    scheduled_dt: Optional[datetime]
    scheduled_date: Optional[date]
    is_enabled: bool
    effective_status: str
    acknowledged_dt: Optional[datetime]
    completed_dt: Optional[datetime]
    snooze_count: int
    ignored_dt: Optional[datetime]
    ack_delay_seconds: Optional[int]
    completion_delay_seconds: Optional[int]
    has_valid_schedule: bool
    occurrence_key: str = ""
    data_provenance: str = "legacy_reminder"  # 'event_log' | 'legacy_reminder'
    repeat_frequency: str = "once"
    quality_flags: List[str] = field(default_factory=list)


@dataclass
class NormalizedActivityCompletion:
    completion_id: int
    activity_id: int
    patient_id: int
    category: str
    completed_dt: Optional[datetime]
    completed_date: Optional[date]
    duration_seconds: Optional[int]
    quality_flags: List[str] = field(default_factory=list)


@dataclass
class NormalizedEmergencyAlert:
    alert_id: int
    patient_id: int
    triggered_dt: Optional[datetime]
    triggered_date: Optional[date]
    status: str
    quality_flags: List[str] = field(default_factory=list)


@dataclass
class NormalizedVoiceEvent:
    event_id: int
    patient_id: int
    predicted_intent: str
    outcome_category: str
    event_dt: Optional[datetime]
    event_date: Optional[date]
    quality_flags: List[str] = field(default_factory=list)


@dataclass
class NormalizedPatientBehavior:
    patient_id: int
    as_of: datetime
    reminders: List[NormalizedReminderState]
    activity_completions: List[NormalizedActivityCompletion]
    emergency_alerts: List[NormalizedEmergencyAlert]
    voice_events: List[NormalizedVoiceEvent]
    quality_issues: List[Dict[str, str]]


def build_occurrence_key(reminder_id: int, scheduled_dt: Optional[datetime]) -> str:
    """Deterministic occurrence key matching `ReminderService.build_occurrence_key`."""
    if scheduled_dt is None:
        return f"rem:{reminder_id}@unscheduled"
    return f"rem:{reminder_id}@{scheduled_dt.strftime('%Y-%m-%dT%H:%M:%S')}"


def parse_scheduled_datetime(date_str: Optional[str], time_str: Optional[str]) -> Optional[datetime]:
    """Parses `YYYY-MM-DD` and `HH:MM` / `HH:MM:SS` into a naive local datetime."""
    if not date_str or not time_str:
        return None
    clean_date = str(date_str).strip()
    clean_time = str(time_str).strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(f"{clean_date} {clean_time}", fmt)
        except ValueError:
            continue
    return None


def _compute_valid_delay(
    scheduled_dt: Optional[datetime],
    actual_dt: Optional[datetime],
    record_label: str,
    quality_issues: List[Dict[str, str]],
    record_id: int,
) -> Optional[int]:
    if scheduled_dt is None or actual_dt is None:
        return None
    delta = int((actual_dt - scheduled_dt).total_seconds())
    if delta < 0:
        quality_issues.append({
            "severity": "warning",
            "category": "completion_before_scheduled",
            "source": record_label,
            "record_id": str(record_id),
            "detail": f"Event timestamp ({actual_dt.isoformat()}) precedes scheduled time ({scheduled_dt.isoformat()}).",
        })
        return None
    return delta


def _derive_event_occurrence_key(ev, rem_sched_map: Dict[int, Optional[datetime]]) -> Tuple[str, Optional[datetime]]:
    """
    Resolves `(occurrence_key, scheduled_dt)` for a ReminderEvent row.
    Backward-compatible with pre-correction rows lacking `occurrence_key` or `scheduled_for`.
    """
    sched_dt = ev.scheduled_for
    if sched_dt is None:
        sched_dt = rem_sched_map.get(ev.reminder_id)

    occ_key = getattr(ev, "occurrence_key", None)
    if occ_key and str(occ_key).strip():
        return str(occ_key).strip(), sched_dt

    return build_occurrence_key(ev.reminder_id, sched_dt), sched_dt


def _sort_events_chronologically(events: list) -> list:
    return sorted(
        events,
        key=lambda e: (e.event_timestamp or datetime.min, e.id or 0),
    )


def normalize_patient_events(raw: RawPatientEvents) -> NormalizedPatientBehavior:
    """
    Normalizes raw patient records chronologically at OCCURRENCE granularity
    and attaches data-quality flags.
    """
    issues: List[Dict[str, str]] = []
    cutoff = raw.as_of

    rem_by_id = {rem.id: rem for rem in raw.reminders}
    rem_sched_map: Dict[int, Optional[datetime]] = {
        rem.id: parse_scheduled_datetime(rem.date_str, rem.time_str) for rem in raw.reminders
    }

    # Pre-validate Reminder metadata (once per reminder row, not per occurrence)
    rem_meta: Dict[int, Tuple[str, str, bool, str, List[str]]] = {}
    for rem in raw.reminders:
        flags: List[str] = []
        sched_dt = rem_sched_map[rem.id]
        if sched_dt is None:
            flags.append("invalid_or_missing_scheduled_timestamp")
            issues.append({
                "severity": "error",
                "category": "invalid_timestamp",
                "source": "reminders",
                "record_id": str(rem.id),
                "detail": f"Could not parse date_str={rem.date_str!r}, time_str={rem.time_str!r}.",
            })

        rtype = (rem.reminder_type or "").strip().lower()
        if rtype not in VALID_REMINDER_TYPES:
            flags.append("missing_or_unknown_category")
            issues.append({
                "severity": "warning",
                "category": "missing_or_invalid_category",
                "source": "reminders",
                "record_id": str(rem.id),
                "detail": f"Unexpected reminder_type={rem.reminder_type!r}.",
            })
            rtype = rtype or "unknown"

        status = (rem.status or "").strip().lower()
        if status not in VALID_REMINDER_STATUSES:
            flags.append("inconsistent_status")
            issues.append({
                "severity": "warning",
                "category": "inconsistent_status",
                "source": "reminders",
                "record_id": str(rem.id),
                "detail": f"Unexpected reminder status={rem.status!r}.",
            })

        rep_freq = (getattr(rem, "repeat_frequency", None) or "once").strip().lower()
        rem_meta[rem.id] = (rtype, status, bool(rem.is_enabled), rep_freq, flags)

    # Group reminder_events by deterministic `occurrence_key` & deduplicate identical rows
    events_by_occ: Dict[str, list] = {}
    occ_sched_map: Dict[str, Optional[datetime]] = {}
    occ_rem_id_map: Dict[str, int] = {}
    seen_event_sigs = set()

    for ev in raw.reminder_events:
        # Enforce causal cutoff defensively even if caller passes unfiltered RawPatientEvents
        if ev.event_timestamp is not None and ev.event_timestamp > cutoff:
            continue
        if ev.event_timestamp is None:
            issues.append({
                "severity": "warning",
                "category": "missing_timestamp",
                "source": "reminder_events",
                "record_id": str(ev.id),
                "detail": f"ReminderEvent id={ev.id} has event_timestamp=None.",
            })

        occ_key, sched_dt = _derive_event_occurrence_key(ev, rem_sched_map)
        sig = (
            occ_key,
            ev.event_type,
            ev.new_status,
            ev.event_timestamp.isoformat() if ev.event_timestamp else None,
        )
        if sig in seen_event_sigs:
            issues.append({
                "severity": "warning",
                "category": "duplicate_event_record",
                "source": "reminder_events",
                "record_id": str(ev.id),
                "detail": f"Duplicate reminder event ignored for occurrence={occ_key} ({ev.event_type}).",
            })
            continue
        seen_event_sigs.add(sig)

        events_by_occ.setdefault(occ_key, []).append(ev)
        occ_rem_id_map[occ_key] = ev.reminder_id
        if occ_key not in occ_sched_map or occ_sched_map[occ_key] is None:
            occ_sched_map[occ_key] = sched_dt

    norm_reminders: List[NormalizedReminderState] = []
    handled_occ_keys = set()

    # 1. Normalize each distinct occurrence observed in `reminder_events`
    for occ_key in sorted(events_by_occ.keys()):
        occ_events = _sort_events_chronologically(events_by_occ[occ_key])
        rem_id = occ_rem_id_map[occ_key]
        rem = rem_by_id.get(rem_id)
        sched_dt = occ_sched_map.get(occ_key)

        # Future scheduled occurrences beyond `as_of` cutoff are excluded
        if sched_dt is not None and sched_dt > cutoff:
            handled_occ_keys.add(occ_key)
            continue

        if rem_id in rem_meta:
            rtype, rem_status, rem_enabled, rep_freq, base_flags = rem_meta[rem_id]
            flags = list(base_flags)
        else:
            rtype, rem_status, rem_enabled, rep_freq, flags = "unknown", "pending", True, "once", []

        ack_dt: Optional[datetime] = None
        comp_dt: Optional[datetime] = None
        ign_dt: Optional[datetime] = None
        snooze_cnt = 0
        prev_status_seen: Optional[str] = None
        derived_status: Optional[str] = None
        occ_enabled = rem_enabled
        superseded_rescheduled = False

        for ev in occ_events:
            if ev.event_type == "rescheduled":
                superseded_rescheduled = True
                continue
            # Track per-occurrence duplicate transitions (not across different days)
            if ev.event_type in STATUS_BEARING_EVENTS:
                if prev_status_seen == ev.new_status and ev.event_type != "snoozed":
                    flags.append("duplicate_status_transition")
                    issues.append({
                        "severity": "warning",
                        "category": "duplicate_status_transition",
                        "source": "reminder_events",
                        "record_id": str(ev.id),
                        "detail": f"Repeated transition to status '{ev.new_status}' on occurrence={occ_key}.",
                    })
                prev_status_seen = ev.new_status
                if ev.new_status in VALID_REMINDER_STATUSES:
                    derived_status = ev.new_status

            if ev.event_type == "acknowledged" and ack_dt is None:
                ack_dt = ev.event_timestamp
            elif ev.event_type == "completed":
                comp_dt = ev.event_timestamp
            elif ev.event_type == "snoozed":
                snooze_cnt += 1
            elif ev.event_type == "ignored":
                ign_dt = ev.event_timestamp
            elif ev.event_type == "disabled":
                occ_enabled = False
            elif ev.event_type == "enabled":
                occ_enabled = True

        # Skip unactioned pending occurrence superseded by a reschedule (e.g. 08:00 -> 09:00)
        if superseded_rescheduled and derived_status in (None, "pending") and comp_dt is None and ack_dt is None and ign_dt is None and snooze_cnt == 0:
            handled_occ_keys.add(occ_key)
            continue

        # Strictly derive status from events <= cutoff (prevents bleeding current `rem.status`
        # across recurring occurrences or leaking post-`as_of` ignored/snoozed transitions!)
        effective_status = derived_status or "pending"

        # If this occurrence IS the current `rem` row's occurrence and has no status-bearing
        # event (e.g. only 'disabled' event), fall back cautiously only for completed <= cutoff.
        is_current_rem_occ = (
            rem is not None and build_occurrence_key(rem.id, rem_sched_map.get(rem.id)) == occ_key
        )
        if derived_status is None and is_current_rem_occ:
            if rem_status == "completed" and rem.completed_at is not None and rem.completed_at <= cutoff:
                effective_status = "completed"
                comp_dt = rem.completed_at
            else:
                effective_status = "pending"

        # Preserve completed_dt if status is completed and event timestamp was None
        if effective_status == "completed" and comp_dt is None and is_current_rem_occ:
            if rem.completed_at is not None and rem.completed_at <= cutoff:
                comp_dt = rem.completed_at

        # Historical actioned occurrences stay valid even if the reminder definition is later disabled
        if effective_status in ("completed", "acknowledged", "ignored") or snooze_cnt > 0:
            occ_enabled = True

        ack_delay = _compute_valid_delay(sched_dt, ack_dt, "reminders_ack", issues, rem_id)
        comp_delay = _compute_valid_delay(sched_dt, comp_dt, "reminders_complete", issues, rem_id)

        norm_reminders.append(NormalizedReminderState(
            reminder_id=rem_id,
            patient_id=raw.patient_id,
            reminder_type=rtype,
            scheduled_dt=sched_dt,
            scheduled_date=sched_dt.date() if sched_dt else None,
            is_enabled=occ_enabled,
            effective_status=effective_status,
            acknowledged_dt=ack_dt,
            completed_dt=comp_dt,
            snooze_count=snooze_cnt,
            ignored_dt=ign_dt,
            ack_delay_seconds=ack_delay,
            completion_delay_seconds=comp_delay,
            has_valid_schedule=sched_dt is not None,
            occurrence_key=occ_key,
            data_provenance="event_log",
            repeat_frequency=rep_freq,
            quality_flags=flags,
        ))
        handled_occ_keys.add(occ_key)

    # 2. Legacy fallback: include `Reminder` rows whose current `occurrence_key` has NO event-log entry
    for rem in raw.reminders:
        sched_dt = rem_sched_map[rem.id]
        occ_key = build_occurrence_key(rem.id, sched_dt)
        if occ_key in handled_occ_keys:
            continue

        # Future scheduled reminders beyond `as_of` cutoff are excluded from historical features
        if sched_dt is not None and sched_dt > cutoff:
            continue

        rtype, status, rem_enabled, rep_freq, base_flags = rem_meta[rem.id]
        flags = list(base_flags)

        ack_dt = None
        comp_dt = None
        ign_dt = None
        snooze_cnt = 0
        effective_status = status

        if status == "acknowledged":
            ack_dt = rem.updated_at
            if ack_dt is None:
                flags.append("missing_acknowledgement_timestamp")
                issues.append({
                    "severity": "info",
                    "category": "missing_timestamp",
                    "source": "reminders",
                    "record_id": str(rem.id),
                    "detail": "Acknowledged legacy reminder lacks updated_at/event timestamp.",
                })
        elif status == "completed":
            comp_dt = rem.completed_at
            if comp_dt is None:
                flags.append("missing_completion_timestamp")
                issues.append({
                    "severity": "warning",
                    "category": "missing_timestamp",
                    "source": "reminders",
                    "record_id": str(rem.id),
                    "detail": "Completed legacy reminder has completed_at=None.",
                })
        elif status == "snoozed":
            snooze_cnt = 1

        # Respect causal cutoff on legacy completed/acknowledged timestamps
        if comp_dt is not None and comp_dt > cutoff:
            comp_dt = None
            effective_status = "pending"
        elif ack_dt is not None and ack_dt > cutoff:
            ack_dt = None
            if effective_status == "acknowledged":
                effective_status = "pending"

        ack_delay = _compute_valid_delay(sched_dt, ack_dt, "reminders_ack", issues, rem.id)
        comp_delay = _compute_valid_delay(sched_dt, comp_dt, "reminders_complete", issues, rem.id)

        norm_reminders.append(NormalizedReminderState(
            reminder_id=rem.id,
            patient_id=rem.patient_id,
            reminder_type=rtype,
            scheduled_dt=sched_dt,
            scheduled_date=sched_dt.date() if sched_dt else None,
            is_enabled=rem_enabled,
            effective_status=effective_status,
            acknowledged_dt=ack_dt,
            completed_dt=comp_dt,
            snooze_count=snooze_cnt,
            ignored_dt=ign_dt,
            ack_delay_seconds=ack_delay,
            completion_delay_seconds=comp_delay,
            has_valid_schedule=sched_dt is not None,
            occurrence_key=occ_key,
            data_provenance="legacy_reminder",
            repeat_frequency=rep_freq,
            quality_flags=flags,
        ))
        handled_occ_keys.add(occ_key)

    # Sort normalized occurrences chronologically
    norm_reminders.sort(key=lambda r: (r.scheduled_dt or datetime.min, r.reminder_id, r.occurrence_key))

    # Activity completions
    act_cat_map = {a.id: (a.category or "routine").strip().lower() for a in raw.activities}
    norm_completions: List[NormalizedActivityCompletion] = []
    seen_comp_sigs = set()
    for comp in raw.activity_completions:
        flags = []
        if comp.completed_at is None:
            flags.append("missing_completion_timestamp")
            issues.append({
                "severity": "warning",
                "category": "missing_timestamp",
                "source": "activity_completions",
                "record_id": str(comp.id),
                "detail": "ActivityCompletion has completed_at=None.",
            })
            continue
        if comp.completed_at > cutoff:
            continue
        sig = (comp.activity_id, comp.completed_at.isoformat(), comp.duration_seconds)
        if sig in seen_comp_sigs:
            issues.append({
                "severity": "warning",
                "category": "duplicate_event_record",
                "source": "activity_completions",
                "record_id": str(comp.id),
                "detail": "Duplicate activity completion timestamp/duration detected.",
            })
            continue
        seen_comp_sigs.add(sig)

        dur: Optional[int] = comp.duration_seconds
        if dur is not None and dur < 0:
            flags.append("negative_duration")
            issues.append({
                "severity": "error",
                "category": "negative_duration",
                "source": "activity_completions",
                "record_id": str(comp.id),
                "detail": f"Impossible negative duration_seconds={dur}; excluded from duration averages.",
            })
            dur = None
        elif dur == 0:
            flags.append("zero_duration")
            dur = None

        norm_completions.append(NormalizedActivityCompletion(
            completion_id=comp.id,
            activity_id=comp.activity_id,
            patient_id=raw.patient_id,
            category=act_cat_map.get(comp.activity_id, "routine"),
            completed_dt=comp.completed_at,
            completed_date=comp.completed_at.date(),
            duration_seconds=dur,
            quality_flags=flags,
        ))

    # Emergency alerts
    norm_alerts: List[NormalizedEmergencyAlert] = []
    for al in raw.emergency_alerts:
        flags = []
        if al.triggered_at is None:
            flags.append("missing_triggered_timestamp")
            issues.append({
                "severity": "warning",
                "category": "missing_timestamp",
                "source": "emergency_alerts",
                "record_id": str(al.id),
                "detail": "EmergencyAlert has triggered_at=None.",
            })
            continue
        if al.triggered_at > cutoff:
            continue
        norm_alerts.append(NormalizedEmergencyAlert(
            alert_id=al.id,
            patient_id=al.patient_id,
            triggered_dt=al.triggered_at,
            triggered_date=al.triggered_at.date(),
            status=(al.status or "active").lower(),
            quality_flags=flags,
        ))

    # Voice interaction metadata
    norm_voice: List[NormalizedVoiceEvent] = []
    for ve in raw.voice_events:
        if ve.event_timestamp is None:
            issues.append({
                "severity": "warning",
                "category": "missing_timestamp",
                "source": "voice_interaction_events",
                "record_id": str(ve.id),
                "detail": "VoiceInteractionEvent has event_timestamp=None.",
            })
            continue
        if ve.event_timestamp > cutoff:
            continue
        norm_voice.append(NormalizedVoiceEvent(
            event_id=ve.id,
            patient_id=ve.patient_id,
            predicted_intent=ve.predicted_intent,
            outcome_category=ve.outcome_category,
            event_dt=ve.event_timestamp,
            event_date=ve.event_timestamp.date(),
        ))

    return NormalizedPatientBehavior(
        patient_id=raw.patient_id,
        as_of=cutoff,
        reminders=norm_reminders,
        activity_completions=norm_completions,
        emergency_alerts=norm_alerts,
        voice_events=norm_voice,
        quality_issues=issues,
    )

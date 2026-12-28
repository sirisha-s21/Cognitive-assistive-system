"""
Patient-Scoped Behavioral Event Collector (Phase 3).

Strict tenant isolation:
- Requires explicit `patient_id` (int) verified against `PatientProfile`.
- Never falls back to the first patient in the database.
- Performs efficient batch queries scoped to `patient_id` and `as_of` cutoff.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.database.models import (
    Activity,
    ActivityCompletion,
    EmergencyAlert,
    PatientProfile,
    Reminder,
    ReminderEvent,
    VoiceInteractionEvent,
)


@dataclass
class RawPatientEvents:
    patient_id: int
    as_of: datetime
    reminders: List[Reminder]
    reminder_events: List[ReminderEvent]
    activities: List[Activity]
    activity_completions: List[ActivityCompletion]
    emergency_alerts: List[EmergencyAlert]
    voice_events: List[VoiceInteractionEvent]


def collect_patient_events(
    db: Session,
    patient_id: Optional[int],
    as_of: Optional[datetime] = None,
) -> RawPatientEvents:
    """
    Collects all behavioral source records belonging strictly to `patient_id`
    up to `as_of` (preventing future records from leaking into historical runs).

    Raises PermissionError if `patient_id` is None or does not exist.
    """
    if patient_id is None or isinstance(patient_id, bool) or not isinstance(patient_id, int):
        raise PermissionError("Explicit integer patient_id is required for behavioral event collection.")

    patient = db.query(PatientProfile).filter(PatientProfile.id == patient_id).first()
    if not patient:
        raise PermissionError(f"Patient profile {patient_id} not found.")

    cutoff = as_of or datetime.now()

    reminders = (
        db.query(Reminder)
        .filter(Reminder.patient_id == patient_id)
        .order_by(Reminder.date_str.asc(), Reminder.time_str.asc(), Reminder.id.asc())
        .all()
    )

    reminder_events = (
        db.query(ReminderEvent)
        .filter(
            ReminderEvent.patient_id == patient_id,
            or_(ReminderEvent.event_timestamp.is_(None), ReminderEvent.event_timestamp <= cutoff),
        )
        .order_by(ReminderEvent.event_timestamp.asc(), ReminderEvent.id.asc())
        .all()
    )

    activities = (
        db.query(Activity)
        .filter(Activity.patient_id == patient_id)
        .order_by(Activity.id.asc())
        .all()
    )

    activity_completions = (
        db.query(ActivityCompletion)
        .join(Activity, ActivityCompletion.activity_id == Activity.id)
        .filter(
            Activity.patient_id == patient_id,
            or_(ActivityCompletion.completed_at.is_(None), ActivityCompletion.completed_at <= cutoff),
        )
        .order_by(ActivityCompletion.completed_at.asc(), ActivityCompletion.id.asc())
        .all()
    )

    emergency_alerts = (
        db.query(EmergencyAlert)
        .filter(
            EmergencyAlert.patient_id == patient_id,
            or_(EmergencyAlert.triggered_at.is_(None), EmergencyAlert.triggered_at <= cutoff),
        )
        .order_by(EmergencyAlert.triggered_at.asc(), EmergencyAlert.id.asc())
        .all()
    )

    voice_events = (
        db.query(VoiceInteractionEvent)
        .filter(
            VoiceInteractionEvent.patient_id == patient_id,
            or_(VoiceInteractionEvent.event_timestamp.is_(None), VoiceInteractionEvent.event_timestamp <= cutoff),
        )
        .order_by(VoiceInteractionEvent.event_timestamp.asc(), VoiceInteractionEvent.id.asc())
        .all()
    )

    return RawPatientEvents(
        patient_id=patient_id,
        as_of=cutoff,
        reminders=reminders,
        reminder_events=reminder_events,
        activities=activities,
        activity_completions=activity_completions,
        emergency_alerts=emergency_alerts,
        voice_events=voice_events,
    )

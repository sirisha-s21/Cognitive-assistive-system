from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from typing import List, Optional
from app.database.models import Reminder, ReminderEvent

class ReminderService:
    @staticmethod
    def get_all_reminders(db: Session, patient_id: int) -> List[Reminder]:
        """Retrieves all reminders for a specific patient ordered by date and time."""
        return db.query(Reminder).filter(
            Reminder.patient_id == patient_id
        ).order_by(Reminder.date_str.asc(), Reminder.time_str.asc()).all()

    @staticmethod
    def _parse_scheduled_dt(reminder: Reminder) -> Optional[datetime]:
        if not reminder.date_str or not reminder.time_str:
            return None
        for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
            try:
                return datetime.strptime(f"{reminder.date_str} {reminder.time_str}", fmt)
            except (ValueError, TypeError):
                continue
        return None

    @staticmethod
    def build_occurrence_key(reminder_id: int, scheduled_dt: Optional[datetime]) -> str:
        """
        Deterministic key identifying a single scheduled occurrence of a reminder.
        Includes date AND time so recurring reminders across days and multiple
        same-day occurrences never collide.
        """
        if scheduled_dt is None:
            return f"rem:{reminder_id}@unscheduled"
        return f"rem:{reminder_id}@{scheduled_dt.strftime('%Y-%m-%dT%H:%M:%S')}"

    @staticmethod
    def _record_event(
        db: Session,
        reminder: Reminder,
        event_type: str,
        previous_status: Optional[str],
        new_status: str,
        event_ts: datetime,
        snooze_minutes: Optional[int] = None,
        source: str = "service",
        scheduled_dt_override: Optional[datetime] = None,
    ) -> None:
        scheduled_dt = scheduled_dt_override if scheduled_dt_override is not None else ReminderService._parse_scheduled_dt(reminder)
        occ_key = ReminderService.build_occurrence_key(reminder.id, scheduled_dt)
        delay_sec = None
        if scheduled_dt is not None and event_type in ("acknowledged", "completed", "snoozed", "ignored"):
            delay_sec = int((event_ts - scheduled_dt).total_seconds())
        db.add(ReminderEvent(
            reminder_id=reminder.id,
            patient_id=reminder.patient_id,
            occurrence_key=occ_key,
            event_type=event_type,
            previous_status=previous_status,
            new_status=new_status,
            scheduled_for=scheduled_dt,
            event_timestamp=event_ts,
            snooze_minutes=snooze_minutes,
            response_delay_seconds=delay_sec,
            source=source,
        ))

    @staticmethod
    def _get_owned_reminder(db: Session, reminder_id: int, patient_id: Optional[int] = None) -> Optional[Reminder]:
        query = db.query(Reminder).filter(Reminder.id == reminder_id)
        if patient_id is not None:
            query = query.filter(Reminder.patient_id == patient_id)
        return query.first()

    @staticmethod
    def get_due_reminders(db: Session, patient_id: int, now: Optional[datetime] = None) -> List[Reminder]:
        """
        Retrieves reminders for a specific patient that are currently due.
        Criteria:
        - patient_id == patient_id
        - is_enabled == True
        - Pending reminders: scheduled local datetime <= now (and not snoozed into the future)
        - Snoozed reminders: snoozed_until is set and snoozed_until <= now
        - Acknowledged, Completed, and Ignored reminders DO NOT re-trigger.
        """
        current = now or datetime.now()
        current_date_str = current.strftime("%Y-%m-%d")
        current_time_str = current.strftime("%H:%M")

        candidates = db.query(Reminder).filter(
            Reminder.patient_id == patient_id,
            Reminder.is_enabled == True,
            Reminder.status.in_(["pending", "snoozed"])
        ).all()

        due_list = []
        seen_ids = set()
        for r in candidates:
            if r.id in seen_ids:
                continue

            if r.status == "snoozed":
                if r.snoozed_until and r.snoozed_until <= current:
                    due_list.append(r)
                    seen_ids.add(r.id)
                continue

            # status == "pending"
            if r.snoozed_until and current < r.snoozed_until:
                continue

            scheduled_dt = ReminderService._parse_scheduled_dt(r)
            if scheduled_dt is not None:
                if scheduled_dt <= current:
                    due_list.append(r)
                    seen_ids.add(r.id)
            elif r.date_str <= current_date_str and r.time_str <= current_time_str:
                due_list.append(r)
                seen_ids.add(r.id)

        due_list.sort(key=lambda r: (r.snoozed_until if r.status == "snoozed" and r.snoozed_until else (ReminderService._parse_scheduled_dt(r) or datetime.max), r.id))
        return due_list

    @staticmethod
    def get_next_reminder(db: Session, patient_id: int, now: Optional[datetime] = None) -> Optional[Reminder]:
        """Retrieves the single next scheduled or snoozed upcoming reminder for a specific patient."""
        current = now or datetime.now()

        active_items = db.query(Reminder).filter(
            Reminder.patient_id == patient_id,
            Reminder.is_enabled == True,
            Reminder.status.in_(["pending", "acknowledged", "snoozed"])
        ).all()

        if not active_items:
            return None

        def effective_time(r: Reminder) -> datetime:
            if r.status == "snoozed" and r.snoozed_until:
                return r.snoozed_until
            parsed = ReminderService._parse_scheduled_dt(r)
            return parsed if parsed is not None else datetime.max

        active_items.sort(key=lambda r: (effective_time(r), r.id))
        upcoming = [r for r in active_items if effective_time(r) >= current]
        return upcoming[0] if upcoming else active_items[0]

    @staticmethod
    def create_reminder(
        db: Session,
        patient_id: int,
        data: dict,
        created_by_user_id: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> Reminder:
        """
        Creates a new reminder in the database.
        Crucial: The reminder belongs to the patient (patient_id).
        created_by_user_id optionally tracks who authored it (Caregiver or Patient).
        """
        current = now or datetime.now()
        reminder = Reminder(
            patient_id=patient_id,
            created_by_user_id=created_by_user_id,
            title=data.get("title"),
            description=data.get("description"),
            reminder_type=data.get("reminder_type", "medication"),
            date_str=data.get("date_str", current.strftime("%Y-%m-%d")),
            time_str=data.get("time_str", current.strftime("%H:%M")),
            repeat_frequency=data.get("repeat_frequency", "once"),
            icon=data.get("icon", "pill"),
            voice_message=data.get("voice_message") or f"Time for {data.get('title')}",
            is_enabled=data.get("is_enabled", True),
            status="pending"
        )
        db.add(reminder)
        db.flush()
        ReminderService._record_event(
            db,
            reminder=reminder,
            event_type="created",
            previous_status=None,
            new_status="pending",
            event_ts=now or reminder.created_at or current,
        )
        db.commit()
        db.refresh(reminder)
        return reminder

    @staticmethod
    def update_reminder(
        db: Session,
        reminder_id: int,
        data: dict,
        patient_id: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Reminder]:
        """Updates an existing reminder scoped to patient_id when provided."""
        reminder = ReminderService._get_owned_reminder(db, reminder_id, patient_id=patient_id)
        if not reminder:
            return None

        old_sched = ReminderService._parse_scheduled_dt(reminder)
        old_status = reminder.status
        old_enabled = bool(reminder.is_enabled)

        allowed_fields = {
            "title", "description", "reminder_type", "date_str", "time_str",
            "repeat_frequency", "icon", "voice_message", "is_enabled", "status"
        }
        for key, value in data.items():
            if key in allowed_fields and value is not None:
                setattr(reminder, key, value)

        new_sched = ReminderService._parse_scheduled_dt(reminder)
        event_ts = now or datetime.now()

        # Log explicit lifecycle transitions when schedule rolls over, status changes, or enabled toggles
        if new_sched != old_sched and new_sched is not None:
            # Mark an unactioned pending occurrence superseded ONLY if it was moved
            # BEFORE becoming due (event_ts < old_sched), e.g. 08:00 -> 09:00 at 07:30.
            # Past-due missed occurrences on recurring rollovers (event_ts >= old_sched)
            # MUST remain preserved as missed history.
            if old_status == "pending" and old_sched is not None and event_ts < old_sched:
                ReminderService._record_event(
                    db,
                    reminder=reminder,
                    event_type="rescheduled",
                    previous_status=old_status,
                    new_status="rescheduled",
                    event_ts=event_ts,
                    source="update",
                    scheduled_dt_override=old_sched,
                )
            ReminderService._record_event(
                db,
                reminder=reminder,
                event_type="scheduled",
                previous_status=old_status,
                new_status=reminder.status,
                event_ts=event_ts,
                source="update",
                scheduled_dt_override=new_sched,
            )
        elif reminder.status != old_status:
            ev_type = (
                reminder.status
                if reminder.status in ("acknowledged", "completed", "snoozed", "ignored")
                else "updated"
            )
            ReminderService._record_event(
                db,
                reminder=reminder,
                event_type=ev_type,
                previous_status=old_status,
                new_status=reminder.status,
                event_ts=event_ts,
                source="update",
            )
        if bool(reminder.is_enabled) != old_enabled:
            ReminderService._record_event(
                db,
                reminder=reminder,
                event_type="enabled" if reminder.is_enabled else "disabled",
                previous_status=reminder.status,
                new_status=reminder.status,
                event_ts=event_ts,
                source="toggle",
            )

        db.commit()
        db.refresh(reminder)
        return reminder

    @staticmethod
    def delete_reminder(db: Session, reminder_id: int, patient_id: Optional[int] = None) -> bool:
        """Deletes a reminder from database scoped to patient_id when provided."""
        reminder = ReminderService._get_owned_reminder(db, reminder_id, patient_id=patient_id)
        if not reminder:
            return False
        db.delete(reminder)
        db.commit()
        return True

    @staticmethod
    def acknowledge_reminder(db: Session, reminder_id: int, patient_id: Optional[int] = None, now: Optional[datetime] = None) -> Optional[Reminder]:
        """Marks a reminder as acknowledged by patient (clears snoozed_until)."""
        reminder = ReminderService._get_owned_reminder(db, reminder_id, patient_id=patient_id)
        if not reminder:
            return None
        prev = reminder.status
        event_ts = now or datetime.now()
        reminder.status = "acknowledged"
        reminder.snoozed_until = None
        ReminderService._record_event(
            db,
            reminder=reminder,
            event_type="acknowledged",
            previous_status=prev,
            new_status="acknowledged",
            event_ts=event_ts,
        )
        db.commit()
        db.refresh(reminder)
        return reminder

    @staticmethod
    def complete_reminder(db: Session, reminder_id: int, patient_id: Optional[int] = None, now: Optional[datetime] = None) -> Optional[Reminder]:
        """Marks a reminder as completed by patient."""
        reminder = ReminderService._get_owned_reminder(db, reminder_id, patient_id=patient_id)
        if not reminder:
            return None
        prev = reminder.status
        event_ts = now or datetime.now()
        reminder.status = "completed"
        reminder.snoozed_until = None
        reminder.completed_at = event_ts
        ReminderService._record_event(
            db,
            reminder=reminder,
            event_type="completed",
            previous_status=prev,
            new_status="completed",
            event_ts=event_ts,
        )
        db.commit()
        db.refresh(reminder)
        return reminder

    @staticmethod
    def snooze_reminder(db: Session, reminder_id: int, minutes: int, patient_id: Optional[int] = None, now: Optional[datetime] = None) -> Optional[Reminder]:
        """Snoozes a reminder for N minutes (1..1440)."""
        if not isinstance(minutes, int) or isinstance(minutes, bool) or minutes < 1 or minutes > 1440:
            raise ValueError("Snooze minutes must be an integer between 1 and 1440.")
        reminder = ReminderService._get_owned_reminder(db, reminder_id, patient_id=patient_id)
        if not reminder:
            return None
        prev = reminder.status
        base_time = now or datetime.now()
        reminder.status = "snoozed"
        reminder.snoozed_until = base_time + timedelta(minutes=minutes)
        ReminderService._record_event(
            db,
            reminder=reminder,
            event_type="snoozed",
            previous_status=prev,
            new_status="snoozed",
            event_ts=base_time,
            snooze_minutes=minutes,
        )
        db.commit()
        db.refresh(reminder)
        return reminder

    @staticmethod
    def ignore_reminder(db: Session, reminder_id: int, patient_id: Optional[int] = None, now: Optional[datetime] = None) -> Optional[Reminder]:
        """Marks a reminder as ignored after alert timeout."""
        reminder = ReminderService._get_owned_reminder(db, reminder_id, patient_id=patient_id)
        if not reminder:
            return None
        prev = reminder.status
        event_ts = now or datetime.now()
        reminder.status = "ignored"
        reminder.snoozed_until = None
        ReminderService._record_event(
            db,
            reminder=reminder,
            event_type="ignored",
            previous_status=prev,
            new_status="ignored",
            event_ts=event_ts,
        )
        db.commit()
        db.refresh(reminder)
        return reminder

    @staticmethod
    def toggle_reminder(
        db: Session,
        reminder_id: int,
        patient_id: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> Optional[Reminder]:
        """Toggles a reminder's is_enabled state and records an audit event."""
        reminder = ReminderService._get_owned_reminder(db, reminder_id, patient_id=patient_id)
        if not reminder:
            return None
        reminder.is_enabled = not reminder.is_enabled
        ReminderService._record_event(
            db,
            reminder=reminder,
            event_type="enabled" if reminder.is_enabled else "disabled",
            previous_status=reminder.status,
            new_status=reminder.status,
            event_ts=now or datetime.now(),
            source="toggle",
        )
        db.commit()
        db.refresh(reminder)
        return reminder

    @staticmethod
    def seed_default_reminders(db: Session, patient_id: int, patient_name: str = "Eleanor"):
        """Populates initial sample reminders for a specific patient if none exist."""
        if db.query(Reminder).filter(Reminder.patient_id == patient_id).count() == 0:
            today_str = datetime.now().strftime("%Y-%m-%d")
            sample_reminders = [
                Reminder(
                    patient_id=patient_id,
                    title="Morning Medication with Water",
                    description="Take 1 blue pill from the morning medicine box.",
                    reminder_type="medication",
                    date_str=today_str,
                    time_str="09:00",
                    repeat_frequency="daily",
                    icon="pill",
                    voice_message=f"{patient_name}, it is 9:00 AM. Time to take your morning medicine with water.",
                    is_enabled=True,
                    status="pending"
                ),
                Reminder(
                    patient_id=patient_id,
                    title="Breakfast Meal",
                    description="Eat warm oats and fruits prepared in dining room.",
                    reminder_type="meal",
                    date_str=today_str,
                    time_str="09:30",
                    repeat_frequency="daily",
                    icon="meal",
                    voice_message="It is breakfast time. Enjoy your breakfast in the dining room.",
                    is_enabled=True,
                    status="pending"
                ),
                Reminder(
                    patient_id=patient_id,
                    title="Doctor Appointment with Dr. Miller",
                    description="Routine memory consultation at City Health Clinic.",
                    reminder_type="appointment",
                    date_str=today_str,
                    time_str="14:30",
                    repeat_frequency="once",
                    icon="doctor",
                    voice_message="You have a doctor appointment with Doctor Miller at 2:30 PM.",
                    is_enabled=True,
                    status="pending"
                ),
                Reminder(
                    patient_id=patient_id,
                    title="Evening Hydration & Walk",
                    description="Drink a full glass of water and take a 15-minute garden walk.",
                    reminder_type="activity",
                    date_str=today_str,
                    time_str="17:00",
                    repeat_frequency="daily",
                    icon="walk",
                    voice_message="Time for your evening hydration and short garden walk.",
                    is_enabled=True,
                    status="pending"
                )
            ]
            db.add_all(sample_reminders)
            db.commit()


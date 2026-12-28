from app.schemas.patient import PatientProfile as PatientProfileSchema, DashboardSummary, NextItemSummary
from app.database.models import PatientProfile as PatientProfileModel, EmergencyContact
from app.services.reminder_service import ReminderService
from datetime import datetime
from typing import Optional
from sqlalchemy.orm import Session

class PatientService:
    @staticmethod
    def get_patient_profile(db: Session, patient_id: Optional[int] = None, user_id: Optional[int] = None) -> Optional[PatientProfileModel]:
        """
        Retrieves patient profile strictly by explicit patient_id or user_id.
        Never falls back to the first patient in the database.
        """
        if patient_id is not None:
            return db.query(PatientProfileModel).filter(PatientProfileModel.id == patient_id).first()
        if user_id is not None:
            return db.query(PatientProfileModel).filter(PatientProfileModel.user_id == user_id).first()
        return None

    @staticmethod
    def get_dashboard_summary(db: Session, patient_id: int) -> DashboardSummary:
        """Generates summary data for the Patient Dashboard homepage dynamically from database."""
        profile = db.query(PatientProfileModel).filter(PatientProfileModel.id == patient_id).first()
        patient_name = profile.preferred_name if profile else "Friend"

        hour = datetime.now().hour
        if hour < 12:
            greeting = "Good Morning"
        elif hour < 17:
            greeting = "Good Afternoon"
        else:
            greeting = "Good Evening"

        now = datetime.now()
        date_str = now.strftime("%A, %B %d")

        next_item = None
        next_rem = ReminderService.get_next_reminder(db, patient_id)
        all_rems = ReminderService.get_all_reminders(db, patient_id)
        active_count = len([r for r in all_rems if r.is_enabled and r.status in ["pending", "acknowledged"]])

        if next_rem:
            next_item = NextItemSummary(
                type=next_rem.reminder_type,
                title=next_rem.title,
                time_display=next_rem.time_str,
                icon=next_rem.icon or "💊"
            )

        if not next_item:
            next_item = NextItemSummary(
                type="routine",
                title="Rest & Hydration",
                time_display=now.strftime("%H:%M"),
                icon="💧"
            )

        emergency_contact = db.query(EmergencyContact).filter(
            EmergencyContact.patient_id == patient_id,
            EmergencyContact.is_primary == True
        ).first() or db.query(EmergencyContact).filter(EmergencyContact.patient_id == patient_id).first()

        emergency_phone = emergency_contact.phone_number if emergency_contact else "+1 (555) 234-5678"

        return DashboardSummary(
            patient_name=patient_name,
            greeting=f"{greeting}, {patient_name}!",
            date_display=date_str,
            next_item=next_item,
            active_reminders_count=active_count,
            emergency_contact_phone=emergency_phone
        )


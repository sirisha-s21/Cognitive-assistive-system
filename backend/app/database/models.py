from sqlalchemy import Column, Integer, Float, String, Boolean, DateTime, Text, ForeignKey, UniqueConstraint
from sqlalchemy.orm import relationship as orm_relationship
from datetime import datetime
from app.database.db import Base

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(50), nullable=False)  # 'patient' or 'caregiver'
    created_at = Column(DateTime, default=datetime.now)

    # Relationships
    patient_profile = orm_relationship("PatientProfile", back_populates="user", uselist=False, cascade="all, delete-orphan")
    caregiver_profile = orm_relationship("CaregiverProfile", back_populates="user", uselist=False, cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "name": self.name,
            "email": self.email,
            "role": self.role,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "patient_profile_id": self.patient_profile.id if self.patient_profile else None,
            "caregiver_profile_id": self.caregiver_profile.id if self.caregiver_profile else None,
        }

class PatientProfile(Base):
    __tablename__ = "patient_profiles"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    preferred_name = Column(String(255), nullable=False)
    age = Column(Integer, nullable=True)
    home_address = Column(String(255), nullable=True)
    date_of_birth = Column(String(20), nullable=True)
    gender = Column(String(50), nullable=True)
    phone = Column(String(50), nullable=True)
    emergency_active = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.now)

    # Relationships
    user = orm_relationship("User", back_populates="patient_profile")
    caregiver_links = orm_relationship("PatientCaregiver", back_populates="patient", cascade="all, delete-orphan")
    
    # Patient-Owned Data
    reminders = orm_relationship("Reminder", back_populates="patient", cascade="all, delete-orphan")
    familiar_people = orm_relationship("FamiliarPerson", back_populates="patient", cascade="all, delete-orphan")
    activities = orm_relationship("Activity", back_populates="patient", cascade="all, delete-orphan")
    emergency_contacts = orm_relationship("EmergencyContact", back_populates="patient", cascade="all, delete-orphan")
    emergency_alerts = orm_relationship("EmergencyAlert", back_populates="patient", cascade="all, delete-orphan")
    cognitive_logs = orm_relationship("CognitiveLog", back_populates="patient", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "name": self.user.name if self.user else self.preferred_name,
            "email": self.user.email if self.user else None,
            "preferred_name": self.preferred_name,
            "age": self.age,
            "home_address": self.home_address or "742 Evergreen Terrace, Springfield",
            "date_of_birth": self.date_of_birth,
            "gender": self.gender,
            "phone": self.phone,
            "emergency_active": bool(self.emergency_active),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

class CaregiverProfile(Base):
    __tablename__ = "caregiver_profiles"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), unique=True, nullable=False)
    phone = Column(String(50), nullable=True)
    address = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.now)

    # Relationships
    user = orm_relationship("User", back_populates="caregiver_profile")
    patient_links = orm_relationship("PatientCaregiver", back_populates="caregiver", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "name": self.user.name if self.user else "Caregiver",
            "email": self.user.email if self.user else None,
            "phone": self.phone,
            "address": self.address,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

class PatientCaregiver(Base):
    __tablename__ = "patient_caregivers"
    __table_args__ = (
        UniqueConstraint("patient_id", "caregiver_id", name="uq_patient_caregiver"),
    )

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    caregiver_id = Column(Integer, ForeignKey("caregiver_profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    relationship_type = Column(String(100), default="Primary Caregiver")  # 'Daughter', 'Son', 'Primary Caregiver', 'Nurse'
    status = Column(String(50), default="approved", nullable=False)        # 'approved', 'pending', 'rejected', 'revoked'
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    # Relationships
    patient = orm_relationship("PatientProfile", back_populates="caregiver_links")
    caregiver = orm_relationship("CaregiverProfile", back_populates="patient_links")

    def to_dict(self):
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "caregiver_id": self.caregiver_id,
            "relationship_type": self.relationship_type,
            "status": self.status or "approved",
            "patient_name": self.patient.preferred_name if self.patient else f"Patient {self.patient_id}",
            "patient_email": self.patient.user.email if (self.patient and self.patient.user) else None,
            "caregiver_name": self.caregiver.user.name if (self.caregiver and self.caregiver.user) else f"Caregiver {self.caregiver_id}",
            "caregiver_email": self.caregiver.user.email if (self.caregiver and self.caregiver.user) else None,
            "caregiver_phone": self.caregiver.phone if self.caregiver else None,
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

# --- Patient-Owned Data Models ---

class Reminder(Base):
    __tablename__ = "reminders"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    created_by_user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    
    title = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    reminder_type = Column(String(50), nullable=False)  # 'medication', 'meal', 'appointment', 'activity'
    date_str = Column(String(20), nullable=False)       # 'YYYY-MM-DD' (Local date)
    time_str = Column(String(10), nullable=False)       # 'HH:MM' (Local 24-hour time)
    repeat_frequency = Column(String(50), default="once") # 'once', 'daily', 'weekly'
    icon = Column(String(50), nullable=True)             # Optional icon descriptor
    voice_message = Column(Text, nullable=False)        # Text to be spoken during alerts
    is_enabled = Column(Boolean, default=True)
    status = Column(String(50), default="pending")       # 'pending', 'acknowledged', 'completed', 'ignored'
    snoozed_until = Column(DateTime, nullable=True)      # Local datetime when snooze expires
    created_at = Column(DateTime, default=datetime.now)
    completed_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=datetime.now, onupdate=datetime.now)

    # Relationship
    patient = orm_relationship("PatientProfile", back_populates="reminders")
    created_by = orm_relationship("User", foreign_keys=[created_by_user_id])

    def to_dict(self):
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "created_by_user_id": self.created_by_user_id,
            "title": self.title,
            "description": self.description,
            "reminder_type": self.reminder_type,
            "date_str": self.date_str,
            "time_str": self.time_str,
            "repeat_frequency": self.repeat_frequency,
            "icon": self.icon,
            "voice_message": self.voice_message,
            "is_enabled": self.is_enabled,
            "status": self.status,
            "snoozed_until": self.snoozed_until.isoformat() if self.snoozed_until else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

class FamiliarPerson(Base):
    __tablename__ = "familiar_people"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(255), nullable=False)
    relationship_name = Column(String(100), nullable=False)
    photo_url = Column(Text, nullable=True)
    phone_number = Column(String(50), nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now)

    # Relationship
    patient = orm_relationship("PatientProfile", back_populates="familiar_people")

    def to_dict(self):
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "name": self.name,
            "relationship": self.relationship_name,
            "photo_url": self.photo_url or "https://images.unsplash.com/photo-1534528741775-53994a69daeb?auto=format&fit=crop&w=300&q=80",
            "phone_number": self.phone_number,
            "notes": self.notes,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

class Activity(Base):
    __tablename__ = "activities"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    created_by_user_id = Column(Integer, ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    title = Column(String(255), nullable=False)
    category = Column(String(100), nullable=False)  # 'medication', 'meal', 'hygiene', 'routine'
    description = Column(Text, nullable=True)
    icon = Column(String(50), nullable=True)
    created_at = Column(DateTime, default=datetime.now)

    # Relationships
    patient = orm_relationship("PatientProfile", back_populates="activities")
    steps = orm_relationship("ActivityStep", back_populates="activity", cascade="all, delete-orphan", order_by="ActivityStep.step_number")
    completions = orm_relationship("ActivityCompletion", back_populates="activity", cascade="all, delete-orphan")

    def to_dict(self):
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "created_by_user_id": self.created_by_user_id,
            "title": self.title,
            "category": self.category,
            "description": self.description,
            "icon": self.icon or "📋",
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

class ActivityStep(Base):
    __tablename__ = "activity_steps"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    activity_id = Column(Integer, ForeignKey("activities.id", ondelete="CASCADE"), nullable=False, index=True)
    step_number = Column(Integer, nullable=False)
    title = Column(String(255), nullable=False)
    instruction = Column(Text, nullable=False)
    voice_instruction = Column(Text, nullable=False)
    image_url = Column(Text, nullable=True)

    activity = orm_relationship("Activity", back_populates="steps")

    def to_dict(self):
        return {
            "id": self.id,
            "activity_id": self.activity_id,
            "step_number": self.step_number,
            "title": self.title,
            "instruction": self.instruction,
            "voice_instruction": self.voice_instruction,
            "image_url": self.image_url
        }

class ActivityCompletion(Base):
    __tablename__ = "activity_completions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    activity_id = Column(Integer, ForeignKey("activities.id", ondelete="CASCADE"), nullable=False, index=True)
    completed_at = Column(DateTime, default=datetime.now)
    duration_seconds = Column(Integer, default=0)

    activity = orm_relationship("Activity", back_populates="completions")

    def to_dict(self):
        return {
            "id": self.id,
            "activity_id": self.activity_id,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "duration_seconds": self.duration_seconds
        }

class EmergencyContact(Base):
    __tablename__ = "emergency_contacts"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    name = Column(String(255), nullable=False)
    relationship_name = Column(String(100), nullable=False)
    phone_number = Column(String(50), nullable=False)
    email = Column(String(100), nullable=True)
    is_primary = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.now)

    patient = orm_relationship("PatientProfile", back_populates="emergency_contacts")

    def to_dict(self):
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "name": self.name,
            "relationship": self.relationship_name,
            "phone_number": self.phone_number,
            "email": self.email,
            "is_primary": self.is_primary,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

class EmergencyAlert(Base):
    __tablename__ = "emergency_alerts"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    triggered_at = Column(DateTime, default=datetime.now)
    location_address = Column(Text, nullable=True)
    latitude = Column(String(50), nullable=True)
    longitude = Column(String(50), nullable=True)
    status = Column(String(50), default="active")  # 'active', 'resolved'
    resolved_at = Column(DateTime, nullable=True)
    notes = Column(Text, nullable=True)
    notified_contacts = Column(Text, nullable=True)

    patient = orm_relationship("PatientProfile", back_populates="emergency_alerts")

    def to_dict(self):
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "triggered_at": self.triggered_at.isoformat() if self.triggered_at else None,
            "location_address": self.location_address,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "status": self.status,
            "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None,
            "notes": self.notes,
            "notified_contacts": self.notified_contacts
        }

class CognitiveLog(Base):
    __tablename__ = "cognitive_logs"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    date_str = Column(String(20), nullable=False)  # 'YYYY-MM-DD'
    stability_score = Column(Integer, default=85)   # 0 to 100
    adherence_rate = Column(Integer, default=90)    # 0 to 100 percentage
    avg_routine_duration_seconds = Column(Integer, default=180)
    confusion_incidents_count = Column(Integer, default=0)
    ai_observation = Column(Text, nullable=True)
    caregiver_recommendation = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.now)

    patient = orm_relationship("PatientProfile", back_populates="cognitive_logs")

    def to_dict(self):
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "date_str": self.date_str,
            "stability_score": self.stability_score,
            "adherence_rate": self.adherence_rate,
            "avg_routine_duration_seconds": self.avg_routine_duration_seconds,
            "confusion_incidents_count": self.confusion_incidents_count,
            "ai_observation": self.ai_observation,
            "caregiver_recommendation": self.caregiver_recommendation,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ReminderEvent(Base):
    """Immutable chronological audit log of reminder lifecycle transitions (Phase 3)."""
    __tablename__ = "reminder_events"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    reminder_id = Column(Integer, ForeignKey("reminders.id", ondelete="CASCADE"), nullable=False, index=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    occurrence_key = Column(String(100), nullable=True, index=True)
    event_type = Column(String(50), nullable=False)       # 'created', 'scheduled', 'acknowledged', 'completed', 'snoozed', 'ignored', 'enabled', 'disabled', 'updated'
    previous_status = Column(String(50), nullable=True)
    new_status = Column(String(50), nullable=False)
    scheduled_for = Column(DateTime, nullable=True)
    event_timestamp = Column(DateTime, default=datetime.now, nullable=False, index=True)
    snooze_minutes = Column(Integer, nullable=True)
    response_delay_seconds = Column(Integer, nullable=True)
    source = Column(String(50), default="service", nullable=False)
    created_at = Column(DateTime, default=datetime.now)

    def to_dict(self):
        return {
            "id": self.id,
            "reminder_id": self.reminder_id,
            "patient_id": self.patient_id,
            "occurrence_key": self.occurrence_key,
            "event_type": self.event_type,
            "previous_status": self.previous_status,
            "new_status": self.new_status,
            "scheduled_for": self.scheduled_for.isoformat() if self.scheduled_for else None,
            "event_timestamp": self.event_timestamp.isoformat() if self.event_timestamp else None,
            "snooze_minutes": self.snooze_minutes,
            "response_delay_seconds": self.response_delay_seconds,
            "source": self.source,
        }


class VoiceInteractionEvent(Base):
    """
    Non-sensitive voice interaction metadata for behavioral analytics (Phase 3).
    Privacy guarantee: NEVER stores raw audio, transcripts, or personal names.
    """
    __tablename__ = "voice_interaction_events"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    patient_id = Column(Integer, ForeignKey("patient_profiles.id", ondelete="CASCADE"), nullable=False, index=True)
    predicted_intent = Column(String(50), nullable=False)
    engine = Column(String(50), nullable=False)
    confidence = Column(Float, nullable=True)
    fallback_used = Column(Boolean, default=False, nullable=False)
    outcome_category = Column(String(50), nullable=False)  # 'answered', 'unknown', 'clarification', 'safety_help', 'safety_emergency'
    event_timestamp = Column(DateTime, default=datetime.now, nullable=False, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "patient_id": self.patient_id,
            "predicted_intent": self.predicted_intent,
            "engine": self.engine,
            "confidence": self.confidence,
            "fallback_used": bool(self.fallback_used),
            "outcome_category": self.outcome_category,
            "event_timestamp": self.event_timestamp.isoformat() if self.event_timestamp else None,
        }






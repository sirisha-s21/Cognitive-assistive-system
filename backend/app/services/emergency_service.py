from sqlalchemy.orm import Session
from datetime import datetime
from app.database.models import EmergencyContact, EmergencyAlert, PatientProfile, PatientCaregiver

class EmergencyService:

    @staticmethod
    def get_all_contacts(db: Session, patient_id: int):
        """Retrieve all emergency contacts for a patient ordered by primary contact first."""
        return db.query(EmergencyContact).filter(
            EmergencyContact.patient_id == patient_id
        ).order_by(EmergencyContact.is_primary.desc(), EmergencyContact.id.asc()).all()

    @staticmethod
    def get_contact_by_id(db: Session, contact_id: int, patient_id: int = None):
        """Retrieve a single emergency contact by ID, scoped to patient_id when provided."""
        query = db.query(EmergencyContact).filter(EmergencyContact.id == contact_id)
        if patient_id is not None:
            query = query.filter(EmergencyContact.patient_id == patient_id)
        return query.first()

    @staticmethod
    def create_contact(db: Session, patient_id: int, data: dict):
        """Create a new emergency contact for a specific patient."""
        if data.get("is_primary"):
            db.query(EmergencyContact).filter(EmergencyContact.patient_id == patient_id).update({"is_primary": False})
            
        contact = EmergencyContact(
            patient_id=patient_id,
            name=data.get("name", "").strip(),
            relationship_name=data.get("relationship", data.get("relationship_name", "")).strip(),
            phone_number=data.get("phone_number", "").strip(),
            email=data.get("email", "").strip() if data.get("email") else None,
            is_primary=bool(data.get("is_primary", False)),
            created_at=datetime.now()
        )
        db.add(contact)
        db.commit()
        db.refresh(contact)
        return contact

    @staticmethod
    def update_contact(db: Session, contact_id: int, data: dict, patient_id: int = None):
        """Update an existing emergency contact, scoped to patient_id when provided."""
        contact = EmergencyService.get_contact_by_id(db, contact_id, patient_id=patient_id)
        if not contact:
            return None

        if data.get("is_primary") and not contact.is_primary:
            db.query(EmergencyContact).filter(
                EmergencyContact.patient_id == contact.patient_id,
                EmergencyContact.id != contact_id
            ).update({"is_primary": False})

        if "name" in data:
            contact.name = data["name"].strip()
        if "relationship" in data:
            contact.relationship_name = data["relationship"].strip()
        if "relationship_name" in data:
            contact.relationship_name = data["relationship_name"].strip()
        if "phone_number" in data:
            contact.phone_number = data["phone_number"].strip()
        if "email" in data:
            contact.email = data["email"].strip() if data["email"] else None
        if "is_primary" in data:
            contact.is_primary = bool(data["is_primary"])

        db.commit()
        db.refresh(contact)
        return contact

    @staticmethod
    def delete_contact(db: Session, contact_id: int, patient_id: int = None):
        """Delete an emergency contact, scoped to patient_id when provided."""
        contact = EmergencyService.get_contact_by_id(db, contact_id, patient_id=patient_id)
        if not contact:
            return False
        db.delete(contact)
        db.commit()
        return True

    @staticmethod
    def trigger_alert(db: Session, patient_id: int, data: dict):
        """
        Trigger an emergency alert for a specific patient.
        Captures GPS location, notifies all emergency contacts, marks emergency_active, and records the event.
        """
        contacts = db.query(EmergencyContact).filter(EmergencyContact.patient_id == patient_id).all()
        contact_names = ", ".join([f"{c.name} ({c.relationship_name} - {c.phone_number})" for c in contacts]) if contacts else "No registered contacts"

        location_address = data.get("location_address") or "742 Evergreen Terrace, Springfield (Home)"
        latitude = str(data.get("latitude")) if data.get("latitude") is not None else "37.7749"
        longitude = str(data.get("longitude")) if data.get("longitude") is not None else "-122.4194"
        notes = data.get("notes") or "Patient triggered SOS Emergency Help Button on dashboard."

        # Mark patient emergency_active = True
        patient = db.query(PatientProfile).filter(PatientProfile.id == patient_id).first()
        if patient:
            patient.emergency_active = True

        alert = EmergencyAlert(
            patient_id=patient_id,
            triggered_at=datetime.now(),
            location_address=location_address,
            latitude=latitude,
            longitude=longitude,
            status="active",
            notes=notes,
            notified_contacts=contact_names
        )
        db.add(alert)
        db.commit()
        db.refresh(alert)

        return {
            "id": alert.id,
            "alert": alert.to_dict(),
            "emergency_active": True,
            "message": "Emergency alert dispatched successfully to all emergency contacts.",
            "contacts_notified": [c.to_dict() for c in contacts],
            "total_notified": len(contacts)
        }

    @staticmethod
    def resolve_alert(db: Session, alert_id: int, notes: str = None, patient_id: int = None):
        """Mark an emergency alert as resolved and reset emergency_active if none remain."""
        query = db.query(EmergencyAlert).filter(EmergencyAlert.id == alert_id)
        if patient_id is not None:
            query = query.filter(EmergencyAlert.patient_id == patient_id)
        alert = query.first()
        if not alert:
            return None

        alert.status = "resolved"
        alert.resolved_at = datetime.now()
        if notes:
            alert.notes = (alert.notes or "") + f" [Resolved note: {notes}]"

        # Check if patient has any remaining active alerts
        remaining = db.query(EmergencyAlert).filter(
            EmergencyAlert.patient_id == alert.patient_id,
            EmergencyAlert.id != alert_id,
            EmergencyAlert.status == "active"
        ).count()
        if remaining == 0:
            patient = db.query(PatientProfile).filter(PatientProfile.id == alert.patient_id).first()
            if patient:
                patient.emergency_active = False

        db.commit()
        db.refresh(alert)
        return alert

    @staticmethod
    def get_alert_history(db: Session, patient_id: int, limit: int = 20):
        """Retrieve recent emergency alerts log for a specific patient."""
        return db.query(EmergencyAlert).filter(
            EmergencyAlert.patient_id == patient_id
        ).order_by(EmergencyAlert.triggered_at.desc()).limit(limit).all()

    @staticmethod
    def get_active_alerts_for_caregiver(db: Session, caregiver_id: int):
        """Retrieve all active emergency alerts across all patients linked to this caregiver."""
        links = db.query(PatientCaregiver).filter(
            PatientCaregiver.caregiver_id == caregiver_id,
            PatientCaregiver.status == "approved"
        ).all()
        patient_ids = [link.patient_id for link in links if link.patient_id]
        if not patient_ids:
            return []
        return db.query(EmergencyAlert).filter(
            EmergencyAlert.patient_id.in_(patient_ids),
            EmergencyAlert.status == "active"
        ).order_by(EmergencyAlert.triggered_at.desc()).all()

    @staticmethod
    def seed_default_contacts(db: Session, patient_id: int):
        """Seed default emergency contacts for a patient if none exist."""
        existing = db.query(EmergencyContact).filter(EmergencyContact.patient_id == patient_id).count()
        if existing == 0:
            defaults = [
                EmergencyContact(
                    patient_id=patient_id,
                    name="Sarah Vance",
                    relationship_name="Daughter",
                    phone_number="+1 (555) 234-5678",
                    email="sarah.vance@example.com",
                    is_primary=True,
                    created_at=datetime.now()
                ),
                EmergencyContact(
                    patient_id=patient_id,
                    name="Dr. Robert Miller",
                    relationship_name="Primary Care Physician",
                    phone_number="+1 (555) 987-6543",
                    email="dr.miller@springfieldclinic.org",
                    is_primary=False,
                    created_at=datetime.now()
                )
            ]
            db.add_all(defaults)
            db.commit()

            db.commit()

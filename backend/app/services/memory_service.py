from sqlalchemy.orm import Session
from typing import List, Optional
from app.database.models import FamiliarPerson

class MemoryService:
    @staticmethod
    def get_all_people(db: Session, patient_id: int) -> List[FamiliarPerson]:
        """Retrieves all familiar people for a specific patient ordered by name."""
        return db.query(FamiliarPerson).filter(
            FamiliarPerson.patient_id == patient_id
        ).order_by(FamiliarPerson.name.asc()).all()

    @staticmethod
    def get_person_by_id(db: Session, person_id: int, patient_id: Optional[int] = None) -> Optional[FamiliarPerson]:
        """Retrieves a single familiar person record, scoped to patient_id when provided."""
        query = db.query(FamiliarPerson).filter(FamiliarPerson.id == person_id)
        if patient_id is not None:
            query = query.filter(FamiliarPerson.patient_id == patient_id)
        return query.first()

    @staticmethod
    def create_person(db: Session, patient_id: int, data: dict) -> FamiliarPerson:
        """Creates a new familiar person record for a specific patient."""
        person = FamiliarPerson(
            patient_id=patient_id,
            name=data.get("name"),
            relationship_name=data.get("relationship", data.get("relationship_name", "Family")),
            photo_url=data.get("photo_url"),
            phone_number=data.get("phone_number"),
            notes=data.get("notes")
        )
        db.add(person)
        db.commit()
        db.refresh(person)
        return person

    @staticmethod
    def update_person(db: Session, person_id: int, data: dict, patient_id: Optional[int] = None) -> Optional[FamiliarPerson]:
        """Updates an existing familiar person record, scoped to patient_id when provided."""
        person = MemoryService.get_person_by_id(db, person_id, patient_id=patient_id)
        if not person:
            return None

        if "name" in data: person.name = data["name"]
        if "relationship" in data: person.relationship_name = data["relationship"]
        if "relationship_name" in data: person.relationship_name = data["relationship_name"]
        if "photo_url" in data: person.photo_url = data["photo_url"]
        if "phone_number" in data: person.phone_number = data["phone_number"]
        if "notes" in data: person.notes = data["notes"]

        db.commit()
        db.refresh(person)
        return person

    @staticmethod
    def delete_person(db: Session, person_id: int, patient_id: Optional[int] = None) -> bool:
        """Deletes a familiar person record, scoped to patient_id when provided."""
        person = MemoryService.get_person_by_id(db, person_id, patient_id=patient_id)
        if not person:
            return False
        db.delete(person)
        db.commit()
        return True

    @staticmethod
    def seed_default_memories(db: Session, patient_id: int):
        """Populates initial sample familiar people for a specific patient if empty."""
        if db.query(FamiliarPerson).filter(FamiliarPerson.patient_id == patient_id).count() == 0:
            sample_people = [
                FamiliarPerson(
                    patient_id=patient_id,
                    name="Anita Vance",
                    relationship_name="Daughter",
                    photo_url="https://images.unsplash.com/photo-1544005313-94ddf0286df2?auto=format&fit=crop&w=300&q=80",
                    phone_number="+1 (555) 234-5678",
                    notes="Lives 10 minutes away. Visits every evening at 5:00 PM."
                ),
                FamiliarPerson(
                    patient_id=patient_id,
                    name="David Vance",
                    relationship_name="Son",
                    photo_url="https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?auto=format&fit=crop&w=300&q=80",
                    phone_number="+1 (555) 345-6789",
                    notes="Lives in Chicago. Calls every Sunday morning at 10:00 AM."
                ),
                FamiliarPerson(
                    patient_id=patient_id,
                    name="Lakshmi Vance",
                    relationship_name="Sister",
                    photo_url="https://images.unsplash.com/photo-1573496359142-b8d87734a5a2?auto=format&fit=crop&w=300&q=80",
                    phone_number="+1 (555) 456-7890",
                    notes="Loves gardening and shares morning walks."
                )
            ]
            db.add_all(sample_people)
            db.commit()


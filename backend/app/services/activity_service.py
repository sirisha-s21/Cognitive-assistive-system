from sqlalchemy.orm import Session
from datetime import datetime
from typing import List, Optional
from app.database.models import Activity, ActivityStep, ActivityCompletion

class ActivityService:
    @staticmethod
    def get_all_activities(db: Session, patient_id: int) -> List[Activity]:
        """Retrieves all activities for a specific patient ordered by title."""
        return db.query(Activity).filter(
            Activity.patient_id == patient_id
        ).order_by(Activity.title.asc()).all()

    @staticmethod
    def get_activity_by_id(db: Session, activity_id: int, patient_id: Optional[int] = None) -> Optional[Activity]:
        """Retrieves a single activity with its ordered steps, scoped to patient_id when provided."""
        query = db.query(Activity).filter(Activity.id == activity_id)
        if patient_id is not None:
            query = query.filter(Activity.patient_id == patient_id)
        return query.first()

    @staticmethod
    def create_activity(db: Session, patient_id: int, data: dict, created_by_user_id: Optional[int] = None) -> Activity:
        """Creates a new routine activity and its ordered steps for a specific patient."""
        activity = Activity(
            patient_id=patient_id,
            created_by_user_id=created_by_user_id,
            title=data.get("title"),
            category=data.get("category", "routine"),
            description=data.get("description"),
            icon=data.get("icon", "📋")
        )
        db.add(activity)
        db.commit()
        db.refresh(activity)

        steps_data = data.get("steps", [])
        for idx, step_info in enumerate(steps_data, start=1):
            step = ActivityStep(
                activity_id=activity.id,
                step_number=idx,
                title=step_info.get("title", f"Step {idx}"),
                instruction=step_info.get("instruction", ""),
                voice_instruction=step_info.get("voice_instruction", step_info.get("instruction", "")),
                image_url=step_info.get("image_url")
            )
            db.add(step)

        db.commit()
        db.refresh(activity)
        return activity

    @staticmethod
    def update_activity(db: Session, activity_id: int, data: dict, patient_id: Optional[int] = None) -> Optional[Activity]:
        """Updates an existing activity and its steps, scoped to patient_id when provided."""
        activity = ActivityService.get_activity_by_id(db, activity_id, patient_id=patient_id)
        if not activity:
            return None

        if "title" in data: activity.title = data["title"]
        if "category" in data: activity.category = data["category"]
        if "description" in data: activity.description = data["description"]
        if "icon" in data: activity.icon = data["icon"]

        if "steps" in data:
            db.query(ActivityStep).filter(ActivityStep.activity_id == activity_id).delete()
            for idx, step_info in enumerate(data["steps"], start=1):
                step = ActivityStep(
                    activity_id=activity.id,
                    step_number=idx,
                    title=step_info.get("title", f"Step {idx}"),
                    instruction=step_info.get("instruction", ""),
                    voice_instruction=step_info.get("voice_instruction", step_info.get("instruction", "")),
                    image_url=step_info.get("image_url")
                )
                db.add(step)

        db.commit()
        db.refresh(activity)
        return activity

    @staticmethod
    def delete_activity(db: Session, activity_id: int, patient_id: Optional[int] = None) -> bool:
        """Deletes an activity and its steps, scoped to patient_id when provided."""
        activity = ActivityService.get_activity_by_id(db, activity_id, patient_id=patient_id)
        if not activity:
            return False
        db.delete(activity)
        db.commit()
        return True

    @staticmethod
    def record_completion(db: Session, activity_id: int, duration_seconds: int = 0, patient_id: Optional[int] = None) -> Optional[ActivityCompletion]:
        """Records an activity completion event for cognitive monitoring analytics."""
        activity = ActivityService.get_activity_by_id(db, activity_id, patient_id=patient_id)
        if not activity:
            return None
        completion = ActivityCompletion(
            activity_id=activity.id,
            completed_at=datetime.now(),
            duration_seconds=max(0, int(duration_seconds or 0))
        )
        db.add(completion)
        db.commit()
        db.refresh(completion)
        return completion

    @staticmethod
    def seed_default_activities(db: Session, patient_id: int):
        """Populates initial routine activities for a specific patient if empty."""
        if db.query(Activity).filter(Activity.patient_id == patient_id).count() == 0:
            # 1. Eating Routine
            eat_activity = Activity(
                patient_id=patient_id,
                title="Eating a Meal",
                category="meal",
                description="Step-by-step guidance for comfortable dining.",
                icon="🍲"
            )
            db.add(eat_activity)
            db.commit()
            db.refresh(eat_activity)

            eat_steps = [
                ActivityStep(activity_id=eat_activity.id, step_number=1, title="Dining Table", instruction="Go to the dining table.", voice_instruction="Step 1: Go to the dining table.", image_url="https://images.unsplash.com/photo-1517248135467-4c7edcad34c4?auto=format&fit=crop&w=400&q=80"),
                ActivityStep(activity_id=eat_activity.id, step_number=2, title="Sit Comfortably", instruction="Sit comfortably in your chair.", voice_instruction="Step 2: Sit comfortably in your chair.", image_url="https://images.unsplash.com/photo-1541558869434-2840d308329a?auto=format&fit=crop&w=400&q=80"),
                ActivityStep(activity_id=eat_activity.id, step_number=3, title="Take Food", instruction="Take your food plate and spoon.", voice_instruction="Step 3: Take your food plate and spoon.", image_url="https://images.unsplash.com/photo-1498837167922-ddd27525d352?auto=format&fit=crop&w=400&q=80"),
                ActivityStep(activity_id=eat_activity.id, step_number=4, title="Eat Slowly", instruction="Eat slowly and enjoy your meal.", voice_instruction="Step 4: Eat slowly and enjoy your meal.", image_url="https://images.unsplash.com/photo-1504674900247-0877df9cc836?auto=format&fit=crop&w=400&q=80"),
                ActivityStep(activity_id=eat_activity.id, step_number=5, title="Drink Water", instruction="Drink a glass of fresh water.", voice_instruction="Step 5: Drink a glass of fresh water.", image_url="https://images.unsplash.com/photo-1548839140-29a749e1bc4e?auto=format&fit=crop&w=400&q=80")
            ]
            db.add_all(eat_steps)

            # 2. Taking Medication Routine
            med_activity = Activity(
                patient_id=patient_id,
                title="Taking Morning Medication",
                category="medication",
                description="Step-by-step instructions for safely taking morning pills.",
                icon="💊"
            )
            db.add(med_activity)
            db.commit()
            db.refresh(med_activity)

            med_steps = [
                ActivityStep(activity_id=med_activity.id, step_number=1, title="Medicine Box", instruction="Go to your morning medicine box on the kitchen counter.", voice_instruction="Step 1: Go to your morning medicine box on the kitchen counter.", image_url="https://images.unsplash.com/photo-1584308666744-24d5c474f2ae?auto=format&fit=crop&w=400&q=80"),
                ActivityStep(activity_id=med_activity.id, step_number=2, title="Morning Pill", instruction="Take 1 blue pill marked for morning.", voice_instruction="Step 2: Take 1 blue pill marked for morning.", image_url="https://images.unsplash.com/photo-1576602976047-174e57a47881?auto=format&fit=crop&w=400&q=80"),
                ActivityStep(activity_id=med_activity.id, step_number=3, title="Take With Water", instruction="Swallow the pill with a full glass of water.", voice_instruction="Step 3: Swallow the pill with a full glass of water.", image_url="https://images.unsplash.com/photo-1548839140-29a749e1bc4e?auto=format&fit=crop&w=400&q=80"),
                ActivityStep(activity_id=med_activity.id, step_number=4, title="Press Done", instruction="Press the Done button on your screen.", voice_instruction="Step 4: Press the Done button on your screen.", image_url="https://images.unsplash.com/photo-1555774698-0b77e0d5fac6?auto=format&fit=crop&w=400&q=80")
            ]
            db.add_all(med_steps)

            db.commit()


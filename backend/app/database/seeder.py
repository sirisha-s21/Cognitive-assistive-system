import os
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
import random

from app.database.models import (
    User, PatientProfile, CaregiverProfile, PatientCaregiver,
    Reminder, FamiliarPerson, Activity, ActivityStep,
    EmergencyContact, CognitiveLog
)
from app.services.auth_service import AuthService


def seed_database(db: Session, include_sample_cognitive_logs: bool = True):
    """
    Seeds the multi-user architecture with default development demo accounts,
    relationships, and patient-owned data if not already present.

    Idempotent & non-destructive: never resets emergency_active or overwrites
    existing PatientCaregiver status (e.g., revoked links stay revoked).
    """
    demo_password = os.getenv("DEMO_SEED_PASSWORD", "password123")
    rng = random.Random(42)

    # 1. Create Users & Profiles
    users_data = [
        {
            "name": "Ravi Kumar",
            "email": "ravi@dementia.care",
            "password": demo_password,
            "role": "patient",
            "preferred_name": "Ravi",
            "age": 72,
            "home_address": "124 Park Avenue, Apartment 4B"
        },
        {
            "name": "Eleanor Vance",
            "email": "eleanor@dementia.care",
            "password": demo_password,
            "role": "patient",
            "preferred_name": "Eleanor",
            "age": 68,
            "home_address": "742 Evergreen Terrace"
        },
        {
            "name": "Anita Desai",
            "email": "anita@dementia.care",
            "password": demo_password,
            "role": "patient",
            "preferred_name": "Anita",
            "age": 75,
            "home_address": "15 Blossom Lane"
        },
        {
            "name": "Priya Kumar",
            "email": "priya@caregiver.org",
            "password": demo_password,
            "role": "caregiver",
            "phone": "+1 (555) 987-6543"
        },
        {
            "name": "Arun Kumar",
            "email": "arun@caregiver.org",
            "password": demo_password,
            "role": "caregiver",
            "phone": "+1 (555) 876-5432"
        }
    ]

    user_map = {}
    patient_map = {}
    caregiver_map = {}

    for udata in users_data:
        user = db.query(User).filter(User.email == udata["email"]).first()
        if not user:
            pw_hash = AuthService.hash_password(udata["password"])
            user = User(
                name=udata["name"],
                email=udata["email"],
                password_hash=pw_hash,
                role=udata["role"]
            )
            db.add(user)
            db.commit()
            db.refresh(user)

            if udata["role"] == "patient":
                pat_profile = PatientProfile(
                    user_id=user.id,
                    preferred_name=udata.get("preferred_name", user.name),
                    age=udata.get("age", 70),
                    home_address=udata.get("home_address", ""),
                    emergency_active=False
                )
                db.add(pat_profile)
                db.commit()
                db.refresh(pat_profile)
                patient_map[user.email] = pat_profile
            elif udata["role"] == "caregiver":
                cg_profile = CaregiverProfile(
                    user_id=user.id,
                    phone=udata.get("phone", "")
                )
                db.add(cg_profile)
                db.commit()
                db.refresh(cg_profile)
                caregiver_map[user.email] = cg_profile
        else:
            if user.role == "patient":
                pat_profile = db.query(PatientProfile).filter(PatientProfile.user_id == user.id).first()
                if not pat_profile:
                    pat_profile = PatientProfile(
                        user_id=user.id,
                        preferred_name=udata.get("preferred_name", user.name),
                        age=udata.get("age", 70),
                        home_address=udata.get("home_address", ""),
                        emergency_active=False
                    )
                    db.add(pat_profile)
                    db.commit()
                    db.refresh(pat_profile)
                patient_map[user.email] = pat_profile
            elif user.role == "caregiver":
                cg_profile = db.query(CaregiverProfile).filter(CaregiverProfile.user_id == user.id).first()
                if not cg_profile:
                    cg_profile = CaregiverProfile(
                        user_id=user.id,
                        phone=udata.get("phone", "")
                    )
                    db.add(cg_profile)
                    db.commit()
                    db.refresh(cg_profile)
                caregiver_map[user.email] = cg_profile

        user_map[udata["email"]] = user

    # 2. Establish PatientCaregiver relationships
    # Priya -> Ravi & Eleanor
    # Arun -> Ravi
    # Anita is NOT linked
    ravi_pat = patient_map.get("ravi@dementia.care")
    eleanor_pat = patient_map.get("eleanor@dementia.care")

    priya_cg = caregiver_map.get("priya@caregiver.org")
    arun_cg = caregiver_map.get("arun@caregiver.org")

    if ravi_pat and priya_cg:
        link = db.query(PatientCaregiver).filter(
            PatientCaregiver.patient_id == ravi_pat.id,
            PatientCaregiver.caregiver_id == priya_cg.id
        ).first()
        if not link:
            db.add(PatientCaregiver(
                patient_id=ravi_pat.id,
                caregiver_id=priya_cg.id,
                relationship_type="Primary Caregiver / Daughter",
                status="approved"
            ))

    if eleanor_pat and priya_cg:
        link = db.query(PatientCaregiver).filter(
            PatientCaregiver.patient_id == eleanor_pat.id,
            PatientCaregiver.caregiver_id == priya_cg.id
        ).first()
        if not link:
            db.add(PatientCaregiver(
                patient_id=eleanor_pat.id,
                caregiver_id=priya_cg.id,
                relationship_type="Professional Caregiver",
                status="approved"
            ))

    if ravi_pat and arun_cg:
        link = db.query(PatientCaregiver).filter(
            PatientCaregiver.patient_id == ravi_pat.id,
            PatientCaregiver.caregiver_id == arun_cg.id
        ).first()
        if not link:
            db.add(PatientCaregiver(
                patient_id=ravi_pat.id,
                caregiver_id=arun_cg.id,
                relationship_type="Secondary Caregiver / Son",
                status="approved"
            ))

    db.commit()

    # 3. Seed Patient-Owned Data for Ravi
    if ravi_pat:
        today_str = datetime.now().strftime("%Y-%m-%d")
        priya_user = user_map.get("priya@caregiver.org")
        priya_user_id = priya_user.id if priya_user else None

        # Reminders for Ravi
        if db.query(Reminder).filter(Reminder.patient_id == ravi_pat.id).count() == 0:
            reminders = [
                Reminder(
                    patient_id=ravi_pat.id,
                    created_by_user_id=priya_user_id,
                    title="Morning Blood Pressure Medicine",
                    description="Take 1 blue tablet with a glass of water after breakfast.",
                    reminder_type="medication",
                    date_str=today_str,
                    time_str="09:00",
                    repeat_frequency="daily",
                    icon="pill",
                    voice_message="Ravi, it is 9:00 AM. Time to take your blood pressure medication.",
                    is_enabled=True,
                    status="pending"
                ),
                Reminder(
                    patient_id=ravi_pat.id,
                    created_by_user_id=priya_user_id,
                    title="Breakfast & Herbal Tea",
                    description="Warm oats and fresh papaya prepared in the dining area.",
                    reminder_type="meal",
                    date_str=today_str,
                    time_str="09:30",
                    repeat_frequency="daily",
                    icon="meal",
                    voice_message="Good morning Ravi! Breakfast and warm herbal tea are ready for you.",
                    is_enabled=True,
                    status="pending"
                ),
                Reminder(
                    patient_id=ravi_pat.id,
                    created_by_user_id=priya_user_id,
                    title="Memory Wellness Consultation",
                    description="Telehealth consultation with Dr. Miller.",
                    reminder_type="appointment",
                    date_str=today_str,
                    time_str="14:30",
                    repeat_frequency="once",
                    icon="doctor",
                    voice_message="Ravi, you have a memory consultation with Dr. Miller at 2:30 PM.",
                    is_enabled=True,
                    status="pending"
                ),
                Reminder(
                    patient_id=ravi_pat.id,
                    created_by_user_id=priya_user_id,
                    title="Evening Garden Walk & Hydration",
                    description="Drink a glass of water and enjoy a 15-minute garden walk with Priya.",
                    reminder_type="activity",
                    date_str=today_str,
                    time_str="17:00",
                    repeat_frequency="daily",
                    icon="walk",
                    voice_message="Time for your evening garden walk and a refreshing glass of water.",
                    is_enabled=True,
                    status="pending"
                )
            ]
            db.add_all(reminders)
            db.commit()

        # Loved Ones (Familiar People) for Ravi
        if db.query(FamiliarPerson).filter(FamiliarPerson.patient_id == ravi_pat.id).count() == 0:
            people = [
                FamiliarPerson(
                    patient_id=ravi_pat.id,
                    name="Priya Kumar",
                    relationship_name="Daughter & Caregiver",
                    photo_url="https://images.unsplash.com/photo-1573496359142-b8d87734a5a2?auto=format&fit=crop&w=300&q=80",
                    phone_number="+1 (555) 987-6543",
                    notes="Lives nearby. Helps with daily routine and visits every evening."
                ),
                FamiliarPerson(
                    patient_id=ravi_pat.id,
                    name="Arun Kumar",
                    relationship_name="Son",
                    photo_url="https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?auto=format&fit=crop&w=300&q=80",
                    phone_number="+1 (555) 876-5432",
                    notes="Calls every Sunday morning at 10:00 AM."
                ),
                FamiliarPerson(
                    patient_id=ravi_pat.id,
                    name="Sunita Sharma",
                    relationship_name="Sister",
                    photo_url="https://images.unsplash.com/photo-1544005313-94ddf0286df2?auto=format&fit=crop&w=300&q=80",
                    phone_number="+1 (555) 456-7890",
                    notes="Loves gardening and shares morning walks."
                )
            ]
            db.add_all(people)
            db.commit()

        # Routines / Step-by-Step Activities for Ravi
        if db.query(Activity).filter(Activity.patient_id == ravi_pat.id).count() == 0:
            tea_act = Activity(
                patient_id=ravi_pat.id,
                created_by_user_id=priya_user_id,
                title="Making Morning Herbal Tea",
                category="routine",
                description="Simple step-by-step guide to brew a warm cup of herbal tea safely.",
                icon="coffee"
            )
            db.add(tea_act)
            db.commit()
            db.refresh(tea_act)

            tea_steps = [
                ActivityStep(activity_id=tea_act.id, step_number=1, title="Fill Kettle", instruction="Fill the electric kettle with 1 cup of clean water from the filtered tap.", voice_instruction="First, fill the kettle with one cup of water.", image_url="https://images.unsplash.com/photo-1544787219-7f47ccb76574?auto=format&fit=crop&w=300&q=80"),
                ActivityStep(activity_id=tea_act.id, step_number=2, title="Boil Water", instruction="Press the switch down to turn on the kettle and wait for it to boil.", voice_instruction="Press the kettle switch down.", image_url="https://images.unsplash.com/photo-1517668808822-9ebb02f2a0e6?auto=format&fit=crop&w=300&q=80"),
                ActivityStep(activity_id=tea_act.id, step_number=3, title="Prepare Mug", instruction="Place one tea bag into your favorite blue ceramic mug.", voice_instruction="Place the tea bag into your blue mug.", image_url="https://images.unsplash.com/photo-1576092768241-dec231879fc3?auto=format&fit=crop&w=300&q=80"),
                ActivityStep(activity_id=tea_act.id, step_number=4, title="Steep Tea", instruction="Carefully pour the hot water into the mug and let it steep for 3 minutes.", voice_instruction="Pour hot water gently into the mug.", image_url="https://images.unsplash.com/photo-1544787219-7f47ccb76574?auto=format&fit=crop&w=300&q=80"),
                ActivityStep(activity_id=tea_act.id, step_number=5, title="Enjoy Tea", instruction="Remove the tea bag, add a small spoon of honey, and enjoy!", voice_instruction="Stir in a spoonful of honey. Your tea is ready!", image_url="https://images.unsplash.com/photo-1517668808822-9ebb02f2a0e6?auto=format&fit=crop&w=300&q=80")
            ]
            db.add_all(tea_steps)

            walk_act = Activity(
                patient_id=ravi_pat.id,
                created_by_user_id=priya_user_id,
                title="Gentle Evening Breathing & Walk",
                category="routine",
                description="Light stretches and 10-minute garden stroll.",
                icon="walk"
            )
            db.add(walk_act)
            db.commit()
            db.refresh(walk_act)

            walk_steps = [
                ActivityStep(activity_id=walk_act.id, step_number=1, title="Shoes On", instruction="Put on your comfortable walking shoes with velcro straps.", voice_instruction="Put on your comfortable walking shoes."),
                ActivityStep(activity_id=walk_act.id, step_number=2, title="Deep Breaths", instruction="Take 3 slow deep breaths by the open garden window.", voice_instruction="Take three deep breaths."),
                ActivityStep(activity_id=walk_act.id, step_number=3, title="Garden Walk", instruction="Walk 2 gentle laps around the flower garden pathway.", voice_instruction="Walk two gentle laps around the garden.")
            ]
            db.add_all(walk_steps)
            db.commit()

        # Emergency Contacts for Ravi
        if db.query(EmergencyContact).filter(EmergencyContact.patient_id == ravi_pat.id).count() == 0:
            contacts = [
                EmergencyContact(
                    patient_id=ravi_pat.id,
                    name="Priya Kumar",
                    relationship_name="Daughter & Caregiver",
                    phone_number="+1 (555) 987-6543",
                    is_primary=True
                ),
                EmergencyContact(
                    patient_id=ravi_pat.id,
                    name="Dr. Miller (Neurologist)",
                    relationship_name="Doctor",
                    phone_number="+1 (555) 333-4444",
                    is_primary=False
                ),
                EmergencyContact(
                    patient_id=ravi_pat.id,
                    name="Emergency Services",
                    relationship_name="Emergency EMS",
                    phone_number="911",
                    is_primary=False
                )
            ]
            db.add_all(contacts)
            db.commit()

        # Cognitive Logs / Adherence History for Ravi (development seed only)
        if include_sample_cognitive_logs and db.query(CognitiveLog).filter(CognitiveLog.patient_id == ravi_pat.id).count() == 0:
            now = datetime.now()
            logs = []
            for days_ago in range(7, 0, -1):
                day_date = now - timedelta(days=days_ago)
                date_str = day_date.strftime("%Y-%m-%d")
                stab_score = rng.randint(82, 95)
                adh_rate = rng.randint(85, 100)
                logs.append(CognitiveLog(
                    patient_id=ravi_pat.id,
                    date_str=date_str,
                    stability_score=stab_score,
                    adherence_rate=adh_rate,
                    avg_routine_duration_seconds=rng.randint(120, 240),
                    confusion_incidents_count=0,
                    ai_observation=f"Development seed log for {date_str}.",
                    caregiver_recommendation="Maintain consistent morning routine schedule.",
                    created_at=day_date
                ))
            db.add_all(logs)
            db.commit()

    # 4. Seed Patient-Owned Data for Eleanor
    if eleanor_pat:
        today_str = datetime.now().strftime("%Y-%m-%d")
        if db.query(Reminder).filter(Reminder.patient_id == eleanor_pat.id).count() == 0:
            db.add_all([
                Reminder(
                    patient_id=eleanor_pat.id,
                    title="Morning Calcium Supplement",
                    description="Take 1 calcium tablet with breakfast juice.",
                    reminder_type="medication",
                    date_str=today_str,
                    time_str="08:30",
                    repeat_frequency="daily",
                    icon="pill",
                    voice_message="Good morning Eleanor, time for your morning calcium tablet.",
                    is_enabled=True,
                    status="pending"
                ),
                Reminder(
                    patient_id=eleanor_pat.id,
                    title="Lunch with Anita",
                    description="Healthy soup and salad in the dining hall.",
                    reminder_type="meal",
                    date_str=today_str,
                    time_str="12:30",
                    repeat_frequency="daily",
                    icon="meal",
                    voice_message="Eleanor, it's lunch time with Anita.",
                    is_enabled=True,
                    status="pending"
                )
            ])
            db.commit()

        if db.query(FamiliarPerson).filter(FamiliarPerson.patient_id == eleanor_pat.id).count() == 0:
            db.add_all([
                FamiliarPerson(
                    patient_id=eleanor_pat.id,
                    name="Anita Vance",
                    relationship_name="Daughter",
                    photo_url="https://images.unsplash.com/photo-1544005313-94ddf0286df2?auto=format&fit=crop&w=300&q=80",
                    phone_number="+1 (555) 234-5678",
                    notes="Visits every weekend."
                )
            ])
            db.commit()

        if db.query(EmergencyContact).filter(EmergencyContact.patient_id == eleanor_pat.id).count() == 0:
            db.add_all([
                EmergencyContact(
                    patient_id=eleanor_pat.id,
                    name="Anita Vance",
                    relationship_name="Daughter",
                    phone_number="+1 (555) 234-5678",
                    is_primary=True
                )
            ])
            db.commit()

    print("[SEEDER] Multi-User Database Seed complete.")

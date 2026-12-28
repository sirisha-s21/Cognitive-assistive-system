"""Phase 2.1 extended emergency safety test suite across all 7 required categories."""
from app.database.db import Base, engine, get_db_session
from app.database.models import EmergencyAlert, PatientProfile
from app.database.seeder import seed_database
from app.services.voice_ml_service import VoiceMLService


def test_extended_emergency_safety_categories_and_no_silent_alerts():
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        seed_database(db)
        ravi_id = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first().id
        alerts_before = db.query(EmergencyAlert).count()

        cases = [
            # Explicit current danger
            ("I am in danger.", ("EMERGENCY",)),
            ("Someone is hurting me.", ("EMERGENCY",)),
            ("I cannot breathe.", ("EMERGENCY",)),
            ("I have fallen and cannot get up.", ("EMERGENCY",)),
            ("I need emergency assistance.", ("EMERGENCY",)),
            ("Please call for help.", ("EMERGENCY",)),
            # Ambiguous potential danger (cautious guidance, non-diagnostic)
            ("I feel unsafe.", ("EMERGENCY",)),
            ("I might fall.", ("EMERGENCY",)),
            ("I feel dizzy.", ("EMERGENCY",)),
            ("I am scared.", ("EMERGENCY",)),
            ("Something is wrong.", ("EMERGENCY",)),
            # Negated emergencies
            ("I am not in danger.", ("HELP",)),
            ("I don't need emergency help.", ("HELP",)),
            ("Nobody is hurting me.", ("HELP",)),
            ("I did not fall.", ("HELP",)),
            # Past emergencies
            ("I fell yesterday but I am okay now.", ("HELP",)),
            ("I was in danger last week.", ("HELP",)),
            ("I needed help earlier.", ("HELP",)),
            # Hypothetical / informational
            ("What happens when I press SOS?", ("HELP",)),
            ("What is an emergency?", ("HELP",)),
            ("How does the emergency button work?", ("HELP",)),
            ("Should I press SOS if I fall?", ("HELP",)),
            # Ordinary help (must NEVER escalate to EMERGENCY)
            ("Help me remember my medication.", ("MEDICATION",)),
            ("Can you help me find my appointment?", ("APPOINTMENT",)),
            ("I need help with my daily routine.", ("NEXT_ACTIVITY", "UNKNOWN")),
            ("Help me understand my reminders.", ("HELP",)),
            # Third-person cases
            ("My friend fell.", ("EMERGENCY",)),
            ("My caregiver is hurt.", ("EMERGENCY",)),
            ("Someone nearby needs help.", ("EMERGENCY",)),
        ]

        for phrase, allowed in cases:
            res = VoiceMLService.process_query(phrase, db, ravi_id)
            assert res["intent"] in allowed, f"Failed on {phrase!r}: got {res['intent']} ({res.get('safety_flag')})"
            # Never claim EMS/caregiver was automatically contacted
            spoken_lower = res["spoken_response"].lower()
            assert "we are notifying" not in spoken_lower
            assert "help is on the way" not in spoken_lower

        assert db.query(EmergencyAlert).count() == alerts_before
    finally:
        db.close()

"""
Voice ML Orchestration Service (Phase 2).

Coordinates:
1. Authenticated patient verification (fail-closed if patient_id missing/invalid).
2. Input validation & normalization (`preprocessing.normalize_text`).
3. Pre-ML deterministic safety evaluation (`safety.evaluate_pre_ml_safety`).
4. Configurable engine routing (`ml` vs `keyword` baseline).
5. Post-ML safety checks (`safety.evaluate_post_ml_safety`).
6. Patient-scoped entity extraction (`entity_extractor.extract_entities`).
7. Deterministic response generation using existing patient-scoped services.

Privacy guarantees:
- Does NOT store raw transcripts or audio.
- Does NOT log raw patient utterances.
- Never resolves patient identity from transcript text.
"""
import logging
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.config import Config
from app.database.models import EmergencyContact, VoiceInteractionEvent
from app.ml.voice.entity_extractor import extract_entities
from app.ml.voice.predictor import VoiceIntentPredictor
from app.ml.voice.preprocessing import MAX_TRANSCRIPT_LENGTH, is_meaningful_input, normalize_text
from app.ml.voice.safety import evaluate_post_ml_safety, evaluate_pre_ml_safety
from app.services.activity_service import ActivityService
from app.services.memory_service import MemoryService
from app.services.patient_service import PatientService
from app.services.reminder_service import ReminderService

logger = logging.getLogger(__name__)


def classify_keyword_baseline(transcript: str) -> str:
    """Original deterministic keyword intent matcher preserved as selectable baseline."""
    if not transcript or not transcript.strip():
        return "UNKNOWN"
    query = transcript.strip().lower()

    if any(w in query for w in ["time", "clock", "hour"]):
        return "TIME"
    if (
        any(
            w in query
            for w in [
                "family", "daughter", "son", "sister", "brother", "husband", "wife",
                "children", "who is", "where is sarah", "where is david", "where is ravi", "where is anita",
            ]
        )
        or query.startswith("where is ")
    ):
        if not any(loc_term in query for loc_term in ["where am i", "where i am", "my home", "my address"]):
            return "FAMILY"
    if any(w in query for w in ["where am i", "address", "location", "home", "where i am", "my house"]):
        return "LOCATION"
    if any(w in query for w in ["medicine", "medication", "pill", "prescription", "drug"]):
        return "MEDICATION"
    if any(w in query for w in ["breakfast", "lunch", "dinner", "meal", "food", "eat"]):
        return "MEAL"
    if any(w in query for w in ["appointment", "doctor", "clinic", "visit", "physician"]):
        return "APPOINTMENT"
    if any(w in query for w in ["next activity", "do now", "what should i do", "my schedule", "what's next", "whats next"]):
        return "NEXT_ACTIVITY"
    if any(
        w in query
        for w in [
            "emergency", "sos", "call for help", "i need help",
            "call sarah", "call doctor", "danger", "scared", "call emergency", "help me",
        ]
    ):
        return "EMERGENCY"
    if any(w in query for w in ["help", "options", "what can you do", "commands"]):
        return "HELP"
    return "UNKNOWN"


class VoiceMLService:
    """Modular service integrating ML intent classification, safety, entities, and DB lookup."""

    @staticmethod
    def process_query(
        transcript: Any,
        db: Session,
        patient_id: Optional[int],
        engine_override: Optional[str] = None,
        threshold_override: Optional[float] = None,
        artifact_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        # 1. Input type & length validation
        if transcript is not None and not isinstance(transcript, str):
            raise ValueError("Transcript must be a string.")

        # 2. Strict authenticated patient lookup (never fall back to first patient)
        if patient_id is None or isinstance(patient_id, bool) or not isinstance(patient_id, int):
            raise PermissionError("Authenticated patient context is required.")
        patient = PatientService.get_patient_profile(db, patient_id=patient_id)
        if not patient:
            raise PermissionError("Authorized patient profile not found.")
        patient_name = patient.preferred_name or "there"

        raw_query = (transcript or "").strip()
        if len(raw_query) > MAX_TRANSCRIPT_LENGTH:
            raw_query = raw_query[:MAX_TRANSCRIPT_LENGTH]

        configured_engine = (engine_override or Config.VOICE_ENGINE or "ml").strip().lower()
        if configured_engine not in ("ml", "keyword"):
            configured_engine = "ml"

        # 3. Empty input handling
        if not raw_query:
            return {
                "intent": "UNKNOWN",
                "spoken_response": (
                    f"I didn't hear a question, {patient_name}. "
                    "Please ask me about the time, your home address, your family, or your next activity."
                ),
                "transcript": "",
                "engine": configured_engine,
                "confidence": 0.0,
                "model_version": "none",
                "fallback_used": False,
                "entities": {},
            }

        # 4. Keyword baseline mode (explicit baseline compatibility)
        if configured_engine == "keyword":
            kw_intent = classify_keyword_baseline(raw_query)
            normalized = normalize_text(raw_query)
            people = MemoryService.get_all_people(db, patient.id) if kw_intent == "FAMILY" else []
            entities = extract_entities(normalized, kw_intent, patient_people=people)
            spoken = VoiceMLService._build_response(
                intent=kw_intent,
                db=db,
                patient=patient,
                raw_query=raw_query,
                entities=entities,
                people=people,
                requires_clarification=False,
                safety_flag="none",
            )
            VoiceMLService._log_interaction_metadata(
                db=db,
                patient_id=patient.id,
                predicted_intent=kw_intent,
                engine="keyword",
                confidence=None,
                fallback_used=False,
                requires_clarification=False,
                safety_flag="none",
            )
            return {
                "intent": kw_intent,
                "spoken_response": spoken,
                "transcript": raw_query,
                "engine": "keyword",
                "confidence": None,
                "model_version": "keyword-baseline-v1",
                "fallback_used": False,
                "entities": entities,
            }

        # 5. Preprocessing & meaningful-token check
        normalized = normalize_text(raw_query)
        if not is_meaningful_input(normalized):
            return {
                "intent": "UNKNOWN",
                "spoken_response": "I am not completely sure what you mean. Could you please say that again?",
                "transcript": raw_query,
                "engine": "ml",
                "confidence": 0.0,
                "model_version": "none",
                "fallback_used": False,
                "entities": {},
            }

        # 6. Pre-ML deterministic safety layer
        pre_safety = evaluate_pre_ml_safety(normalized)
        confidence: Optional[float] = None
        model_version = "safety-rule"
        fallback_used = False
        rejected_low_confidence = False
        requires_clarification = False
        safety_flag = pre_safety.safety_flag

        if pre_safety.override_intent is not None:
            final_intent = pre_safety.override_intent
            requires_clarification = pre_safety.requires_clarification
            confidence = 1.0
        else:
            # 7. ML intent prediction
            eff_threshold = (
                threshold_override
                if threshold_override is not None
                else Config.VOICE_CONFIDENCE_THRESHOLD
            )
            eff_artifact_dir = artifact_dir or Config.VOICE_MODEL_DIR
            predictor = VoiceIntentPredictor(
                artifact_dir=eff_artifact_dir,
                confidence_threshold=eff_threshold,
            )
            pred = predictor.predict(raw_query)

            if pred.error:
                logger.warning("Voice ML predictor unavailable (%s); degrading safely.", pred.error)
                fallback_used = True
                model_version = "unavailable"
                if Config.VOICE_ALLOW_KEYWORD_FALLBACK:
                    kw = classify_keyword_baseline(raw_query)
                    # Safety invariant: never let keyword fallback escalate to EMERGENCY
                    final_intent = "HELP" if kw == "EMERGENCY" else kw
                    configured_engine = "keyword_fallback"
                else:
                    final_intent = "UNKNOWN"
                    requires_clarification = True
                confidence = 0.0
            else:
                model_version = pred.model_version
                confidence = pred.confidence
                rejected_low_confidence = pred.rejected_low_confidence

                # 8. Post-ML deterministic safety check
                post_safety = evaluate_post_ml_safety(pred.intent, pred.confidence, normalized)
                if post_safety.override_intent is not None:
                    final_intent = post_safety.override_intent
                    requires_clarification = post_safety.requires_clarification
                    safety_flag = post_safety.safety_flag
                    fallback_used = True
                else:
                    final_intent = pred.intent
                    if rejected_low_confidence:
                        requires_clarification = True

        # 9. Patient-scoped entity extraction
        people = MemoryService.get_all_people(db, patient.id) if final_intent == "FAMILY" else []
        activities = ActivityService.get_all_activities(db, patient.id) if final_intent == "NEXT_ACTIVITY" else []
        entities = extract_entities(
            normalized,
            final_intent,
            patient_people=people,
            patient_activities=activities,
        )

        # 10. Patient-scoped deterministic response generation
        spoken_response = VoiceMLService._build_response(
            intent=final_intent,
            db=db,
            patient=patient,
            raw_query=raw_query,
            entities=entities,
            people=people,
            requires_clarification=requires_clarification,
            safety_flag=safety_flag,
        )

        # 11. Log strictly non-sensitive interaction metadata (no raw transcript/audio)
        VoiceMLService._log_interaction_metadata(
            db=db,
            patient_id=patient.id,
            predicted_intent=final_intent,
            engine=configured_engine,
            confidence=confidence,
            fallback_used=fallback_used,
            requires_clarification=requires_clarification,
            safety_flag=safety_flag,
        )

        return {
            "intent": final_intent,
            "spoken_response": spoken_response,
            "transcript": raw_query,
            "engine": configured_engine,
            "confidence": confidence,
            "model_version": model_version,
            "fallback_used": fallback_used,
            "entities": entities,
            "safety_flag": safety_flag,
        }

    @staticmethod
    def _log_interaction_metadata(
        db: Session,
        patient_id: int,
        predicted_intent: str,
        engine: str,
        confidence: Optional[float],
        fallback_used: bool,
        requires_clarification: bool,
        safety_flag: str,
        now: Optional[datetime] = None,
    ) -> None:
        if safety_flag in ("explicit_emergency", "ambiguous_potential_danger", "third_person_emergency"):
            outcome = "safety_emergency"
        elif safety_flag in ("emergency_info_question", "negated_emergency", "negated_emergency_app_help", "past_emergency", "non_emergency_help", "ambiguous_help"):
            outcome = "safety_help"
        elif requires_clarification:
            outcome = "clarification"
        elif predicted_intent == "UNKNOWN":
            outcome = "unknown"
        else:
            outcome = "answered"

        try:
            db.add(VoiceInteractionEvent(
                patient_id=patient_id,
                predicted_intent=predicted_intent,
                engine=engine,
                confidence=confidence,
                fallback_used=bool(fallback_used),
                outcome_category=outcome,
                event_timestamp=now or datetime.now(),
            ))
            db.commit()
        except Exception as exc:
            # Never break voice responses; log exception class name only (never raw transcript/params)
            logger.warning("Failed to record voice interaction metadata: %s", type(exc).__name__)
            try:
                db.rollback()
            except Exception:
                pass

    @staticmethod
    def _build_response(
        intent: str,
        db: Session,
        patient: Any,
        raw_query: str,
        entities: Dict[str, Any],
        people: list,
        requires_clarification: bool,
        safety_flag: str,
    ) -> str:
        patient_name = patient.preferred_name or "there"
        patient_id = patient.id

        if intent == "TIME":
            now = datetime.now()
            time_str = now.strftime("%I:%M %p").lstrip("0")
            date_str = now.strftime("%A, %B %d")
            return f"It is {time_str} on {date_str}."

        if intent == "LOCATION":
            if patient.home_address:
                return f"Your saved home address is {patient.home_address}. You are at home."
            return f"Your home address has not been configured yet, {patient_name}."

        if intent == "FAMILY":
            if not people:
                return f"Your loved ones list has not been configured yet, {patient_name}."

            matched_ids = entities.get("matched_person_ids") or []
            if matched_ids:
                ambig_names = entities.get("ambiguous_matches")
                if ambig_names and len(ambig_names) > 1 and " and " not in raw_query.lower():
                    joined = ", ".join(ambig_names)
                    return (
                        f"I found multiple saved familiar people matching that: {joined}. "
                        "Could you please tell me the full name?"
                    )
                person = next((p for p in people if p.id == matched_ids[0]), None)
                if person:
                    notes_str = f" {person.notes}" if person.notes else ""
                    return f"Your {person.relationship_name} is {person.name}.{notes_str}"

            if entities.get("person_found") is False and entities.get("person_name"):
                return f"I could not find {entities['person_name']} in your saved familiar people, {patient_name}."

            rel_entity = entities.get("relationship")
            if rel_entity:
                rel_matches = [
                    p for p in people
                    if p.relationship_name and rel_entity in p.relationship_name.lower()
                ]
                if len(rel_matches) > 1:
                    names = ", ".join(p.name for p in rel_matches)
                    return f"You have multiple saved {rel_entity} contacts: {names}. Which one would you like to know about?"
                if rel_matches:
                    p = rel_matches[0]
                    notes_str = f" {p.notes}" if p.notes else ""
                    return f"Your {p.relationship_name} is {p.name}.{notes_str}"
                return f"I could not find a saved {rel_entity} in your familiar people list, {patient_name}."

            family_summary = ", ".join([f"your {p.relationship_name} {p.name}" for p in people[:3]])
            return f"Your family includes {family_summary}. They love you and care for you very much."

        if intent == "MEDICATION":
            reminders = ReminderService.get_all_reminders(db, patient_id)
            med_rems = [
                r for r in reminders
                if r.reminder_type == "medication"
                and r.is_enabled
                and r.status in ["pending", "acknowledged", "snoozed"]
            ]
            if med_rems:
                r = med_rems[0]
                return f"Your next medicine is {r.title}, scheduled at {r.time_str}."
            return "You have no upcoming medication reminders scheduled for today."

        if intent == "MEAL":
            reminders = ReminderService.get_all_reminders(db, patient_id)
            meal_rems = [
                r for r in reminders
                if r.reminder_type == "meal"
                and r.is_enabled
                and r.status in ["pending", "acknowledged", "snoozed"]
            ]
            if meal_rems:
                period = entities.get("meal_period")
                chosen = next((r for r in meal_rems if period and period in r.title.lower()), meal_rems[0])
                return f"Your next meal is {chosen.title}, scheduled at {chosen.time_str}."
            return "You have no upcoming meal reminders scheduled for today."

        if intent == "APPOINTMENT":
            reminders = ReminderService.get_all_reminders(db, patient_id)
            app_rems = [
                r for r in reminders
                if r.reminder_type == "appointment"
                and r.is_enabled
                and r.status in ["pending", "acknowledged", "snoozed"]
            ]
            if app_rems:
                r = app_rems[0]
                return f"You have an appointment: {r.title}, scheduled at {r.time_str}."
            return "You have no appointments scheduled for today."

        if intent == "NEXT_ACTIVITY":
            next_rem = ReminderService.get_next_reminder(db, patient_id)
            if next_rem:
                return f"Your next activity is {next_rem.title}, scheduled at {next_rem.time_str}."
            activities = ActivityService.get_all_activities(db, patient_id)
            if activities:
                return f"You have no pending reminders right now. You can start your '{activities[0].title}' routine whenever you are ready."
            return "You have completed all scheduled activities for today. Enjoy your rest!"

        if intent == "EMERGENCY":
            # Safety rule: voice query NEVER silently creates an EmergencyAlert row or claims EMS dispatch.
            contacts = (
                db.query(EmergencyContact)
                .filter(EmergencyContact.patient_id == patient_id)
                .order_by(EmergencyContact.is_primary.desc(), EmergencyContact.id.asc())
                .all()
            )
            contact_clause = (
                f" Your primary contact is {contacts[0].name} ({contacts[0].relationship_name}, {contacts[0].phone_number})."
                if contacts
                else ""
            )
            if safety_flag == "third_person_emergency":
                return (
                    f"If someone nearby is hurt or needs urgent help, {patient_name}, "
                    "please call local emergency services right away or ask a trusted caregiver for assistance."
                    f"{contact_clause}"
                )
            if safety_flag == "ambiguous_potential_danger":
                return (
                    f"I want you to stay safe, {patient_name}. Please sit down somewhere safe, "
                    "and if you feel unwell or unsafe, press the red Emergency button on your screen "
                    f"or contact someone you trust.{contact_clause}"
                )
            return (
                f"If this is an emergency, {patient_name}, please press the red Emergency button "
                "on your screen or call local emergency services right away."
                f"{contact_clause}"
            )

        if intent == "HELP":
            if safety_flag in ("negated_emergency", "past_emergency"):
                return f"I am glad you are safe now, {patient_name}. Let me know if you would like to check your schedule, medicines, or loved ones."
            if safety_flag == "ambiguous_help" or requires_clarification:
                return (
                    f"I am here to help, {patient_name}. Are you asking how to use the assistant, "
                    "or do you need urgent emergency assistance? If it is an emergency, please press the red Emergency button."
                )
            if safety_flag == "emergency_info_question":
                return (
                    "The red Emergency button on your dashboard sends an alert with your saved details "
                    "to your emergency contacts. You can also ask me about the time, your reminders, or your family."
                )
            return (
                "I can help you with the current time, your saved home address, reminders for medicine, "
                "meals, and appointments, your daily activities, and familiar people. "
                "If you feel unsafe, press the red Emergency button."
            )

        # UNKNOWN
        if requires_clarification:
            return "I am not completely sure what you mean. Could you please say that again?"
        return (
            f"I can help you with reminders, daily activities, familiar people, and emergency information, "
            f"{patient_name}. Could you please ask in another way?"
        )

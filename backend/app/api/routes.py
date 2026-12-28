from flask import Blueprint, jsonify, request, g
from datetime import datetime
from app.database.db import get_db_session, DB_TYPE
from app.database.models import User, PatientCaregiver, PatientProfile, CaregiverProfile
from app.services.auth_service import AuthService, require_auth, require_role, require_patient_access
from app.services.patient_service import PatientService
from app.services.reminder_service import ReminderService
from app.services.voice_service import VoiceService
from app.services.memory_service import MemoryService
from app.services.activity_service import ActivityService
from app.services.emergency_service import EmergencyService
from app.services.analytics_service import AnalyticsService
from app.services.behavioral_feature_service import BehavioralFeatureService
from app.services.behavioral_monitoring_service import BehavioralMonitoringService

bp = Blueprint('api', __name__)

# --- Health Check ---
@bp.route("/health", methods=["GET"])
def health_check():
    """Health check endpoint to confirm backend API is running."""
    return jsonify({
        "status": "online",
        "system": "Cognitive Assistive System API (Flask)",
        "database": DB_TYPE,
        "version": "2.0.0",
        "phase": "Multi-User Role-Based Architecture",
        "description": f"Flask Backend with Patient/Caregiver Role Separation & {DB_TYPE} Active"
    })

# ==========================================
# 1. AUTHENTICATION ROUTES
# ==========================================

@bp.route("/auth/register", methods=["POST"])
def auth_register():
    """Register a new User and create associated Patient or Caregiver profile."""
    data = request.get_json() or {}
    db = get_db_session()
    try:
        result = AuthService.register_user(db, data)
        return jsonify(result), 201
    except ValueError as e:
        return jsonify({"detail": str(e)}), 400
    except Exception as e:
        return jsonify({"detail": f"Registration error: {str(e)}"}), 500
    finally:
        db.close()

@bp.route("/auth/login", methods=["POST"])
def auth_login():
    """Authenticate User and return JWT token with profile details."""
    data = request.get_json() or {}
    identifier = data.get("email") or data.get("username") or data.get("user") or ""
    password = data.get("password", "")
    db = get_db_session()
    try:
        result = AuthService.login_user(db, identifier, password)
        return jsonify(result), 200
    except ValueError as e:
        return jsonify({"detail": str(e)}), 401
    except Exception as e:
        return jsonify({"detail": f"Login error: {str(e)}"}), 500
    finally:
        db.close()

@bp.route("/auth/me", methods=["GET"])
@require_auth
def auth_me():
    """Retrieve current logged-in user and active profile details."""
    user = g.current_user
    return jsonify({
        "user": user.to_dict(),
        "role": user.role,
        "patient_profile": user.patient_profile.to_dict() if user.patient_profile else None,
        "caregiver_profile": user.caregiver_profile.to_dict() if user.caregiver_profile else None
    }), 200

# ==========================================
# 2. PATIENT-FACING ROUTES (/api/patient/...)
# Protected: Accessible ONLY by users with role 'patient'
# ==========================================

@bp.route("/patient/profile", methods=["GET"])
@require_role(["patient"])
def get_patient_profile():
    """Retrieve own patient profile information."""
    user = g.current_user
    if not user.patient_profile:
        return jsonify({"detail": "Patient profile not found"}), 404
    return jsonify(user.patient_profile.to_dict())

@bp.route("/patient/dashboard", methods=["GET"])
@bp.route("/dashboard/summary", methods=["GET"])
@require_role(["patient"])
def get_patient_dashboard():
    """Retrieve summarized patient dashboard data for logged-in patient."""
    user = g.current_user
    if not user.patient_profile:
        return jsonify({"detail": "Patient profile not found"}), 404
    patient_id = user.patient_profile.id
    summary = PatientService.get_dashboard_summary(g.db, patient_id)
    return jsonify(summary.model_dump())

@bp.route("/patient/reminders", methods=["GET"])
@require_role(["patient"])
def get_patient_reminders():
    """Retrieve all reminders belonging to the logged-in patient."""
    patient_id = g.current_user.patient_profile.id
    reminders = ReminderService.get_all_reminders(g.db, patient_id)
    return jsonify([r.to_dict() for r in reminders])

@bp.route("/patient/reminders/due", methods=["GET"])
@require_role(["patient"])
def get_patient_due_reminders():
    """Retrieve currently due reminders for logged-in patient."""
    patient_id = g.current_user.patient_profile.id
    due_list = ReminderService.get_due_reminders(g.db, patient_id)
    return jsonify([r.to_dict() for r in due_list])

@bp.route("/patient/reminders/next", methods=["GET"])
@require_role(["patient"])
def get_patient_next_reminder():
    """Retrieve single next scheduled reminder for logged-in patient."""
    patient_id = g.current_user.patient_profile.id
    next_rem = ReminderService.get_next_reminder(g.db, patient_id)
    if not next_rem:
        return jsonify({"detail": "No upcoming reminders found"}), 404
    return jsonify(next_rem.to_dict())

@bp.route("/patient/reminders/<int:reminder_id>/acknowledge", methods=["POST"])
@require_role(["patient"])
def patient_acknowledge_reminder(reminder_id):
    """Patient acknowledges reminder ('I See This')."""
    patient_id = g.current_user.patient_profile.id
    rem = ReminderService.acknowledge_reminder(g.db, reminder_id, patient_id=patient_id)
    if not rem:
        return jsonify({"detail": "Reminder not found or unauthorized"}), 404
    return jsonify(rem.to_dict())

@bp.route("/patient/reminders/<int:reminder_id>/complete", methods=["POST"])
@require_role(["patient"])
def patient_complete_reminder(reminder_id):
    """Patient marks reminder as completed."""
    patient_id = g.current_user.patient_profile.id
    rem = ReminderService.complete_reminder(g.db, reminder_id, patient_id=patient_id)
    if not rem:
        return jsonify({"detail": "Reminder not found or unauthorized"}), 404
    return jsonify(rem.to_dict())

@bp.route("/patient/reminders/<int:reminder_id>/snooze", methods=["POST"])
@require_role(["patient"])
def patient_snooze_reminder(reminder_id):
    """Patient snoozes reminder for N minutes."""
    data = request.get_json() or {}
    minutes = data.get("minutes", 10)
    if not isinstance(minutes, int) or isinstance(minutes, bool) or minutes < 1 or minutes > 1440:
        return jsonify({"detail": "minutes must be an integer between 1 and 1440."}), 400
    patient_id = g.current_user.patient_profile.id
    rem = ReminderService.snooze_reminder(g.db, reminder_id, minutes, patient_id=patient_id)
    if not rem:
        return jsonify({"detail": "Reminder not found or unauthorized"}), 404
    return jsonify(rem.to_dict())

@bp.route("/patient/reminders/<int:reminder_id>/ignore", methods=["POST"])
@require_role(["patient"])
def patient_ignore_reminder(reminder_id):
    """Patient or timeout ignores reminder."""
    patient_id = g.current_user.patient_profile.id
    rem = ReminderService.ignore_reminder(g.db, reminder_id, patient_id=patient_id)
    if not rem:
        return jsonify({"detail": "Reminder not found or unauthorized"}), 404
    return jsonify(rem.to_dict())

@bp.route("/patient/memories", methods=["GET"])
@require_role(["patient"])
def get_patient_memories():
    """Retrieve familiar loved ones for logged-in patient."""
    patient_id = g.current_user.patient_profile.id
    people = MemoryService.get_all_people(g.db, patient_id)
    return jsonify([p.to_dict() for p in people])

@bp.route("/patient/activities", methods=["GET"])
@require_role(["patient"])
def get_patient_activities():
    """Retrieve daily routine guides for logged-in patient."""
    patient_id = g.current_user.patient_profile.id
    activities = ActivityService.get_all_activities(g.db, patient_id)
    return jsonify([a.to_dict() for a in activities])

@bp.route("/patient/activities/<int:activity_id>", methods=["GET"])
@require_role(["patient"])
def get_patient_activity(activity_id):
    """Retrieve single routine guide for logged-in patient."""
    patient_id = g.current_user.patient_profile.id
    activity = ActivityService.get_activity_by_id(g.db, activity_id, patient_id=patient_id)
    if not activity:
        return jsonify({"detail": "Activity guide not found"}), 404
    return jsonify(activity.to_dict())

@bp.route("/patient/activities/<int:activity_id>/complete", methods=["POST"])
@require_role(["patient"])
def patient_complete_activity(activity_id):
    """Record patient's routine completion event for cognitive monitoring."""
    data = request.get_json() or {}
    duration = data.get("duration_seconds", 0)
    patient_id = g.current_user.patient_profile.id
    completion = ActivityService.record_completion(g.db, activity_id, duration, patient_id=patient_id)
    if not completion:
        return jsonify({"detail": "Activity guide not found"}), 404
    return jsonify(completion.to_dict()), 201

@bp.route("/patient/voice/query", methods=["POST"])
@bp.route("/voice/query", methods=["POST"])
@require_role(["patient"])
def patient_voice_query():
    """Process patient voice query in their authenticated personalized context."""
    data = request.get_json(silent=True)
    if data is None or not isinstance(data, dict):
        return jsonify({"detail": "Invalid JSON request body."}), 400

    # Accept 'transcript' (primary) or 'query' (legacy frontend field), never patient_id from body
    transcript = data.get("transcript") if "transcript" in data else data.get("query", "")
    if transcript is not None and not isinstance(transcript, str):
        return jsonify({"detail": "transcript must be a string."}), 400
    if isinstance(transcript, str) and len(transcript) > 1000:
        return jsonify({"detail": "transcript exceeds maximum allowed length (1000 characters)."}), 400

    if not g.current_user.patient_profile:
        return jsonify({"detail": "Patient profile not found."}), 404

    patient_id = g.current_user.patient_profile.id
    try:
        result = VoiceService.process_query(transcript, g.db, patient_id)
        return jsonify(result), 200
    except PermissionError as exc:
        return jsonify({"detail": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400

@bp.route("/patient/emergency/contacts", methods=["GET"])
@require_role(["patient"])
def get_patient_emergency_contacts():
    """Retrieve emergency contacts for logged-in patient."""
    patient_id = g.current_user.patient_profile.id
    contacts = EmergencyService.get_all_contacts(g.db, patient_id)
    return jsonify([c.to_dict() for c in contacts])

@bp.route("/patient/emergency", methods=["POST"])
@bp.route("/patient/emergency/trigger", methods=["POST"])
@require_role(["patient"])
def patient_trigger_emergency():
    """Trigger SOS emergency alert for logged-in patient."""
    data = request.get_json() or {}
    patient_id = g.current_user.patient_profile.id
    result = EmergencyService.trigger_alert(g.db, patient_id, data)
    return jsonify(result), 201

# ==========================================
# 3. CAREGIVER-FACING ROUTES (/api/caregiver/...)
# Protected: Accessible ONLY by users with role 'caregiver'
# and authorized via PatientCaregiver relationship.
# ==========================================

@bp.route("/caregiver/patients", methods=["GET"])
@require_role(["caregiver"])
def get_caregiver_patients():
    """Retrieve all patients linked to the authenticated caregiver."""
    caregiver_id = g.current_user.caregiver_profile.id
    links = g.db.query(PatientCaregiver).filter(
        PatientCaregiver.caregiver_id == caregiver_id,
        PatientCaregiver.status == "approved"
    ).all()
    
    patients_data = []
    for link in links:
        patient = link.patient
        if patient:
            # Count active reminders
            all_rems = ReminderService.get_all_reminders(g.db, patient.id)
            pending_count = len([r for r in all_rems if r.is_enabled and r.status in ["pending", "acknowledged", "snoozed"]])
            next_rem = ReminderService.get_next_reminder(g.db, patient.id)

            patients_data.append({
                "id": patient.id,
                "patient_id": patient.id,
                "user_id": patient.user_id,
                "name": patient.user.name if patient.user else patient.preferred_name,
                "preferred_name": patient.preferred_name,
                "age": patient.age,
                "relationship_type": link.relationship_type,
                "active_reminders_count": pending_count,
                "next_reminder": next_rem.title if next_rem else "None scheduled",
                "next_reminder_time": next_rem.time_str if next_rem else None,
            })
    return jsonify(patients_data), 200

@bp.route("/caregiver/patients/<int:patient_id>/overview", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def get_caregiver_patient_overview(patient_id):
    """Retrieve full clinical & daily care overview for an assigned patient."""
    patient = g.db.query(PatientProfile).filter(PatientProfile.id == patient_id).first()
    if not patient:
        return jsonify({"detail": "Patient not found"}), 404

    reminders = ReminderService.get_all_reminders(g.db, patient_id)
    analytics = AnalyticsService.get_overview(g.db, patient_id)
    alerts = EmergencyService.get_alert_history(g.db, patient_id, limit=5)
    active_alerts = [a for a in alerts if a.status == "active"]

    return jsonify({
        "patient": patient.to_dict(),
        "active_reminders": [r.to_dict() for r in reminders if r.is_enabled and r.status in ["pending", "acknowledged", "snoozed"]],
        "completed_reminders": [r.to_dict() for r in reminders if r.status == "completed"],
        "missed_reminders": [r.to_dict() for r in reminders if r.status == "ignored"],
        "stability_score": analytics.get("stability_score"),
        "adherence_rate": analytics.get("adherence_rate"),
        "emergency_status": "Active Alert" if active_alerts else "Normal",
        "emergency_alerts": [a.to_dict() for a in active_alerts]
    }), 200

# --- Caregiver Reminder Management ---

@bp.route("/caregiver/patients/<int:patient_id>/reminders", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_get_reminders(patient_id):
    """Retrieve all reminders for an assigned patient."""
    reminders = ReminderService.get_all_reminders(g.db, patient_id)
    return jsonify([r.to_dict() for r in reminders])

@bp.route("/caregiver/patients/<int:patient_id>/reminders", methods=["POST"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_create_reminder(patient_id):
    """Caregiver creates a reminder FOR the patient. Stored with patient_id."""
    data = request.get_json() or {}
    created_by_user_id = g.current_user.id
    reminder = ReminderService.create_reminder(
        g.db,
        patient_id=patient_id,
        data=data,
        created_by_user_id=created_by_user_id
    )
    return jsonify(reminder.to_dict()), 201

@bp.route("/caregiver/patients/<int:patient_id>/reminders/<int:reminder_id>", methods=["PUT"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_update_reminder(patient_id, reminder_id):
    """Caregiver updates a patient reminder (ownership verified in query)."""
    data = request.get_json() or {}
    reminder = ReminderService.update_reminder(g.db, reminder_id, data, patient_id=patient_id)
    if not reminder:
        return jsonify({"detail": "Reminder not found or unauthorized"}), 404
    return jsonify(reminder.to_dict())

@bp.route("/caregiver/patients/<int:patient_id>/reminders/<int:reminder_id>", methods=["DELETE"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_delete_reminder(patient_id, reminder_id):
    """Caregiver deletes a patient reminder (ownership verified in query)."""
    success = ReminderService.delete_reminder(g.db, reminder_id, patient_id=patient_id)
    if not success:
        return jsonify({"detail": "Reminder not found or unauthorized"}), 404
    return jsonify({"message": "Reminder deleted successfully"})

@bp.route("/caregiver/patients/<int:patient_id>/reminders/<int:reminder_id>/toggle", methods=["POST"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_toggle_reminder(patient_id, reminder_id):
    """Caregiver toggles reminder is_enabled state (ownership verified in query)."""
    rem = ReminderService.toggle_reminder(g.db, reminder_id, patient_id=patient_id)
    if not rem:
        return jsonify({"detail": "Reminder not found or unauthorized"}), 404
    return jsonify(rem.to_dict())

# --- Caregiver Routine Management ---

@bp.route("/caregiver/patients/<int:patient_id>/activities", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_get_activities(patient_id):
    """Caregiver views patient routine guides."""
    activities = ActivityService.get_all_activities(g.db, patient_id)
    return jsonify([a.to_dict() for a in activities])

@bp.route("/caregiver/patients/<int:patient_id>/activities", methods=["POST"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_create_activity(patient_id):
    """Caregiver builds a new routine guide for the patient."""
    data = request.get_json() or {}
    activity = ActivityService.create_activity(
        g.db,
        patient_id=patient_id,
        data=data,
        created_by_user_id=g.current_user.id
    )
    return jsonify(activity.to_dict()), 201

@bp.route("/caregiver/patients/<int:patient_id>/activities/<int:activity_id>", methods=["PUT"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_update_activity(patient_id, activity_id):
    """Caregiver edits a routine guide (ownership verified in query)."""
    data = request.get_json() or {}
    act = ActivityService.update_activity(g.db, activity_id, data, patient_id=patient_id)
    if not act:
        return jsonify({"detail": "Activity guide not found or unauthorized"}), 404
    return jsonify(act.to_dict())

@bp.route("/caregiver/patients/<int:patient_id>/activities/<int:activity_id>", methods=["DELETE"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_delete_activity(patient_id, activity_id):
    """Caregiver deletes a routine guide (ownership verified in query)."""
    success = ActivityService.delete_activity(g.db, activity_id, patient_id=patient_id)
    if not success:
        return jsonify({"detail": "Activity guide not found or unauthorized"}), 404
    return jsonify({"message": "Activity guide deleted successfully"})

# --- Caregiver Loved Ones Management ---

@bp.route("/caregiver/patients/<int:patient_id>/memories", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_get_memories(patient_id):
    """Caregiver views patient loved ones records."""
    people = MemoryService.get_all_people(g.db, patient_id)
    return jsonify([p.to_dict() for p in people])

@bp.route("/caregiver/patients/<int:patient_id>/memories", methods=["POST"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_create_memory(patient_id):
    """Caregiver adds a loved one record for the patient."""
    data = request.get_json() or {}
    person = MemoryService.create_person(g.db, patient_id, data)
    return jsonify(person.to_dict()), 201

@bp.route("/caregiver/patients/<int:patient_id>/memories/<int:person_id>", methods=["PUT"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_update_memory(patient_id, person_id):
    """Caregiver updates a loved one record (ownership verified in query)."""
    data = request.get_json() or {}
    person = MemoryService.update_person(g.db, person_id, data, patient_id=patient_id)
    if not person:
        return jsonify({"detail": "Loved one record not found or unauthorized"}), 404
    return jsonify(person.to_dict())

@bp.route("/caregiver/patients/<int:patient_id>/memories/<int:person_id>", methods=["DELETE"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_delete_memory(patient_id, person_id):
    """Caregiver deletes a loved one record (ownership verified in query)."""
    success = MemoryService.delete_person(g.db, person_id, patient_id=patient_id)
    if not success:
        return jsonify({"detail": "Loved one record not found or unauthorized"}), 404
    return jsonify({"message": "Loved one record deleted successfully"})

# --- Caregiver Emergency Support ---

@bp.route("/caregiver/patients/<int:patient_id>/emergency/contacts", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_get_emergency_contacts(patient_id):
    """Caregiver views emergency contacts for a patient."""
    contacts = EmergencyService.get_all_contacts(g.db, patient_id)
    return jsonify([c.to_dict() for c in contacts])

@bp.route("/caregiver/patients/<int:patient_id>/emergency/contacts", methods=["POST"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_create_emergency_contact(patient_id):
    """Caregiver adds an emergency contact for a patient."""
    data = request.get_json() or {}
    contact = EmergencyService.create_contact(g.db, patient_id, data)
    return jsonify(contact.to_dict()), 201

@bp.route("/caregiver/patients/<int:patient_id>/emergency/contacts/<int:contact_id>", methods=["PUT"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_update_emergency_contact(patient_id, contact_id):
    """Caregiver edits an emergency contact (ownership verified in query)."""
    data = request.get_json() or {}
    contact = EmergencyService.update_contact(g.db, contact_id, data, patient_id=patient_id)
    if not contact:
        return jsonify({"detail": "Contact not found or unauthorized"}), 404
    return jsonify(contact.to_dict())

@bp.route("/caregiver/patients/<int:patient_id>/emergency/contacts/<int:contact_id>", methods=["DELETE"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_delete_emergency_contact(patient_id, contact_id):
    """Caregiver deletes an emergency contact (ownership verified in query)."""
    success = EmergencyService.delete_contact(g.db, contact_id, patient_id=patient_id)
    if not success:
        return jsonify({"detail": "Contact not found or unauthorized"}), 404
    return jsonify({"message": "Emergency contact deleted successfully"})

@bp.route("/caregiver/patients/<int:patient_id>/emergency/history", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_get_emergency_history(patient_id):
    """Caregiver views emergency alerts history for a patient."""
    limit = request.args.get("limit", 20, type=int)
    history = EmergencyService.get_alert_history(g.db, patient_id, limit)
    return jsonify([a.to_dict() for a in history])

@bp.route("/caregiver/patients/<int:patient_id>/emergency/resolve/<int:alert_id>", methods=["POST"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_resolve_emergency_alert(patient_id, alert_id):
    """Caregiver resolves an active emergency alert for a patient (ownership verified in query)."""
    data = request.get_json() or {}
    notes = data.get("notes")
    alert = EmergencyService.resolve_alert(g.db, alert_id, notes, patient_id=patient_id)
    if not alert:
        return jsonify({"detail": "Emergency alert not found or unauthorized"}), 404
    return jsonify(alert.to_dict())

@bp.route("/caregiver/emergency/active", methods=["GET"])
@require_role(["caregiver"])
def caregiver_get_active_emergencies():
    """Retrieve all active emergencies across all patients linked to the authenticated caregiver."""
    caregiver_id = g.current_user.caregiver_profile.id
    alerts = EmergencyService.get_active_alerts_for_caregiver(g.db, caregiver_id)
    results = []
    for a in alerts:
        p_name = a.patient.preferred_name if (a.patient and a.patient.preferred_name) else f"Patient {a.patient_id}"
        results.append({
            "id": a.id,
            "patient_id": a.patient_id,
            "patient_name": p_name,
            "triggered_at": a.triggered_at.isoformat() if a.triggered_at else None,
            "location_address": a.location_address,
            "latitude": a.latitude,
            "longitude": a.longitude,
            "notes": a.notes,
            "status": a.status,
            "notified_contacts": a.notified_contacts
        })
    return jsonify({"active_emergencies": results, "count": len(results)}), 200

# --- Caregiver Analytics & AI Insights ---

@bp.route("/caregiver/patients/<int:patient_id>/analytics/overview", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_get_analytics_overview(patient_id):
    """Caregiver retrieves cognitive stability, adherence rates, and weekly trends."""
    overview = AnalyticsService.get_overview(g.db, patient_id)
    return jsonify(overview)

@bp.route("/caregiver/patients/<int:patient_id>/analytics/activities", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_get_analytics_activities(patient_id):
    """Caregiver retrieves routine completion duration metrics."""
    metrics = AnalyticsService.get_activity_metrics(g.db, patient_id)
    return jsonify(metrics)

@bp.route("/caregiver/patients/<int:patient_id>/analytics/insights", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_get_analytics_insights(patient_id):
    """Caregiver retrieves AI clinical observations & suggestions."""
    insights = AnalyticsService.get_ai_insights(g.db, patient_id)
    return jsonify(insights)

@bp.route("/caregiver/patients/<int:patient_id>/behavioral/features", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_get_behavioral_features(patient_id):
    """Caregiver retrieves chronological behavioral features & data quality for an authorized patient."""
    window_days = request.args.get("window_days", 30, type=int)
    if window_days is None or window_days < 1 or window_days > 365:
        return jsonify({"detail": "window_days must be between 1 and 365."}), 400
    try:
        result = BehavioralFeatureService.get_patient_features(
            db=g.db,
            actor=g.current_user,
            patient_id=patient_id,
            window_days=window_days,
        )
        return jsonify(result), 200
    except PermissionError as exc:
        return jsonify({"detail": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400


@bp.route("/caregiver/patients/<int:patient_id>/behavioral/monitoring", methods=["GET"])
@require_role(["caregiver"])
@require_patient_access("patient_id")
def caregiver_get_behavioral_monitoring(patient_id):
    """
    Caregiver retrieves personalized, non-clinical behavioral deviation monitoring
    computed on demand strictly against the patient's own historical baseline.
    """
    baseline_days = request.args.get("baseline_window_days", 30, type=int)
    recent_days = request.args.get("recent_window_days", 7, type=int)
    if baseline_days is None or baseline_days < 7 or baseline_days > 180:
        return jsonify({"detail": "baseline_window_days must be between 7 and 180."}), 400
    if recent_days is None or recent_days < 1 or recent_days > 30:
        return jsonify({"detail": "recent_window_days must be between 1 and 30."}), 400
    include_iforest = str(request.args.get("include_iforest", "false")).strip().lower() in ("1", "true", "yes")
    try:
        result = BehavioralMonitoringService.get_patient_monitoring(
            db=g.db,
            actor=g.current_user,
            patient_id=patient_id,
            baseline_window_days=baseline_days,
            recent_window_days=recent_days,
            include_iforest=include_iforest,
        )
        # Return concise client-facing payload without unnecessary internal model parameters
        return jsonify({
            "patient_id": result["patient_id"],
            "model_version": result["model_version"],
            "primary_detector": result["primary_detector"],
            "clinical_diagnosis": False,
            "status": result["status"],
            "baseline_confidence": result["baseline_confidence"],
            "baseline_window": result["baseline_window"],
            "evaluation_window": result["evaluation_window"],
            "severity": result["severity"],
            "explanations": result["explanations"],
            "alert_policy": result["alert_policy"],
            "data_quality": result["data_quality"],
            "context": result["context"],
            "detector_summary": {
                "mad": {
                    "status": result["detectors"]["mad"]["status"],
                    "anomaly_detected": result["detectors"]["mad"]["anomaly_detected"],
                    "flagged_feature_count": len(result["detectors"]["mad"]["flagged_features"]),
                },
                "isolation_forest": {
                    "status": result["detectors"]["isolation_forest"]["status"],
                    "anomaly_detected": result["detectors"]["isolation_forest"]["anomaly_detected"],
                    "flagged_days": len(result["detectors"]["isolation_forest"]["flagged_dates"]),
                    "evaluated_days": result["detectors"]["isolation_forest"]["recent_evaluated_days"],
                },
            },
        }), 200
    except PermissionError as exc:
        return jsonify({"detail": str(exc)}), 403
    except ValueError as exc:
        return jsonify({"detail": str(exc)}), 400

# --- Caregiver-Patient Link Management ---

@bp.route("/caregiver/links", methods=["GET"])
@require_role(["caregiver"])
def caregiver_get_links():
    """Retrieve all patient link requests and active links for the authenticated caregiver."""
    caregiver_id = g.current_user.caregiver_profile.id
    links = g.db.query(PatientCaregiver).filter(
        PatientCaregiver.caregiver_id == caregiver_id
    ).order_by(PatientCaregiver.created_at.desc()).all()
    return jsonify([l.to_dict() for l in links]), 200

@bp.route("/caregiver/link-patient", methods=["POST"])
@require_role(["caregiver"])
def caregiver_request_patient_link():
    """Caregiver initiates a linking request to an existing patient by email or patient ID."""
    data = request.get_json() or {}
    patient_identifier = str(data.get("patient_identifier") or data.get("email") or data.get("patient_id") or "").strip()
    if not patient_identifier:
        return jsonify({"detail": "Patient email or patient ID is required"}), 400

    target_patient = None
    if "@" in patient_identifier:
        u = g.db.query(User).filter(User.email == patient_identifier.lower(), User.role == "patient").first()
        if u and u.patient_profile:
            target_patient = u.patient_profile
    elif patient_identifier.isdigit():
        target_patient = g.db.query(PatientProfile).filter(PatientProfile.id == int(patient_identifier)).first()

    if not target_patient:
        return jsonify({"detail": "No patient found matching the provided identifier."}), 404

    caregiver_id = g.current_user.caregiver_profile.id
    rel_type = (data.get("relationship_type") or "Primary Caregiver").strip() or "Primary Caregiver"
    notes = data.get("notes")

    existing = g.db.query(PatientCaregiver).filter(
        PatientCaregiver.patient_id == target_patient.id,
        PatientCaregiver.caregiver_id == caregiver_id
    ).first()

    if existing:
        if existing.status == "approved":
            return jsonify({
                "message": f"You are already linked to this patient ({target_patient.preferred_name}).",
                "link": existing.to_dict()
            }), 200
        elif existing.status == "pending":
            return jsonify({
                "message": "A link request is already pending approval from the patient.",
                "link": existing.to_dict()
            }), 200
        else: # previously rejected or revoked, allow re-requesting
            existing.status = "pending"
            existing.relationship_type = rel_type
            if notes:
                existing.notes = notes
            existing.updated_at = datetime.now()
            g.db.commit()
            g.db.refresh(existing)
            return jsonify({
                "message": f"Link request resubmitted. Awaiting patient approval.",
                "link": existing.to_dict()
            }), 200

    link = PatientCaregiver(
        patient_id=target_patient.id,
        caregiver_id=caregiver_id,
        relationship_type=rel_type,
        status="pending",
        notes=notes
    )
    g.db.add(link)
    g.db.commit()
    g.db.refresh(link)
    return jsonify({
        "message": "Link request submitted successfully. Awaiting patient approval.",
        "link": link.to_dict()
    }), 201

@bp.route("/caregiver/patients/<int:patient_id>/link", methods=["POST"])
@require_role(["caregiver"])
def caregiver_link_patient(patient_id):
    """Link current caregiver to a patient by patient profile ID."""
    caregiver_id = g.current_user.caregiver_profile.id
    target_patient = g.db.query(PatientProfile).filter(PatientProfile.id == patient_id).first()
    if not target_patient:
        return jsonify({"detail": "Patient not found"}), 404

    existing = g.db.query(PatientCaregiver).filter(
        PatientCaregiver.patient_id == patient_id,
        PatientCaregiver.caregiver_id == caregiver_id
    ).first()
    if existing:
        return jsonify({"message": f"Link status is '{existing.status}'", "link": existing.to_dict()}), 200

    data = request.get_json() or {}
    rel_type = data.get("relationship_type", "Primary Caregiver")
    link = PatientCaregiver(
        patient_id=patient_id,
        caregiver_id=caregiver_id,
        relationship_type=rel_type,
        status="pending"
    )
    g.db.add(link)
    g.db.commit()
    g.db.refresh(link)
    return jsonify(link.to_dict()), 201

@bp.route("/caregiver/links/<int:link_id>", methods=["DELETE"])
@require_role(["caregiver"])
def caregiver_delete_link(link_id):
    """Caregiver cancels a pending link request or disconnects from a patient."""
    caregiver_id = g.current_user.caregiver_profile.id
    link = g.db.query(PatientCaregiver).filter(
        PatientCaregiver.id == link_id,
        PatientCaregiver.caregiver_id == caregiver_id
    ).first()
    if not link:
        return jsonify({"detail": "Link not found"}), 404

    g.db.delete(link)
    g.db.commit()
    return jsonify({"message": "Link removed successfully."}), 200

# --- Patient Caregiver Link Review & Approval ---

@bp.route("/patient/caregivers", methods=["GET"])
@require_role(["patient"])
def patient_get_caregivers():
    """Retrieve all caregiver relationships and pending link requests for the logged-in patient."""
    patient_id = g.current_user.patient_profile.id
    links = g.db.query(PatientCaregiver).filter(
        PatientCaregiver.patient_id == patient_id
    ).order_by(PatientCaregiver.created_at.desc()).all()
    return jsonify([l.to_dict() for l in links]), 200

@bp.route("/patient/caregivers/<int:link_id>/respond", methods=["POST"])
@require_role(["patient"])
def patient_respond_caregiver_link(link_id):
    """Patient approves or rejects a pending caregiver link request."""
    patient_id = g.current_user.patient_profile.id
    link = g.db.query(PatientCaregiver).filter(
        PatientCaregiver.id == link_id,
        PatientCaregiver.patient_id == patient_id
    ).first()
    if not link:
        return jsonify({"detail": "Caregiver link request not found"}), 404

    data = request.get_json() or {}
    action = (data.get("action") or "").lower().strip()
    if action not in ["approve", "reject"]:
        return jsonify({"detail": "Action must be either 'approve' or 'reject'"}), 400

    link.status = "approved" if action == "approve" else "rejected"
    link.updated_at = datetime.now()
    g.db.commit()
    g.db.refresh(link)

    return jsonify({
        "message": f"Caregiver request has been {link.status}.",
        "link": link.to_dict()
    }), 200

@bp.route("/patient/caregivers/<int:link_id>/revoke", methods=["POST"])
@require_role(["patient"])
def patient_revoke_caregiver_link(link_id):
    """Patient revokes an existing caregiver's access."""
    patient_id = g.current_user.patient_profile.id
    link = g.db.query(PatientCaregiver).filter(
        PatientCaregiver.id == link_id,
        PatientCaregiver.patient_id == patient_id
    ).first()
    if not link:
        return jsonify({"detail": "Caregiver link not found"}), 404

    link.status = "revoked"
    link.updated_at = datetime.now()
    g.db.commit()
    g.db.refresh(link)

    return jsonify({
        "message": "Caregiver access has been revoked.",
        "link": link.to_dict()
    }), 200


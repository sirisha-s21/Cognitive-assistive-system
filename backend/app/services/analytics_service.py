from sqlalchemy.orm import Session
from datetime import datetime, timedelta
from app.database.models import Reminder, Activity, ActivityCompletion, EmergencyAlert, CognitiveLog

class AnalyticsService:

    @staticmethod
    def _compute_category_breakdown(reminders: list) -> list:
        categories = [
            ("medication", "Medication", "💊"),
            ("meal", "Meals & Nutrition", "🍲"),
            ("activity", "Daily Routine & Rest", "🚶"),
            ("appointment", "Appointments", "🩺"),
        ]
        breakdown = []
        for rem_type, label, icon in categories:
            cat_rems = [r for r in reminders if r.reminder_type == rem_type]
            total = len(cat_rems)
            if total > 0:
                done = len([r for r in cat_rems if r.status in ("completed", "acknowledged")])
                pct = round((done / total) * 100)
            else:
                pct = None
            breakdown.append({
                "category": label,
                "reminder_type": rem_type,
                "adherence_pct": pct,
                "total_reminders": total,
                "icon": icon,
            })
        return breakdown

    @staticmethod
    def get_overview(db: Session, patient_id: int) -> dict:
        """
        Calculates patient heuristic Cognitive Stability Index (non-clinical baseline),
        task adherence rates, activity completion metrics, and 7-day trend history.

        Does NOT fabricate values for missing reminders, missing activity completions,
        or missing daily CognitiveLog entries.
        """
        # 1. Reminders adherence metrics for this patient
        reminders = db.query(Reminder).filter(Reminder.patient_id == patient_id).all()
        total_reminders = len(reminders)
        completed_reminders = len([r for r in reminders if r.status == "completed"])
        ack_reminders = len([r for r in reminders if r.status == "acknowledged"])

        adherence_pct = (
            round(((completed_reminders + ack_reminders) / total_reminders) * 100)
            if total_reminders > 0
            else None
        )

        # 2. Activity completions for this patient's activities
        completions = (
            db.query(ActivityCompletion)
            .join(Activity)
            .filter(Activity.patient_id == patient_id)
            .all()
        )
        total_completions = len(completions)
        durations = [
            c.duration_seconds
            for c in completions
            if c.duration_seconds is not None and c.duration_seconds > 0
        ]
        avg_duration = round(sum(durations) / len(durations)) if durations else None
        avg_duration_formatted = (
            (f"{avg_duration // 60}m {avg_duration % 60}s" if avg_duration >= 60 else f"{avg_duration}s")
            if avg_duration is not None
            else "No data"
        )

        # 3. Emergency alerts for this patient
        alerts_count = db.query(EmergencyAlert).filter(EmergencyAlert.patient_id == patient_id).count()

        # 4. Calculate heuristic Cognitive Stability Index (0 - 100) only from available data
        if total_reminders > 0:
            adherence_factor = min(100, max(0, adherence_pct))
            emergency_factor = max(50, 100 - (alerts_count * 10))
            if avg_duration is not None:
                duration_factor = 90 if avg_duration <= 240 else (70 if avg_duration <= 360 else 50)
                stability_score = round(
                    (adherence_factor * 0.50) + (duration_factor * 0.30) + (emergency_factor * 0.20)
                )
            else:
                # Re-weight strictly over observed factors when no completion durations exist
                stability_score = round((adherence_factor * (0.50 / 0.70)) + (emergency_factor * (0.20 / 0.70)))
            stability_score = min(100, max(10, stability_score))

            if stability_score >= 80:
                stability_label = "Stable"
                stability_color = "var(--success-color)"
            elif stability_score >= 60:
                stability_label = "Moderate Attention"
                stability_color = "#eab308"
            else:
                stability_label = "Requires Review"
                stability_color = "var(--danger-color)"
        else:
            stability_score = None
            stability_label = "Insufficient Data"
            stability_color = "var(--text-muted)"

        # 5. Build 7-day trend array strictly from persisted CognitiveLog rows
        days_data = []
        today = datetime.now()
        for i in range(6, -1, -1):
            day_date = today - timedelta(days=i)
            day_str = day_date.strftime("%Y-%m-%d")
            day_label = day_date.strftime("%a")

            log = db.query(CognitiveLog).filter(
                CognitiveLog.patient_id == patient_id,
                CognitiveLog.date_str == day_str
            ).first()
            if log:
                days_data.append({
                    "day_label": day_label,
                    "date_str": day_str,
                    "adherence_rate": log.adherence_rate,
                    "stability_score": log.stability_score,
                    "avg_duration_seconds": log.avg_routine_duration_seconds,
                    "has_data": True,
                })
            else:
                days_data.append({
                    "day_label": day_label,
                    "date_str": day_str,
                    "adherence_rate": None,
                    "stability_score": None,
                    "avg_duration_seconds": None,
                    "has_data": False,
                })

        return {
            "stability_score": stability_score,
            "stability_label": stability_label,
            "stability_color": stability_color,
            "adherence_rate": adherence_pct,
            "total_reminders_tracked": total_reminders,
            "total_routines_completed": total_completions,
            "avg_routine_duration_seconds": avg_duration,
            "avg_routine_duration_formatted": avg_duration_formatted,
            "emergency_incidents_count": alerts_count,
            "weekly_trends": days_data,
            "category_breakdown": AnalyticsService._compute_category_breakdown(reminders),
            "data_status": "available" if total_reminders > 0 else "insufficient_data",
            "is_heuristic_baseline": True,
        }

    @staticmethod
    def get_activity_metrics(db: Session, patient_id: int) -> list:
        """
        Calculates performance analytics for each individual step-by-step routine activity for a specific patient.
        """
        activities = db.query(Activity).filter(Activity.patient_id == patient_id).all()
        results = []

        for act in activities:
            completions = db.query(ActivityCompletion).filter(ActivityCompletion.activity_id == act.id).all()
            count = len(completions)
            durations = [c.duration_seconds for c in completions if c.duration_seconds is not None and c.duration_seconds > 0]
            avg_dur = round(sum(durations) / len(durations)) if durations else None

            if avg_dur is None:
                status = "No Data"
                avg_dur_fmt = "No data"
            else:
                avg_dur_fmt = f"{avg_dur // 60}m {avg_dur % 60}s" if avg_dur >= 60 else f"{avg_dur}s"
                if avg_dur > 240:
                    status = "Elevated Duration"
                elif avg_dur < 60:
                    status = "Quick Completion"
                else:
                    status = "Normal"

            results.append({
                "activity_id": act.id,
                "title": act.title,
                "category": act.category,
                "icon": act.icon or "📋",
                "steps_count": len(act.steps),
                "total_completions": count,
                "avg_duration_seconds": avg_dur,
                "avg_duration_formatted": avg_dur_fmt,
                "status": status
            })

        return results

    @staticmethod
    def get_ai_insights(db: Session, patient_id: int) -> list:
        """
        Rule-based heuristic summary derived strictly from persisted records.
        Never fabricates observations when history is absent.
        """
        overview = AnalyticsService.get_overview(db, patient_id)
        adherence = overview["adherence_rate"]
        stability = overview["stability_score"]
        total_reminders = overview["total_reminders_tracked"]
        total_completions = overview["total_routines_completed"]

        insights = []

        if total_reminders == 0 and total_completions == 0:
            insights.append({
                "type": "info",
                "icon": "ℹ️",
                "title": "Insufficient Recorded Data",
                "observation": "No reminders or completed routines have been recorded for this patient yet.",
                "recommendation": "Schedule daily reminders and log routine completions to build a behavioral baseline."
            })
            return insights

        if adherence is not None:
            insights.append({
                "type": "positive" if adherence >= 80 else "warning",
                "icon": "✨" if adherence >= 80 else "📋",
                "title": "Observed Reminder Adherence",
                "observation": (
                    f"{adherence}% of {total_reminders} tracked reminder(s) are currently "
                    "marked acknowledged or completed."
                ),
                "recommendation": (
                    "Maintain the current reminder schedule."
                    if adherence >= 80
                    else "Review pending or ignored reminders with the patient to check timing convenience."
                )
            })

        if stability is not None:
            insights.append({
                "type": "info",
                "icon": "📊",
                "title": "Heuristic Stability Index (Baseline)",
                "observation": (
                    f"Non-clinical heuristic index is {stability}/100 ({overview['stability_label']}). "
                    "This value summarizes reminder status, recorded durations (if any), and alert counts."
                ),
                "recommendation": "Use this index alongside direct caregiver check-ins; it is not a medical assessment."
            })

        if total_completions == 0:
            insights.append({
                "type": "info",
                "icon": "🕒",
                "title": "No Routine Completion Durations Recorded",
                "observation": "Average routine duration cannot be computed because no activity completions are logged.",
                "recommendation": "Encourage completing guided routines to enable duration tracking."
            })

        if overview["emergency_incidents_count"] > 0:
            insights.append({
                "type": "warning",
                "icon": "⚠️",
                "title": "Emergency Alert History",
                "observation": f"{overview['emergency_incidents_count']} emergency alert record(s) exist for this patient.",
                "recommendation": "Review alert history notes to confirm context and follow up as needed."
            })

        return insights

    @staticmethod
    def seed_default_history(db: Session, patient_id: int):
        """
        Seeds 7 days of realistic baseline cognitive logs and completions for a patient if empty.
        """
        existing = db.query(CognitiveLog).filter(CognitiveLog.patient_id == patient_id).count()
        if existing == 0:
            today = datetime.now()
            sample_logs = []
            adherences = [88, 92, 90, 85, 94, 91, 93]
            stabilities = [84, 88, 87, 82, 89, 87, 88]

            for i in range(7):
                d = today - timedelta(days=(6 - i))
                date_str = d.strftime("%Y-%m-%d")
                sample_logs.append(CognitiveLog(
                    patient_id=patient_id,
                    date_str=date_str,
                    stability_score=stabilities[i],
                    adherence_rate=adherences[i],
                    avg_routine_duration_seconds=140 + (i * 5),
                    confusion_incidents_count=0,
                    ai_observation="Consistent routine completion with responsive voice interaction.",
                    caregiver_recommendation="Maintain current routine spacing.",
                    created_at=d
                ))
            db.add_all(sample_logs)

            # Also seed some historical activity completions if empty
            comp_count = db.query(ActivityCompletion).join(Activity).filter(Activity.patient_id == patient_id).count()
            if comp_count == 0:
                activities = db.query(Activity).filter(Activity.patient_id == patient_id).all()
                if activities:
                    act_id = activities[0].id
                    sample_completions = [
                        ActivityCompletion(activity_id=act_id, completed_at=today - timedelta(days=2), duration_seconds=130),
                        ActivityCompletion(activity_id=act_id, completed_at=today - timedelta(days=1), duration_seconds=145),
                        ActivityCompletion(activity_id=act_id, completed_at=today, duration_seconds=125)
                    ]
                    db.add_all(sample_completions)

            db.commit()


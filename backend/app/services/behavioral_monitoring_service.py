"""
Authorized Caregiver Service Wrapper for Phase 4 Behavioral Deviation Monitoring.

Enforces server-side RBAC and approved PatientCaregiver access before computing
personalized deviation assessments.
"""
from datetime import date, datetime
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.database.models import User
from app.ml.behavioral_monitoring.monitoring_service import BehavioralMonitoringPipeline
from app.services.auth_service import AuthService


class BehavioralMonitoringService:
    @staticmethod
    def get_patient_monitoring(
        db: Session,
        actor: User,
        patient_id: int,
        baseline_window_days: int = 30,
        recent_window_days: int = 7,
        end_date: Optional[date] = None,
        as_of: Optional[datetime] = None,
        include_iforest: bool = False,
    ) -> Dict[str, Any]:
        if not actor or not AuthService.check_patient_access(actor, patient_id, db):
            raise PermissionError(f"Access forbidden for patient_id={patient_id}.")

        return BehavioralMonitoringPipeline.run_for_patient(
            db=db,
            patient_id=patient_id,
            baseline_window_days=baseline_window_days,
            recent_window_days=recent_window_days,
            end_date=end_date,
            as_of=as_of,
            run_iforest=include_iforest,
        )

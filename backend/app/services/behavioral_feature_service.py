"""
Caregiver/Patient-Authorized Service Wrapper for Behavioral Feature Extraction (Phase 3).

Enforces server-side RBAC and approved PatientCaregiver access before running
the behavioral feature pipeline.
"""
from datetime import date, datetime
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from app.database.models import User
from app.ml.behavioral.feature_extractor import BehavioralFeaturePipeline
from app.ml.behavioral.feature_registry import get_feature_registry
from app.services.auth_service import AuthService


class BehavioralFeatureService:
    @staticmethod
    def get_patient_features(
        db: Session,
        actor: User,
        patient_id: int,
        window_days: int = 30,
        end_date: Optional[date] = None,
        as_of: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        if not actor or not AuthService.check_patient_access(actor, patient_id, db):
            raise PermissionError(f"Access forbidden for patient_id={patient_id}.")

        return BehavioralFeaturePipeline.run_for_patient(
            db=db,
            patient_id=patient_id,
            window_days=window_days,
            end_date=end_date,
            as_of=as_of,
        )

    @staticmethod
    def get_feature_dictionary() -> list:
        return get_feature_registry()

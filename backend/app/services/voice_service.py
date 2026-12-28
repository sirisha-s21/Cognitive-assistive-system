"""
Voice Assistant Service facade.

Delegates to `VoiceMLService` (which supports both `VOICE_ENGINE=ml` and the
preserved deterministic `VOICE_ENGINE=keyword` baseline).
"""
from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

from app.services.voice_ml_service import VoiceMLService, classify_keyword_baseline


class VoiceService:
    @staticmethod
    def classify_keyword_intent(transcript: str) -> str:
        """Exposes the original deterministic keyword baseline for testing and comparison."""
        return classify_keyword_baseline(transcript)

    @staticmethod
    def process_query(
        transcript: Any,
        db: Session,
        patient_id: Optional[int],
        engine_override: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Processes a spoken or typed patient query in the authenticated patient's context.
        Preserves existing response keys (`intent`, `spoken_response`, `transcript`) and
        includes additive ML metadata (`engine`, `confidence`, `model_version`, `fallback_used`, `entities`).
        """
        return VoiceMLService.process_query(
            transcript=transcript,
            db=db,
            patient_id=patient_id,
            engine_override=engine_override,
        )


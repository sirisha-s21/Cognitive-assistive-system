"""Phase 2.1 tests for safe model-unavailable fallback behavior."""
import shutil
import tempfile

from app.config import Config
from app.database.db import Base, engine, get_db_session
from app.database.models import PatientProfile
from app.database.seeder import seed_database
from app.ml.voice.model_registry import clear_model_cache
from app.services.voice_ml_service import VoiceMLService


def _get_ravi_id() -> int:
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        seed_database(db)
        return db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first().id
    finally:
        db.close()


def test_missing_model_with_fallback_disabled_returns_safe_unknown(monkeypatch):
    ravi_id = _get_ravi_id()
    empty_dir = tempfile.mkdtemp(prefix="p21_nofb_")
    db = get_db_session()
    try:
        clear_model_cache()
        monkeypatch.setattr(Config, "VOICE_ALLOW_KEYWORD_FALLBACK", False)
        res = VoiceMLService.process_query(
            "When is my next medicine?",
            db,
            ravi_id,
            engine_override="ml",
            artifact_dir=empty_dir,
        )
        assert res["intent"] == "UNKNOWN"
        assert res["fallback_used"] is True
        assert res["model_version"] == "unavailable"
        assert "not completely sure" in res["spoken_response"].lower()
        assert empty_dir not in res["spoken_response"]
    finally:
        clear_model_cache()
        shutil.rmtree(empty_dir, ignore_errors=True)
        db.close()


def test_missing_model_with_explicit_keyword_fallback_preserves_safety(monkeypatch):
    ravi_id = _get_ravi_id()
    empty_dir = tempfile.mkdtemp(prefix="p21_kwfb_")
    db = get_db_session()
    try:
        clear_model_cache()
        monkeypatch.setattr(Config, "VOICE_ALLOW_KEYWORD_FALLBACK", True)
        res = VoiceMLService.process_query(
            "When is my next medicine?",
            db,
            ravi_id,
            engine_override="ml",
            artifact_dir=empty_dir,
        )
        assert res["intent"] == "MEDICATION"
        assert res["fallback_used"] is True
        assert res["engine"] == "keyword_fallback"

        # Safety invariant: weak keyword fallback must NOT escalate non-explicit emergency
        res_safe = VoiceMLService.process_query(
            "I do not need emergency help",
            db,
            ravi_id,
            engine_override="ml",
            artifact_dir=empty_dir,
        )
        assert res_safe["intent"] == "HELP"
    finally:
        clear_model_cache()
        shutil.rmtree(empty_dir, ignore_errors=True)
        db.close()

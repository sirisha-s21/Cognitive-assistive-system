"""Phase 2.1 tests for frozen challenge dataset integrity, extended entities, and log privacy."""
import json
import logging
from pathlib import Path
from types import SimpleNamespace

from app.database.db import Base, engine, get_db_session
from app.database.models import PatientProfile
from app.database.seeder import seed_database
from app.ml.voice.dataset import DATA_DIR, DEFAULT_INTENTS_PATH, load_raw_dataset
from app.ml.voice.entity_extractor import extract_entities
from app.ml.voice.preprocessing import normalize_text
from app.services.voice_ml_service import VoiceMLService


def test_challenge_v1_has_zero_overlap_with_training_eval_dataset():
    _, base_samples = load_raw_dataset(DEFAULT_INTENTS_PATH)
    chal_path = DATA_DIR / "challenge_v1.json"
    assert chal_path.exists()
    chal_samples = json.loads(chal_path.read_text(encoding="utf-8"))["samples"]
    assert len(chal_samples) >= 150

    base_exact = {s["text"] for s in base_samples}
    base_norm = {normalize_text(s["text"]) for s in base_samples if normalize_text(s["text"])}
    for s in chal_samples:
        assert s["text"] not in base_exact
        nt = normalize_text(s["text"])
        if nt:
            assert nt not in base_norm


def test_extended_entity_extraction_case_partial_ambiguous_and_activities():
    people = [
        SimpleNamespace(id=1, name="Priya Kumar", relationship_name="Daughter"),
        SimpleNamespace(id=2, name="Priya Nair", relationship_name="Daughter"),
        SimpleNamespace(id=3, name="Arun Kumar", relationship_name="Son"),
    ]
    acts = [
        SimpleNamespace(id=10, title="Making Morning Herbal Tea"),
    ]

    # Case differences + exact
    e_arun = extract_entities(normalize_text("WHO IS ARUN?"), "FAMILY", patient_people=people)
    assert e_arun["matched_person_ids"] == [3]

    # Partial first-name match
    e_part = extract_entities(normalize_text("Tell me about Aru"), "FAMILY", patient_people=people)
    assert e_part["matched_person_ids"] == [3]

    # Ambiguous first-name match triggers clarification candidates
    e_ambig = extract_entities(normalize_text("Who is Priya?"), "FAMILY", patient_people=people)
    assert e_ambig["matched_person_ids"] == [1, 2]
    assert e_ambig["ambiguous_matches"] == ["Priya Kumar", "Priya Nair"]

    # Multiple entities (meal + time)
    e_multi = extract_entities(normalize_text("When is my lunch today?"), "MEAL")
    assert e_multi["reminder_type"] == "meal"
    assert e_multi["meal_period"] == "lunch"
    assert e_multi["time_ref"] == "today"

    # Daily activity matching
    e_act = extract_entities(normalize_text("Should I make herbal tea next?"), "NEXT_ACTIVITY", patient_activities=acts)
    assert e_act["activity_name"] == "Making Morning Herbal Tea"


def test_raw_transcript_not_logged_during_voice_processing(caplog):
    Base.metadata.create_all(bind=engine)
    db = get_db_session()
    try:
        seed_database(db)
        ravi_id = db.query(PatientProfile).filter(PatientProfile.preferred_name == "Ravi").first().id
        secret_phrase = "unique_sensitive_transcript_marker_xyz"
        with caplog.at_level(logging.DEBUG):
            VoiceMLService.process_query(secret_phrase, db, ravi_id)
        for rec in caplog.records:
            assert secret_phrase not in rec.getMessage()
    finally:
        db.close()

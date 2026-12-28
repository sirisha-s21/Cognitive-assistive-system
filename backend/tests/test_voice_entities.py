"""Tests for patient-scoped voice entity extraction (Phase 2)."""
from types import SimpleNamespace

from app.ml.voice.entity_extractor import extract_entities
from app.ml.voice.preprocessing import normalize_text


def _person(pid: int, name: str, rel: str):
    return SimpleNamespace(id=pid, name=name, relationship_name=rel)


def test_existing_familiar_person_matched_for_patient():
    people = [_person(10, "Priya Kumar", "Daughter"), _person(11, "Arun Kumar", "Son")]
    ents = extract_entities(normalize_text("Who is Priya?"), "FAMILY", patient_people=people)
    assert ents["person_name"] == "Priya Kumar"
    assert ents["matched_person_ids"] == [10]


def test_nonexistent_familiar_person_marked_not_found():
    people = [_person(10, "Priya Kumar", "Daughter")]
    ents = extract_entities(normalize_text("Who is Marcus?"), "FAMILY", patient_people=people)
    assert ents["person_name"] == "Marcus"
    assert ents["person_found"] is False
    assert "matched_person_ids" not in ents


def test_relationship_entity_extracted():
    people = [_person(10, "Priya Kumar", "Daughter")]
    ents = extract_entities(normalize_text("Tell me about my daughter"), "FAMILY", patient_people=people)
    assert ents["relationship"] == "daughter"
    assert "person_name" not in ents


def test_multiple_names_and_patient_isolation():
    patient_a_people = [_person(1, "Priya Kumar", "Daughter"), _person(2, "Arun Kumar", "Son")]
    patient_b_people = [_person(3, "Anita Vance", "Daughter")]

    ents_a = extract_entities(normalize_text("Tell me about Priya and Arun"), "FAMILY", patient_people=patient_a_people)
    assert ents_a["matched_person_ids"] == [1, 2]

    # Patient A's query mentioning Patient B's family member must NOT match against Patient B
    ents_isolated = extract_entities(normalize_text("Who is Anita?"), "FAMILY", patient_people=patient_a_people)
    assert ents_isolated.get("person_found") is False
    assert "matched_person_ids" not in ents_isolated

    # Whereas Patient B matches Anita
    ents_b = extract_entities(normalize_text("Who is Anita?"), "FAMILY", patient_people=patient_b_people)
    assert ents_b["matched_person_ids"] == [3]


def test_reminder_meal_and_time_entities():
    med_ents = extract_entities(normalize_text("When is my next tablet today?"), "MEDICATION")
    assert med_ents["reminder_type"] == "medication"
    assert med_ents["time_ref"] == "today"

    meal_ents = extract_entities(normalize_text("Is it time for breakfast right now?"), "MEAL")
    assert meal_ents["reminder_type"] == "meal"
    assert meal_ents["meal_period"] == "breakfast"
    assert meal_ents["time_ref"] == "now"

    time_ents = extract_entities(normalize_text("What time is it?"), "TIME")
    assert time_ents == {}

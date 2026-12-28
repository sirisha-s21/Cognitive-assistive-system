"""Tests for voice text preprocessing and dataset integrity (Phase 2)."""
import pytest

from app.ml.voice.dataset import (
    DATA_DIR,
    DEFAULT_INTENTS_PATH,
    SUPPORTED_INTENTS,
    check_split_leakage,
    load_csv_split,
    load_raw_dataset,
    stratified_group_split,
    validate_dataset,
)
from app.ml.voice.preprocessing import (
    MAX_TRANSCRIPT_LENGTH,
    is_meaningful_input,
    normalize_text,
)


def test_empty_and_whitespace_inputs():
    assert normalize_text("") == ""
    assert normalize_text("   \t\n  ") == ""
    assert normalize_text(None) == ""
    assert is_meaningful_input("") is False
    assert is_meaningful_input(normalize_text("...!!!???")) is False


def test_invalid_input_type_raises():
    with pytest.raises(TypeError):
        normalize_text(12345)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        normalize_text(["hello"])  # type: ignore[arg-type]


def test_mixed_case_punctuation_and_multiple_spaces():
    res = normalize_text("  What   TIME   is it?!...  ")
    assert res == "what time is it"


def test_negation_and_contractions_preserved():
    assert normalize_text("I'm NOT safe right now!") == "i am not safe right now"
    assert normalize_text("Don't call emergency, I'm fine.") == "do not call emergency i am fine"
    assert normalize_text("I can't find my medicine") == "i cannot find my medicine"
    assert normalize_text("What's my next activity?") == "what is my next activity"


def test_asr_fillers_and_excessive_length_handled():
    assert normalize_text("Um, uh, what time is it?") == "what time is it"
    long_text = "time " * 300
    norm = normalize_text(long_text)
    assert len(norm) <= MAX_TRANSCRIPT_LENGTH
    assert is_meaningful_input(norm) is True


def test_dataset_validation_and_leakage_checks():
    _, samples = load_raw_dataset(DEFAULT_INTENTS_PATH)
    report = validate_dataset(samples)
    assert report["valid"] is True
    assert report["total_samples"] >= 450
    for intent in SUPPORTED_INTENTS:
        assert report["class_distribution"][intent] >= 40

    # Reproducibility check across two calls
    tr1, va1, te1 = stratified_group_split(samples, seed=42)
    tr2, va2, te2 = stratified_group_split(samples, seed=42)
    assert [r["sample_id"] for r in tr1] == [r["sample_id"] for r in tr2]
    assert [r["sample_id"] for r in va1] == [r["sample_id"] for r in va2]
    assert [r["sample_id"] for r in te1] == [r["sample_id"] for r in te2]

    leakage = check_split_leakage(tr1, va1, te1)
    assert leakage["has_hard_leakage"] is False
    assert leakage["group_overlap_train_test"] == 0
    assert leakage["normalized_overlap_train_test"] == 0


def test_dataset_validator_catches_duplicates_and_bad_labels():
    bad_samples = [
        {"sample_id": "1", "text": "What time is it", "intent": "TIME", "source": "s", "group_id": "g1"},
        {"sample_id": "2", "text": "What time is it", "intent": "TIME", "source": "s", "group_id": "g2"},
        {"sample_id": "3", "text": "What time is it?", "intent": "MEDICATION", "source": "s", "group_id": "g3"},
        {"sample_id": "4", "text": "Bad label", "intent": "NON_EXISTENT", "source": "s", "group_id": "g4"},
    ]
    rep = validate_dataset(bad_samples, min_per_class=1)
    assert rep["valid"] is False
    assert rep["contradictory_label_groups"] == 1
    assert any("Exact duplicate" in e for e in rep["errors"])
    assert any("unsupported intent" in e for e in rep["errors"])


def test_saved_csv_splits_match_no_overlap():
    tr = load_csv_split(DATA_DIR / "train.csv")
    va = load_csv_split(DATA_DIR / "validation.csv")
    te = load_csv_split(DATA_DIR / "test.csv")
    assert len(tr) > len(va) and len(tr) > len(te)
    leakage = check_split_leakage(tr, va, te)
    assert leakage["has_hard_leakage"] is False

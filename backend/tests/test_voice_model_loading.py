"""Phase 2.1 tests for model_registry loading, failure modes, path safety, and concurrency."""
import concurrent.futures
import json
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from app.ml.voice.model_registry import (
    ACTIVE_METADATA_FILENAME,
    ACTIVE_MODEL_FILENAME,
    DEFAULT_ARTIFACTS_DIR,
    clear_model_cache,
    load_active_model,
)
from app.ml.voice.predictor import VoiceIntentPredictor


def _copy_valid_artifacts(dst: Path):
    shutil.copy2(DEFAULT_ARTIFACTS_DIR / ACTIVE_MODEL_FILENAME, dst / ACTIVE_MODEL_FILENAME)
    shutil.copy2(DEFAULT_ARTIFACTS_DIR / ACTIVE_METADATA_FILENAME, dst / ACTIVE_METADATA_FILENAME)


def test_missing_model_and_missing_manifest_and_empty_dir():
    clear_model_cache()
    tmp = Path(tempfile.mkdtemp(prefix="p21_empty_"))
    try:
        # Empty directory
        pipe, meta, err = load_active_model(artifact_dir=str(tmp), force_reload=True)
        assert pipe is None and meta is None and "not found" in err.lower()

        # Model exists, manifest missing
        shutil.copy2(DEFAULT_ARTIFACTS_DIR / ACTIVE_MODEL_FILENAME, tmp / ACTIVE_MODEL_FILENAME)
        pipe2, meta2, err2 = load_active_model(artifact_dir=str(tmp), force_reload=True)
        assert pipe2 is None and meta2 is None and "metadata file not found" in err2.lower()

        # Manifest exists, model missing
        (tmp / ACTIVE_MODEL_FILENAME).unlink()
        shutil.copy2(DEFAULT_ARTIFACTS_DIR / ACTIVE_METADATA_FILENAME, tmp / ACTIVE_METADATA_FILENAME)
        pipe3, meta3, err3 = load_active_model(artifact_dir=str(tmp), force_reload=True)
        assert pipe3 is None and meta3 is None and "model artifact not found" in err3.lower()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        clear_model_cache()


def test_wrong_checksum_and_corrupted_joblib():
    clear_model_cache()
    tmp = Path(tempfile.mkdtemp(prefix="p21_corrupt_"))
    try:
        _copy_valid_artifacts(tmp)

        # Tampered checksum
        meta = json.loads((tmp / ACTIVE_METADATA_FILENAME).read_text(encoding="utf-8"))
        meta["artifact_sha256"] = "f" * 64
        (tmp / ACTIVE_METADATA_FILENAME).write_text(json.dumps(meta), encoding="utf-8")
        pipe, _, err = load_active_model(artifact_dir=str(tmp), force_reload=True)
        assert pipe is None and "checksum mismatch" in err.lower()

        # Corrupted joblib matching checksum -> safe deserialize failure
        (tmp / ACTIVE_MODEL_FILENAME).write_bytes(b"not-a-valid-joblib-pickle")
        from app.ml.voice.model_registry import compute_file_sha256
        meta["artifact_sha256"] = compute_file_sha256(tmp / ACTIVE_MODEL_FILENAME)
        (tmp / ACTIVE_METADATA_FILENAME).write_text(json.dumps(meta), encoding="utf-8")
        pipe2, _, err2 = load_active_model(artifact_dir=str(tmp), force_reload=True)
        assert pipe2 is None and "deserialize" in err2.lower()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        clear_model_cache()


def test_unsupported_model_version_and_incompatible_sklearn_version():
    clear_model_cache()
    tmp = Path(tempfile.mkdtemp(prefix="p21_ver_"))
    try:
        _copy_valid_artifacts(tmp)
        orig_meta = json.loads((tmp / ACTIVE_METADATA_FILENAME).read_text(encoding="utf-8"))

        # Unsupported model_version prefix
        bad_ver = dict(orig_meta, model_version="legacy-v0-unknown")
        (tmp / ACTIVE_METADATA_FILENAME).write_text(json.dumps(bad_ver), encoding="utf-8")
        pipe, _, err = load_active_model(artifact_dir=str(tmp), force_reload=True)
        assert pipe is None and "unsupported voice ml model version" in err.lower()

        # Unsupported schema version
        bad_schema = dict(orig_meta, model_schema_version="99.0")
        (tmp / ACTIVE_METADATA_FILENAME).write_text(json.dumps(bad_schema), encoding="utf-8")
        pipe_s, _, err_s = load_active_model(artifact_dir=str(tmp), force_reload=True)
        assert pipe_s is None and "schema version" in err_s.lower()

        # Incompatible scikit-learn major.minor version
        bad_sk = dict(orig_meta, sklearn_version="0.19.0")
        (tmp / ACTIVE_METADATA_FILENAME).write_text(json.dumps(bad_sk), encoding="utf-8")
        pipe_k, _, err_k = load_active_model(artifact_dir=str(tmp), force_reload=True)
        assert pipe_k is None and "incompatible scikit-learn" in err_k.lower()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        clear_model_cache()


def test_path_traversal_rejected_and_singleton_cache_and_concurrency():
    clear_model_cache()
    pipe, meta, err = load_active_model(artifact_dir="../../etc/passwd", force_reload=True)
    assert pipe is None and meta is None and "traversal" in err.lower()

    predictor = VoiceIntentPredictor()
    with patch("app.ml.voice.model_registry.joblib.load", wraps=__import__("joblib").load) as spy:
        queries = [
            "What time is it?",
            "When should I take my tablets?",
            "Where am I?",
            "Tell me about my family",
            "When is dinner?",
            "What is my next activity?",
        ] * 4
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(predictor.predict, queries))
        assert spy.call_count == 1
        assert len(results) == len(queries)
        assert all(r.error is None and 0.0 <= r.confidence <= 1.0 for r in results)

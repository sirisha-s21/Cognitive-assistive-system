"""
Safe local model artifact registry with singleton caching and SHA-256 verification.

Security guarantees:
- Loads ONLY from a configured local trusted directory (rejects path traversal).
- Never accepts user-uploaded pickle/joblib files.
- Verifies artifact SHA-256 checksum recorded in metadata.json when present.
- Caches loaded model in-process so Flask does not reload artifacts per request.
- Handles missing or corrupted artifacts gracefully without crashing the API.
"""
import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import sklearn

logger = logging.getLogger(__name__)

DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ACTIVE_MODEL_FILENAME = "voice_intent_model.joblib"
ACTIVE_METADATA_FILENAME = "voice_intent_metadata.json"
SUPPORTED_SCHEMA_VERSIONS = {"1.0"}
SUPPORTED_MODEL_PREFIX = "voice-v1-"

_CACHE_LOCK = threading.Lock()
_CACHED_BUNDLE: Optional[Tuple[str, Any, Dict[str, Any]]] = None


def compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_safe_artifact_dir(artifact_dir: Optional[str] = None) -> Path:
    if not artifact_dir or not str(artifact_dir).strip():
        return DEFAULT_ARTIFACTS_DIR.resolve()
    raw = str(artifact_dir)
    if "\x00" in raw:
        raise ValueError("Invalid artifact directory path.")
    raw_parts = Path(raw).parts
    if ".." in raw_parts:
        raise ValueError("Path traversal segments ('..') are not allowed in artifact directory path.")
    candidate = Path(raw).resolve()
    if candidate.exists() and not candidate.is_dir():
        raise ValueError(f"Artifact path is not a directory: {candidate}")
    return candidate


def _major_minor(version_str: str) -> Optional[Tuple[str, str]]:
    parts = str(version_str or "").strip().split(".")
    if len(parts) < 2:
        return None
    return parts[0], parts[1]


def save_active_model(
    pipeline: Any,
    metadata: Dict[str, Any],
    artifact_dir: Optional[str] = None,
) -> Dict[str, str]:
    """Saves trained sklearn pipeline and its JSON metadata + SHA-256 checksum."""
    target_dir = _resolve_safe_artifact_dir(artifact_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    model_path = target_dir / ACTIVE_MODEL_FILENAME
    meta_path = target_dir / ACTIVE_METADATA_FILENAME

    joblib.dump(pipeline, model_path)
    checksum = compute_file_sha256(model_path)

    full_meta = dict(metadata)
    full_meta["artifact_filename"] = ACTIVE_MODEL_FILENAME
    full_meta["artifact_sha256"] = checksum
    full_meta["artifact_size_bytes"] = model_path.stat().st_size

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(full_meta, f, indent=2, sort_keys=True)

    # Invalidate cached model if saving into active directory
    clear_model_cache()

    return {
        "model_path": str(model_path),
        "metadata_path": str(meta_path),
        "artifact_sha256": checksum,
    }


def load_active_model(
    artifact_dir: Optional[str] = None,
    force_reload: bool = False,
) -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[str]]:
    """
    Loads the active voice intent model and metadata (cached per process).

    Returns (pipeline, metadata, error_message). On failure, returns (None, None, reason)
    so callers can degrade safely without exposing stack traces.
    """
    global _CACHED_BUNDLE

    try:
        target_dir = _resolve_safe_artifact_dir(artifact_dir)
    except ValueError as exc:
        return None, None, str(exc)

    cache_key = str(target_dir)

    with _CACHE_LOCK:
        if not force_reload and _CACHED_BUNDLE is not None and _CACHED_BUNDLE[0] == cache_key:
            return _CACHED_BUNDLE[1], _CACHED_BUNDLE[2], None

        model_path = target_dir / ACTIVE_MODEL_FILENAME
        meta_path = target_dir / ACTIVE_METADATA_FILENAME

        if not model_path.exists():
            msg = f"Voice ML model artifact not found in {target_dir}."
            logger.warning(msg)
            return None, None, msg

        if not meta_path.exists():
            msg = f"Voice ML metadata file not found in {target_dir}."
            logger.warning(msg)
            return None, None, msg

        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            if not isinstance(metadata, dict):
                return None, None, "Voice ML metadata is malformed."
        except Exception as exc:
            logger.warning("Failed to read voice ML metadata: %s", exc)
            return None, None, "Failed to read voice ML metadata."

        expected_sha = metadata.get("artifact_sha256")
        if expected_sha:
            try:
                actual_sha = compute_file_sha256(model_path)
            except Exception as exc:
                logger.warning("Failed to checksum voice ML artifact: %s", exc)
                return None, None, "Failed to verify voice ML artifact integrity."
            if actual_sha != expected_sha:
                msg = "Voice ML artifact checksum mismatch; refusing to load corrupted/untrusted file."
                logger.error(msg)
                return None, None, msg

        model_version = str(metadata.get("model_version", ""))
        if not model_version.startswith(SUPPORTED_MODEL_PREFIX):
            msg = f"Unsupported voice ML model version: {model_version or 'missing'}."
            logger.error(msg)
            return None, None, msg

        schema_ver = metadata.get("model_schema_version")
        if schema_ver is not None and str(schema_ver) not in SUPPORTED_SCHEMA_VERSIONS:
            msg = f"Unsupported voice ML model schema version: {schema_ver}."
            logger.error(msg)
            return None, None, msg

        saved_sklearn = metadata.get("sklearn_version")
        if saved_sklearn:
            saved_mm = _major_minor(saved_sklearn)
            runtime_mm = _major_minor(sklearn.__version__)
            if saved_mm and runtime_mm and saved_mm != runtime_mm:
                msg = (
                    f"Incompatible scikit-learn version: artifact built with {saved_sklearn}, "
                    f"runtime is {sklearn.__version__}."
                )
                logger.error(msg)
                return None, None, msg

        try:
            pipeline = joblib.load(model_path)
        except Exception as exc:
            logger.warning("Failed to load voice ML artifact: %s", exc)
            return None, None, "Failed to deserialize voice ML model artifact."

        if (
            not hasattr(pipeline, "predict")
            or not hasattr(pipeline, "predict_proba")
            or not hasattr(pipeline, "classes_")
            or len(getattr(pipeline, "classes_", [])) == 0
        ):
            return None, None, "Loaded artifact does not expose a compatible classifier interface."

        _CACHED_BUNDLE = (cache_key, pipeline, metadata)
        return pipeline, metadata, None


def clear_model_cache() -> None:
    """Clears the in-process cached model bundle (useful for tests/reloading)."""
    global _CACHED_BUNDLE
    with _CACHE_LOCK:
        _CACHED_BUNDLE = None

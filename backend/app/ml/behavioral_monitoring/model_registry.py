"""
Safe Local Artifact Registry for Per-Patient Isolation Forest Models (Phase 4).

Security guarantees:
- Loads/saves artifacts strictly inside the configured trusted local directory.
- Rejects path traversal attempts and patient_id mismatches.
- Verifies SHA-256 checksum, schema version, and scikit-learn major.minor compatibility.
- Degrades gracefully (returns None + error code) on missing/corrupted artifacts.
- Never accepts arbitrary paths from HTTP requests.
"""
import hashlib
import json
import os
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import joblib
import sklearn


SCHEMA_VERSION = "1.0"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_patient_paths(base_dir: str, patient_id: int) -> Tuple[str, str]:
    if isinstance(patient_id, bool) or not isinstance(patient_id, int) or patient_id < 1:
        raise ValueError("patient_id must be a positive integer.")
    root = os.path.abspath(base_dir)
    model_path = os.path.abspath(os.path.join(root, f"patient_{patient_id}_iforest.joblib"))
    manifest_path = os.path.abspath(os.path.join(root, f"patient_{patient_id}_manifest.json"))
    if os.path.commonpath([root, model_path]) != root or os.path.commonpath([root, manifest_path]) != root:
        raise ValueError("Unsafe artifact path detected.")
    return model_path, manifest_path


def save_patient_iforest_artifact(
    base_dir: str,
    patient_id: int,
    bundle: Dict[str, Any],
    baseline_window_start: Optional[str],
    baseline_window_end: Optional[str],
) -> Dict[str, Any]:
    os.makedirs(base_dir, exist_ok=True)
    model_path, manifest_path = _safe_patient_paths(base_dir, patient_id)
    joblib.dump(bundle, model_path)
    checksum = _sha256_file(model_path)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "patient_id": patient_id,
        "model_version": bundle.get("model_version", "behavioral_iforest_v1"),
        "sklearn_version": sklearn.__version__,
        "feature_names": bundle.get("feature_names", []),
        "train_rows_count": bundle.get("train_rows_count", 0),
        "baseline_window_start": baseline_window_start,
        "baseline_window_end": baseline_window_end,
        "saved_at": datetime.now().isoformat(),
        "artifact_sha256": checksum,
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


def load_patient_iforest_artifact(
    base_dir: str,
    patient_id: int,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Loads and validates a saved per-patient IsolationForest bundle.
    Returns `(bundle, None)` on success or `(None, error_code)` on any failure.
    """
    try:
        model_path, manifest_path = _safe_patient_paths(base_dir, patient_id)
    except ValueError:
        return None, "invalid_artifact_path"

    if not os.path.isfile(model_path) or not os.path.isfile(manifest_path):
        return None, "artifact_missing"

    try:
        with open(manifest_path, "r", encoding="utf-8") as fh:
            manifest = json.load(fh)
    except Exception:
        return None, "manifest_corrupted"

    if manifest.get("schema_version") != SCHEMA_VERSION:
        return None, "unsupported_schema_version"
    if manifest.get("patient_id") != patient_id:
        return None, "patient_id_mismatch"

    saved_sk = str(manifest.get("sklearn_version", "")).split(".")[:2]
    cur_sk = sklearn.__version__.split(".")[:2]
    if saved_sk != cur_sk:
        return None, "incompatible_sklearn_version"

    expected_hash = manifest.get("artifact_sha256")
    if not expected_hash or _sha256_file(model_path) != expected_hash:
        return None, "checksum_mismatch"

    try:
        bundle = joblib.load(model_path)
    except Exception:
        return None, "artifact_corrupted"

    if not isinstance(bundle, dict) or "model" not in bundle or "feature_names" not in bundle:
        return None, "invalid_bundle_structure"

    return bundle, None

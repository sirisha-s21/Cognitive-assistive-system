"""
Reproducible training, validation-based model selection, and threshold tuning
for the Phase 2 Voice Intent Classifier.

Usage (from project root):
    python -m backend.app.ml.voice.train
or (from backend/):
    python -m app.ml.voice.train

Methodology:
1. Validates `intents.json` and builds deterministic group-stratified splits
   (`train.csv`, `validation.csv`, `test.csv`).
2. Fits TF-IDF (word 1-2 n-grams + char_wb 3-5 n-grams) + classifiers strictly
   on training data inside scikit-learn Pipelines.
3. Tunes hyperparameters on the validation split ONLY.
4. Selects the final model on validation using Macro F1 + Emergency Recall +
   UNKNOWN Recall (never touching the held-out test set).
5. Selects the confidence threshold on validation data ONLY.
6. Saves the finalized artifact and metadata via `model_registry.save_active_model`.
"""
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import scipy
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

# Allow execution either as `python -m backend.app.ml.voice.train` or from backend/
_BACKEND_DIR = str(Path(__file__).resolve().parents[3])
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from app.ml.voice.dataset import (
    DATA_DIR,
    DEFAULT_INTENTS_PATH,
    SUPPORTED_INTENTS,
    build_and_save_splits,
    load_csv_split,
)
from app.ml.voice.model_registry import DEFAULT_ARTIFACTS_DIR, save_active_model
from app.ml.voice.predictor import predict_with_threshold
from app.ml.voice.preprocessing import normalize_text

RANDOM_SEED = 42
MODEL_VERSION_PREFIX = "voice-v1"


def build_feature_union() -> FeatureUnion:
    """Combines word n-grams and character-boundary n-grams (CPU-efficient sparse matrix)."""
    return FeatureUnion([
        (
            "word_tfidf",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=1,
                token_pattern=r"(?u)\b\w+\b",
            ),
        ),
        (
            "char_tfidf",
            TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                sublinear_tf=True,
                min_df=1,
            ),
        ),
    ])


def _score_validation(y_true: List[str], y_pred: List[str]) -> Dict[str, float]:
    macro_f1 = float(f1_score(y_true, y_pred, labels=SUPPORTED_INTENTS, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    per_class_rec = recall_score(y_true, y_pred, labels=SUPPORTED_INTENTS, average=None, zero_division=0)
    rec_map = dict(zip(SUPPORTED_INTENTS, [float(r) for r in per_class_rec]))
    emg_recall = rec_map["EMERGENCY"]
    unk_recall = rec_map["UNKNOWN"]
    # Documented composite selection score (validation only):
    # Balances overall class quality with emergency safety and out-of-scope rejection.
    selection_score = (0.50 * macro_f1) + (0.25 * emg_recall) + (0.25 * unk_recall)
    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "emergency_recall": round(emg_recall, 4),
        "unknown_recall": round(unk_recall, 4),
        "selection_score": round(selection_score, 4),
    }


def _tune_threshold(
    pipeline: Pipeline,
    x_val: List[str],
    y_val: List[str],
) -> Tuple[float, Dict[str, Any]]:
    """Selects confidence threshold strictly on the validation set."""
    candidates = [round(t, 2) for t in np.arange(0.25, 0.86, 0.05)]
    best_thresh = 0.45
    best_metrics: Dict[str, Any] = {}
    best_score = -1.0
    sweep = []

    for thr in candidates:
        preds = [r[0] for r in predict_with_threshold(pipeline, x_val, threshold=thr)]
        metrics = _score_validation(y_val, preds)
        sweep.append({"threshold": thr, **metrics})
        # Prefer higher threshold on exact ties for safer rejection
        if metrics["selection_score"] > best_score or (
            metrics["selection_score"] == best_score and thr > best_thresh
        ):
            best_score = metrics["selection_score"]
            best_thresh = thr
            best_metrics = metrics

    return best_thresh, {"best_threshold": best_thresh, "best_val_metrics": best_metrics, "sweep": sweep}


def train_and_select_models(
    artifact_dir: Path = DEFAULT_ARTIFACTS_DIR,
    seed: int = RANDOM_SEED,
    rebuild_splits: bool = True,
) -> Dict[str, Any]:
    """Trains LR, calibrated LinearSVC, and MultinomialNB; selects best model via validation only."""
    if rebuild_splits or not (DATA_DIR / "train.csv").exists():
        manifest = build_and_save_splits(DEFAULT_INTENTS_PATH, DATA_DIR, seed=seed)
    else:
        with open(DATA_DIR / "split_manifest.json", "r", encoding="utf-8") as f:
            manifest = json.load(f)

    train_rows = load_csv_split(DATA_DIR / "train.csv")
    val_rows = load_csv_split(DATA_DIR / "validation.csv")

    x_train = [normalize_text(r["text"]) for r in train_rows]
    y_train = [r["intent"] for r in train_rows]
    x_val = [normalize_text(r["text"]) for r in val_rows]
    y_val = [r["intent"] for r in val_rows]

    candidate_results: Dict[str, Any] = {}
    best_pipelines: Dict[str, Pipeline] = {}

    # --- Model B: TF-IDF + Logistic Regression ---
    lr_best_val = None
    lr_best_pipe = None
    lr_best_c = None
    lr_train_time = 0.0
    for c_val in [0.5, 1.0, 2.0, 5.0]:
        pipe = Pipeline([
            ("features", build_feature_union()),
            (
                "clf",
                LogisticRegression(
                    C=c_val,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ])
        t0 = time.perf_counter()
        pipe.fit(x_train, y_train)
        elapsed = time.perf_counter() - t0
        preds = pipe.predict(x_val).tolist()
        metrics = _score_validation(y_val, preds)
        if lr_best_val is None or metrics["selection_score"] > lr_best_val["selection_score"]:
            lr_best_val = metrics
            lr_best_pipe = pipe
            lr_best_c = c_val
            lr_train_time = elapsed

    thr_lr, sweep_lr = _tune_threshold(lr_best_pipe, x_val, y_val)
    candidate_results["logistic_regression"] = {
        "hyperparameters": {"C": lr_best_c, "max_iter": 2000, "class_weight": "balanced"},
        "train_time_seconds": round(lr_train_time, 4),
        "val_metrics_raw": lr_best_val,
        "confidence_threshold": thr_lr,
        "val_metrics_thresholded": sweep_lr["best_val_metrics"],
        "threshold_sweep": sweep_lr["sweep"],
    }
    best_pipelines["logistic_regression"] = lr_best_pipe

    # --- Model C: TF-IDF + Calibrated Linear SVM ---
    svm_best_val = None
    svm_best_pipe = None
    svm_best_c = None
    svm_train_time = 0.0
    for c_val in [0.25, 0.5, 1.0, 2.0]:
        base_svc = LinearSVC(C=c_val, class_weight="balanced", random_state=seed)
        pipe = Pipeline([
            ("features", build_feature_union()),
            (
                "clf",
                CalibratedClassifierCV(
                    estimator=base_svc,
                    cv=5,
                    method="sigmoid",
                ),
            ),
        ])
        t0 = time.perf_counter()
        pipe.fit(x_train, y_train)
        elapsed = time.perf_counter() - t0
        preds = pipe.predict(x_val).tolist()
        metrics = _score_validation(y_val, preds)
        if svm_best_val is None or metrics["selection_score"] > svm_best_val["selection_score"]:
            svm_best_val = metrics
            svm_best_pipe = pipe
            svm_best_c = c_val
            svm_train_time = elapsed

    thr_svm, sweep_svm = _tune_threshold(svm_best_pipe, x_val, y_val)
    candidate_results["linear_svm"] = {
        "hyperparameters": {"C": svm_best_c, "calibration": "sigmoid_cv5", "class_weight": "balanced"},
        "train_time_seconds": round(svm_train_time, 4),
        "val_metrics_raw": svm_best_val,
        "confidence_threshold": thr_svm,
        "val_metrics_thresholded": sweep_svm["best_val_metrics"],
        "threshold_sweep": sweep_svm["sweep"],
    }
    best_pipelines["linear_svm"] = svm_best_pipe

    # --- Optional Model D: TF-IDF + Multinomial Naive Bayes ---
    nb_best_val = None
    nb_best_pipe = None
    nb_best_alpha = None
    nb_train_time = 0.0
    for alpha in [0.1, 0.5, 1.0]:
        pipe = Pipeline([
            ("features", build_feature_union()),
            ("clf", MultinomialNB(alpha=alpha)),
        ])
        t0 = time.perf_counter()
        pipe.fit(x_train, y_train)
        elapsed = time.perf_counter() - t0
        preds = pipe.predict(x_val).tolist()
        metrics = _score_validation(y_val, preds)
        if nb_best_val is None or metrics["selection_score"] > nb_best_val["selection_score"]:
            nb_best_val = metrics
            nb_best_pipe = pipe
            nb_best_alpha = alpha
            nb_train_time = elapsed

    thr_nb, sweep_nb = _tune_threshold(nb_best_pipe, x_val, y_val)
    candidate_results["multinomial_nb"] = {
        "hyperparameters": {"alpha": nb_best_alpha},
        "train_time_seconds": round(nb_train_time, 4),
        "val_metrics_raw": nb_best_val,
        "confidence_threshold": thr_nb,
        "val_metrics_thresholded": sweep_nb["best_val_metrics"],
        "threshold_sweep": sweep_nb["sweep"],
    }
    best_pipelines["multinomial_nb"] = nb_best_pipe

    # --- Model Selection strictly on validation thresholded selection_score ---
    # Restrict primary selection to required LR and Linear SVM (tie-break: higher macro_f1, faster train)
    primary_candidates = ["logistic_regression", "linear_svm"]
    selected_name = max(
        primary_candidates,
        key=lambda name: (
            candidate_results[name]["val_metrics_thresholded"]["selection_score"],
            candidate_results[name]["val_metrics_thresholded"]["macro_f1"],
            -candidate_results[name]["train_time_seconds"],
        ),
    )

    selected_pipe = best_pipelines[selected_name]
    selected_info = candidate_results[selected_name]
    model_version = f"{MODEL_VERSION_PREFIX}-{selected_name}"

    metadata = {
        "model_schema_version": "1.0",
        "model_version": model_version,
        "selected_model": selected_name,
        "algorithm": selected_name,
        "feature_config": {
            "word_tfidf": {"analyzer": "word", "ngram_range": [1, 2], "sublinear_tf": True, "min_df": 1},
            "char_tfidf": {"analyzer": "char_wb", "ngram_range": [3, 5], "sublinear_tf": True, "min_df": 1},
        },
        "classes": list(selected_pipe.classes_),
        "confidence_threshold": selected_info["confidence_threshold"],
        "min_margin": 0.0,
        "hyperparameters": selected_info["hyperparameters"],
        "selection_criterion": "0.50 * macro_f1 + 0.25 * emergency_recall + 0.25 * unknown_recall (validation split only)",
        "validation_metrics_raw": selected_info["val_metrics_raw"],
        "validation_metrics_thresholded": selected_info["val_metrics_thresholded"],
        "train_time_seconds": selected_info["train_time_seconds"],
        "dataset_name": manifest["dataset_name"],
        "dataset_version": manifest["dataset_version"],
        "dataset_sha256": manifest["dataset_sha256"],
        "dataset_provenance": manifest["provenance"],
        "split_counts": manifest["counts"],
        "random_seed": seed,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "joblib_version": joblib.__version__,
        "candidate_summary": {
            name: {
                "hyperparameters": info["hyperparameters"],
                "train_time_seconds": info["train_time_seconds"],
                "confidence_threshold": info["confidence_threshold"],
                "val_metrics_raw": info["val_metrics_raw"],
                "val_metrics_thresholded": info["val_metrics_thresholded"],
            }
            for name, info in candidate_results.items()
        },
    }

    saved_info = save_active_model(selected_pipe, metadata, artifact_dir=str(artifact_dir))

    # Persist all candidate pipelines alongside for reproducible evaluation (not loaded at runtime)
    for name, pipe in best_pipelines.items():
        joblib.dump(pipe, Path(artifact_dir) / f"candidate_{name}.joblib")

    with open(Path(artifact_dir) / "training_report.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "selected_model": selected_name,
                "model_version": model_version,
                "saved": saved_info,
                "candidates": candidate_results,
            },
            f,
            indent=2,
        )

    return {
        "selected_model": selected_name,
        "model_version": model_version,
        "confidence_threshold": selected_info["confidence_threshold"],
        "saved": saved_info,
        "candidates": {
            name: {
                "val_raw": info["val_metrics_raw"],
                "val_thresholded": info["val_metrics_thresholded"],
                "confidence_threshold": info["confidence_threshold"],
                "train_time_seconds": info["train_time_seconds"],
            }
            for name, info in candidate_results.items()
        },
    }


if __name__ == "__main__":
    summary = train_and_select_models()
    print(json.dumps(summary, indent=2))

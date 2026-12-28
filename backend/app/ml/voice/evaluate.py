"""
Reproducible held-out test-set evaluation for Phase 2 Voice Intent Classifiers.

Compares:
1. Original deterministic keyword baseline (verbatim rules from VoiceService)
2. TF-IDF + Logistic Regression (threshold selected on validation only)
3. TF-IDF + Calibrated Linear SVM (threshold selected on validation only)
4. Optional TF-IDF + Multinomial Naive Bayes

Exports real measured CSV/JSON reports and matplotlib figures to experiments/voice/.
NEVER tunes hyperparameters or thresholds on the held-out test set.
"""
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_BACKEND_DIR = _PROJECT_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.ml.voice.dataset import DATA_DIR, SUPPORTED_INTENTS, load_csv_split
from app.ml.voice.model_registry import DEFAULT_ARTIFACTS_DIR
from app.ml.voice.predictor import predict_with_threshold
from app.ml.voice.preprocessing import normalize_text
from app.ml.voice.safety import evaluate_post_ml_safety, evaluate_pre_ml_safety


def classify_intent_keyword_baseline(transcript: str) -> str:
    """
    Verbatim copy of the pre-existing sequential substring keyword classifier
    from Phase 0/1 `backend/app/services/voice_service.py` (lines 19-122).
    Preserved unmodified for a fair baseline comparison.
    """
    if not transcript or not transcript.strip():
        return "UNKNOWN"
    query = transcript.strip().lower()

    if any(w in query for w in ["time", "clock", "hour"]):
        return "TIME"
    if any(w in query for w in ["family", "daughter", "son", "sister", "brother", "husband", "wife", "children", "who is", "where is sarah", "where is david", "where is ravi", "where is anita"]) or query.startswith("where is "):
        if not any(loc_term in query for loc_term in ["where am i", "where i am", "my home", "my address"]):
            return "FAMILY"
    if any(w in query for w in ["where am i", "address", "location", "home", "where i am", "my house"]):
        return "LOCATION"
    if any(w in query for w in ["medicine", "medication", "pill", "prescription", "drug"]):
        return "MEDICATION"
    if any(w in query for w in ["breakfast", "lunch", "dinner", "meal", "food", "eat"]):
        return "MEAL"
    if any(w in query for w in ["appointment", "doctor", "clinic", "visit", "physician"]):
        return "APPOINTMENT"
    if any(w in query for w in ["next activity", "do now", "what should i do", "my schedule", "what's next", "whats next"]):
        return "NEXT_ACTIVITY"
    if any(w in query for w in ["emergency", "sos", "call for help", "i need help", "call sarah", "call doctor", "danger", "scared", "call emergency", "help me"]):
        return "EMERGENCY"
    if any(w in query for w in ["help", "options", "what can you do", "commands"]):
        return "HELP"
    return "UNKNOWN"


def _multiclass_brier(y_true: List[str], proba: np.ndarray, classes: List[str]) -> float:
    class_to_idx = {c: i for i, c in enumerate(classes)}
    one_hot = np.zeros_like(proba)
    for row_idx, label in enumerate(y_true):
        one_hot[row_idx, class_to_idx[label]] = 1.0
    return float(np.mean(np.sum((proba - one_hot) ** 2, axis=1)))


def _measure_latency_ms(fn: Callable[[str], Any], texts: List[str], repeats: int = 10) -> Dict[str, float]:
    """Measures single-utterance inference latency in ms (excluding model loading & network/TTS)."""
    # Warm-up
    for t in texts[:5]:
        fn(t)
    samples_ms = []
    for _ in range(repeats):
        for t in texts:
            t0 = time.perf_counter()
            fn(t)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(samples_ms, dtype=float)
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "n_trials": int(len(arr)),
    }


def _compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    rejected_flags: Optional[List[bool]] = None,
) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_p = float(precision_score(y_true, y_pred, labels=SUPPORTED_INTENTS, average="macro", zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, labels=SUPPORTED_INTENTS, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, labels=SUPPORTED_INTENTS, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=SUPPORTED_INTENTS, average="weighted", zero_division=0))

    per_intent = {}
    rep = classification_report(y_true, y_pred, labels=SUPPORTED_INTENTS, output_dict=True, zero_division=0)
    for intent in SUPPORTED_INTENTS:
        per_intent[intent] = {
            "precision": round(float(rep[intent]["precision"]), 4),
            "recall": round(float(rep[intent]["recall"]), 4),
            "f1": round(float(rep[intent]["f1-score"]), 4),
            "support": int(rep[intent]["support"]),
        }

    # Safety & out-of-scope metrics
    emg_true_idx = [i for i, y in enumerate(y_true) if y == "EMERGENCY"]
    emg_fn = sum(1 for i in emg_true_idx if y_pred[i] != "EMERGENCY")
    help_true_idx = [i for i, y in enumerate(y_true) if y == "HELP"]
    help_as_emg = sum(1 for i in help_true_idx if y_pred[i] == "EMERGENCY")
    unk_true_idx = [i for i, y in enumerate(y_true) if y == "UNKNOWN"]
    unk_accepted_as_known = sum(1 for i in unk_true_idx if y_pred[i] != "UNKNOWN")

    # Known-intent subset accuracy (excluding true UNKNOWN)
    known_idx = [i for i, y in enumerate(y_true) if y != "UNKNOWN"]
    known_acc = sum(1 for i in known_idx if y_pred[i] == y_true[i]) / len(known_idx) if known_idx else 0.0

    # Coverage / selective accuracy when confidence rejection flags are present
    if rejected_flags is not None:
        accepted_idx = [i for i, rej in enumerate(rejected_flags) if not rej]
        coverage = len(accepted_idx) / len(y_true) if y_true else 0.0
        selective_acc = (
            sum(1 for i in accepted_idx if y_pred[i] == y_true[i]) / len(accepted_idx)
            if accepted_idx
            else 0.0
        )
        low_conf_reject_rate = sum(1 for r in rejected_flags if r) / len(rejected_flags) if rejected_flags else 0.0
    else:
        coverage = 1.0
        selective_acc = acc
        low_conf_reject_rate = 0.0

    cm = confusion_matrix(y_true, y_pred, labels=SUPPORTED_INTENTS).tolist()

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "known_intent_accuracy": round(float(known_acc), 4),
        "emergency_recall": per_intent["EMERGENCY"]["recall"],
        "emergency_precision": per_intent["EMERGENCY"]["precision"],
        "emergency_false_negatives": int(emg_fn),
        "emergency_support": len(emg_true_idx),
        "help_misclassified_as_emergency": int(help_as_emg),
        "help_support": len(help_true_idx),
        "unknown_recall": per_intent["UNKNOWN"]["recall"],
        "unknown_false_accepts": int(unk_accepted_as_known),
        "unknown_support": len(unk_true_idx),
        "coverage": round(float(coverage), 4),
        "selective_accuracy": round(float(selective_acc), 4),
        "low_confidence_rejection_rate": round(float(low_conf_reject_rate), 4),
        "per_intent": per_intent,
        "confusion_matrix": cm,
        "labels": SUPPORTED_INTENTS,
    }


def _plot_confusion_matrix(cm: List[List[int]], labels: List[str], title: str, out_path: Path) -> None:
    arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(arr, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Intent")
    ax.set_ylabel("True Intent")
    ax.set_title(title)

    thresh = arr.max() / 2.0 if arr.max() > 0 else 1.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            ax.text(
                j, i, str(arr[i, j]),
                ha="center", va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_model_comparison(summary_rows: List[Dict[str, Any]], out_path: Path) -> None:
    models = [r["display_name"] for r in summary_rows]
    metrics = [
        ("accuracy", "Accuracy"),
        ("macro_f1", "Macro F1"),
        ("emergency_recall", "Emergency Recall"),
        ("unknown_recall", "UNKNOWN Recall"),
    ]
    x = np.arange(len(models))
    width = 0.19

    fig, ax = plt.subplots(figsize=(9.5, 5))
    for idx, (key, label) in enumerate(metrics):
        vals = [r[key] for r in summary_rows]
        ax.bar(x + (idx - 1.5) * width, vals, width, label=label)

    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Score (0.0 – 1.0)")
    ax.set_title("Held-Out Test Set Comparison (Synthetic Development Dataset)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_per_intent_f1(selected_name: str, per_intent: Dict[str, Dict[str, Any]], baseline_per_intent: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    x = np.arange(len(SUPPORTED_INTENTS))
    width = 0.36
    base_vals = [baseline_per_intent[i]["f1"] for i in SUPPORTED_INTENTS]
    ml_vals = [per_intent[i]["f1"] for i in SUPPORTED_INTENTS]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, base_vals, width, label="Keyword Baseline")
    ax.bar(x + width / 2, ml_vals, width, label=f"Selected ML ({selected_name})")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(SUPPORTED_INTENTS, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("F1-Score")
    ax.set_title("Per-Intent F1-Score: Keyword Baseline vs Selected ML Model (Held-Out Test Set)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_latency(summary_rows: List[Dict[str, Any]], out_path: Path) -> None:
    models = [r["display_name"] for r in summary_rows]
    means = [r["latency_mean_ms"] for r in summary_rows]
    p95s = [r["latency_p95_ms"] for r in summary_rows]
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(x - width / 2, means, width, label="Mean (ms)")
    ax.bar(x + width / 2, p95s, width, label="P95 (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=9)
    ax.set_ylabel("Inference Latency (ms / utterance)")
    ax.set_title("Single-Utterance Classifier Latency (Excludes Network / DB / TTS)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_full_evaluation(
    artifact_dir: Path = DEFAULT_ARTIFACTS_DIR,
    output_root: Path = _PROJECT_ROOT / "experiments" / "voice",
) -> Dict[str, Any]:
    reports_dir = output_root / "reports"
    figures_dir = output_root / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    with open(artifact_dir / "voice_intent_metadata.json", "r", encoding="utf-8") as f:
        active_meta = json.load(f)
    with open(artifact_dir / "training_report.json", "r", encoding="utf-8") as f:
        train_report = json.load(f)
    with open(DATA_DIR / "split_manifest.json", "r", encoding="utf-8") as f:
        split_manifest = json.load(f)

    test_rows = load_csv_split(DATA_DIR / "test.csv")
    raw_texts = [r["text"] for r in test_rows]
    norm_texts = [normalize_text(r["text"]) for r in test_rows]
    y_true = [r["intent"] for r in test_rows]

    all_reports: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []

    # 1. Keyword baseline (verbatim pre-existing rules)
    kw_preds = [classify_intent_keyword_baseline(t) for t in raw_texts]
    kw_metrics = _compute_metrics(y_true, kw_preds)
    kw_latency = _measure_latency_ms(classify_intent_keyword_baseline, raw_texts, repeats=20)
    all_reports["keyword_baseline"] = {
        "display_name": "Keyword Baseline",
        "metrics": kw_metrics,
        "latency": kw_latency,
        "artifact_size_bytes": None,
        "brier_score": None,
    }
    summary_rows.append({
        "model": "keyword_baseline",
        "display_name": "Keyword Baseline",
        "accuracy": kw_metrics["accuracy"],
        "balanced_accuracy": kw_metrics["balanced_accuracy"],
        "macro_precision": kw_metrics["macro_precision"],
        "macro_recall": kw_metrics["macro_recall"],
        "macro_f1": kw_metrics["macro_f1"],
        "weighted_f1": kw_metrics["weighted_f1"],
        "emergency_recall": kw_metrics["emergency_recall"],
        "unknown_recall": kw_metrics["unknown_recall"],
        "coverage": kw_metrics["coverage"],
        "selective_accuracy": kw_metrics["selective_accuracy"],
        "latency_mean_ms": kw_latency["mean_ms"],
        "latency_median_ms": kw_latency["median_ms"],
        "latency_p95_ms": kw_latency["p95_ms"],
        "artifact_size_bytes": None,
        "brier_score": None,
    })

    # 2. Candidate ML models (with validation-selected confidence thresholds)
    display_map = {
        "logistic_regression": "Logistic Regression",
        "linear_svm": "Linear SVM (Cal.)",
        "multinomial_nb": "Multinomial NB",
    }
    for name in ("logistic_regression", "linear_svm", "multinomial_nb"):
        cand_path = artifact_dir / f"candidate_{name}.joblib"
        if not cand_path.exists():
            continue
        pipe = joblib.load(cand_path)
        thr = float(train_report["candidates"][name]["confidence_threshold"])
        preds_raw = pipe.predict(norm_texts).tolist()
        thr_out = predict_with_threshold(pipe, norm_texts, threshold=thr)
        preds_thr = [r[0] for r in thr_out]
        rejected = [r[4] for r in thr_out]
        proba = pipe.predict_proba(norm_texts)
        brier = _multiclass_brier(y_true, proba, list(pipe.classes_))

        # Measure full preprocess + predict_proba + threshold latency
        def _infer_one(text: str, _p=pipe, _thr=thr):
            nt = normalize_text(text)
            return predict_with_threshold(_p, [nt], threshold=_thr)[0]

        lat = _measure_latency_ms(_infer_one, raw_texts, repeats=10)
        size_bytes = cand_path.stat().st_size

        metrics_raw = _compute_metrics(y_true, preds_raw)
        metrics_thr = _compute_metrics(y_true, preds_thr, rejected_flags=rejected)

        all_reports[name] = {
            "display_name": display_map[name],
            "confidence_threshold": thr,
            "metrics_raw": metrics_raw,
            "metrics": metrics_thr,
            "latency": lat,
            "artifact_size_bytes": size_bytes,
            "brier_score": round(brier, 4),
        }
        summary_rows.append({
            "model": name,
            "display_name": display_map[name],
            "accuracy": metrics_thr["accuracy"],
            "balanced_accuracy": metrics_thr["balanced_accuracy"],
            "macro_precision": metrics_thr["macro_precision"],
            "macro_recall": metrics_thr["macro_recall"],
            "macro_f1": metrics_thr["macro_f1"],
            "weighted_f1": metrics_thr["weighted_f1"],
            "emergency_recall": metrics_thr["emergency_recall"],
            "unknown_recall": metrics_thr["unknown_recall"],
            "coverage": metrics_thr["coverage"],
            "selective_accuracy": metrics_thr["selective_accuracy"],
            "latency_mean_ms": lat["mean_ms"],
            "latency_median_ms": lat["median_ms"],
            "latency_p95_ms": lat["p95_ms"],
            "artifact_size_bytes": size_bytes,
            "brier_score": round(brier, 4),
        })

    selected_name = active_meta["selected_model"]
    selected_pipe = joblib.load(artifact_dir / "voice_intent_model.joblib")
    selected_thr = float(active_meta["confidence_threshold"])

    # 3. Also evaluate full ML + deterministic safety layer on held-out test set
    def _predict_with_safety(text: str) -> str:
        nt = normalize_text(text)
        pre = evaluate_pre_ml_safety(nt)
        if pre.override_intent is not None:
            return pre.override_intent
        intent, _, conf, _, _ = predict_with_threshold(selected_pipe, [nt], threshold=selected_thr)[0]
        post = evaluate_post_ml_safety(intent, conf, nt)
        return post.override_intent if post.override_intent is not None else intent

    safety_preds = [_predict_with_safety(t) for t in raw_texts]
    safety_metrics = _compute_metrics(y_true, safety_preds)
    all_reports["selected_ml_with_safety_layer"] = {
        "display_name": f"{display_map[selected_name]} + Safety Layer",
        "metrics": safety_metrics,
    }

    # Export CSV: model_comparison.csv
    comp_fields = list(summary_rows[0].keys())
    with open(reports_dir / "model_comparison.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=comp_fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    # Export CSV: per_intent_metrics.csv
    pi_rows = []
    for model_key in all_reports:
        if "metrics" not in all_reports[model_key]:
            continue
        for intent, vals in all_reports[model_key]["metrics"]["per_intent"].items():
            pi_rows.append({"model": model_key, "intent": intent, **vals})
    with open(reports_dir / "per_intent_metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "intent", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(pi_rows)

    # Export JSON: classification_report.json & experiment_metadata.json
    with open(reports_dir / "classification_report.json", "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2)

    exp_meta = {
        "selected_model": selected_name,
        "model_version": active_meta["model_version"],
        "confidence_threshold": selected_thr,
        "dataset_version": split_manifest["dataset_version"],
        "dataset_sha256": split_manifest["dataset_sha256"],
        "dataset_provenance": split_manifest["provenance"],
        "split_counts": split_manifest["counts"],
        "note": "Offline evaluation on synthetic manually authored development dataset; does NOT represent real patient speech or clinical accuracy.",
        "environment": {
            "python_version": platform.python_version(),
            "sklearn_version": sklearn.__version__,
            "platform": platform.platform(),
        },
        "latency_scope": "Single-utterance preprocessing + feature extraction + classifier predict_proba + threshold check; excludes model load, network, DB, and browser STT/TTS.",
    }
    with open(reports_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(exp_meta, f, indent=2)

    # Generate figures strictly from measured results
    _plot_model_comparison(summary_rows, figures_dir / "model_comparison.png")
    _plot_confusion_matrix(
        all_reports[selected_name]["metrics"]["confusion_matrix"],
        SUPPORTED_INTENTS,
        f"Confusion Matrix — {display_map[selected_name]} (Held-Out Test Set, n={len(y_true)})",
        figures_dir / "confusion_matrix.png",
    )
    _plot_per_intent_f1(
        display_map[selected_name],
        all_reports[selected_name]["metrics"]["per_intent"],
        all_reports["keyword_baseline"]["metrics"]["per_intent"],
        figures_dir / "per_intent_f1.png",
    )
    _plot_latency(summary_rows, figures_dir / "inference_latency.png")

    return {
        "selected_model": selected_name,
        "confidence_threshold": selected_thr,
        "summary_rows": summary_rows,
        "selected_with_safety": {
            "accuracy": safety_metrics["accuracy"],
            "macro_f1": safety_metrics["macro_f1"],
            "emergency_recall": safety_metrics["emergency_recall"],
            "help_misclassified_as_emergency": safety_metrics["help_misclassified_as_emergency"],
            "unknown_recall": safety_metrics["unknown_recall"],
        },
    }


if __name__ == "__main__":
    print(json.dumps(run_full_evaluation(), indent=2))

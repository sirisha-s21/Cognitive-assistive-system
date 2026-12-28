"""
Runtime voice intent predictor wrapping a loaded scikit-learn Pipeline.

Applies:
- Consistent preprocessing (`normalize_text`).
- Probability extraction (`predict_proba`).
- Configurable confidence threshold & optional top-2 probability margin rejection.
- Safe handling for empty/meaningless inputs and missing artifacts.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from app.ml.voice.model_registry import load_active_model
from app.ml.voice.preprocessing import is_meaningful_input, normalize_text


@dataclass
class IntentPrediction:
    intent: str
    raw_intent: str
    confidence: float
    margin: float
    rejected_low_confidence: bool
    model_version: str
    engine: str
    fallback_used: bool = False
    top_k: List[Dict[str, Any]] = field(default_factory=list)
    error: Optional[str] = None


def predict_with_threshold(
    pipeline: Any,
    normalized_texts: List[str],
    threshold: float = 0.0,
    min_margin: float = 0.0,
) -> List[Tuple[str, str, float, float, bool]]:
    """
    Runs batch prediction and returns list of tuples:
    (final_intent, raw_intent, top1_prob, margin_top1_minus_top2, rejected).
    """
    if not normalized_texts:
        return []

    classes = list(pipeline.classes_)
    proba_matrix = pipeline.predict_proba(normalized_texts)
    results = []
    for probs in proba_matrix:
        order = np.argsort(probs)[::-1]
        top1_idx = int(order[0])
        top1_prob = float(probs[top1_idx])
        top2_prob = float(probs[int(order[1])]) if len(order) > 1 else 0.0
        margin = max(0.0, top1_prob - top2_prob)
        raw_intent = str(classes[top1_idx])

        rejected = False
        final_intent = raw_intent
        if raw_intent != "UNKNOWN":
            if top1_prob < threshold or (min_margin > 0.0 and margin < min_margin):
                final_intent = "UNKNOWN"
                rejected = True
        results.append((final_intent, raw_intent, top1_prob, margin, rejected))
    return results


class VoiceIntentPredictor:
    """Reusable singleton-backed predictor for runtime Flask inference."""

    def __init__(
        self,
        artifact_dir: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        min_margin: float = 0.0,
    ):
        self.artifact_dir = artifact_dir
        self.override_threshold = confidence_threshold
        self.min_margin = min_margin

    def predict(self, transcript: str) -> IntentPrediction:
        """Predicts intent for a single raw transcript string."""
        normalized = normalize_text(transcript)
        if not is_meaningful_input(normalized):
            return IntentPrediction(
                intent="UNKNOWN",
                raw_intent="UNKNOWN",
                confidence=0.0,
                margin=0.0,
                rejected_low_confidence=False,
                model_version="none",
                engine="ml",
                fallback_used=False,
            )

        pipeline, metadata, error = load_active_model(artifact_dir=self.artifact_dir)
        if error or pipeline is None or metadata is None:
            return IntentPrediction(
                intent="UNKNOWN",
                raw_intent="UNKNOWN",
                confidence=0.0,
                margin=0.0,
                rejected_low_confidence=False,
                model_version="unavailable",
                engine="ml",
                fallback_used=True,
                error=error or "Model unavailable",
            )

        threshold = (
            float(self.override_threshold)
            if self.override_threshold is not None
            else float(metadata.get("confidence_threshold", 0.50))
        )
        margin_rule = (
            float(self.min_margin)
            if self.min_margin > 0.0
            else float(metadata.get("min_margin", 0.0))
        )
        model_version = str(metadata.get("model_version", "voice-v1"))

        classes = list(pipeline.classes_)
        try:
            probs = pipeline.predict_proba([normalized])[0]
        except Exception:
            return IntentPrediction(
                intent="UNKNOWN",
                raw_intent="UNKNOWN",
                confidence=0.0,
                margin=0.0,
                rejected_low_confidence=False,
                model_version="unavailable",
                engine="ml",
                fallback_used=True,
                error="Voice ML inference failed safely.",
            )
        order = np.argsort(probs)[::-1]
        top_k = [
            {"intent": str(classes[int(i)]), "probability": round(float(probs[int(i)]), 4)}
            for i in order[:3]
        ]

        final_intent, raw_intent, top1_prob, margin, rejected = predict_with_threshold(
            pipeline, [normalized], threshold=threshold, min_margin=margin_rule
        )[0]

        return IntentPrediction(
            intent=final_intent,
            raw_intent=raw_intent,
            confidence=round(top1_prob, 4),
            margin=round(margin, 4),
            rejected_low_confidence=rejected,
            model_version=model_version,
            engine="ml",
            fallback_used=False,
            top_k=top_k,
        )

"""
Chronological Evaluation Helpers for Phase 4 Behavioral Deviation Monitoring.

Compares:
1. MAD-based personalized detector
2. Personalized Isolation Forest
3. Combined consensus (MAD OR IF / MAD AND IF reported explicitly)
Using identical chronological windows and separate ground-truth labels.
"""
from datetime import date, timedelta
from typing import Any, Dict, List, Optional

from app.ml.behavioral_monitoring.feature_preprocessor import split_chronological_windows
from app.ml.behavioral_monitoring.isolation_forest_detector import run_iforest_detector
from app.ml.behavioral_monitoring.mad_detector import run_mad_detector
from app.ml.behavioral_monitoring.monitoring_config import MonitoringConfig


def _safe_div(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den > 0 else None


def compute_classification_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, Any]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = (
        round(2 * precision * recall / (precision + recall), 4)
        if precision is not None and recall is not None and (precision + recall) > 0
        else (0.0 if (tp + fp + fn) > 0 else None)
    )
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)

    return {
        "n_evaluated": len(y_true),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "false_positive_rate": fpr,
        "false_negative_rate": fnr,
    }


def evaluate_patient_rolling_window(
    daily_records: List[Dict[str, Any]],
    ground_truth_by_date: Dict[str, int],
    baseline_days: int = 30,
    eval_window_days: int = 7,
    config: MonitoringConfig = MonitoringConfig(),
) -> Dict[str, Any]:
    """
    Runs chronological rolling evaluation on a single synthetic patient history
    starting at day index `baseline_days`. Ground-truth labels are NEVER passed
    into detectors.
    """
    ordered = sorted(daily_records, key=lambda r: r["date_str"])
    dates = [date.fromisoformat(r["date_str"]) for r in ordered]

    records_out: List[Dict[str, Any]] = []
    if len(ordered) <= baseline_days:
        return {"windows": records_out}

    eff_cfg = MonitoringConfig(
        min_history_days=config.min_history_days,
        preferred_history_days=config.preferred_history_days,
        baseline_window_days=baseline_days,
        recent_window_days=eval_window_days,
        min_persistence_days=config.min_persistence_days,
        iforest_n_estimators=config.iforest_n_estimators,
        iforest_random_state=config.iforest_random_state,
        iforest_score_quantile=config.iforest_score_quantile,
        iforest_min_flagged_days_ratio=config.iforest_min_flagged_days_ratio,
    )

    # Evaluate non-overlapping or daily-stepped causal windows after baseline_days
    for idx in range(baseline_days, len(ordered)):
        eval_end = dates[idx]
        eval_start = eval_end - timedelta(days=eval_window_days - 1)
        # Only pass history <= eval_end to enforce zero future leakage
        visible = ordered[: idx + 1]
        windows = split_chronological_windows(visible, eval_start, eval_end, eff_cfg)
        mad = run_mad_detector(windows, config=eff_cfg)
        ifo = run_iforest_detector(windows, config=eff_cfg)

        if mad["status"] != "evaluated" and ifo["status"] != "evaluated":
            continue

        # Window ground truth: 1 if >= 2 days in the recent eval window are true deviation days
        win_gt_days = sum(
            ground_truth_by_date.get(r["date_str"], 0)
            for r in windows.recent_rows
        )
        gt_label = 1 if win_gt_days >= config.min_persistence_days else 0

        mad_pred = 1 if mad.get("anomaly_detected") else 0
        ifo_pred = 1 if ifo.get("anomaly_detected") else 0
        # Combined consensus (OR favors recall; AND favors precision — evaluate AND as conservative alert)
        comb_or = 1 if (mad_pred == 1 or ifo_pred == 1) else 0
        comb_and = 1 if (mad_pred == 1 and ifo_pred == 1) else 0

        records_out.append({
            "date_str": eval_end.isoformat(),
            "y_true": gt_label,
            "mad_pred": mad_pred,
            "iforest_pred": ifo_pred,
            "combined_or_pred": comb_or,
            "combined_and_pred": comb_and,
            "mad_status": mad["status"],
            "iforest_status": ifo["status"],
        })

    return {"windows": records_out}

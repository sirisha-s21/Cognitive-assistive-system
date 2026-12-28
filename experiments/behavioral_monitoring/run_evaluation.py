"""
Phase 4 Reproducible Synthetic Cohort Evaluation & Benchmark Script.

Generates 10 synthetic patient scenarios (zero real patient data), keeps
ground-truth anomaly labels strictly separate from detector inputs, performs
chronological rolling evaluation comparing:
1. Personalized MAD detector
2. Personalized Isolation Forest detector
3. Combined Consensus — OR (higher recall)
4. Combined Consensus — AND (conservative alert)

Outputs written to `experiments/behavioral_monitoring/`:
- synthetic_cohort.csv
- evaluation_results.json
- method_comparison.csv
- performance_benchmarks.json
- evaluation_report.md
"""
import csv
import json
import os
import platform
import sys
import time
import tracemalloc
from datetime import date, timedelta
from statistics import mean
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure backend package is importable when executed from repository root
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.ml.behavioral_monitoring.evaluation import (
    compute_classification_metrics,
    evaluate_patient_rolling_window,
)
from app.ml.behavioral_monitoring.explanation_engine import generate_explanations
from app.ml.behavioral_monitoring.feature_preprocessor import split_chronological_windows
from app.ml.behavioral_monitoring.isolation_forest_detector import run_iforest_detector
from app.ml.behavioral_monitoring.mad_detector import run_mad_detector
from app.ml.behavioral_monitoring.monitoring_config import MonitoringConfig
from app.ml.behavioral_monitoring.severity_classifier import classify_severity

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def _make_day(
    pid: int,
    d: date,
    comp_rate: float,
    ack_rate: float,
    med_rate: float,
    meal_rate: float,
    snooze_freq: float,
    comp_delay_sec: float,
    act_count: float,
    act_dur_sec: float,
    has_data: bool = True,
) -> Dict[str, Any]:
    if not has_data:
        return {
            "patient_id": pid,
            "date_str": d.isoformat(),
            "reminder_completion_rate": None,
            "reminder_acknowledgement_rate": None,
            "medication_completion_rate": None,
            "meal_completion_rate": None,
            "snooze_frequency": None,
            "median_completion_delay_seconds": None,
            "completed_activity_count": 0,
            "median_activity_duration_seconds": None,
            "emergency_event_count": 0,
            "has_reminder_data": False,
            "has_activity_data": False,
            "has_any_observed_data": False,
        }
    return {
        "patient_id": pid,
        "date_str": d.isoformat(),
        "reminder_completion_rate": round(float(np.clip(comp_rate, 0.0, 1.0)), 4),
        "reminder_acknowledgement_rate": round(float(np.clip(ack_rate, 0.0, 1.0)), 4),
        "medication_completion_rate": round(float(np.clip(med_rate, 0.0, 1.0)), 4),
        "meal_completion_rate": round(float(np.clip(meal_rate, 0.0, 1.0)), 4),
        "snooze_frequency": round(max(0.0, float(snooze_freq)), 4),
        "median_completion_delay_seconds": round(max(0.0, float(comp_delay_sec)), 2),
        "completed_activity_count": int(max(0, round(act_count))),
        "median_activity_duration_seconds": round(max(10.0, float(act_dur_sec)), 2) if act_count >= 1 else None,
        "emergency_event_count": 0,
        "has_reminder_data": True,
        "has_activity_data": act_count >= 1,
        "has_any_observed_data": True,
    }


def generate_synthetic_cohort(seed: int = 42) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    start_date = date(2026, 10, 1)
    n_days = 55
    scenarios: List[Tuple[int, str, int]] = [
        (1, "stable_routine", n_days),
        (2, "natural_variation", n_days),
        (3, "gradual_delay_increase", n_days),
        (4, "sudden_completion_drop", n_days),
        (5, "increasing_snooze_frequency", n_days),
        (6, "decreasing_activity_participation", n_days),
        (7, "temporary_disruption_and_recovery", n_days),
        (8, "missing_and_incomplete_observations", n_days),
        (9, "insufficient_history", 5),
        (10, "multiple_simultaneous_deviations", n_days),
    ]

    cohort: List[Dict[str, Any]] = []
    for pid, name, length in scenarios:
        records: List[Dict[str, Any]] = []
        gt: Dict[str, int] = {}

        for i in range(length):
            d = start_date + timedelta(days=i)
            comp = 0.85 + rng.normal(0, 0.04)
            ack = 0.94 + rng.normal(0, 0.03)
            med = 0.92 + rng.normal(0, 0.05)
            meal = 0.84 + rng.normal(0, 0.06)
            snooze = 0.12 + abs(rng.normal(0, 0.05))
            delay = 420.0 + rng.normal(0, 60.0)
            act_cnt = 2.0 + rng.normal(0, 0.35)
            act_dur = 210.0 + rng.normal(0, 22.0)
            has_data = True
            is_anom = 0

            if name == "natural_variation":
                comp = 0.78 + rng.normal(0, 0.10)
                ack = 0.88 + rng.normal(0, 0.07)
                delay = 540.0 + rng.normal(0, 140.0)
                snooze = 0.22 + abs(rng.normal(0, 0.12))
            elif name == "gradual_delay_increase" and i >= 35:
                step = i - 34
                delay += 95.0 * step
                is_anom = 1 if step >= 5 else 0
            elif name == "sudden_completion_drop" and i >= 38:
                comp -= 0.42
                med -= 0.45
                ack -= 0.30
                is_anom = 1
            elif name == "increasing_snooze_frequency" and i >= 36:
                snooze += 0.65 + 0.04 * (i - 35)
                delay += 380.0
                is_anom = 1
            elif name == "decreasing_activity_participation" and i >= 37:
                act_cnt = 0.0
                act_dur = 0.0
                is_anom = 1
            elif name == "temporary_disruption_and_recovery":
                if 35 <= i <= 41:
                    comp -= 0.38
                    med -= 0.35
                    snooze += 0.50
                    is_anom = 1
            elif name == "missing_and_incomplete_observations":
                if i % 4 == 0:
                    has_data = False
                elif i >= 40:
                    comp -= 0.40
                    med -= 0.40
                    is_anom = 1
            elif name == "multiple_simultaneous_deviations" and i >= 36:
                comp -= 0.40
                ack -= 0.32
                med -= 0.42
                meal -= 0.38
                snooze += 0.62
                delay += 900.0
                act_cnt = 0.0
                is_anom = 1

            records.append(
                _make_day(pid, d, comp, ack, med, meal, snooze, delay, act_cnt, act_dur, has_data=has_data)
            )
            gt[d.isoformat()] = is_anom

        cohort.append({
            "patient_id": pid,
            "scenario": name,
            "records": records,
            "ground_truth": gt,
        })
    return cohort


def _first_detection_delay(windows: List[Dict[str, Any]], pred_key: str) -> Any:
    first_gt = next((i for i, w in enumerate(windows) if w["y_true"] == 1), None)
    if first_gt is None:
        return None
    for j in range(first_gt, len(windows)):
        if windows[j][pred_key] == 1:
            return j - first_gt
    return None


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    cohort = generate_synthetic_cohort(seed=42)
    cfg = MonitoringConfig(min_history_days=7, preferred_history_days=14, baseline_window_days=30, recent_window_days=7)

    # 1. Export synthetic_cohort.csv (explicitly tagged synthetic_ground_truth)
    cohort_csv = os.path.join(OUT_DIR, "synthetic_cohort.csv")
    fieldnames = [
        "patient_id", "scenario", "date_str",
        "reminder_completion_rate", "reminder_acknowledgement_rate",
        "medication_completion_rate", "meal_completion_rate",
        "snooze_frequency", "median_completion_delay_seconds",
        "completed_activity_count", "median_activity_duration_seconds",
        "has_any_observed_data", "synthetic_ground_truth_label",
    ]
    with open(cohort_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for pat in cohort:
            for rec in pat["records"]:
                w.writerow({
                    "patient_id": pat["patient_id"],
                    "scenario": pat["scenario"],
                    "date_str": rec["date_str"],
                    "reminder_completion_rate": rec["reminder_completion_rate"],
                    "reminder_acknowledgement_rate": rec["reminder_acknowledgement_rate"],
                    "medication_completion_rate": rec["medication_completion_rate"],
                    "meal_completion_rate": rec["meal_completion_rate"],
                    "snooze_frequency": rec["snooze_frequency"],
                    "median_completion_delay_seconds": rec["median_completion_delay_seconds"],
                    "completed_activity_count": rec["completed_activity_count"],
                    "median_activity_duration_seconds": rec["median_activity_duration_seconds"],
                    "has_any_observed_data": rec["has_any_observed_data"],
                    "synthetic_ground_truth_label": pat["ground_truth"][rec["date_str"]],
                })

    # 2. Chronological rolling evaluation + separate per-stage benchmark
    all_windows: List[Dict[str, Any]] = []
    per_scenario: List[Dict[str, Any]] = []
    delay_stats: Dict[str, List[int]] = {"mad_pred": [], "iforest_pred": [], "combined_or_pred": [], "combined_and_pred": []}

    insufficient_history_verified = False
    for pat in cohort:
        ev = evaluate_patient_rolling_window(
            pat["records"],
            pat["ground_truth"],
            baseline_days=30,
            eval_window_days=7,
            config=cfg,
        )
        ws = ev["windows"]
        if pat["scenario"] == "insufficient_history":
            insufficient_history_verified = (len(ws) == 0)
            per_scenario.append({
                "patient_id": pat["patient_id"],
                "scenario": pat["scenario"],
                "evaluated_windows": 0,
                "status": "insufficient_history_correctly_suppressed",
            })
            continue

        all_windows.extend(ws)
        for pk in delay_stats:
            dd = _first_detection_delay(ws, pk)
            if dd is not None:
                delay_stats[pk].append(dd)

        yt = [w["y_true"] for w in ws]
        per_scenario.append({
            "patient_id": pat["patient_id"],
            "scenario": pat["scenario"],
            "evaluated_windows": len(ws),
            "positive_windows": sum(yt),
            "mad": compute_classification_metrics(yt, [w["mad_pred"] for w in ws]),
            "isolation_forest": compute_classification_metrics(yt, [w["iforest_pred"] for w in ws]),
            "combined_or": compute_classification_metrics(yt, [w["combined_or_pred"] for w in ws]),
            "combined_and": compute_classification_metrics(yt, [w["combined_and_pred"] for w in ws]),
        })

    y_true = [w["y_true"] for w in all_windows]
    methods = {
        "MAD": ("mad_pred", [w["mad_pred"] for w in all_windows]),
        "IsolationForest": ("iforest_pred", [w["iforest_pred"] for w in all_windows]),
        "Combined_OR": ("combined_or_pred", [w["combined_or_pred"] for w in all_windows]),
        "Combined_AND": ("combined_and_pred", [w["combined_and_pred"] for w in all_windows]),
    }

    comparison_rows: List[Dict[str, Any]] = []
    for label, (pk, preds) in methods.items():
        m = compute_classification_metrics(y_true, preds)
        m["method"] = label
        m["mean_detection_delay_days"] = round(float(mean(delay_stats[pk])), 2) if delay_stats[pk] else None
        m["explainability"] = (
            "High (per-feature baseline delta & modified z-score)"
            if label == "MAD"
            else (
                "Moderate (multivariate decision score; no per-feature attribution alone)"
                if label == "IsolationForest"
                else "High (consensus paired with MAD deterministic explanations)"
            )
        )
        comparison_rows.append(m)

    # 3. Repeat-run determinism check
    run_a = evaluate_patient_rolling_window(cohort[9]["records"], cohort[9]["ground_truth"], 30, 7, cfg)["windows"]
    run_b = evaluate_patient_rolling_window(cohort[9]["records"], cohort[9]["ground_truth"], 30, 7, cfg)["windows"]
    deterministic_identical = (run_a == run_b)

    # 4. CPU & Memory Benchmark (5 repeats over 9 evaluable patients)
    stage_times: Dict[str, List[float]] = {
        "preprocessing": [], "mad": [], "iforest": [], "severity_and_explain": [], "total": []
    }
    tracemalloc.start()
    t_batch0 = time.perf_counter()
    for _ in range(5):
        for pat in cohort:
            if pat["scenario"] == "insufficient_history":
                continue
            eval_end = date.fromisoformat(pat["records"][-1]["date_str"])
            eval_start = eval_end - timedelta(days=6)
            t0 = time.perf_counter()
            wins = split_chronological_windows(pat["records"], eval_start, eval_end, cfg)
            t1 = time.perf_counter()
            mad_r = run_mad_detector(wins, cfg)
            t2 = time.perf_counter()
            ifo_r = run_iforest_detector(wins, cfg)
            t3 = time.perf_counter()
            sev_r = classify_severity(mad_r, ifo_r, "good", wins.baseline_observed_days, cfg)
            generate_explanations(mad_r, ifo_r, sev_r, {"quality_status": "good"}, "baseline", "recent")
            t4 = time.perf_counter()
            stage_times["preprocessing"].append((t1 - t0) * 1000.0)
            stage_times["mad"].append((t2 - t1) * 1000.0)
            stage_times["iforest"].append((t3 - t2) * 1000.0)
            stage_times["severity_and_explain"].append((t4 - t3) * 1000.0)
            stage_times["total"].append((t4 - t0) * 1000.0)
    total_batch_ms = (time.perf_counter() - t_batch0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    bench = {
        "hardware_environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "dataset": {
            "patients_total": len(cohort),
            "patients_evaluable": len(cohort) - 1,
            "days_per_patient": 55,
            "repeats": 5,
            "total_patient_runs": len(stage_times["total"]),
        },
        "total_batch_time_ms": round(total_batch_ms, 4),
        "peak_traced_memory_mb": round(peak_bytes / (1024 * 1024), 4),
        "mean_stage_ms": {k: round(float(np.mean(v)), 4) for k, v in stage_times.items()},
        "p95_stage_ms": {k: round(float(np.percentile(v, 95)), 4) for k, v in stage_times.items()},
        "deterministic_repeat_identical": deterministic_identical,
    }

    # 5. Write JSON / CSV / Markdown reports
    with open(os.path.join(OUT_DIR, "evaluation_results.json"), "w", encoding="utf-8") as fh:
        json.dump({
            "disclaimer": "Synthetic prototype evaluation only — NOT clinical validation or dementia diagnosis.",
            "seed": 42,
            "insufficient_history_suppressed": insufficient_history_verified,
            "deterministic_repeat_identical": deterministic_identical,
            "total_evaluated_windows": len(all_windows),
            "total_positive_windows": sum(y_true),
            "comparison": comparison_rows,
            "per_scenario": per_scenario,
        }, fh, indent=2)

    comp_csv = os.path.join(OUT_DIR, "method_comparison.csv")
    comp_fields = [
        "method", "n_evaluated", "tp", "fp", "tn", "fn",
        "precision", "recall", "f1_score",
        "false_positive_rate", "false_negative_rate",
        "mean_detection_delay_days", "explainability",
    ]
    with open(comp_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=comp_fields)
        w.writeheader()
        for row in comparison_rows:
            w.writerow(row)

    with open(os.path.join(OUT_DIR, "performance_benchmarks.json"), "w", encoding="utf-8") as fh:
        json.dump(bench, fh, indent=2)

    md_lines = [
        "# Phase 4 Synthetic Evaluation Report",
        "",
        "> **Research disclaimer**: Generated strictly from a seeded synthetic cohort (`seed=42`, 10 scenarios). Metrics are NOT clinical accuracy and do NOT validate dementia diagnosis or progression prediction.",
        "",
        "## Method Comparison (Chronological Rolling Windows, `n={}`)".format(len(all_windows)),
        "",
        "| Method | Precision | Recall | F1 | FPR | FNR | TP | FP | TN | FN | Mean Delay (days) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in comparison_rows:
        md_lines.append(
            f"| {r['method']} | {r['precision']} | {r['recall']} | {r['f1_score']} | "
            f"{r['false_positive_rate']} | {r['false_negative_rate']} | "
            f"{r['tp']} | {r['fp']} | {r['tn']} | {r['fn']} | {r['mean_detection_delay_days']} |"
        )
    md_lines.extend([
        "",
        "## Performance & Memory Benchmark",
        "",
        f"- Total batch time (45 runs): `{bench['total_batch_time_ms']} ms`",
        f"- Mean total per-patient monitoring latency: `{bench['mean_stage_ms']['total']} ms` (P95: `{bench['p95_stage_ms']['total']} ms`)",
        f"- MAD mean latency: `{bench['mean_stage_ms']['mad']} ms` | Isolation Forest mean latency: `{bench['mean_stage_ms']['iforest']} ms`",
        f"- Peak traced memory (`tracemalloc`): `{bench['peak_traced_memory_mb']} MB`",
        f"- Deterministic repeat-run identity: `{deterministic_identical}`",
        f"- Insufficient-history scenario suppressed cleanly: `{insufficient_history_verified}`",
    ])
    with open(os.path.join(OUT_DIR, "evaluation_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md_lines) + "\n")

    print(json.dumps({"comparison": comparison_rows, "benchmarks": bench}, indent=2))


if __name__ == "__main__":
    main()

"""
Phase 4.1 Independent Synthetic Validation & Sensitivity Analysis.

Strictly separates:
1. Calibration cohort (`seed=202`, 16 independent synthetic scenarios)
   -> Used ONLY for limited sensitivity analysis & configuration selection.
2. Independent final test cohort (`seed=303`, 16 disjoint synthetic scenarios)
   -> Evaluated ONCE using the frozen configuration (never tuned on test!).

Saves artifacts under `experiments/behavioral_monitoring/validation/`.
Zero real patient records are used anywhere.
"""
import csv
import json
import os
import platform
import sys
import tempfile
import time
import tracemalloc
from datetime import date, datetime, timedelta
from statistics import mean, median
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BACKEND_DIR = os.path.join(ROOT_DIR, "backend")
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from app.ml.behavioral_monitoring.evaluation import (
    compute_classification_metrics,
    evaluate_patient_rolling_window,
)
from app.ml.behavioral_monitoring.explanation_engine import generate_explanations
from app.ml.behavioral_monitoring.feature_preprocessor import (
    split_chronological_windows,
    transform_rows_to_matrix,
)
from app.ml.behavioral_monitoring.isolation_forest_detector import (
    fit_patient_iforest,
    run_iforest_detector,
)
from app.ml.behavioral_monitoring.mad_detector import run_mad_detector
from app.ml.behavioral_monitoring.monitoring_config import MonitoringConfig
from app.ml.behavioral_monitoring.severity_classifier import classify_severity

OUT_DIR = os.path.dirname(os.path.abspath(__file__))


def _make_day(
    pid: int,
    d: date,
    comp: float,
    ack: float,
    med: float,
    meal: float,
    snooze: float,
    delay: float,
    act_cnt: float,
    act_dur: float,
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
        "reminder_completion_rate": round(float(np.clip(comp, 0.0, 1.0)), 4),
        "reminder_acknowledgement_rate": round(float(np.clip(ack, 0.0, 1.0)), 4),
        "medication_completion_rate": round(float(np.clip(med, 0.0, 1.0)), 4),
        "meal_completion_rate": round(float(np.clip(meal, 0.0, 1.0)), 4),
        "snooze_frequency": round(max(0.0, float(snooze)), 4),
        "median_completion_delay_seconds": round(max(0.0, float(delay)), 2),
        "completed_activity_count": int(max(0, round(act_cnt))),
        "median_activity_duration_seconds": round(max(10.0, float(act_dur)), 2) if act_cnt >= 1 else None,
        "emergency_event_count": 0,
        "has_reminder_data": True,
        "has_activity_data": act_cnt >= 1,
        "has_any_observed_data": True,
    }


SCENARIO_SPECS: List[Tuple[str, int]] = [
    ("stable_high_adherence", 60),
    ("stable_low_baseline", 60),
    ("natural_variation_wide", 60),
    ("constant_zero_mad_stable", 60),
    ("constant_zero_mad_drop", 60),
    ("gradual_delay_increase", 60),
    ("gradual_completion_decline", 60),
    ("sudden_completion_drop", 60),
    ("increasing_snooze_frequency", 60),
    ("decreasing_activity_participation", 60),
    ("temporary_disruption_recovery", 60),
    ("missing_observations_stable", 60),
    ("missing_observations_with_drop", 60),
    ("multiple_simultaneous_deviations", 60),
    ("positive_improvement_no_alert", 60),
    ("insufficient_history", 5),
]


def generate_cohort(seed: int, pid_offset: int = 0) -> List[Dict[str, Any]]:
    rng = np.random.default_rng(seed)
    start_date = date(2026, 9, 1)
    cohort: List[Dict[str, Any]] = []

    for idx, (scenario, length) in enumerate(SCENARIO_SPECS):
        pid = pid_offset + idx + 1
        # Personalize baseline per patient
        base_comp = 0.62 if scenario == "stable_low_baseline" else float(rng.uniform(0.78, 0.92))
        base_ack = float(np.clip(base_comp + rng.uniform(0.05, 0.12), 0.70, 0.98))
        base_med = float(np.clip(base_comp + rng.uniform(0.03, 0.10), 0.68, 0.99))
        base_meal = float(np.clip(base_comp - rng.uniform(0.0, 0.06), 0.60, 0.96))
        base_snooze = float(rng.uniform(0.06, 0.22))
        base_delay = float(rng.uniform(280.0, 620.0))
        base_act = float(rng.choice([2.0, 3.0]))
        base_dur = float(rng.uniform(160.0, 260.0))

        records: List[Dict[str, Any]] = []
        gt: Dict[str, int] = {}

        for i in range(length):
            d = start_date + timedelta(days=i)
            comp = base_comp + rng.normal(0, 0.04)
            ack = base_ack + rng.normal(0, 0.03)
            med = base_med + rng.normal(0, 0.04)
            meal = base_meal + rng.normal(0, 0.05)
            snooze = base_snooze + abs(rng.normal(0, 0.04))
            delay = base_delay + rng.normal(0, 55.0)
            act = base_act + rng.normal(0, 0.30)
            dur = base_dur + rng.normal(0, 20.0)
            has_data = True
            is_anom = 0

            if scenario == "natural_variation_wide":
                comp = base_comp + rng.normal(0, 0.09)
                ack = base_ack + rng.normal(0, 0.06)
                delay = base_delay + rng.normal(0, 120.0)
                snooze = base_snooze + abs(rng.normal(0, 0.10))
            elif scenario == "constant_zero_mad_stable":
                comp, ack, med, meal = 0.85, 0.95, 1.0, 0.80
                snooze, delay, act, dur = 0.0, 300.0, 2.0, 180.0
            elif scenario == "constant_zero_mad_drop":
                comp, ack, med, meal = 0.85, 0.95, 1.0, 0.80
                snooze, delay, act, dur = 0.0, 300.0, 2.0, 180.0
                if i >= 40:
                    comp, med = 0.40, 0.45
                    is_anom = 1
            elif scenario == "gradual_delay_increase" and i >= 36:
                step = i - 35
                delay += 95.0 * step
                is_anom = 1 if step >= 4 else 0
            elif scenario == "gradual_completion_decline" and i >= 36:
                step = i - 35
                comp -= 0.055 * step
                med -= 0.05 * step
                is_anom = 1 if step >= 4 else 0
            elif scenario == "sudden_completion_drop" and i >= 40:
                comp -= 0.40
                med -= 0.42
                ack -= 0.28
                is_anom = 1
            elif scenario == "increasing_snooze_frequency" and i >= 39:
                snooze += 0.65 + 0.04 * (i - 38)
                delay += 350.0
                is_anom = 1
            elif scenario == "decreasing_activity_participation" and i >= 40:
                act = 0.0
                is_anom = 1
            elif scenario == "temporary_disruption_recovery" and 38 <= i <= 44:
                comp -= 0.38
                med -= 0.36
                snooze += 0.55
                is_anom = 1
            elif scenario == "missing_observations_stable":
                if i % 4 == 0:
                    has_data = False
            elif scenario == "missing_observations_with_drop":
                if i % 4 == 0:
                    has_data = False
                elif i >= 41:
                    comp -= 0.40
                    med -= 0.40
                    is_anom = 1
            elif scenario == "multiple_simultaneous_deviations" and i >= 39:
                comp -= 0.38
                ack -= 0.30
                med -= 0.42
                meal -= 0.35
                snooze += 0.65
                delay += 850.0
                act = 0.0
                is_anom = 1
            elif scenario == "positive_improvement_no_alert" and i >= 40:
                comp = 0.99
                ack = 1.0
                med = 1.0
                snooze = 0.0
                delay = 60.0
                act = base_act + 1.0

            records.append(_make_day(pid, d, comp, ack, med, meal, snooze, delay, act, dur, has_data=has_data))
            gt[d.isoformat()] = is_anom

        cohort.append({
            "patient_id": pid,
            "scenario": scenario,
            "has_episode": any(v == 1 for v in gt.values()),
            "records": records,
            "ground_truth": gt,
        })
    return cohort


def _export_cohort_csv(cohort: List[Dict[str, Any]], path: str) -> None:
    fields = [
        "patient_id", "scenario", "date_str",
        "reminder_completion_rate", "reminder_acknowledgement_rate",
        "medication_completion_rate", "meal_completion_rate",
        "snooze_frequency", "median_completion_delay_seconds",
        "completed_activity_count", "median_activity_duration_seconds",
        "has_any_observed_data", "synthetic_ground_truth_label",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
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


def _eval_cohort(cohort: List[Dict[str, Any]], cfg: MonitoringConfig):
    all_windows = []
    overlap_rows = []
    scenario_rows = []
    delays = {"mad_pred": [], "iforest_pred": [], "combined_or_pred": [], "combined_and_pred": []}
    episodes = {k: {"total": 0, "detected": 0, "missed": 0} for k in delays}
    false_alerts_per_30d = {k: [] for k in delays}
    recovery_detected = None

    for pat in cohort:
        if pat["scenario"] == "insufficient_history":
            ev = evaluate_patient_rolling_window(pat["records"], pat["ground_truth"], 30, 7, cfg)
            scenario_rows.append({
                "patient_id": pat["patient_id"],
                "scenario": pat["scenario"],
                "has_episode": False,
                "evaluated_windows": len(ev["windows"]),
                "mad_episode_detected": False,
                "iforest_episode_detected": False,
                "mad_fp_windows": 0,
                "iforest_fp_windows": 0,
                "mad_f1": None,
                "iforest_f1": None,
                "notes": "insufficient_history_suppressed" if len(ev["windows"]) == 0 else "unexpected_eval",
            })
            continue

        ev = evaluate_patient_rolling_window(pat["records"], pat["ground_truth"], 30, 7, cfg)
        ws = ev["windows"]
        for w in ws:
            w_copy = dict(w)
            w_copy["patient_id"] = pat["patient_id"]
            w_copy["scenario"] = pat["scenario"]
            w_copy["both_detect"] = int(w["mad_pred"] == 1 and w["iforest_pred"] == 1)
            w_copy["only_mad"] = int(w["mad_pred"] == 1 and w["iforest_pred"] == 0)
            w_copy["only_iforest"] = int(w["mad_pred"] == 0 and w["iforest_pred"] == 1)
            w_copy["neither"] = int(w["mad_pred"] == 0 and w["iforest_pred"] == 0)
            overlap_rows.append(w_copy)
        all_windows.extend(ws)

        yt = [w["y_true"] for w in ws]
        m_mad = compute_classification_metrics(yt, [w["mad_pred"] for w in ws])
        m_ifo = compute_classification_metrics(yt, [w["iforest_pred"] for w in ws])

        for pk in delays:
            fp_cnt = sum(1 for w in ws if w["y_true"] == 0 and w[pk] == 1)
            if not pat["has_episode"]:
                false_alerts_per_30d[pk].append(round(fp_cnt * (30.0 / max(1, len(ws))), 2))
            else:
                episodes[pk]["total"] += 1
                first_gt = next(i for i, w in enumerate(ws) if w["y_true"] == 1)
                det_idx = next((j for j in range(first_gt, len(ws)) if ws[j][pk] == 1), None)
                if det_idx is not None:
                    episodes[pk]["detected"] += 1
                    delays[pk].append(det_idx - first_gt)
                else:
                    episodes[pk]["missed"] += 1

        if pat["scenario"] == "temporary_disruption_recovery":
            # Check if final window (well after recovery day 44) returns to normal (mad_pred == 0)
            recovery_detected = {
                "mad_recovered_final_window": (ws[-1]["mad_pred"] == 0),
                "iforest_recovered_final_window": (ws[-1]["iforest_pred"] == 0),
                "final_window_date": ws[-1]["date_str"],
            }

        scenario_rows.append({
            "patient_id": pat["patient_id"],
            "scenario": pat["scenario"],
            "has_episode": pat["has_episode"],
            "evaluated_windows": len(ws),
            "positive_windows": sum(yt),
            "mad_episode_detected": any(w["mad_pred"] == 1 for w in ws if w["y_true"] == 1) if pat["has_episode"] else False,
            "iforest_episode_detected": any(w["iforest_pred"] == 1 for w in ws if w["y_true"] == 1) if pat["has_episode"] else False,
            "mad_fp_windows": m_mad["fp"],
            "iforest_fp_windows": m_ifo["fp"],
            "mad_f1": m_mad["f1_score"],
            "iforest_f1": m_ifo["f1_score"],
            "notes": "",
        })

    yt_all = [w["y_true"] for w in all_windows]
    methods = {}
    for label, pk in [("MAD", "mad_pred"), ("IsolationForest", "iforest_pred"), ("Combined_OR", "combined_or_pred"), ("Combined_AND", "combined_and_pred")]:
        met = compute_classification_metrics(yt_all, [w[pk] for w in all_windows])
        met["mean_detection_delay_days"] = round(float(mean(delays[pk])), 2) if delays[pk] else None
        met["median_detection_delay_days"] = round(float(median(delays[pk])), 2) if delays[pk] else None
        met["episodes"] = episodes[pk]
        met["mean_false_alert_windows_per_30d_normal_patient"] = (
            round(float(mean(false_alerts_per_30d[pk])), 2) if false_alerts_per_30d[pk] else None
        )
        methods[label] = met

    overlap_summary = {
        "total_windows": len(overlap_rows),
        "both_detect": sum(r["both_detect"] for r in overlap_rows),
        "only_mad": sum(r["only_mad"] for r in overlap_rows),
        "only_iforest": sum(r["only_iforest"] for r in overlap_rows),
        "neither": sum(r["neither"] for r in overlap_rows),
        "mad_fp": sum(1 for r in overlap_rows if r["y_true"] == 0 and r["mad_pred"] == 1),
        "iforest_fp": sum(1 for r in overlap_rows if r["y_true"] == 0 and r["iforest_pred"] == 1),
        "tp_overlap_both": sum(1 for r in overlap_rows if r["y_true"] == 1 and r["mad_pred"] == 1 and r["iforest_pred"] == 1),
        "tp_only_mad": sum(1 for r in overlap_rows if r["y_true"] == 1 and r["mad_pred"] == 1 and r["iforest_pred"] == 0),
        "tp_only_iforest": sum(1 for r in overlap_rows if r["y_true"] == 1 and r["mad_pred"] == 0 and r["iforest_pred"] == 1),
        "fn_overlap_both": sum(1 for r in overlap_rows if r["y_true"] == 1 and r["mad_pred"] == 0 and r["iforest_pred"] == 0),
    }

    return methods, overlap_summary, overlap_rows, scenario_rows, recovery_detected


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    # Disjoint synthetic seeds
    cal_cohort = generate_cohort(seed=202, pid_offset=100)
    test_cohort = generate_cohort(seed=303, pid_offset=200)

    _export_cohort_csv(cal_cohort, os.path.join(OUT_DIR, "calibration_dataset.csv"))
    _export_cohort_csv(test_cohort, os.path.join(OUT_DIR, "independent_test_dataset.csv"))

    # 1. Small calibration-only sensitivity analysis (NO final test data touched!)
    base_cfg = MonitoringConfig()
    sensitivity_mad = []
    for min_hist, min_pers in [(7, 2), (7, 3), (14, 2)]:
        c = MonitoringConfig(min_history_days=min_hist, min_persistence_days=min_pers)
        m, _, _, _, _ = _eval_cohort(cal_cohort, c)
        sensitivity_mad.append({
            "min_history_days": min_hist,
            "min_persistence_days": min_pers,
            "precision": m["MAD"]["precision"],
            "recall": m["MAD"]["recall"],
            "f1_score": m["MAD"]["f1_score"],
            "fpr": m["MAD"]["false_positive_rate"],
            "episodes_detected": m["MAD"]["episodes"]["detected"],
            "episodes_total": m["MAD"]["episodes"]["total"],
        })

    sensitivity_iforest = []
    for cont, n_est, ratio in [(0.05, 50, 0.43), (0.10, 50, 0.43), (0.05, 100, 0.43)]:
        c = MonitoringConfig(iforest_contamination=cont, iforest_n_estimators=n_est, iforest_min_flagged_days_ratio=ratio)
        m, _, _, _, _ = _eval_cohort(cal_cohort, c)
        sensitivity_iforest.append({
            "contamination": cont,
            "n_estimators": n_est,
            "min_flagged_days_ratio": ratio,
            "precision": m["IsolationForest"]["precision"],
            "recall": m["IsolationForest"]["recall"],
            "f1_score": m["IsolationForest"]["f1_score"],
            "fpr": m["IsolationForest"]["false_positive_rate"],
        })

    # Freeze existing Phase 4 default configuration (documented, NOT tuned on test set!)
    frozen_cfg = base_cfg
    frozen_payload = {
        "disclaimer": "Engineering prototype defaults selected prior to independent final test; NOT clinically optimal.",
        "calibration_seed": 202,
        "independent_test_seed": 303,
        "primary_runtime_detector": "mad",
        "isolation_forest_runtime_mode": "opt_in_experimental",
        "min_history_days": frozen_cfg.min_history_days,
        "preferred_history_days": frozen_cfg.preferred_history_days,
        "baseline_window_days": frozen_cfg.baseline_window_days,
        "recent_window_days": frozen_cfg.recent_window_days,
        "min_persistence_days": frozen_cfg.min_persistence_days,
        "iforest_n_estimators": frozen_cfg.iforest_n_estimators,
        "iforest_contamination": frozen_cfg.iforest_contamination,
        "iforest_score_quantile": frozen_cfg.iforest_score_quantile,
        "iforest_min_flagged_days_ratio": frozen_cfg.iforest_min_flagged_days_ratio,
        "alert_cooldown_days": frozen_cfg.alert_cooldown_days,
        "calibration_sensitivity_mad": sensitivity_mad,
        "calibration_sensitivity_iforest": sensitivity_iforest,
    }
    with open(os.path.join(OUT_DIR, "frozen_configuration.json"), "w", encoding="utf-8") as fh:
        json.dump(frozen_payload, fh, indent=2)

    # 2. Single untouched final evaluation on INDEPENDENT TEST COHORT (seed=303)
    test_methods, overlap_summary, overlap_rows, scenario_rows, recovery_info = _eval_cohort(test_cohort, frozen_cfg)

    with open(os.path.join(OUT_DIR, "prediction_overlap.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(overlap_rows[0].keys()))
        w.writeheader()
        w.writerows(overlap_rows)

    with open(os.path.join(OUT_DIR, "scenario_level_results.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(scenario_rows[0].keys()))
        w.writeheader()
        w.writerows(scenario_rows)

    # 3. Separate detailed latency & memory benchmark (NO tracemalloc during timing!)
    stage_ms: Dict[str, List[float]] = {
        "preprocessing": [], "mad": [], "iforest_train": [], "iforest_infer": [],
        "severity_and_explain": [], "full_mad_default": [], "full_with_iforest": [],
    }
    for _ in range(5):
        for pat in test_cohort:
            if pat["scenario"] == "insufficient_history":
                continue
            eval_end = date.fromisoformat(pat["records"][-1]["date_str"])
            eval_start = eval_end - timedelta(days=6)
            t0 = time.perf_counter()
            wins = split_chronological_windows(pat["records"], eval_start, eval_end, frozen_cfg)
            t1 = time.perf_counter()
            mad_r = run_mad_detector(wins, frozen_cfg)
            t2 = time.perf_counter()
            sev_r = classify_severity(mad_r, {"anomaly_detected": False}, "good", wins.baseline_observed_days, frozen_cfg)
            generate_explanations(mad_r, {"status": "not_run_default_mad_primary"}, sev_r, {"quality_status": "good"}, "b", "r")
            t3 = time.perf_counter()

            bundle = fit_patient_iforest(wins, frozen_cfg)
            t4 = time.perf_counter()
            if bundle is not None:
                run_iforest_detector(wins, frozen_cfg, bundle=bundle)
            t5 = time.perf_counter()

            stage_ms["preprocessing"].append((t1 - t0) * 1000.0)
            stage_ms["mad"].append((t2 - t1) * 1000.0)
            stage_ms["severity_and_explain"].append((t3 - t2) * 1000.0)
            stage_ms["iforest_train"].append((t4 - t3) * 1000.0)
            stage_ms["iforest_infer"].append((t5 - t4) * 1000.0)
            stage_ms["full_mad_default"].append((t3 - t0) * 1000.0)
            stage_ms["full_with_iforest"].append((t5 - t0) * 1000.0)

    # Separate memory trace pass
    tracemalloc.start()
    sample_pat = test_cohort[0]
    wins_mem = split_chronological_windows(
        sample_pat["records"],
        date.fromisoformat(sample_pat["records"][-1]["date_str"]) - timedelta(days=6),
        date.fromisoformat(sample_pat["records"][-1]["date_str"]),
        frozen_cfg,
    )
    run_mad_detector(wins_mem, frozen_cfg)
    _, peak_mad_bytes = tracemalloc.get_traced_memory()
    run_iforest_detector(wins_mem, frozen_cfg)
    _, peak_if_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    bench = {
        "hardware_environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
        "workload": {
            "patients_evaluable": len(test_cohort) - 1,
            "days_per_patient": 60,
            "repeats": 5,
            "total_runs": len(stage_ms["mad"]),
            "timing_excludes_tracemalloc_overhead": True,
        },
        "stages_ms": {
            k: {
                "mean": round(float(np.mean(v)), 4),
                "median": round(float(np.median(v)), 4),
                "p95": round(float(np.percentile(v, 95)), 4),
            }
            for k, v in stage_ms.items()
        },
        "peak_traced_memory_mb": {
            "mad_only": round(peak_mad_bytes / (1024 * 1024), 4),
            "mad_plus_iforest": round(peak_if_bytes / (1024 * 1024), 4),
        },
    }

    with open(os.path.join(OUT_DIR, "performance_benchmarks.json"), "w", encoding="utf-8") as fh:
        json.dump(bench, fh, indent=2)

    results = {
        "disclaimer": "Synthetic independent evaluation only — NOT clinical validation or dementia diagnosis.",
        "calibration_seed": 202,
        "independent_test_seed": 303,
        "n_scenarios_total": len(test_cohort),
        "n_windows_evaluated": overlap_summary["total_windows"],
        "methods": test_methods,
        "prediction_overlap": overlap_summary,
        "recovery_check": recovery_info,
    }
    with open(os.path.join(OUT_DIR, "independent_evaluation_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    md = [
        "# Phase 4.1 Independent Synthetic Validation Report",
        "",
        "> **Disclaimer**: Strictly synthetic data (`calibration seed=202`, `independent test seed=303`). Not clinical validation or dementia diagnosis.",
        "",
        f"## Rolling-Window Metrics (Independent Test, `n={overlap_summary['total_windows']}` windows)",
        "",
        "| Method | Precision | Recall | F1 | FPR | FNR | TP | FP | TN | FN | Mean / Med Delay (d) | Episodes Detected | False Alert Win / 30d |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, m in test_methods.items():
        ep = m["episodes"]
        md.append(
            f"| {label} | {m['precision']} | {m['recall']} | {m['f1_score']} | "
            f"{m['false_positive_rate']} | {m['false_negative_rate']} | "
            f"{m['tp']} | {m['fp']} | {m['tn']} | {m['fn']} | "
            f"{m['mean_detection_delay_days']} / {m['median_detection_delay_days']} | "
            f"{ep['detected']}/{ep['total']} | {m['mean_false_alert_windows_per_30d_normal_patient']} |"
        )
    md.extend([
        "",
        "## Prediction Overlap",
        "",
        f"- Both detect: `{overlap_summary['both_detect']}` | Only MAD: `{overlap_summary['only_mad']}` | Only IF: `{overlap_summary['only_iforest']}` | Neither: `{overlap_summary['neither']}`",
        f"- TP overlap: `{overlap_summary['tp_overlap_both']}` | TP only MAD: `{overlap_summary['tp_only_mad']}` | TP only IF: `{overlap_summary['tp_only_iforest']}` | FN both: `{overlap_summary['fn_overlap_both']}`",
        "",
        "## Performance (timing isolated from `tracemalloc`)",
        "",
        f"- `full_mad_default`: mean `{bench['stages_ms']['full_mad_default']['mean']} ms`, median `{bench['stages_ms']['full_mad_default']['median']} ms`, P95 `{bench['stages_ms']['full_mad_default']['p95']} ms`",
        f"- `full_with_iforest`: mean `{bench['stages_ms']['full_with_iforest']['mean']} ms`, median `{bench['stages_ms']['full_with_iforest']['median']} ms`, P95 `{bench['stages_ms']['full_with_iforest']['p95']} ms`",
        f"- `iforest_train`: mean `{bench['stages_ms']['iforest_train']['mean']} ms` | `iforest_infer`: mean `{bench['stages_ms']['iforest_infer']['mean']} ms`",
        f"- Peak memory: MAD `{bench['peak_traced_memory_mb']['mad_only']} MB` | MAD+IF `{bench['peak_traced_memory_mb']['mad_plus_iforest']} MB`",
    ])
    with open(os.path.join(OUT_DIR, "evaluation_report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")

    print(json.dumps({"methods": test_methods, "overlap": overlap_summary, "recovery": recovery_info, "bench": bench}, indent=2))


if __name__ == "__main__":
    main()

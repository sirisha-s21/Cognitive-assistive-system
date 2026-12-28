"""
Configuration and feature-selection specification for Phase 4
Personalized Behavioral Deviation Monitoring.

All thresholds are transparent prototype defaults — NOT clinically validated cutoffs.
"""
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass(frozen=True)
class MonitoredFeatureSpec:
    name: str
    display_name: str
    unit: str
    direction: str  # 'lower_is_deviation' | 'higher_is_deviation' | 'bidirectional'
    min_meaningful_delta: float  # Used when MAD == 0 (constant baseline)
    mild_z_threshold: float = 2.5
    significant_z_threshold: float = 3.5
    rationale: str = ""


# Curated, non-redundant behavioral monitoring features selected from Phase 3 registry.
MONITORED_FEATURES: List[MonitoredFeatureSpec] = [
    MonitoredFeatureSpec(
        name="reminder_completion_rate",
        display_name="Reminder completion rate",
        unit="rate",
        direction="lower_is_deviation",
        min_meaningful_delta=0.20,
        mild_z_threshold=2.8,
        significant_z_threshold=3.5,
        rationale="Primary app-recorded routine adherence indicator; normalized by eligible scheduled reminders so unscheduled days yield None.",
    ),
    MonitoredFeatureSpec(
        name="reminder_acknowledgement_rate",
        display_name="Reminder acknowledgement rate",
        unit="rate",
        direction="lower_is_deviation",
        min_meaningful_delta=0.20,
        mild_z_threshold=2.8,
        significant_z_threshold=3.5,
        rationale="Captures patient engagement with prompts even when full task completion is delayed.",
    ),
    MonitoredFeatureSpec(
        name="medication_completion_rate",
        display_name="Medication reminder completion rate",
        unit="rate",
        direction="lower_is_deviation",
        min_meaningful_delta=0.25,
        mild_z_threshold=2.8,
        significant_z_threshold=3.5,
        rationale="High-priority reminder category (app-recorded interaction only; does not verify physical intake).",
    ),
    MonitoredFeatureSpec(
        name="meal_completion_rate",
        display_name="Meal reminder completion rate",
        unit="rate",
        direction="lower_is_deviation",
        min_meaningful_delta=0.25,
        mild_z_threshold=2.8,
        significant_z_threshold=3.5,
        rationale="Tracks shifts in meal-prompt follow-through relative to personal history.",
    ),
    MonitoredFeatureSpec(
        name="snooze_frequency",
        display_name="Reminder snooze frequency",
        unit="snoozes_per_reminder",
        direction="higher_is_deviation",
        min_meaningful_delta=0.30,
        mild_z_threshold=2.8,
        significant_z_threshold=3.5,
        rationale="Repeated deferrals per scheduled reminder often precede missed items.",
    ),
    MonitoredFeatureSpec(
        name="median_completion_delay_seconds",
        display_name="Reminder completion delay",
        unit="seconds",
        direction="higher_is_deviation",
        min_meaningful_delta=300.0,
        mild_z_threshold=3.0,
        significant_z_threshold=4.0,
        rationale="Robust daily median delay from scheduled time to recorded completion.",
    ),
    MonitoredFeatureSpec(
        name="completed_activity_count",
        display_name="Completed guided activities",
        unit="count",
        direction="lower_is_deviation",
        min_meaningful_delta=1.5,
        mild_z_threshold=2.8,
        significant_z_threshold=3.5,
        rationale="Reflects participation in guided daily routines (only evaluated when activity logging exists in baseline).",
    ),
    MonitoredFeatureSpec(
        name="median_activity_duration_seconds",
        display_name="Guided activity duration",
        unit="seconds",
        direction="bidirectional",
        min_meaningful_delta=90.0,
        mild_z_threshold=3.0,
        significant_z_threshold=4.0,
        rationale="Detects notable pacing shifts (either much slower or much shorter) compared with personal baseline.",
    ),
]

FEATURE_SPEC_BY_NAME: Dict[str, MonitoredFeatureSpec] = {f.name: f for f in MONITORED_FEATURES}

# Explicitly excluded features from Phase 3 registry with documented reasons.
EXCLUDED_FEATURES: List[Dict[str, str]] = [
    {"name": "patient_id", "reason": "Identifier; must never enter statistical or ML models."},
    {"name": "date_str", "reason": "Calendar timestamp; used for ordering and splits only."},
    {"name": "scheduled_reminders", "reason": "Contextual caregiver-controlled schedule volume, not patient adherence."},
    {"name": "completed_reminders", "reason": "Raw count confounded by schedule volume; represented via reminder_completion_rate."},
    {"name": "acknowledged_reminders", "reason": "Raw count confounded by schedule volume; represented via reminder_acknowledgement_rate."},
    {"name": "ignored_reminders", "reason": "Redundant inverse of completion/missed rates."},
    {"name": "missed_reminders", "reason": "Raw count confounded by schedule volume; inverse of reminder_completion_rate."},
    {"name": "snoozed_reminders", "reason": "Redundant with snooze_frequency (which also captures repeated snoozes)."},
    {"name": "snooze_event_count", "reason": "Raw count confounded by schedule volume; represented via snooze_frequency."},
    {"name": "average_completion_delay_seconds", "reason": "Outlier-sensitive mean; median_completion_delay_seconds is preferred."},
    {"name": "average_ack_delay_seconds", "reason": "Frequently missing on legacy rows without reminder_events; reserved for future work once history accumulates."},
    {"name": "appointment_completion_rate", "reason": "Too sparse for daily monitoring (appointments do not occur daily)."},
    {"name": "activity_reminder_completion_rate", "reason": "Sparse subset already captured inside overall reminder_completion_rate."},
    {"name": "avg_activity_duration_seconds", "reason": "Redundant with outlier-robust median_activity_duration_seconds."},
    {"name": "emergency_event_count", "reason": "Exposed as context only — NEVER used as an anomaly/cognitive-decline feature."},
    {"name": "days_since_last_emergency", "reason": "Exposed as context only — NEVER used as an anomaly/cognitive-decline feature."},
    {"name": "voice_interaction_count", "reason": "Higher interaction volume is not inherently concerning; sparse on legacy deployments."},
    {"name": "voice_unknown_rate", "reason": "Sensitive to ASR errors and new phrasing; contextual only until real speech data exists."},
    {"name": "rolling_*", "reason": "Smoothed transforms of already-included daily features; omitted from per-day IF matrix to avoid collinearity."},
]


@dataclass(frozen=True)
class MonitoringConfig:
    """Prototype configuration constants for Phase 4 monitoring."""
    min_history_days: int = 7
    preferred_history_days: int = 14
    baseline_window_days: int = 30
    recent_window_days: int = 7
    mad_consistency_constant: float = 0.6745
    min_persistence_days: int = 2
    iforest_n_estimators: int = 50
    iforest_random_state: int = 42
    iforest_contamination: float = 0.05
    iforest_score_quantile: float = 0.02  # Flag tail days below 2nd percentile of historical scores
    iforest_min_features: int = 2
    iforest_min_flagged_days_ratio: float = 0.43  # >= 3 of 7 recent observed days
    alert_cooldown_days: int = 3
    model_version: str = "behavioral_monitor_v1"
    iforest_model_version: str = "behavioral_iforest_v1"
    mad_model_version: str = "behavioral_mad_v1"
    feature_names: List[str] = field(default_factory=lambda: [f.name for f in MONITORED_FEATURES])

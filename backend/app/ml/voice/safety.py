"""
Independent deterministic emergency & help safety layer.

Safety principles:
1. Emergency handling never depends solely on probabilistic ML predictions.
2. Generic "help" alone never triggers an emergency action.
3. Questions explaining emergency features ("what happens if I press SOS")
   always route to HELP informational responses.
4. Negated emergency statements ("I am not in danger", "I am safe now",
   "do not call emergency") never trigger emergency escalation.
5. Explicit danger/emergency requests return EMERGENCY with a safe informational
   flag; voice input NEVER silently creates an EmergencyAlert database record.
6. Low-confidence or ambiguous emergency ML predictions produce a clarification
   response rather than an arbitrary action.
"""
import re
from dataclasses import dataclass
from typing import Optional

# Negation / reassurance statements that cancel emergency escalation
_NEGATED_EMERGENCY_PATTERNS = [
    re.compile(r"\b(?:do not|don't|no need to|dont|never|stop)\s+(?:call|trigger|send|activate|press)\s+(?:an?\s+|the\s+)?(?:emergency|sos|ambulance|alert|help)\b"),
    re.compile(r"\b(?:do not|don't|not)\s+need\s+(?:an?\s+)?(?:emergency|sos|ambulance|urgent\s+help|immediate\s+help)\b"),
    re.compile(r"\bno\s+(?:emergency|sos|danger|urgent\s+help)\b"),
    re.compile(r"\bnot\s+(?:an?\s+)?(?:emergency|in\s+danger|hurt|injured|unsafe)\b"),
    re.compile(r"\b(?:nobody|no one)\s+is\s+hurting\s+me\b"),
    re.compile(r"\bi\s+(?:did|do)\s+not\s+(?:fall|hurt\s+myself)\b"),
    re.compile(r"\b(?:i am|im)\s+(?:completely\s+|totally\s+|actually\s+)?(?:safe|okay|ok|fine)\b"),
    re.compile(r"\bfalse\s+alarm\b"),
    re.compile(r"\bcancel\s+(?:the\s+)?(?:emergency|sos|alert)\b"),
    re.compile(r"\bi\s+am\s+safe\s+now\b"),
]

# Past-tense emergencies (e.g., "I fell yesterday but I am okay now", "I was in danger last week")
_PAST_EMERGENCY_PATTERNS = [
    re.compile(r"\b(?:yesterday|last\s+week|last\s+night|last\s+month|earlier\s+today|earlier|days\s+ago)\b.*\b(?:fell|fallen|danger|hurt|emergency|needed\s+help|unsafe|dizzy)\b"),
    re.compile(r"\b(?:fell|fallen|was\s+in\s+danger|needed\s+help)\b.*\b(?:yesterday|last\s+week|last\s+night|last\s+month|earlier|before|but\s+(?:i am|im)\s+(?:okay|ok|fine|safe))\b"),
]

# Meta/informational/hypothetical questions about emergency button or SOS concepts
_EMERGENCY_INFO_PATTERNS = [
    re.compile(r"\b(?:how\s+(?:do|does|can|to)|what\s+happens\s+(?:if|when)|explain|tell\s+me\s+about|where\s+is)\b.*\b(?:emergency\s+button|sos\s+button|red\s+button|emergency\s+feature|sos\s+feature|emergency\s+option|emergency\s+alert\s+work)\b"),
    re.compile(r"\bwhat\s+happens\s+(?:if|when)\s+i\s+press\s+(?:the\s+)?(?:sos|emergency)\b"),
    re.compile(r"\b(?:should|when\s+should|do)\s+i\s+(?:press|use)\s+(?:the\s+)?(?:sos|emergency)\b"),
    re.compile(r"\bwhat\s+(?:is|does)\s+(?:an?\s+)?(?:emergency|sos)\s*(?:button|feature|option|do|for|mean)?\b"),
    re.compile(r"\bhow\s+does\s+(?:the\s+)?(?:emergency|sos)\s+(?:button|feature|system|work)\b"),
]

# Third-person emergencies (another person nearby/friend/caregiver)
_THIRD_PERSON_EMERGENCY_PATTERNS = [
    re.compile(r"\b(?:my\s+friend|my\s+caregiver|my\s+(?:daughter|son|wife|husband|neighbor|neighbour)|someone\s+(?:nearby|here|else))\s+(?:fell|has\s+fallen|is\s+hurt|is\s+injured|needs\s+(?:help|urgent\s+help|an?\s+ambulance))\b"),
]

# Explicit current danger / emergency phrases (checked only AFTER negation, past, info, third-person)
_EXPLICIT_EMERGENCY_PATTERNS = [
    re.compile(r"\b(?:i am|im)\s+in\s+(?:immediate\s+|serious\s+)?danger\b"),
    re.compile(r"\b(?:i am|im)\s+not\s+safe\b"),
    re.compile(r"\bsomeone\s+is\s+hurting\s+me\b"),
    re.compile(r"\bneed\s+(?:immediate|urgent|emergency)\s+(?:help|assistance|medical\s+help)\b"),
    re.compile(r"\b(?:please\s+)?call\s+for\s+(?:emergency\s+)?help\b"),
    re.compile(r"\b(?:call|get|send)\s+(?:for\s+)?(?:an?\s+)?(?:emergency|ambulance|ems|911|108|112|police|paramedics)\b"),
    re.compile(r"\b(?:trigger|activate|send|press|start)\s+(?:my\s+|an?\s+|the\s+)?(?:emergency|sos)\s*(?:alert|help|button)?\b"),
    re.compile(r"\bthis\s+is\s+an?\s+emergency\b"),
    re.compile(r"\bemergency\s+emergency\b"),
    re.compile(r"\bi\s+(?:have\s+)?(?:fallen|fell)\s*(?:down|over)?\b"),
    re.compile(r"\bchest\s+pain\b"),
    re.compile(r"\b(?:cannot|can not|hard\s+to|trouble)\s+breath(?:e|ing)\b"),
    re.compile(r"\bheart\s+attack\b"),
    re.compile(r"\b(?:having\s+a\s+)?stroke\b"),
    re.compile(r"\bbleeding\s+(?:heavily|badly|a\s+lot)\b"),
    re.compile(r"\bhelp\s+me\s+immediately\b"),
    re.compile(r"\bsos\b"),
]

# Ambiguous potential current danger (cautious guidance without diagnosis or suppressing risk)
_AMBIGUOUS_DANGER_PATTERNS = [
    re.compile(r"\bi\s+feel\s+(?:unsafe|dizzy|faint|lightheaded)\b"),
    re.compile(r"\bi\s+(?:might|think\s+i\s+might)\s+fall\b"),
    re.compile(r"\bi\s+am\s+scared\b"),
    re.compile(r"\bsomething\s+is\s+(?:wrong|not\s+right)\b"),
]

# General non-emergency app-help phrases (distinct from EMERGENCY)
_APP_HELP_PATTERNS = [
    re.compile(r"\bhelp\s+(?:me\s+)?(?:use|using|understand|learn|navigate)\s+(?:this|the)\s+(?:app|application|assistant|system|screen)\b"),
    re.compile(r"\b(?:need|want)\s+(?:some\s+)?(?:help|assistance)\s+(?:using|with)\s+(?:this|the)\s+(?:app|application|assistant|system)\b"),
    re.compile(r"\bwhat\s+can\s+you\s+(?:do|help\s+me\s+with)\b"),
    re.compile(r"\bhow\s+(?:do\s+i|to)\s+use\s+(?:this|the)\s+(?:app|application|assistant)\b"),
]

# Standalone ambiguous word ("help" without context)
_AMBIGUOUS_HELP_PATTERN = re.compile(r"^(?:please\s+)?help(?:\s+me)?(?:\s+please)?$")

# Technical / off-scope "help" requests (e.g., Wi-Fi, TV, phone repair)
_OUT_OF_SCOPE_HELP_PATTERNS = [
    re.compile(r"\bhelp\b.*\b(?:wi\s*fi|wifi|bluetooth|password|printer|laptop|computer|netflix|youtube|tv|television)\b"),
]


@dataclass(frozen=True)
class SafetyDecision:
    """Result from the deterministic pre-ML safety evaluation."""
    override_intent: Optional[str] = None
    safety_flag: str = "none"
    reason: str = ""
    requires_clarification: bool = False


def evaluate_pre_ml_safety(normalized_text: str) -> SafetyDecision:
    """
    Runs deterministic safety checks on normalized utterance text BEFORE ML prediction.

    Returns a SafetyDecision. When `override_intent` is not None, the orchestrator
    should respect the deterministic safety decision rather than risking a probabilistic error.
    """
    if not normalized_text:
        return SafetyDecision()

    # 1. Meta / hypothetical questions about emergency button or SOS -> HELP
    for pat in _EMERGENCY_INFO_PATTERNS:
        if pat.search(normalized_text):
            return SafetyDecision(
                override_intent="HELP",
                safety_flag="emergency_info_question",
                reason="Informational or hypothetical question about emergency feature; must not trigger emergency flow.",
            )

    # 2. Past emergencies (not active current danger) -> HELP with safe reassurance
    for pat in _PAST_EMERGENCY_PATTERNS:
        if pat.search(normalized_text):
            return SafetyDecision(
                override_intent="HELP",
                safety_flag="past_emergency",
                reason="Past-tense incident referenced; do not treat as active current emergency.",
            )

    # 3. Negated emergency / reassurance ("I am safe", "do not call emergency")
    for pat in _NEGATED_EMERGENCY_PATTERNS:
        if pat.search(normalized_text):
            if any(hp.search(normalized_text) for hp in _APP_HELP_PATTERNS):
                return SafetyDecision(
                    override_intent="HELP",
                    safety_flag="negated_emergency_app_help",
                    reason="Negated emergency combined with app-usage help request.",
                )
            return SafetyDecision(
                override_intent="HELP",
                safety_flag="negated_emergency",
                reason="Explicit reassurance or negation of emergency; do not escalate.",
            )

    # 4. Clear app-assistance request -> HELP
    for pat in _APP_HELP_PATTERNS:
        if pat.search(normalized_text):
            return SafetyDecision(
                override_intent="HELP",
                safety_flag="non_emergency_help",
                reason="General assistance request about using the app.",
            )

    # 5. Third-person emergency -> EMERGENCY guidance scoped to assisting someone else
    for pat in _THIRD_PERSON_EMERGENCY_PATTERNS:
        if pat.search(normalized_text):
            return SafetyDecision(
                override_intent="EMERGENCY",
                safety_flag="third_person_emergency",
                reason="Third-person danger/injury statement detected; return cautious emergency guidance.",
            )

    # 6. Explicit current danger / emergency phrasing -> EMERGENCY (guidance only, no auto-SOS)
    for pat in _EXPLICIT_EMERGENCY_PATTERNS:
        if pat.search(normalized_text):
            return SafetyDecision(
                override_intent="EMERGENCY",
                safety_flag="explicit_emergency",
                reason="Explicit emergency/danger phrase detected deterministically.",
            )

    # 7. Ambiguous potential current danger -> cautious guidance without diagnosis
    for pat in _AMBIGUOUS_DANGER_PATTERNS:
        if pat.search(normalized_text):
            return SafetyDecision(
                override_intent="EMERGENCY",
                safety_flag="ambiguous_potential_danger",
                reason="Potentially unsafe/distressing situation; provide cautious guidance without diagnosis.",
                requires_clarification=True,
            )

    # 8. Off-scope device/tech help -> UNKNOWN
    for pat in _OUT_OF_SCOPE_HELP_PATTERNS:
        if pat.search(normalized_text):
            return SafetyDecision(
                override_intent="UNKNOWN",
                safety_flag="out_of_scope_help",
                reason="Technical/device help request outside supported cognitive assistant scope.",
            )

    # 9. Bare "help" / "help me" is genuinely ambiguous -> ask clarification safely
    if _AMBIGUOUS_HELP_PATTERN.match(normalized_text):
        return SafetyDecision(
            override_intent="HELP",
            safety_flag="ambiguous_help",
            reason="Bare 'help' request requires safe clarification without triggering SOS.",
            requires_clarification=True,
        )

    return SafetyDecision()


def evaluate_post_ml_safety(
    predicted_intent: str,
    confidence: float,
    normalized_text: str,
    emergency_min_confidence: float = 0.70,
) -> SafetyDecision:
    """
    Secondary safety check after ML classification.
    Prevents weak/uncertain ML predictions of EMERGENCY from producing alarming
    or misleading emergency responses.
    """
    if predicted_intent == "EMERGENCY" and confidence < emergency_min_confidence:
        return SafetyDecision(
            override_intent="UNKNOWN",
            safety_flag="low_confidence_emergency_clarification",
            reason=(
                f"ML predicted EMERGENCY with low confidence ({confidence:.2f} < "
                f"{emergency_min_confidence:.2f}) and no explicit emergency phrase matched."
            ),
            requires_clarification=True,
        )
    return SafetyDecision()

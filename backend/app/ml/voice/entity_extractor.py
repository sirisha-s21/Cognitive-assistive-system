"""
Patient-scoped lightweight entity extraction.

Strict privacy/isolation rule:
- Person names and relationships are matched ONLY against the authenticated
  patient's own `familiar_people` records.
- No hardcoded patient or family member names exist in this module.
- Never accepts or resolves a patient identity from the utterance text.
"""
import re
from typing import Any, Dict, List, Optional

_REMINDER_TYPE_KEYWORDS = {
    "medication": ["medicine", "medication", "medications", "meds", "pill", "pills", "tablet", "tablets", "capsule", "dose", "prescription", "syrup"],
    "meal": ["meal", "meals", "breakfast", "lunch", "dinner", "supper", "snack", "food", "eat", "tiffin"],
    "appointment": ["appointment", "appointments", "doctor", "clinic", "hospital", "checkup", "physician", "visit", "consultation", "neurologist"],
    "activity": ["activity", "routine", "walk", "exercise", "tea", "breathing", "schedule", "task"],
}

_MEAL_PERIODS = ["breakfast", "lunch", "dinner", "supper", "snack"]

_TIME_REFS = [
    ("now", ["right now", "now", "currently", "at the moment"]),
    ("tomorrow", ["tomorrow"]),
    ("today", ["today", "tonight", "this morning", "this afternoon", "this evening"]),
    ("next", ["next", "upcoming", "later"]),
]

_RELATIONSHIP_SYNONYMS = {
    "daughter": ["daughter", "beti"],
    "son": ["son", "beta"],
    "sister": ["sister", "didi"],
    "brother": ["brother", "bhaiya"],
    "wife": ["wife", "spouse"],
    "husband": ["husband", "spouse"],
    "mother": ["mother", "mom", "mum", "amma"],
    "father": ["father", "dad", "papa", "abba"],
    "caregiver": ["caregiver", "nurse", "caretaker", "helper"],
    "doctor": ["doctor", "physician"],
    "friend": ["friend", "neighbor", "neighbour"],
    "family": ["family", "loved ones", "relatives"],
    "grandson": ["grandson"],
    "granddaughter": ["granddaughter"],
}

_PERSON_QUERY_PATTERNS = [
    re.compile(r"\bwho\s+is\s+(?:this\s+|that\s+)?([a-z][a-z\s]{1,30}?)(?:\s+again|\s+please)?$"),
    re.compile(r"\bwhere\s+is\s+(?:my\s+)?([a-z][a-z\s]{1,30}?)(?:\s+now|\s+today|\s+please)?$"),
    re.compile(r"\btell\s+me\s+about\s+(?:my\s+)?([a-z][a-z\s]{1,30}?)(?:\s+please)?$"),
    re.compile(r"\bwhen\s+(?:is|does|will)\s+(?:my\s+)?([a-z][a-z\s]{1,30}?)\s+(?:coming|visiting|calling)\b"),
]

_IGNORED_PERSON_CANDIDATES = {
    "my", "my family", "family", "loved ones", "home", "house", "address",
    "this", "that", "it", "there", "here", "she", "he", "they", "someone",
    "the doctor", "doctor", "my daughter", "my son", "my sister", "my brother",
    "my wife", "my husband", "my mother", "my father", "my caregiver",
    "my next meal", "my medicine", "my appointment", "my friend", "daughter",
    "son", "sister", "brother", "wife", "husband", "mother", "father",
    "caregiver", "nurse", "friend", "grandson", "granddaughter", "medicine",
    "meal", "breakfast", "lunch", "dinner", "appointment", "time", "next",
}


def extract_entities(
    normalized_text: str,
    intent: str,
    patient_people: Optional[List[Any]] = None,
    patient_activities: Optional[List[Any]] = None,
) -> Dict[str, Any]:
    """
    Extracts structured, non-sensitive entities relevant to the predicted intent.

    Parameters
    ----------
    normalized_text : str
        Output of `preprocessing.normalize_text`.
    intent : str
        Final resolved intent label.
    patient_people : list, optional
        List of `FamiliarPerson` ORM objects belonging ONLY to the authenticated patient.
    patient_activities : list, optional
        List of `Activity` ORM objects belonging ONLY to the authenticated patient.
    """
    entities: Dict[str, Any] = {}
    if not normalized_text:
        return entities

    tokens = set(normalized_text.split())

    # 1. Reminder / activity category
    if intent in ("MEDICATION", "MEAL", "APPOINTMENT", "NEXT_ACTIVITY"):
        for rtype, keywords in _REMINDER_TYPE_KEYWORDS.items():
            if any(k in tokens or f" {k} " in f" {normalized_text} " for k in keywords):
                entities["reminder_type"] = rtype
                break
        if "reminder_type" not in entities:
            default_map = {
                "MEDICATION": "medication",
                "MEAL": "meal",
                "APPOINTMENT": "appointment",
            }
            if intent in default_map:
                entities["reminder_type"] = default_map[intent]

    # 1b. Patient-scoped activity name match (NEXT_ACTIVITY only)
    if intent == "NEXT_ACTIVITY" and patient_activities:
        matched_acts = []
        for act in patient_activities:
            title = (getattr(act, "title", "") or "").strip().lower()
            if not title:
                continue
            significant_words = [w for w in title.split() if len(w) >= 4]
            if title in normalized_text or any(w in tokens for w in significant_words):
                matched_acts.append(act.title)
        if matched_acts:
            entities["activity_name"] = matched_acts[0]

    # 2. Meal period
    if intent == "MEAL":
        for period in _MEAL_PERIODS:
            if period in tokens:
                entities["meal_period"] = period
                break

    # 3. Relative time reference
    for label, phrases in _TIME_REFS:
        if any(p in normalized_text for p in phrases):
            entities["time_ref"] = label
            break

    # 4. Relationship & person name (strictly patient-scoped)
    if intent == "FAMILY":
        for canonical_rel, syns in _RELATIONSHIP_SYNONYMS.items():
            if any(re.search(rf"\b{re.escape(s)}\b", normalized_text) for s in syns):
                if canonical_rel != "family":
                    entities["relationship"] = canonical_rel
                break

        people = patient_people or []
        exact_matches: List[Any] = []
        partial_matches: List[Any] = []

        # Exact normalized full-name or first-name token match ONLY inside authenticated patient's list
        for person in people:
            full_name = (getattr(person, "name", "") or "").strip().lower()
            if not full_name:
                continue
            first_name = full_name.split()[0]
            if re.search(rf"\b{re.escape(full_name)}\b", normalized_text) or (
                len(first_name) >= 2 and re.search(rf"\b{re.escape(first_name)}\b", normalized_text)
            ):
                exact_matches.append(person)
            elif len(first_name) >= 4:
                # Safe partial prefix match (token in query is >=3 chars prefix of first_name)
                for tok in tokens:
                    if len(tok) >= 3 and tok not in _IGNORED_PERSON_CANDIDATES and first_name.startswith(tok):
                        partial_matches.append(person)
                        break

        matched_people = exact_matches or partial_matches
        if matched_people:
            entities["matched_person_ids"] = [p.id for p in matched_people]
            entities["person_name"] = matched_people[0].name
            if len(matched_people) > 1:
                entities["ambiguous_matches"] = [p.name for p in matched_people]
        else:
            # Capture an explicit queried name even if not found so caller can respond honestly
            for pat in _PERSON_QUERY_PATTERNS:
                m = pat.search(normalized_text)
                if m:
                    candidate = m.group(1).strip()
                    if candidate and candidate not in _IGNORED_PERSON_CANDIDATES:
                        candidate = re.sub(r"^(?:the|my|a|an)\s+", "", candidate).strip()
                        if candidate and candidate not in _IGNORED_PERSON_CANDIDATES:
                            if candidate in _RELATIONSHIP_SYNONYMS:
                                entities.setdefault("relationship", candidate)
                            else:
                                entities["person_name"] = candidate.title()
                                entities["person_found"] = False
                            break

    return entities

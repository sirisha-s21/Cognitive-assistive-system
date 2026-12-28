"""
Reusable text preprocessing for voice intent classification.

Design choices:
- Preserves negation words ("not", "no", "never", "dont" -> "do not") because
  negation flips safety-critical statements ("I am safe" vs "I am not safe").
- Avoids aggressive stemming/lemmatization/stopword removal that can erase
  meaningful distinctions on short assistive commands ("where am i" vs "who is").
- Normalizes common contractions and mild speech-recognition punctuation artifacts.
- Enforces input type and max length bounds safely.
"""
import re
import unicodedata

MAX_TRANSCRIPT_LENGTH = 500

# Common English contractions expanded to keep negation and intent verbs explicit.
_CONTRACTIONS = {
    "what's": "what is",
    "whats": "what is",
    "who's": "who is",
    "whos": "who is",
    "where's": "where is",
    "wheres": "where is",
    "when's": "when is",
    "whens": "when is",
    "it's": "it is",
    "that's": "that is",
    "i'm": "i am",
    "im": "i am",
    "i've": "i have",
    "i'll": "i will",
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "wont": "will not",
    "don't": "do not",
    "dont": "do not",
    "didn't": "did not",
    "didnt": "did not",
    "doesn't": "does not",
    "doesnt": "does not",
    "isn't": "is not",
    "isnt": "is not",
    "aren't": "are not",
    "arent": "are not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "couldn't": "could not",
    "let's": "let us",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "there's": "there is",
    "haven't": "have not",
    "hasn't": "has not",
}

# Precompiled regexes
_CONTRACTION_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_CONTRACTIONS.keys(), key=len, reverse=True)) + r")\b"
)
_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9\s\-]")
_HYPHEN_PATTERN = re.compile(r"[\-]+")
_WHITESPACE_PATTERN = re.compile(r"\s+")

# Minor ASR filler words removed only at start/end of utterance if surrounded by spaces
_LEADING_FILLERS = re.compile(r"^(?:uh+|um+|ah+|er+|hmm+|okay+|ok|hey|well)\s+", re.IGNORECASE)


def normalize_text(text: str, max_length: int = MAX_TRANSCRIPT_LENGTH) -> str:
    """
    Normalizes an input utterance string into a clean lowercase representation
    suitable for TF-IDF vectorization and deterministic safety checks.

    Raises TypeError for non-string, non-None inputs.
    """
    if text is None:
        return ""
    if not isinstance(text, str):
        raise TypeError(f"Expected transcript string, got {type(text).__name__}.")

    cleaned = text[:max_length]
    # Unicode normalization (NFKC handles curly quotes, full-width chars, etc.)
    cleaned = unicodedata.normalize("NFKC", cleaned)
    # Normalize curly apostrophes to ASCII before contraction expansion
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'").replace("`", "'")
    cleaned = cleaned.lower().strip()
    if not cleaned:
        return ""

    # Expand contractions (preserves "not" in "don't", "can't", etc.)
    cleaned = _CONTRACTION_PATTERN.sub(lambda m: _CONTRACTIONS[m.group(0)], cleaned)

    # Replace hyphens (e.g., "wi-fi" -> "wi fi", "check-up" -> "check up")
    cleaned = _HYPHEN_PATTERN.sub(" ", cleaned)

    # Remove remaining punctuation while preserving letters, digits, and whitespace
    cleaned = _NON_ALNUM_PATTERN.sub(" ", cleaned)

    # Collapse repeated whitespace
    cleaned = _WHITESPACE_PATTERN.sub(" ", cleaned).strip()

    # Strip repeated leading conversational fillers (after punctuation cleanup)
    prev = None
    while prev != cleaned:
        prev = cleaned
        stripped = _LEADING_FILLERS.sub("", cleaned).strip()
        if stripped:
            cleaned = stripped

    return cleaned


def is_meaningful_input(normalized_text: str) -> bool:
    """Returns True if normalized text contains at least one alphanumeric token."""
    return bool(normalized_text and re.search(r"[a-z0-9]", normalized_text))

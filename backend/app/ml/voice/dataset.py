"""
Dataset loading, validation, leakage checking, and reproducible group-based splitting.

Guarantees:
- Removes/flags exact and normalized duplicate utterances.
- Flags contradictory labels for identical normalized utterances.
- Checks paraphrase `group_id` leakage across train/validation/test partitions.
- Uses fixed random seed (default 42) and stratified group splitting so each
  intent is represented in train, validation, and held-out test splits while
  keeping closely related paraphrases inside the same split.
- Exports train.csv, validation.csv, test.csv, and split_manifest.json.
"""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

from app.ml.voice.preprocessing import normalize_text

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_INTENTS_PATH = DATA_DIR / "intents.json"

SUPPORTED_INTENTS = [
    "TIME",
    "LOCATION",
    "FAMILY",
    "MEDICATION",
    "MEAL",
    "APPOINTMENT",
    "NEXT_ACTIVITY",
    "EMERGENCY",
    "HELP",
    "UNKNOWN",
]


def compute_dataset_sha256(path: Path = DEFAULT_INTENTS_PATH) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        digest.update(f.read())
    return digest.hexdigest()


def load_raw_dataset(path: Path = DEFAULT_INTENTS_PATH) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """Loads intents.json and attaches deterministic sample IDs and source metadata."""
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    source = raw.get("provenance", "synthetic_manual_development_data")
    samples: List[Dict[str, str]] = []
    for idx, item in enumerate(raw.get("samples", []), start=1):
        samples.append({
            "sample_id": f"S{idx:04d}",
            "text": str(item.get("text", "")),
            "intent": str(item.get("intent", "")),
            "source": str(item.get("source", source)),
            "group_id": str(item.get("group_id", f"grp_{idx:04d}")),
        })
    return raw, samples


def validate_dataset(samples: List[Dict[str, str]], min_per_class: int = 10) -> Dict[str, Any]:
    """
    Validates schema, labels, duplicates, contradictory labels, and class counts.
    Returns a structured report dict with `valid` boolean and `errors`/`warnings`.
    """
    errors: List[str] = []
    warnings: List[str] = []
    required_fields = {"sample_id", "text", "intent", "source", "group_id"}

    seen_exact: Dict[str, str] = {}
    seen_norm: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    class_counts: Counter = Counter()

    for row in samples:
        missing = required_fields - set(row.keys())
        if missing:
            errors.append(f"Row {row.get('sample_id', '?')} missing fields: {sorted(missing)}")
            continue
        text = row["text"].strip()
        intent = row["intent"].strip()
        if not text:
            errors.append(f"Row {row['sample_id']} has empty text.")
            continue
        if intent not in SUPPORTED_INTENTS:
            errors.append(f"Row {row['sample_id']} has unsupported intent '{intent}'.")
            continue

        class_counts[intent] += 1

        if text in seen_exact:
            errors.append(f"Exact duplicate text between {seen_exact[text]} and {row['sample_id']}: {text!r}")
        else:
            seen_exact[text] = row["sample_id"]

        norm = normalize_text(text)
        seen_norm[norm].append((row["sample_id"], intent))

    normalized_duplicates = 0
    contradictory_labels = 0
    for norm_text, entries in seen_norm.items():
        if len(entries) > 1:
            intents_set = {i for _, i in entries}
            ids = [sid for sid, _ in entries]
            if len(intents_set) > 1:
                contradictory_labels += 1
                errors.append(
                    f"Contradictory labels for normalized text {norm_text!r}: {entries}"
                )
            else:
                normalized_duplicates += 1
                warnings.append(
                    f"Normalized duplicate ({norm_text!r}) across IDs {ids} with same intent {next(iter(intents_set))}."
                )

    for intent in SUPPORTED_INTENTS:
        if class_counts[intent] < min_per_class:
            errors.append(
                f"Intent '{intent}' has only {class_counts[intent]} samples (min required: {min_per_class})."
            )

    return {
        "valid": len(errors) == 0,
        "total_samples": len(samples),
        "class_distribution": {k: class_counts[k] for k in SUPPORTED_INTENTS},
        "normalized_duplicate_groups": normalized_duplicates,
        "contradictory_label_groups": contradictory_labels,
        "errors": errors,
        "warnings": warnings,
    }


def _jaccard_tokens(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def check_split_leakage(
    train_rows: List[Dict[str, str]],
    val_rows: List[Dict[str, str]],
    test_rows: List[Dict[str, str]],
    near_dup_threshold: float = 0.85,
) -> Dict[str, Any]:
    """Checks exact, normalized, group_id, and high-overlap near-duplicate leakage across splits."""
    def _sets(rows):
        norm = {normalize_text(r["text"]) for r in rows}
        groups = {r["group_id"] for r in rows}
        return norm, groups

    tr_norm, tr_grp = _sets(train_rows)
    va_norm, va_grp = _sets(val_rows)
    te_norm, te_grp = _sets(test_rows)

    norm_overlap_tr_va = sorted(tr_norm & va_norm)
    norm_overlap_tr_te = sorted(tr_norm & te_norm)
    norm_overlap_va_te = sorted(va_norm & te_norm)

    grp_overlap_tr_va = sorted(tr_grp & va_grp)
    grp_overlap_tr_te = sorted(tr_grp & te_grp)
    grp_overlap_va_te = sorted(va_grp & te_grp)

    near_dups_tr_te = []
    for te_row in test_rows:
        tn = normalize_text(te_row["text"])
        for tr_row in train_rows:
            if te_row["intent"] != tr_row["intent"]:
                continue
            rn = normalize_text(tr_row["text"])
            sim = _jaccard_tokens(tn, rn)
            if sim >= near_dup_threshold and len(tn.split()) >= 4:
                near_dups_tr_te.append({
                    "test_id": te_row["sample_id"],
                    "train_id": tr_row["sample_id"],
                    "jaccard": round(sim, 3),
                    "test_text": te_row["text"],
                    "train_text": tr_row["text"],
                })

    has_hard_leakage = any([
        norm_overlap_tr_va,
        norm_overlap_tr_te,
        norm_overlap_va_te,
        grp_overlap_tr_va,
        grp_overlap_tr_te,
        grp_overlap_va_te,
    ])

    return {
        "has_hard_leakage": has_hard_leakage,
        "normalized_overlap_train_val": len(norm_overlap_tr_va),
        "normalized_overlap_train_test": len(norm_overlap_tr_te),
        "normalized_overlap_val_test": len(norm_overlap_va_te),
        "group_overlap_train_val": len(grp_overlap_tr_va),
        "group_overlap_train_test": len(grp_overlap_tr_te),
        "group_overlap_val_test": len(grp_overlap_va_te),
        "near_duplicates_train_test": near_dups_tr_te,
    }


def stratified_group_split(
    samples: List[Dict[str, str]],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[Dict[str, str]], List[Dict[str, str]], List[Dict[str, str]]]:
    """
    Deterministic stratified split by `group_id` within each intent class.

    Ensures:
    - No `group_id` ever crosses train, validation, and test splits.
    - Every intent class contributes groups to train, validation, and test.
    - Reproducible ordering given `seed`.
    """
    rng = random.Random(seed)
    by_intent_groups: Dict[str, Dict[str, List[Dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for row in samples:
        by_intent_groups[row["intent"]][row["group_id"]].append(row)

    train_rows: List[Dict[str, str]] = []
    val_rows: List[Dict[str, str]] = []
    test_rows: List[Dict[str, str]] = []

    for intent in sorted(by_intent_groups.keys()):
        group_ids = sorted(by_intent_groups[intent].keys())
        rng.shuffle(group_ids)
        n_groups = len(group_ids)
        if n_groups < 3:
            raise ValueError(f"Intent '{intent}' needs at least 3 distinct group_ids for 3-way group split (got {n_groups}).")

        n_test = max(1, round(n_groups * test_ratio))
        n_val = max(1, round(n_groups * val_ratio))
        # Ensure at least 1 group remains for training
        while n_test + n_val >= n_groups:
            if n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break

        test_gids = set(group_ids[:n_test])
        val_gids = set(group_ids[n_test:n_test + n_val])

        for gid in group_ids:
            rows = by_intent_groups[intent][gid]
            if gid in test_gids:
                test_rows.extend(rows)
            elif gid in val_gids:
                val_rows.extend(rows)
            else:
                train_rows.extend(rows)

    return train_rows, val_rows, test_rows


def _write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    fieldnames = ["sample_id", "text", "intent", "source", "group_id"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})


def load_csv_split(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def build_and_save_splits(
    intents_path: Path = DEFAULT_INTENTS_PATH,
    output_dir: Path = DATA_DIR,
    seed: int = 42,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Dict[str, Any]:
    """Validates dataset, creates deterministic group-stratified splits, and saves CSVs + manifest."""
    raw, samples = load_raw_dataset(intents_path)
    validation = validate_dataset(samples)
    if not validation["valid"]:
        raise ValueError(f"Dataset validation failed: {validation['errors']}")

    train_rows, val_rows, test_rows = stratified_group_split(
        samples, val_ratio=val_ratio, test_ratio=test_ratio, seed=seed
    )
    leakage = check_split_leakage(train_rows, val_rows, test_rows)
    if leakage["has_hard_leakage"]:
        raise ValueError(f"Hard split leakage detected: {leakage}")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "train.csv", train_rows)
    _write_csv(output_dir / "validation.csv", val_rows)
    _write_csv(output_dir / "test.csv", test_rows)

    def _dist(rows):
        c = Counter(r["intent"] for r in rows)
        return {k: c[k] for k in SUPPORTED_INTENTS}

    manifest = {
        "dataset_name": raw.get("dataset_name"),
        "dataset_version": raw.get("dataset_version"),
        "dataset_sha256": compute_dataset_sha256(intents_path),
        "provenance": raw.get("provenance"),
        "seed": seed,
        "split_strategy": "stratified_by_group_id_within_intent",
        "counts": {
            "total": len(samples),
            "train": len(train_rows),
            "validation": len(val_rows),
            "test": len(test_rows),
        },
        "class_distribution": {
            "all": _dist(samples),
            "train": _dist(train_rows),
            "validation": _dist(val_rows),
            "test": _dist(test_rows),
        },
        "validation_report": validation,
        "leakage_report": leakage,
    }
    with open(output_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return manifest


if __name__ == "__main__":
    report = build_and_save_splits()
    print(json.dumps({
        "dataset_version": report["dataset_version"],
        "counts": report["counts"],
        "valid": report["validation_report"]["valid"],
        "hard_leakage": report["leakage_report"]["has_hard_leakage"],
        "near_duplicates_train_test": len(report["leakage_report"]["near_duplicates_train_test"]),
    }, indent=2))

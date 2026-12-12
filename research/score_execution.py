"""Score previously observed execution rows offline; never submit Cypher to a database."""
import argparse
from collections import Counter
import json
from pathlib import Path


def read_index(path):
    index = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["id"]
        if not isinstance(key, str) or not key or key in index:
            raise ValueError(f"invalid or duplicate case id: {key!r}")
        index[key] = row
    return index


def canonical(rows):
    if not isinstance(rows, list) or any(not isinstance(row, list) for row in rows):
        raise ValueError("expected rows as a list of row-value lists")
    return [json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) for row in rows]


def compare(reference, observed):
    if not reference:
        raise ValueError("reference set is empty")
    extra = set(observed) - set(reference)
    if extra:
        raise ValueError(f"unexpected prediction IDs: {sorted(extra)}")
    metrics, by_kind, details = Counter(), {}, {}
    for key, case in reference.items():
        ordered = case.get("ordered", False)
        if type(ordered) is not bool:
            raise ValueError(f"{key}: ordered must be Boolean")
        target = canonical(case["expected_rows"])
        informative = bool(target) and all(any(v is not None for v in row) for row in case["expected_rows"])
        metrics["informative_cases" if informative else "empty_or_null_cases"] += 1
        predicted = observed.get(key)
        if predicted is None:
            result = "missing"
        elif predicted.get("status", "ok") == "execution_error":
            result = "execution_error"
        elif predicted.get("status", "ok") != "ok":
            raise ValueError(f"{key}: invalid prediction status")
        else:
            actual = canonical(predicted["rows"])
            same = actual == target if ordered else Counter(actual) == Counter(target)
            result = "correct" if same else "wrong_rows"
        metrics[result] += 1
        if result == "correct" and informative:
            metrics["informative_correct"] += 1
        kind = case.get("kind", "other")
        by_kind.setdefault(kind, Counter())[result] += 1
        details[key] = result
    return {"cases": len(reference), **metrics, "accuracy": metrics["correct"] / len(reference),
            "by_kind": by_kind, "status_by_id": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", help="JSONL: id, expected_rows, optional ordered and kind")
    parser.add_argument("observed", help="JSONL: id, rows or status=execution_error")
    args = parser.parse_args()
    print(json.dumps(compare(read_index(args.reference), read_index(args.observed)), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

"""Score complete independent NLVR label reviews, opening the key last."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html.parser
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

VALID_JUDGMENTS = {"true", "false", "ambiguous"}
VALID_CONFIDENCE = {"", "high", "medium", "low"}
RESPONSE_COLUMNS = ["review_id", "judgment", "confidence", "note"]
BOOTSTRAP_REPLICATES = 10_000


class _ArticleIds(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "article":
            values = dict(attrs)
            item_id = values.get("data-id")
            if isinstance(item_id, str):
                self.ids.append(item_id)


def _page_ids(path: Path, expected_sha256: str) -> list[str]:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"review HTML hash mismatch: {path.name}")
    parser = _ArticleIds()
    parser.feed(content.decode("utf-8"))
    if not parser.ids or len(parser.ids) != len(set(parser.ids)):
        raise ValueError(f"review HTML has no unique item IDs: {path.name}")
    return parser.ids


def _load_complete_csv(path: Path, expected_ids: set[str]) -> dict[str, dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"review response is missing: {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != RESPONSE_COLUMNS:
            raise ValueError(f"unexpected response columns in {path.name}")
        rows: dict[str, dict[str, str]] = {}
        for row in reader:
            item_id = (row.get("review_id") or "").strip()
            if not item_id or item_id in rows:
                raise ValueError(f"missing or duplicate review_id in {path.name}")
            judgment = (row.get("judgment") or "").strip().casefold()
            confidence = (row.get("confidence") or "").strip().casefold()
            if judgment not in VALID_JUDGMENTS or confidence not in VALID_CONFIDENCE:
                raise ValueError(f"invalid or incomplete judgment in {path.name}")
            rows[item_id] = {
                "judgment": judgment,
                "confidence": confidence,
                "note": (row.get("note") or "").strip(),
            }
    if set(rows) != expected_ids:
        missing = expected_ids - rows.keys()
        extra = rows.keys() - expected_ids
        raise ValueError(
            f"response is not complete for {path.name}: missing={len(missing)}, extra={len(extra)}"
        )
    return rows


def _bootstrap_interval(values: list[int], seed: int) -> list[float] | None:
    if not values:
        return None
    rng = random.Random(seed)
    means = []
    for _ in range(BOOTSTRAP_REPLICATES):
        means.append(sum(rng.choices(values, k=len(values))) / len(values))
    means.sort()
    return [means[int(0.025 * len(means))], means[int(0.975 * len(means))]]


def _review_metrics(
    responses: dict[str, dict[str, str]],
    key_rows_by_review_id: dict[str, dict[str, Any]],
    reviewer: str,
) -> dict[str, Any]:
    determinate = []
    ambiguous = 0
    for review_id, response in responses.items():
        label = key_rows_by_review_id[review_id]["publisher_final_label"]
        judgment = response["judgment"]
        if judgment == "ambiguous":
            ambiguous += 1
        else:
            determinate.append(int(judgment == label))
    correct = sum(determinate)
    return {
        "reviewer": reviewer,
        "items": len(responses),
        "ambiguous": ambiguous,
        "ambiguous_fraction": ambiguous / len(responses) if responses else None,
        "determinate": len(determinate),
        "agreement_with_publisher_final_label_when_determinate": (
            correct / len(determinate) if determinate else None
        ),
        "determinate_95pct_component_bootstrap_interval": _bootstrap_interval(
            determinate, seed=20261205 + ord(reviewer)
        ),
        "component_units": len(responses),
    }


def score_reviews(
    reviewer_dir: Path,
    reviewer_a_csv: Path,
    reviewer_b_csv: Path,
    restricted_key_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    if output_path.exists():
        raise FileExistsError(f"refusing to overwrite score output: {output_path}")
    receipt_path = reviewer_dir / "reviewer-package-receipt.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("format") != "nlvr_blind_label_review_package_v1":
        raise ValueError("unsupported review package receipt")
    ids_a = _page_ids(reviewer_dir / "reviewer-A.html", receipt["reviewer_files_sha256"]["A"])
    ids_b = _page_ids(reviewer_dir / "reviewer-B.html", receipt["reviewer_files_sha256"]["B"])
    if len(ids_a) != receipt.get("items") or len(ids_b) != receipt.get("items"):
        raise ValueError("review forms do not contain the expected frozen sample size")

    # Complete both forms before opening any label mapping or source metadata.
    response_a = _load_complete_csv(reviewer_a_csv, set(ids_a))
    response_b = _load_complete_csv(reviewer_b_csv, set(ids_b))

    key_bytes = restricted_key_path.read_bytes()
    if hashlib.sha256(key_bytes).hexdigest() != receipt.get("restricted_key_sha256"):
        raise ValueError("restricted key hash differs from the package receipt")
    key = json.loads(key_bytes)
    if key.get("format") != "nlvr_blind_label_review_restricted_key_v1":
        raise ValueError("unsupported restricted key")
    key_rows = key.get("rows")
    if not isinstance(key_rows, list) or len(key_rows) != len(ids_a):
        raise ValueError("restricted key row count differs from reviewer sample")
    key_a = {row["reviewer_ids"]["A"]: row for row in key_rows}
    key_b = {row["reviewer_ids"]["B"]: row for row in key_rows}
    if set(key_a) != set(ids_a) or set(key_b) != set(ids_b):
        raise ValueError("restricted key aliases differ from review pages")
    if len({row["source_component_id"] for row in key_rows}) != len(key_rows):
        raise ValueError("restricted key contains repeated source components")

    match_a = _review_metrics(response_a, key_a, "A")
    match_b = _review_metrics(response_b, key_b, "B")
    pair_labels = [
        (
            response_a[row["reviewer_ids"]["A"]]["judgment"],
            response_b[row["reviewer_ids"]["B"]]["judgment"],
        )
        for row in key_rows
    ]
    observed = Counter(left == right for left, right in pair_labels)
    class_counts_a = Counter(response_a[item_id]["judgment"] for item_id in ids_a)
    class_counts_b = Counter(response_b[item_id]["judgment"] for item_id in ids_b)
    expected_agreement = sum(
        class_counts_a[label] * class_counts_b[label] for label in VALID_JUDGMENTS
    ) / len(pair_labels) ** 2
    raw_agreement = observed[True] / len(pair_labels)
    result = {
        "format": "nlvr_blind_label_review_score_v1",
        "source_revision": key["source_revision"],
        "sample_seed": key["sample_seed"],
        "items": len(key_rows),
        "uncertainty_method": {
            "name": "percentile bootstrap over sampled components",
            "components_per_resample": len(key_rows),
            "replicates": BOOTSTRAP_REPLICATES,
            "seeds": {"A": 20261205 + ord("A"), "B": 20261205 + ord("B")},
        },
        "reviewer_a": {**match_a, "judgment_counts": dict(class_counts_a)},
        "reviewer_b": {**match_b, "judgment_counts": dict(class_counts_b)},
        "inter_reviewer": {
            "raw_agreement": raw_agreement,
            "cohen_kappa_three_class": (
                (raw_agreement - expected_agreement) / (1 - expected_agreement)
                if expected_agreement < 1
                else None
            ),
            "agreement_count": observed[True],
            "disagreement_count": observed[False],
        },
        "interpretation": (
            "agreement with the publisher's final training label is not proof of semantic truth; "
            "ambiguous judgments are reported separately"
        ),
        "publisher_labels_changed": False,
        "evaluation_split_accessed": False,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer-dir", type=Path, required=True)
    parser.add_argument("--reviewer-a-csv", type=Path, required=True)
    parser.add_argument("--reviewer-b-csv", type=Path, required=True)
    parser.add_argument("--restricted-key", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            score_reviews(
                args.reviewer_dir,
                args.reviewer_a_csv,
                args.reviewer_b_csv,
                args.restricted_key,
                args.output,
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

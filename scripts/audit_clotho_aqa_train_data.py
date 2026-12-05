"""Audit Clotho-AQA training annotations without loading audio or official held-out labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SOURCE_ID = "zenodo:6473207"
SPLIT_NAMESPACE = "tiny-omni-decision:clotho-aqa:train-only:v1"
EXPECTED_TRAIN_MD5 = {
    "clotho_aqa_train.csv": "508513b91001ab17e641eaaa162ca045",
    "clotho_aqa_metadata.csv": "e555d8a5a4b275ca7c437a33c0739d65",
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_text(value: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", value.casefold()).split())


def _license_class(value: str | None) -> str:
    license_url = (value or "").strip().casefold()
    if not license_url:
        return "MISSING_LICENSE"
    if "creativecommons.org/publicdomain/zero/" in license_url:
        return "CC0"
    if re.search(r"creativecommons\.org/licenses/by(?:/[0-9.]+)?/?(?:$|\?)", license_url):
        return "CC-BY"
    if "creativecommons.org/licenses/by-nc" in license_url:
        return "CC-BY-NC"
    return "OTHER_OR_UNRESOLVED"


def _read_csv(path: Path) -> tuple[list[dict[str, str]], bytes]:
    raw = path.read_bytes()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream)), raw


def audit_rows(
    train_rows: list[dict[str, str]],
    metadata_rows: list[dict[str, str]],
    *,
    train_sha256: str = "fixture",
    metadata_sha256: str = "fixture",
    dev_fraction: float = 0.40,
    seed: int = 17,
) -> dict[str, Any]:
    """Summarize train-only support and a deterministic uploader-group split.

    Audio is never opened. The split uses the dataset's uploader field as a
    conservative source-group proxy; this is not a speaker identity claim.
    """
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between zero and one")

    required_train = {"file_name", "QuestionText", "answer", "confidence"}
    if train_rows and not required_train.issubset(train_rows[0]):
        raise ValueError("train annotation CSV is missing required columns")
    required_meta = {"file_name", "manufacturer", "license", "sound_link"}
    if metadata_rows and not required_meta.issubset(metadata_rows[0]):
        raise ValueError("metadata CSV is missing required columns")

    metadata = {row["file_name"].strip(): row for row in metadata_rows}
    by_asset: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in train_rows:
        file_name = row["file_name"].strip()
        question = row["QuestionText"].strip()
        if not file_name or not question:
            raise ValueError("train annotations contain an empty asset or question")
        by_asset[file_name].append(row)

    asset_license_counts: Counter[str] = Counter()
    group_for_asset: dict[str, str] = {}
    eligible_assets: set[str] = set()
    sound_links: Counter[str] = Counter()
    missing_uploader_assets = 0
    for file_name in sorted(by_asset):
        metadata_row = metadata.get(file_name)
        license_name = (
            "MISSING_METADATA"
            if metadata_row is None
            else _license_class(metadata_row.get("license"))
        )
        asset_license_counts[license_name] += 1
        if metadata_row is None or license_name not in {"CC0", "CC-BY"}:
            continue
        uploader = metadata_row.get("manufacturer", "").strip()
        if not uploader:
            missing_uploader_assets += 1
            continue
        group_id = _sha256(f"{SPLIT_NAMESPACE}:{uploader}".encode())
        group_for_asset[file_name] = group_id
        eligible_assets.add(file_name)
        sound_link = metadata_row.get("sound_link", "").strip()
        if sound_link:
            sound_links[sound_link] += 1

    uploader_groups = sorted(set(group_for_asset.values()))
    group_order = sorted(
        uploader_groups,
        key=lambda group_id: hashlib.sha256(
            f"{SPLIT_NAMESPACE}:seed={seed}:{group_id}".encode()
        ).hexdigest(),
    )
    dev_group_count = math.ceil(len(group_order) * dev_fraction)
    dev_groups = set(group_order[:dev_group_count])
    split_by_asset = {
        file_name: "development" if group_id in dev_groups else "train"
        for file_name, group_id in group_for_asset.items()
    }

    question_rows: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    normalized_question_raw_forms: dict[tuple[str, str], set[str]] = defaultdict(set)
    normalized_question_rows: Counter[tuple[str, str]] = Counter()
    for row in train_rows:
        file_name = row["file_name"].strip()
        raw_question = row["QuestionText"].strip()
        normalized_question = _normalize_text(raw_question)
        question_rows[(file_name, raw_question)].append(row)
        normalized_question_raw_forms[(file_name, normalized_question)].add(raw_question)
        normalized_question_rows[(file_name, normalized_question)] += 1

    binary_questions: list[dict[str, Any]] = []
    response_rows_per_question: Counter[int] = Counter()
    for (file_name, raw_question), responses in question_rows.items():
        response_rows_per_question[len(responses)] += 1
        if file_name not in eligible_assets:
            continue
        answers = [_normalize_text(response["answer"]) for response in responses]
        if not answers or any(answer not in {"yes", "no"} for answer in answers):
            continue
        yes_votes = answers.count("yes")
        no_votes = answers.count("no")
        binary_questions.append(
            {
                "asset": file_name,
                "query": _normalize_text(raw_question),
                "yes_votes": yes_votes,
                "no_votes": no_votes,
                "responses": len(answers),
                "split": split_by_asset[file_name],
                "group": group_for_asset[file_name],
            }
        )

    per_split: dict[str, dict[str, Any]] = {}
    for split_name in ("train", "development"):
        assets = {row["asset"] for row in binary_questions if row["split"] == split_name}
        groups = {row["group"] for row in binary_questions if row["split"] == split_name}
        selected_questions = [
            row for row in binary_questions if row["split"] == split_name
        ]
        yes_votes = sum(row["yes_votes"] for row in selected_questions)
        no_votes = sum(row["no_votes"] for row in selected_questions)
        unanimous = sum(
            row["yes_votes"] == 0 or row["no_votes"] == 0
            for row in selected_questions
        )
        majority_correct_votes = sum(
            max(row["yes_votes"], row["no_votes"]) for row in selected_questions
        )
        per_split[split_name] = {
            "independent_uploader_groups": len(groups),
            "unique_assets": len(assets),
            "binary_question_groups": len(selected_questions),
            "annotator_votes": yes_votes + no_votes,
            "yes_votes": yes_votes,
            "no_votes": no_votes,
            "unanimous_question_groups": unanimous,
            "majority_agreement_rate": round(
                majority_correct_votes / (yes_votes + no_votes), 6
            )
            if yes_votes + no_votes
            else None,
        }

    train_template_votes: dict[str, Counter[str]] = defaultdict(Counter)
    train_prior = Counter()
    for row in binary_questions:
        if row["split"] != "train":
            continue
        train_template_votes[row["query"]].update(
            {"yes": row["yes_votes"], "no": row["no_votes"]}
        )
        train_prior.update({"yes": row["yes_votes"], "no": row["no_votes"]})
    fallback = "yes" if train_prior["yes"] >= train_prior["no"] else "no"
    dev_questions = [row for row in binary_questions if row["split"] == "development"]
    query_only_expected_correct = 0.0
    global_prior_expected_correct = 0.0
    query_seen = 0
    for row in dev_questions:
        prior_votes = row["yes_votes"] if fallback == "yes" else row["no_votes"]
        global_prior_expected_correct += prior_votes / row["responses"]
        template_votes = train_template_votes.get(row["query"])
        if template_votes:
            query_seen += 1
            prediction = "yes" if template_votes["yes"] >= template_votes["no"] else "no"
        else:
            prediction = fallback
        selected_votes = row["yes_votes"] if prediction == "yes" else row["no_votes"]
        query_only_expected_correct += selected_votes / row["responses"]

    split_assignment = sorted(
        (
            _sha256(file_name.encode()),
            group_for_asset[file_name],
            split_by_asset[file_name],
        )
        for file_name in eligible_assets
    )
    within_asset_duplicate_questions = sum(
        len(raw_forms) > 1 for raw_forms in normalized_question_raw_forms.values()
    )

    return {
        "schema_version": 1,
        "source_id": SOURCE_ID,
        "scope": "official train annotations and metadata only; no audio or held-out labels",
        "source_hashes": {
            "train_csv_sha256": train_sha256,
            "metadata_csv_sha256": metadata_sha256,
        },
        "split_protocol": {
            "seed": seed,
            "development_fraction_of_uploader_groups": dev_fraction,
            "group_unit": "hashed metadata manufacturer/uploader field",
            "group_count": len(uploader_groups),
            "development_group_count": dev_group_count,
            "train_group_count": len(uploader_groups) - dev_group_count,
            "group_overlap": 0,
            "asset_assignment_sha256": _sha256(
                json.dumps(split_assignment, separators=(",", ":")).encode()
            ),
            "status": "preliminary deterministic split candidate; not a frozen model evaluation",
        },
        "source_support": {
            "train_assets": len(by_asset),
            "license_counts_by_asset": dict(sorted(asset_license_counts.items())),
            "product_reusable_assets_cc0_or_cc_by": len(eligible_assets),
            "eligible_assets_missing_uploader": missing_uploader_assets,
            "unique_nonempty_sound_links_in_eligible_assets": len(sound_links),
            "reused_sound_links_in_eligible_assets": sum(
                count > 1 for count in sound_links.values()
            ),
            "annotation_rows": len(train_rows),
            "exact_question_groups_all_train_assets": len(question_rows),
            "response_rows_per_exact_question_group": dict(
                sorted(response_rows_per_question.items())
            ),
            "within_asset_normalized_question_collisions": within_asset_duplicate_questions,
        },
        "binary_qa_task": {
            "definition": (
                "retain each exact asset/question group whose recorded answers "
                "are all yes/no"
            ),
            "groups": len(binary_questions),
            "by_split": per_split,
            "groups_with_more_than_three_annotator_responses": sum(
                row["responses"] > 3 for row in binary_questions
            ),
            "groups_with_annotator_ties": sum(
                row["yes_votes"] == row["no_votes"] for row in binary_questions
            ),
            "query_only_control": {
                "dev_groups_with_query_seen_in_train": query_seen,
                "dev_groups_total": len(dev_questions),
                "expected_annotator_agreement": round(
                    query_only_expected_correct / len(dev_questions), 6
                )
                if dev_questions
                else None,
                "global_train_majority_expected_annotator_agreement": round(
                    global_prior_expected_correct / len(dev_questions), 6
                )
                if dev_questions
                else None,
            },
        },
        "limitations": [
            "uploader identity is a source-group proxy, not a verified speaker "
            "or recording-session identity",
            "audio payloads and byte/perceptual overlap were not inspected",
            "audio rights are per-file; only CC0 and CC-BY assets are counted as eligible",
            "annotation agreement is not an objective truth ceiling; preserve vote "
            "distributions and ties",
            "query-only control is a metadata heuristic, not a trained baseline",
            "official validation, official test, and sealed-audit data were not read",
        ],
    }


def run_audit(train_csv: Path, metadata_csv: Path) -> dict[str, Any]:
    train_rows, train_bytes = _read_csv(train_csv)
    metadata_rows, metadata_bytes = _read_csv(metadata_csv)
    train_md5 = hashlib.md5(train_bytes).hexdigest()  # noqa: S324 - upstream MD5 receipt check
    metadata_md5 = hashlib.md5(metadata_bytes).hexdigest()  # noqa: S324 - upstream MD5 receipt check
    if train_csv.name in EXPECTED_TRAIN_MD5 and train_md5 != EXPECTED_TRAIN_MD5[train_csv.name]:
        raise ValueError("train CSV does not match the pinned Zenodo file checksum")
    if (
        metadata_csv.name in EXPECTED_TRAIN_MD5
        and metadata_md5 != EXPECTED_TRAIN_MD5[metadata_csv.name]
    ):
        raise ValueError("metadata CSV does not match the pinned Zenodo file checksum")
    result = audit_rows(
        train_rows,
        metadata_rows,
        train_sha256=_sha256(train_bytes),
        metadata_sha256=_sha256(metadata_bytes),
    )
    result["source_hashes"]["train_csv_md5"] = train_md5
    result["source_hashes"]["metadata_csv_md5"] = metadata_md5
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(args.train_csv, args.metadata_csv)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": "AUDIT_COMPLETE"}))


if __name__ == "__main__":
    main()

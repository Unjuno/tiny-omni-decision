"""Audit LibriSpeech train-other-500 group support using CHAPTERS.TXT only."""

from __future__ import annotations

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEED = 17
BASELINE_SUBSETS = {
    "train-clean-100",
    "train-clean-360",
    "dev-clean",
    "dev-other",
}
TARGET_SUBSET = "train-other-500"
KEY_FIELDS = ("reader_id", "project_id", "book_id", "normalized_project_title")
EXPECTED_CHAPTERS_SHA256 = "2e9db25c250a143b031ca003180acfce84b364e31fbc79250e306303e6f25306"
EXPECTED_LICENSE_SHA256 = "908b0b565ae9bf61b7b41447cb0b83564f320375723bcc884ec30e5537a0d5dc"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_title(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def parse_chapters(lines: Iterable[str]) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    fields = (
        "chapter_id",
        "reader_id",
        "minutes",
        "subset",
        "project_id",
        "book_id",
        "chapter_title",
        "project_title",
    )
    for line in lines:
        if not line.strip() or line.lstrip().startswith(";"):
            continue
        values = [value.strip() for value in line.split("|")]
        if len(values) != len(fields):
            continue
        row = dict(zip(fields, values, strict=True))
        if not row["chapter_id"].isdigit():
            continue
        row["normalized_project_title"] = normalize_title(row["project_title"])
        if any(not row[key] for key in KEY_FIELDS):
            raise ValueError("chapter record has an empty identity key")
        records.append(row)
    ids = [row["chapter_id"] for row in records]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chapter ID")
    return records


def _rank(row: dict[str, str], seed: int) -> str:
    payload = ":".join([str(seed), row["chapter_id"], *(row[key] for key in KEY_FIELDS)])
    return hashlib.sha256(payload.encode()).hexdigest()


def select_independent_groups(
    rows: list[dict[str, str]], *, seed: int = SEED
) -> list[dict[str, str]]:
    used: dict[str, set[str]] = {key: set() for key in KEY_FIELDS}
    selected: list[dict[str, str]] = []
    for row in sorted(rows, key=lambda item: (_rank(item, seed), item["chapter_id"])):
        if any(row[key] in used[key] for key in KEY_FIELDS):
            continue
        selected.append(row)
        for key in KEY_FIELDS:
            used[key].add(row[key])
    return selected


def audit_records(records: list[dict[str, str]], *, seed: int = SEED) -> dict[str, Any]:
    baseline = [row for row in records if row["subset"] in BASELINE_SUBSETS]
    candidates = [row for row in records if row["subset"] == TARGET_SUBSET]
    baseline_keys = {key: {row[key] for row in baseline} for key in KEY_FIELDS}
    eligible = [
        row for row in candidates if all(row[key] not in baseline_keys[key] for key in KEY_FIELDS)
    ]
    selected = select_independent_groups(eligible, seed=seed)
    exclusion_reasons = Counter()
    for row in candidates:
        for key in KEY_FIELDS:
            if row[key] in baseline_keys[key]:
                exclusion_reasons[key] += 1
                break
    order_hash = hashlib.sha256(
        "\n".join(row["chapter_id"] for row in selected).encode()
    ).hexdigest()
    return {
        "seed": seed,
        "counts": {
            "baseline_chapters": len(baseline),
            "target_chapters": len(candidates),
            "target_chapters_disjoint_from_baseline_on_all_keys": len(eligible),
            "greedy_multi_key_independent_groups": len(selected),
            "unique_target_readers": len({row["reader_id"] for row in eligible}),
            "unique_target_projects": len({row["project_id"] for row in eligible}),
            "unique_target_books": len({row["book_id"] for row in eligible}),
            "unique_target_normalized_titles": len(
                {row["normalized_project_title"] for row in eligible}
            ),
        },
        "excluded_candidate_first_colliding_key_counts": dict(sorted(exclusion_reasons.items())),
        "selected_chapter_order_sha256": order_hash,
        "selected_candidate_rows": selected,
    }


def run_audit(chapters_path: Path, output_path: Path, *, seed: int = SEED) -> dict[str, Any]:
    external_rows = output_path.with_name("selected-candidate-rows.json")
    if output_path.exists() or external_rows.exists():
        raise FileExistsError("output path must be new; previous artifacts are not overwritten")
    source_hash = sha256_file(chapters_path)
    license_hash = sha256_file(chapters_path.with_name("LICENSE.TXT"))
    if source_hash != EXPECTED_CHAPTERS_SHA256:
        raise ValueError("pinned CHAPTERS.TXT SHA-256 mismatch")
    if license_hash != EXPECTED_LICENSE_SHA256:
        raise ValueError("pinned LICENSE.TXT SHA-256 mismatch")
    records = parse_chapters(chapters_path.read_text(encoding="utf-8").splitlines())
    result = audit_records(records, seed=seed)
    return {
        "schema_version": 1,
        "id": "librispeech-other500-group-support-20261209",
        "status": "METADATA_CANDIDATE_ONLY_TASK_SUPPORT_AND_PRETRAIN_EXPOSURE_OPEN",
        "created_utc": datetime.now(UTC).isoformat(),
        "source": {
            "name": "LibriSpeech SLR12",
            "metadata_file": "CHAPTERS.TXT",
            "metadata_sha256": source_hash,
            "license_file_sha256": license_hash,
            "license_text": "CC BY 4.0 per local LICENSE.TXT and OpenSLR SLR12",
            "metadata_scope": "public TRAIN chapter metadata; no transcript or audio payload",
        },
        "method": {
            "quarantined_subsets": sorted(BASELINE_SUBSETS),
            "candidate_subset": TARGET_SUBSET,
            "baseline_exclusion_keys": list(KEY_FIELDS),
            "independent_selection_keys": list(KEY_FIELDS),
            "selection": "seeded SHA-256 rank, greedy no-reuse across every key",
        },
        "scope": {
            "audio_read": False,
            "transcripts_read": False,
            "existing_checkpoints_read": False,
            "model_loaded": False,
            "gpu_used": False,
            "download_performed": False,
            "sealed_audit_accessed": False,
        },
        "results": {
            key: value
            for key, value in result.items()
            if key != "selected_candidate_rows"
        },
        "selected_candidate_rows_external_only": True,
        "limitations": [
            "Group counts do not prove four-choice option support or task label quality.",
            (
                "A DistilHuBERT checkpoint pretrained on LibriSpeech may have seen this "
                "audio; audit exact exposure before claiming independent generalization."
            ),
            "Metadata eligibility does not establish model-level privacy or product quality.",
        ],
        "_selected_candidate_rows": result["selected_candidate_rows"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chapters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run_audit(args.chapters, args.output)
    rows = result.pop("_selected_candidate_rows")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    external_rows = args.output.with_name("selected-candidate-rows.json")
    external_rows.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["results"], indent=2))


if __name__ == "__main__":
    main()

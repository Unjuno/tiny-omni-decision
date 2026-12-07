"""Select a deterministic, uploader-disjoint Open Images TRAIN rights pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

CC_BY_2_LICENSES = {
    "https://creativecommons.org/licenses/by/2.0/",
    "http://creativecommons.org/licenses/by/2.0/",
}
REQUIRED_COLUMNS = {
    "ImageID",
    "Subset",
    "OriginalLandingURL",
    "License",
    "AuthorProfileURL",
    "Author",
    "Title",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(
    metadata_path: Path,
    expected_sha256: str,
    sample_size: int = 20,
    seed: int = 17,
) -> dict[str, Any]:
    actual_hash = _sha256(metadata_path)
    if actual_hash.lower() != expected_sha256.lower():
        raise ValueError("metadata SHA-256 does not match the pinned receipt")
    if sample_size < 1:
        raise ValueError("sample size must be positive")

    total_rows = 0
    train_rows = 0
    candidate_rows = 0
    best_by_author: dict[str, tuple[str, dict[str, str]]] = {}
    with metadata_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError("image metadata CSV lacks required columns")
        seen_image_ids: set[str] = set()
        for row in reader:
            total_rows += 1
            if row["Subset"].strip().lower() != "train":
                continue
            train_rows += 1
            image_id = row["ImageID"].strip()
            author_group = row["AuthorProfileURL"].strip()
            landing_url = row["OriginalLandingURL"].strip()
            if not image_id or not author_group or not landing_url:
                continue
            if row["License"].strip() not in CC_BY_2_LICENSES:
                continue
            candidate_rows += 1
            if image_id in seen_image_ids:
                raise ValueError("duplicate train image ID in metadata")
            seen_image_ids.add(image_id)
            rank = hashlib.sha256(f"{seed}:{image_id}".encode()).hexdigest()
            prior = best_by_author.get(author_group)
            if prior is None or rank < prior[0]:
                best_by_author[author_group] = (rank, row)

    selected = sorted(best_by_author.values(), key=lambda item: (item[0], item[1]["ImageID"]))[
        :sample_size
    ]
    if len(selected) < sample_size:
        raise ValueError("not enough distinct eligible uploader groups")
    fields = sorted(REQUIRED_COLUMNS)
    return {
        "schema_version": 1,
        "seed": seed,
        "sample_size": sample_size,
        "selection_rule": (
            "Keep the minimum SHA-256 rank(seed:ImageID) row per distinct AuthorProfileURL "
            "among TRAIN rows whose metadata License is exactly CC BY 2.0; take the lowest ranks."
        ),
        "input": {
            "basename": metadata_path.name,
            "bytes": metadata_path.stat().st_size,
            "sha256": actual_hash,
            "total_rows": total_rows,
            "train_rows": train_rows,
            "eligible_cc_by_2_rows": candidate_rows,
            "eligible_unique_author_groups": len(best_by_author),
        },
        "records": [
            {key: row[key].strip() for key in fields}
            | {"selection_rank": rank, "rights_review_status": "UNREVIEWED"}
            for rank, row in selected
        ],
        "media_downloaded": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--sample-size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = prepare(args.metadata, args.expected_sha256, args.sample_size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

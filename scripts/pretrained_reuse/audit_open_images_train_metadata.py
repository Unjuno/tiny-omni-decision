"""Metadata-only, author-grouped Open Images V7 train audit."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Any

COMMERCIAL_LICENSES = {
    "https://creativecommons.org/licenses/by/4.0/",
    "https://creativecommons.org/publicdomain/zero/1.0/",
}
HUMAN_SOURCES = {"verification", "crowdsource-verification"}


def _group_split(author_profile_url: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{author_profile_url}".encode()).digest()
    return "validation" if int.from_bytes(digest[:8], "big") % 5 == 0 else "train"


def _read_metadata(
    connection: sqlite3.Connection, path: Path, source_split: str, seed: int
) -> tuple[int, Counter[str], set[str]]:
    rows = 0
    licenses: Counter[str] = Counter()
    authors: set[str] = set()
    pending: list[tuple[str, str, str, str, str, int, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"ImageID", "License", "AuthorProfileURL", "OriginalMD5", "OriginalSize"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} missing expected columns: {sorted(required)}")
        for row in reader:
            image_id = row["ImageID"].strip().lower()
            author = row["AuthorProfileURL"].strip()
            license_uri = row["License"].strip()
            try:
                original_size = int(row["OriginalSize"] or 0)
            except ValueError:
                original_size = 0
            split = (
                _group_split(author, seed) if source_split == "train" and author else "unassigned"
            )
            pending.append(
                (
                    image_id,
                    source_split,
                    license_uri,
                    author,
                    row["OriginalMD5"].strip(),
                    original_size,
                    split,
                )
            )
            rows += 1
            licenses[license_uri or "UNKNOWN"] += 1
            if author:
                authors.add(author)
            if len(pending) >= 20_000:
                connection.executemany(
                    "INSERT OR IGNORE INTO images VALUES (?, ?, ?, ?, ?, ?, ?)", pending
                )
                pending.clear()
        if pending:
            connection.executemany(
                "INSERT OR IGNORE INTO images VALUES (?, ?, ?, ?, ?, ?, ?)", pending
            )
    return rows, licenses, authors


def audit(
    train_metadata: Path,
    validation_metadata: Path,
    human_labels: Path,
    class_descriptions: Path | None = None,
    *,
    seed: int = 17,
    temporary_directory: Path | None = None,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(
        prefix="open-images-audit-", dir=temporary_directory
    ) as temporary:
        db_path = Path(temporary) / "audit.sqlite"
        with closing(sqlite3.connect(db_path)) as connection:
            connection.execute("PRAGMA temp_store = MEMORY")
            connection.executescript(
                """
                CREATE TABLE images (
                    image_id TEXT PRIMARY KEY,
                    source_split TEXT NOT NULL,
                    license TEXT NOT NULL,
                    author TEXT NOT NULL,
                    original_md5 TEXT NOT NULL,
                    original_size INTEGER NOT NULL,
                    author_split TEXT NOT NULL
                );
                CREATE TABLE labels (
                    image_id TEXT NOT NULL, label_name TEXT NOT NULL, confidence REAL NOT NULL,
                    source TEXT NOT NULL, PRIMARY KEY (image_id, label_name, confidence, source)
                );
                CREATE INDEX labels_image_idx ON labels(image_id);
                """
            )
            train_rows, train_licenses, train_authors = _read_metadata(
                connection, train_metadata, "train", seed
            )
            validation_rows, validation_licenses, validation_authors = _read_metadata(
                connection, validation_metadata, "official_validation", seed
            )
            connection.commit()
            overlap_authors = train_authors & validation_authors
            duplicate_md5, duplicate_train_rows = connection.execute(
                """SELECT COUNT(*), COALESCE(SUM(n),0) FROM (
                       SELECT COUNT(*) AS n FROM images
                       WHERE source_split='train' AND original_md5!=''
                       GROUP BY original_md5 HAVING COUNT(*)>1
                   )"""
            ).fetchone()

            label_rows = 0
            pending_labels: list[tuple[str, str, float, str]] = []
            with human_labels.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                required = {"ImageID", "Source", "LabelName", "Confidence"}
                if not required.issubset(reader.fieldnames or []):
                    raise ValueError(f"{human_labels} missing expected columns: {sorted(required)}")
                for row in reader:
                    source = row["Source"].strip().lower()
                    if source not in HUMAN_SOURCES:
                        continue
                    try:
                        confidence = float(row["Confidence"])
                    except ValueError:
                        continue
                    if confidence not in (0.0, 1.0):
                        continue
                    pending_labels.append(
                        (
                            row["ImageID"].strip().lower(),
                            row["LabelName"].strip(),
                            confidence,
                            source,
                        )
                    )
                    label_rows += 1
                    if len(pending_labels) >= 20_000:
                        connection.executemany(
                            "INSERT OR IGNORE INTO labels VALUES (?, ?, ?, ?)", pending_labels
                        )
                        pending_labels.clear()
                if pending_labels:
                    connection.executemany(
                        "INSERT OR IGNORE INTO labels VALUES (?, ?, ?, ?)", pending_labels
                    )
            connection.commit()
            joined_label_rows = connection.execute(
                """SELECT COUNT(*) FROM labels l JOIN images i USING(image_id)
                   WHERE i.source_split='train'"""
            ).fetchone()[0]
            conflicting_labels = connection.execute(
                """SELECT COUNT(*) FROM (
                       SELECT image_id, label_name FROM labels
                       GROUP BY image_id, label_name HAVING COUNT(DISTINCT confidence)>1
                   )"""
            ).fetchone()[0]

            class_names: dict[str, str] = {}
            if class_descriptions and class_descriptions.exists():
                with class_descriptions.open("r", encoding="utf-8", newline="") as handle:
                    for label_id, name in csv.reader(handle):
                        class_names[label_id] = name
            placeholders = ", ".join("?" for _ in COMMERCIAL_LICENSES)
            query = connection.execute(
                f"""WITH consistent_labels AS (
                       SELECT image_id, label_name, MIN(confidence) AS confidence
                       FROM labels GROUP BY image_id, label_name
                       HAVING COUNT(DISTINCT confidence)=1
                   )
                   SELECT l.label_name, l.confidence, i.author_split,
                          COUNT(DISTINCT i.image_id), COUNT(DISTINCT i.author)
                   FROM consistent_labels l JOIN images i USING(image_id)
                   WHERE i.source_split='train' AND i.author!=''
                     AND i.author_split IN ('train','validation')
                     AND i.license IN ({placeholders})
                     AND (i.original_md5='' OR i.original_md5 NOT IN (
                         SELECT original_md5 FROM images
                         WHERE source_split='train' AND original_md5!=''
                         GROUP BY original_md5 HAVING COUNT(*)>1
                     ))
                   GROUP BY l.label_name, l.confidence, i.author_split""",
                tuple(sorted(COMMERCIAL_LICENSES)),
            )
            class_counts: dict[str, dict[str, Any]] = {}
            for label_id, confidence, split, image_count, author_count in query:
                entry = class_counts.setdefault(
                    label_id,
                    {
                        "display_name": class_names.get(label_id, label_id),
                        **{
                            f"{cohort}_{polarity}_{unit}": 0
                            for cohort in ("train", "validation")
                            for polarity in ("positive", "negative")
                            for unit in ("images", "authors")
                        },
                    },
                )
                polarity = "positive" if confidence == 1.0 else "negative"
                entry[f"{split}_{polarity}_images"] += image_count
                entry[f"{split}_{polarity}_authors"] += author_count

    license_totals = Counter(train_licenses)
    eligible_license_rows = sum(
        count for license_uri, count in license_totals.items() if license_uri in COMMERCIAL_LICENSES
    )
    return {
        "schema_version": 1,
        "seed": seed,
        "metadata": {
            "train_rows": train_rows,
            "train_unique_authors": len(train_authors),
            "train_license_counts": dict(sorted(train_licenses.items())),
            "train_declared_cc_by_or_cc0_rows": eligible_license_rows,
            "official_validation_rows": validation_rows,
            "official_validation_unique_authors": len(validation_authors),
            "official_train_validation_author_overlap": len(overlap_authors),
            "train_duplicate_original_md5_groups": duplicate_md5,
            "train_rows_in_duplicate_original_md5_groups": duplicate_train_rows,
            "human_label_rows_in_v7_train_file": label_rows,
            "human_label_rows_joined_to_train_boxable_metadata": joined_label_rows,
            "human_image_label_pairs_with_conflicting_votes_excluded": conflicting_labels,
            "classes_with_eligible_human_labels": len(class_counts),
        },
        "class_counts": class_counts,
        "limitations": [
            (
                "Publisher license metadata is declarative; individual Flickr rights are "
                "not reverified."
            ),
            "Only explicit human binary labels are retained; unlabeled classes are not negatives.",
            "The author holdout is development data within official train, not a sealed audit.",
            (
                "Duplicate removal uses publisher OriginalMD5; image pixels and perceptual "
                "duplicates were not checked."
            ),
            (
                "Official validation metadata was used only to quantify author overlap; its "
                "labels/test files were not read."
            ),
            (
                "Labels are V7 and join the publisher-linked 2018_04 train boxable "
                "snapshot by image ID."
            ),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-metadata", type=Path, required=True)
    parser.add_argument("--validation-metadata", type=Path, required=True)
    parser.add_argument("--human-labels", type=Path, required=True)
    parser.add_argument("--class-descriptions", type=Path)
    parser.add_argument("--temporary-directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = audit(
        args.train_metadata,
        args.validation_metadata,
        args.human_labels,
        args.class_descriptions,
        seed=args.seed,
        temporary_directory=args.temporary_directory,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["metadata"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

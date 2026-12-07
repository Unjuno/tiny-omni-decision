"""Audit Open Images train labels and per-image license metadata without media."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SOURCE_REVISION = "open-images-train-metadata-2018_04-plus-human-labels-v5"
METADATA_URL = (
    "https://storage.googleapis.com/openimages/2018_04/train/"
    "train-images-boxable-with-rotation.csv"
)
LABELS_URL = (
    "https://storage.googleapis.com/openimages/v5/"
    "train-annotations-human-imagelabels-boxable.csv"
)
CLASS_NAMES_URL = "https://storage.googleapis.com/openimages/v5/class-descriptions-boxable.csv"
MIN_CLASS_GROUP_SUPPORT = 200

_LICENSES = {
    "https://creativecommons.org/licenses/by/2.0/": "cc_by_2.0",
    "http://creativecommons.org/licenses/by/2.0/": "cc_by_2.0",
    "https://creativecommons.org/licenses/by/3.0/": "cc_by_3.0",
    "http://creativecommons.org/licenses/by/3.0/": "cc_by_3.0",
    "https://creativecommons.org/licenses/by/4.0/": "cc_by_4.0",
    "http://creativecommons.org/licenses/by/4.0/": "cc_by_4.0",
    "https://creativecommons.org/publicdomain/zero/1.0/": "cc0_1.0",
    "http://creativecommons.org/publicdomain/zero/1.0/": "cc0_1.0",
}
_ALLOWED_LICENSE_BUCKETS = frozenset(_LICENSES.values())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _asset_key(row: dict[str, str]) -> str:
    md5 = row.get("OriginalMD5", "").strip()
    if md5:
        return f"md5:{md5}"
    landing_url = row.get("OriginalLandingURL", "").strip()
    if landing_url:
        parsed = urlsplit(landing_url)
        return f"url:{parsed.netloc.lower()}{parsed.path.rstrip('/')}"
    return f"image:{row['ImageID'].strip()}"


def _author_key(row: dict[str, str]) -> str | None:
    profile = row.get("AuthorProfileURL", "").strip()
    if not profile:
        return None
    parsed = urlsplit(profile)
    if not parsed.netloc or not parsed.path:
        return None
    return f"{parsed.netloc.lower()}{parsed.path.rstrip('/')}"


def _license_bucket(value: str) -> str:
    return _LICENSES.get(value.strip().lower(), "other_or_unverified")


def _class_names(path: Path) -> dict[str, str]:
    names: dict[str, str] = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        for row in reader:
            if len(row) != 2 or not row[0] or not row[1]:
                raise ValueError("class-description file has an invalid row")
            if row[0] in names:
                raise ValueError("class-description file contains duplicate class IDs")
            names[row[0]] = row[1]
    return names


def _build_metadata_index(path: Path, connection: sqlite3.Connection) -> dict[str, Any]:
    required = {
        "ImageID",
        "Subset",
        "OriginalLandingURL",
        "License",
        "OriginalMD5",
        "AuthorProfileURL",
    }
    counts: Counter[str] = Counter()
    batch: list[tuple[str, str, str, str, str, str | None]] = []
    duplicate_metadata_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("image metadata lacks required columns")
        for row in reader:
            image_id = row["ImageID"].strip()
            if not image_id:
                raise ValueError("image metadata contains an empty ID")
            subset = row["Subset"].strip()
            license_url = row["License"].strip()
            bucket = _license_bucket(license_url)
            asset_key = _asset_key(row)
            batch.append((image_id, subset, license_url, bucket, asset_key, _author_key(row)))
            counts[f"subset:{subset}"] += 1
            counts[f"license:{bucket}"] += 1
            if len(batch) >= 20_000:
                before = connection.total_changes
                connection.executemany(
                    "INSERT OR IGNORE INTO images VALUES (?, ?, ?, ?, ?, ?)", batch
                )
                duplicate_metadata_rows += len(batch) - (
                    connection.total_changes - before
                )
                batch.clear()
        if batch:
            before = connection.total_changes
            connection.executemany(
                "INSERT OR IGNORE INTO images VALUES (?, ?, ?, ?, ?, ?)", batch
            )
            duplicate_metadata_rows += len(batch) - (
                connection.total_changes - before
            )
    if duplicate_metadata_rows:
        raise ValueError(
            f"image metadata contains {duplicate_metadata_rows} duplicate image IDs"
        )

    image_rows = connection.execute("SELECT COUNT(*) FROM images").fetchone()[0]
    allowed = sorted(_ALLOWED_LICENSE_BUCKETS)
    placeholders = ", ".join("?" for _ in allowed)
    asset_summary = connection.execute(
        f"""SELECT COUNT(*), COUNT(DISTINCT asset_key),
                   SUM(CASE WHEN license_bucket IN ({placeholders}) THEN 1 ELSE 0 END),
                   COUNT(DISTINCT CASE WHEN license_bucket IN ({placeholders})
                                       THEN asset_key END),
                   COUNT(DISTINCT author_key),
                   SUM(CASE WHEN author_key IS NULL THEN 1 ELSE 0 END),
                   COUNT(DISTINCT CASE WHEN license_bucket IN ({placeholders})
                                       THEN author_key END)
              FROM images""",
        (*allowed, *allowed, *allowed),
    ).fetchone()
    multi_license_assets = connection.execute(
        """SELECT COUNT(*) FROM (
               SELECT asset_key FROM images GROUP BY asset_key
               HAVING COUNT(DISTINCT license_bucket) > 1
           )"""
    ).fetchone()[0]
    return {
        "rows": image_rows,
        "subset_counts": {
            key.removeprefix("subset:"): value
            for key, value in counts.items()
            if key.startswith("subset:")
        },
        "license_rows": {
            key.removeprefix("license:"): value
            for key, value in counts.items()
            if key.startswith("license:")
        },
        "unique_source_asset_keys": asset_summary[1],
        "duplicate_asset_rows": asset_summary[0] - asset_summary[1],
        "candidate_cc_by_or_cc0_rows": asset_summary[2],
        "candidate_cc_by_or_cc0_unique_assets": asset_summary[3],
        "unique_uploader_profile_groups": asset_summary[4],
        "images_missing_uploader_profile": asset_summary[5],
        "candidate_cc_by_or_cc0_uploader_profile_groups": asset_summary[6],
        "source_assets_with_conflicting_license_buckets": multi_license_assets,
    }


def _audit_labels(
    path: Path,
    connection: sqlite3.Connection,
    names: dict[str, str],
) -> dict[str, Any]:
    required = {"ImageID", "Source", "LabelName", "Confidence"}
    source_counts: Counter[str] = Counter()
    batch: list[tuple[str, str, str, str]] = []
    invalid_confidence_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("human-label file lacks required columns")
        for row in reader:
            image_id = row["ImageID"].strip()
            source = row["Source"].strip()
            label = row["LabelName"].strip()
            confidence = row["Confidence"].strip()
            source_counts[source] += 1
            if source != "verification":
                continue
            if not image_id:
                raise ValueError("human-verified label contains an empty image ID")
            if confidence not in {"0", "1"}:
                invalid_confidence_rows += 1
                continue
            if not label:
                raise ValueError("human-verified label contains an empty class ID")
            batch.append((image_id, label, confidence, source))
            if len(batch) >= 50_000:
                connection.executemany(
                    "INSERT INTO verified_labels VALUES (?, ?, ?, ?)", batch
                )
                batch.clear()
    if batch:
        connection.executemany(
            "INSERT INTO verified_labels VALUES (?, ?, ?, ?)", batch
        )
    if invalid_confidence_rows:
        raise ValueError(
            f"found {invalid_confidence_rows} non-binary human-verified confidence rows"
        )
    connection.commit()
    connection.execute(
        "CREATE INDEX verified_labels_by_image_class "
        "ON verified_labels(image_id, label, confidence)"
    )
    connection.commit()
    allowed = sorted(_ALLOWED_LICENSE_BUCKETS)
    placeholders = ", ".join("?" for _ in allowed)
    integrity = connection.execute(
        """WITH grouped AS (
                SELECT image_id, label, MIN(confidence) AS confidence,
                       MAX(confidence) AS max_confidence, COUNT(*) AS row_count
                FROM verified_labels
                GROUP BY image_id, label
            )
            SELECT COUNT(*), SUM(row_count - 1),
                   SUM(CASE WHEN confidence != max_confidence THEN 1 ELSE 0 END),
                   SUM(CASE WHEN confidence = '0' AND confidence = max_confidence
                            THEN 1 ELSE 0 END),
                   SUM(CASE WHEN confidence = '1' AND confidence = max_confidence THEN 1 ELSE 0 END)
            FROM grouped"""
    ).fetchone()
    missing_metadata_rows = connection.execute(
        """WITH grouped AS (
                SELECT image_id, label FROM verified_labels GROUP BY image_id, label
            )
            SELECT COUNT(*) FROM grouped LEFT JOIN images USING(image_id)
            WHERE images.image_id IS NULL"""
    ).fetchone()[0]
    non_train_rows = connection.execute(
        """WITH grouped AS (
                SELECT image_id, label FROM verified_labels GROUP BY image_id, label
            )
            SELECT COUNT(*) FROM grouped JOIN images USING(image_id)
            WHERE images.subset != 'train'"""
    ).fetchone()[0]
    support: dict[tuple[str, str, str], Counter[str]] = defaultdict(Counter)
    unique_verified_rows = integrity[0] or 0
    duplicate_verified_pairs = integrity[1] or 0
    conflicting_verified_pairs = integrity[2] or 0
    confidence_counts = {
        "0": integrity[3] or 0,
        "1": integrity[4] or 0,
    }
    labels_by_class = {
        row[0] for row in connection.execute("SELECT DISTINCT label FROM verified_labels")
    }

    support_rows = connection.execute(
        f"""WITH grouped AS (
                SELECT image_id, label, MIN(confidence) AS confidence,
                       MAX(confidence) AS max_confidence
                FROM verified_labels GROUP BY image_id, label
            )
            SELECT grouped.label, images.license_bucket, grouped.confidence,
                   COUNT(DISTINCT grouped.image_id) AS image_count,
                   COUNT(DISTINCT images.asset_key) AS asset_group_count,
                   COUNT(DISTINCT images.author_key) AS uploader_group_count
            FROM grouped JOIN images USING(image_id)
            WHERE grouped.confidence = grouped.max_confidence
              AND images.subset = 'train'
              AND images.license_bucket IN ({placeholders})
            GROUP BY grouped.label, images.license_bucket, grouped.confidence""",
        allowed,
    )
    for (
        label,
        license_bucket,
        confidence,
        image_count,
        _asset_group_count,
        uploader_group_count,
    ) in support_rows:
        support[(label, license_bucket, confidence)]["images"] = image_count
        support[(label, license_bucket, confidence)]["groups"] = uploader_group_count

    group_conflicts = connection.execute(
        f"""WITH grouped AS (
                SELECT image_id, label, MIN(confidence) AS confidence,
                       MAX(confidence) AS max_confidence
                FROM verified_labels GROUP BY image_id, label
            )
            SELECT COUNT(*) FROM (
                SELECT grouped.label, images.asset_key
                FROM grouped JOIN images USING(image_id)
                WHERE images.license_bucket IN ({placeholders})
                GROUP BY grouped.label, images.asset_key
                HAVING COUNT(DISTINCT grouped.confidence) > 1
            )""",
        allowed,
    ).fetchone()[0]
    class_rows: list[dict[str, Any]] = []
    label_ids = set(names) | labels_by_class
    for label in label_ids:
        pos_images = sum(
            support[(label, license_bucket, "1")]["images"]
            for license_bucket in _ALLOWED_LICENSE_BUCKETS
        )
        neg_images = sum(
            support[(label, license_bucket, "0")]["images"]
            for license_bucket in _ALLOWED_LICENSE_BUCKETS
        )
        pos_groups = sum(
            support[(label, license_bucket, "1")]["groups"]
            for license_bucket in _ALLOWED_LICENSE_BUCKETS
        )
        neg_groups = sum(
            support[(label, license_bucket, "0")]["groups"]
            for license_bucket in _ALLOWED_LICENSE_BUCKETS
        )
        class_rows.append(
            {
                "class_id": label,
                "class_name": names.get(label, label),
                "cc_by_or_cc0_positive_images": pos_images,
                "cc_by_or_cc0_negative_images": neg_images,
                "cc_by_or_cc0_positive_source_groups": pos_groups,
                "cc_by_or_cc0_negative_source_groups": neg_groups,
                "source_group_support_floor": MIN_CLASS_GROUP_SUPPORT,
                "passes_200_groups_per_target": (
                    pos_groups >= MIN_CLASS_GROUP_SUPPORT
                    and neg_groups >= MIN_CLASS_GROUP_SUPPORT
                ),
            }
        )
    class_rows.sort(
        key=lambda item: (
            min(
                item["cc_by_or_cc0_positive_source_groups"],
                item["cc_by_or_cc0_negative_source_groups"],
            ),
            item["class_name"],
        ),
        reverse=True,
    )
    return {
        "rows_by_source": dict(sorted(source_counts.items())),
        "human_verified_rows_by_confidence": dict(sorted(confidence_counts.items())),
        "human_verified_unique_image_class_rows": unique_verified_rows,
        "duplicate_human_verified_image_class_rows": duplicate_verified_pairs,
        "conflicting_human_verified_image_class_rows": conflicting_verified_pairs,
        "conflicting_duplicate_asset_class_targets": group_conflicts,
        "human_verified_rows_missing_image_metadata": missing_metadata_rows,
        "human_verified_rows_with_nontrain_metadata": non_train_rows,
        "classes_in_v5_boxable_vocabulary": len(names),
        "human_verified_class_ids_missing_from_v5_vocabulary": len(
            labels_by_class - set(names)
        ),
        "classes_passing_200_positive_and_200_negative_source_groups": sum(
            item["passes_200_groups_per_target"] for item in class_rows
        ),
        "support_group_unit": "Open Images uploader profile URL",
        "all_class_support_by_uploader_group": class_rows,
        "top_classes_by_minimum_source_group_support": class_rows[:30],
        "support_counts_are_independent_human_raters": False,
    }


def audit(
    metadata_path: Path,
    labels_path: Path,
    class_names_path: Path,
) -> dict[str, Any]:
    names = _class_names(class_names_path)
    with tempfile.TemporaryDirectory(
        prefix="open-images-train-audit-", dir=metadata_path.parent
    ) as temp_dir:
        connection = sqlite3.connect(Path(temp_dir) / "audit.sqlite")
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-131072")
            connection.execute(
                """CREATE TABLE images (
                       image_id TEXT PRIMARY KEY,
                       subset TEXT NOT NULL,
                       license_url TEXT NOT NULL,
                       license_bucket TEXT NOT NULL,
                       asset_key TEXT NOT NULL,
                       author_key TEXT
                   )"""
            )
            connection.execute(
                """CREATE TABLE verified_labels (
                       image_id TEXT NOT NULL,
                       label TEXT NOT NULL,
                       confidence TEXT NOT NULL,
                       source TEXT NOT NULL
                   )"""
            )
            metadata_summary = _build_metadata_index(metadata_path, connection)
            connection.commit()
            label_summary = _audit_labels(labels_path, connection, names)
            connection.commit()
        finally:
            connection.close()
    return {
        "schema_version": 1,
        "source_revision": SOURCE_REVISION,
        "source_urls": {
            "image_metadata": METADATA_URL,
            "human_verified_labels": LABELS_URL,
            "class_names": CLASS_NAMES_URL,
        },
        "inputs": {
            "image_metadata": {
                "basename": metadata_path.name,
                "bytes": metadata_path.stat().st_size,
                "sha256": _sha256(metadata_path),
            },
            "human_verified_labels": {
                "basename": labels_path.name,
                "bytes": labels_path.stat().st_size,
                "sha256": _sha256(labels_path),
            },
            "class_names": {
                "basename": class_names_path.name,
                "bytes": class_names_path.stat().st_size,
                "sha256": _sha256(class_names_path),
            },
        },
        "scope": {
            "source_split": "official train only",
            "publisher_validation_test_and_project_sealed_audit_opened": False,
            "image_pixels_downloaded_or_opened": False,
            "machine_generated_labels_used": False,
            "crowdsource_verification_labels_used_for_support": False,
            "license_candidate_policy": sorted(_ALLOWED_LICENSE_BUCKETS),
            "license_caveat": (
                "Official per-image metadata is a candidate filter, not an independent "
                "verification that the uploader owned the image rights."
            ),
        },
        "metadata": metadata_summary,
        "labels": label_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-metadata", required=True, type=Path)
    parser.add_argument("--human-labels", required=True, type=Path)
    parser.add_argument("--class-names", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.image_metadata, args.human_labels, args.class_names)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

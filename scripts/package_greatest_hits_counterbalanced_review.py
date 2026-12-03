"""Build a review packet that prevents same-event cross-modal carryover.

Each reviewer sees one modality for each source event. Six reviewers are
counterbalanced so every event/modality pair receives two independent ratings.
The previous all-conditions-per-reviewer package is preserved unchanged.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.package_greatest_hits_blind_review import (
    FIELDS,
    MODALITIES,
    _read_array,
    _render_html,
    _verify_float32_wav,
    _write_float32_wav,
    _write_video,
    read_json,
    sha256_file,
    validate_source,
)

REVIEWERS = tuple(f"reviewer-{letter}" for letter in "abcdef")
EXPERIMENT = "greatest-hits-label-observability-counterbalanced-20261203"


def assignments(source_rows: list[dict[str, Any]], *, id_factory=None):
    """Return one modality per reviewer/event, with two reviewers per cell."""
    import secrets

    make_id = id_factory or secrets.token_hex
    public: dict[str, list[dict[str, Any]]] = {}
    restricted: list[dict[str, Any]] = []
    for reviewer_index, reviewer in enumerate(REVIEWERS):
        rows = []
        for source_index, source in enumerate(source_rows):
            modality = MODALITIES[(reviewer_index + source_index) % len(MODALITIES)]
            review_id = make_id(8)
            suffix = "wav" if modality == "audio" else "mkv"
            rows.append(
                {
                    "review_id": review_id,
                    "modality": modality,
                    "media_file": f"media/{modality}/{review_id}.{suffix}",
                }
            )
            restricted.append(
                {
                    "reviewer": reviewer,
                    "review_id": review_id,
                    "source_index": source_index,
                    "source_parent": source["parent"],
                    "event_row": source["event_row"],
                    "released_labels": dict(
                        zip(
                            (field for field, _options in FIELDS),
                            source["released_labels"],
                            strict=True,
                        )
                    ),
                    "modality": modality,
                }
            )
        random.Random(17_031 + reviewer_index).shuffle(rows)
        public[reviewer] = rows
    return public, restricted


def build_package(
    source_root: Path,
    source_manifest_path: Path,
    output: Path,
    restricted_output: Path,
    *,
    id_factory=None,
) -> dict[str, Any]:
    import numpy as np

    if output.exists() or restricted_output.exists():
        raise FileExistsError("both output directories must be new")
    output_resolved, restricted_resolved = output.resolve(), restricted_output.resolve()
    source_resolved = source_root.resolve()
    if (
        output_resolved == restricted_resolved
        or output_resolved in restricted_resolved.parents
        or restricted_resolved in output_resolved.parents
    ):
        raise ValueError("restricted key must be outside the public package directory")
    if any(
        root in child.parents or child in root.parents
        for root in (source_resolved, source_manifest_path.resolve())
        for child in (output_resolved, restricted_resolved)
    ):
        raise ValueError("outputs must be isolated from source data and source manifest")

    _extraction_result, source_rows = validate_source(source_root, read_json(source_manifest_path))
    if len(source_rows) != 21:
        raise ValueError("counterbalanced package requires the frozen 21-event cohort")
    public_rows, restricted_rows = assignments(source_rows, id_factory=id_factory)
    output.mkdir(parents=True, exist_ok=False)
    restricted_output.mkdir(parents=True, exist_ok=False)
    media_hashes: dict[str, str] = {}
    source_by_index = {i: row for i, row in enumerate(source_rows)}
    restricted_by_reviewer_id = {
        (item["reviewer"], item["review_id"]): item for item in restricted_rows
    }
    for reviewer, rows in public_rows.items():
        reviewer_root = output / reviewer
        reviewer_root.mkdir()
        for row in rows:
            key_row = restricted_by_reviewer_id[(reviewer, row["review_id"])]
            source = source_by_index[key_row["source_index"]]
            pcm = _read_array(source["arrays"]["pcm96.npy"])
            rgb = _read_array(source["arrays"]["rgb.npy"])
            pts = _read_array(source["arrays"]["pts.npy"])
            if (
                pcm.shape != (48_000,)
                or pcm.dtype != np.float32
                or not np.isfinite(pcm).all()
                or rgb.ndim != 4
                or rgb.shape[1:] != (256, 456, 3)
                or rgb.dtype != np.uint8
                or not 8 <= len(rgb) <= 16
                or pts.shape != (len(rgb),)
                or not np.isfinite(pts).all()
                or not (np.diff(pts) > 0).all()
            ):
                raise ValueError("unexpected source waveform/frame schema")
            media_path = reviewer_root / row["media_file"]
            if row["modality"] == "audio":
                _write_float32_wav(media_path, pcm)
                _verify_float32_wav(media_path, pcm)
            else:
                onset_start = source["onset_seconds"] - 0.25
                _write_video(
                    media_path,
                    rgb,
                    pts,
                    onset_start,
                    include_audio=row["modality"] == "audio_video",
                    pcm=pcm if row["modality"] == "audio_video" else None,
                )
            relative = f"{reviewer}/{row['media_file']}"
            media_hashes[relative] = sha256_file(media_path)
        form_path = reviewer_root / "review.html"
        form_path.write_text(_render_html(rows, reviewer), encoding="utf-8")
        with zipfile.ZipFile(output / f"{reviewer}.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for item in sorted(reviewer_root.rglob("*")):
                if item.is_file():
                    archive.write(item, item.relative_to(reviewer_root).as_posix())

    key = {
        "schema_version": 2,
        "experiment": EXPERIMENT,
        "restricted": True,
        "source_result_sha256": sha256_file(source_root / "result.json"),
        "source_plan_sha256": sha256_file(source_root / "plan.json"),
        "source_manifest_sha256": sha256_file(source_manifest_path),
        "reviewers": list(REVIEWERS),
        "rows": restricted_rows,
        "media_sha256": media_hashes,
    }
    key_path = restricted_output / "answer-key.json"
    key_path.write_text(json.dumps(key, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    key_hash = sha256_file(key_path)
    counts = {
        reviewer: {
            modality: sum(row["modality"] == modality for row in rows) for modality in MODALITIES
        }
        for reviewer, rows in public_rows.items()
    }
    manifest = {
        "schema_version": 2,
        "experiment": EXPERIMENT,
        "status": "BLINDED_COUNTERBALANCED_REVIEW_PACKAGE_READY",
        "source_cohort": "fixed 21-event TRAIN-only source-review cohort",
        "source_result_sha256": key["source_result_sha256"],
        "source_plan_sha256": key["source_plan_sha256"],
        "source_manifest_sha256": key["source_manifest_sha256"],
        "reviewers": list(REVIEWERS),
        "events": len(source_rows),
        "conditions_per_event": list(MODALITIES),
        "items_per_reviewer": len(source_rows),
        "reviewer_modality_counts": counts,
        "each_reviewer_sees_one_condition_per_event": True,
        "independent_reviewers_per_event_modality": 2,
        "media_sha256": media_hashes,
        "labels_visible_in_public_package": False,
        "answer_key_sha256_restricted": key_hash,
        "models_loaded": 0,
        "gpu_used": False,
        "optimizer_updates": 0,
        "validation_or_test_opened": False,
        "sealed_audit_opened": False,
        "built_utc": datetime.now(UTC).isoformat(),
    }
    (output / "package-manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output / "README.md").write_text(
        """# Counterbalanced Greatest Hits label-observability review

This fixed 21-event sample is TRAIN-only and nonrepresentative. Six reviewers
each receive all 21 events, but only one randomly ordered modality per event.
The assignment rotates conditions so every event/modality cell has two
independent reviewers and each reviewer receives seven items per condition.
Do not inspect released labels, source identity, validation/test, or sealed data.

Judge only evidence in the clip provided. This design prevents a reviewer from
seeing another modality for the same event, but does not make this small sample
representative and does not prove labels are true or a modality is necessary.
Return the downloaded answers JSON unchanged. The answer key is held separately.

Source: Greatest Hits (Owens et al.), author release page and CC BY 4.0:
https://andrewowens.com/vis/ . Retain attribution and follow the linked license.
""",
        encoding="utf-8",
    )
    return {
        "public_manifest": manifest,
        "public_manifest_sha256": sha256_file(output / "package-manifest.json"),
        "restricted_answer_key": str(key_path),
        "restricted_answer_key_sha256": key_hash,
        "output": str(output),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--restricted-output", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build_package(
                args.source_root, args.source_manifest, args.output, args.restricted_output
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()

import csv
import hashlib
import json

import pytest

from scripts.pretrained_reuse.score_inat_blind_pair_review import score_review

FIELDS = [
    "blind_id",
    "image_guess",
    "audio_guess",
    "pair_plausible",
    "confidence_1_to_5",
    "notes",
]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path):
    package = tmp_path / "package"
    media = package / "media"
    media.mkdir(parents=True)
    rows = []
    for index in range(1, 3):
        blind_id = f"pair-{index:03d}"
        for kind, content_type, suffix in (
            ("photo", "image/png", ".png"),
            ("audio", "audio/x-wav", ".wav"),
        ):
            relative = f"media/{blind_id}{suffix}"
            path = package / relative
            path.write_bytes(f"{blind_id}:{kind}".encode())
            rows.append(
                {
                    "blind_id": blind_id,
                    "kind": kind,
                    "relative_path": relative,
                    "sha256": _sha(path),
                    "bytes": path.stat().st_size,
                    "content_type": content_type,
                    "metadata_stripped": True,
                }
            )
    manifest = {
        "format": "inat_blind_review_media_manifest_v1",
        "selection_seed": 17,
        "rows": rows,
        "media_file_count": len(rows),
        "source_labels_or_ids_included": False,
        "descriptive_metadata_stripped": True,
    }
    manifest_path = package / "media-manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    for reviewer in ("a", "b"):
        with (package / f"reviewer-{reviewer}.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for index in range(1, 3):
                writer.writerow({"blind_id": f"pair-{index:03d}"})

    sheet_a = tmp_path / "reviewer-a.csv"
    sheet_b = tmp_path / "reviewer-b.csv"
    responses = [
        {
            "blind_id": "pair-001",
            "image_guess": "Bird",
            "audio_guess": "Bird",
            "pair_plausible": "yes",
            "confidence_1_to_5": "4",
            "notes": "",
        },
        {
            "blind_id": "pair-002",
            "image_guess": "Mammal",
            "audio_guess": "Other / unclear",
            "pair_plausible": "uncertain",
            "confidence_1_to_5": "3",
            "notes": "",
        },
    ]
    for path, rows in ((sheet_a, responses), (sheet_b, responses)):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    key = tmp_path / "restricted-key.json"
    key.write_text(
        json.dumps(
            {
                "format": "inat_paired_asset_blind_review_restricted_key_v1",
                "sanitized_media_manifest_sha256": _sha(manifest_path),
                "records": [
                    {"blind_id": "pair-001", "class_name": "Aves"},
                    {"blind_id": "pair-002", "class_name": "Mammalia"},
                ],
            }
        ),
        encoding="utf-8",
    )
    return package, sheet_a, sheet_b, key


def test_scores_two_completed_reviews_as_data_quality_only(tmp_path):
    package, sheet_a, sheet_b, key = _fixture(tmp_path)

    result = score_review(package, sheet_a, sheet_b, key)

    assert result["status"] == "EXPLORATORY_DATA_QUALITY_REVIEW_ONLY_NOT_MODEL_EVALUATION"
    assert result["n_pairs"] == 2
    assert result["human_label_match_rates"]["image_guess"]["reviewer_a_label_match_rate"] == 1.0
    assert result["human_label_match_rates"]["audio_guess"]["reviewer_a_label_match_rate"] == 0.5
    assert result["inter_rater_agreement"]["pair_plausible"]["raw_agreement"] == 1.0


def test_does_not_open_restricted_key_when_a_sheet_is_incomplete(tmp_path):
    package, sheet_a, _sheet_b, _key = _fixture(tmp_path)
    incomplete = tmp_path / "incomplete.csv"
    incomplete.write_text(",".join(FIELDS) + "\npair-001,,,,,\n", encoding="utf-8")

    with pytest.raises(ValueError, match="reviewer IDs or order"):
        score_review(package, sheet_a, incomplete, tmp_path / "key-must-not-be-opened.json")


def test_rejects_duplicate_reviewer_file(tmp_path):
    package, sheet_a, _sheet_b, key = _fixture(tmp_path)

    with pytest.raises(ValueError, match="two distinct reviewer files"):
        score_review(package, sheet_a, sheet_a, key)


def test_rejects_key_bound_to_a_different_package(tmp_path):
    package, sheet_a, sheet_b, key = _fixture(tmp_path)
    data = json.loads(key.read_text(encoding="utf-8"))
    data["sanitized_media_manifest_sha256"] = "0" * 64
    key.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="not bound"):
        score_review(package, sheet_a, sheet_b, key)

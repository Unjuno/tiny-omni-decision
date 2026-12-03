from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

import scripts.pretrained_reuse.score_bsd35kcs_duplicate_review as scorer


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_sheet(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [
        "blind_id",
        "audio_file",
        "judgment",
        "confidence_1_to_5",
        "ambiguous_reason",
        "notes",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _build_review(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    package_dir = tmp_path / "package"
    audio_dir = package_dir / "audio"
    audio_dir.mkdir(parents=True)
    source_bytes = {
        "blind-a1": b"duplicate-a",
        "blind-a2": b"duplicate-a",
        "blind-b1": b"duplicate-b",
        "blind-b2": b"duplicate-b",
    }
    rows = []
    for index, (blind_id, content) in enumerate(source_bytes.items()):
        (audio_dir / f"{blind_id}.wav").write_bytes(content)
        rows.append(
            {
                "blind_id": blind_id,
                "sound_id": f"source-{index}",
                "source_class": "fx-a" if blind_id != "blind-a2" else "ss-u",
                "duplicate_group_id": "group-a" if blind_id.startswith("blind-a") else "group-b",
                "uploader_fold": 2 if blind_id == "blind-a1" else 4,
                "relative_path": f"audio/{blind_id}.wav",
                "file_sha256": _hash(content),
            }
        )
    orders = {
        "1": ["blind-a1", "blind-a2", "blind-b1", "blind-b2"],
        "2": ["blind-b2", "blind-b1", "blind-a2", "blind-a1"],
    }
    taxonomy = "fx-a — Effects\nss-u — Soundscapes\n".encode()
    (package_dir / "taxonomy.txt").write_bytes(taxonomy)
    package_manifest = {
        "status": "BLINDED_REVIEW_PACKAGE_NOT_YET_REVIEWED",
        "audio_metadata_policy": "RIFF fmt and data chunks only; all other chunks removed",
        "reserved_from_fitting": True,
        "sealed_evaluation_accessed": False,
        "source_labels_or_ids_included": False,
        "source_manifest_sha256": "a" * 64,
        "pinned_taxonomy_member_sha256": _hash(taxonomy),
        "audio_sha256_set": _hash(
            "\n".join(sorted(row["file_sha256"] for row in rows)).encode()
        ),
        "reviewer_order_sha256": {
            reviewer: _hash("\n".join(order).encode()) for reviewer, order in orders.items()
        },
    }
    (package_dir / "package-manifest.json").write_text(json.dumps(package_manifest))
    key = {
        "status": "RESTRICTED_KEY_KEEP_SEPARATE_FROM_REVIEWERS",
        "source_manifest_sha256": "a" * 64,
        "rows": rows,
        "duplicate_groups": [
            {"group_id": "group-a", "group_size": 2, "cross_class": True, "folds": [2, 4]},
            {"group_id": "group-b", "group_size": 2, "cross_class": False, "folds": [4]},
        ],
    }
    key_path = tmp_path / "restricted-key.json"
    key_path.write_text(json.dumps(key))
    sheets = []
    for reviewer, order in orders.items():
        output = []
        for blind_id in order:
            judgment = "fx-a" if blind_id.startswith("blind-a") else "ss-u"
            output.append(
                {
                    "blind_id": blind_id,
                    "audio_file": f"audio/{blind_id}.wav",
                    "judgment": judgment,
                    "confidence_1_to_5": "4",
                    "ambiguous_reason": "",
                    "notes": "",
                }
            )
        sheet = tmp_path / f"reviewer-{reviewer}.csv"
        _write_sheet(sheet, output)
        sheets.append(sheet)
    return package_dir, key_path, sheets[0], sheets[1]


def _pin_fixture(package_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        scorer,
        "EXPECTED_PACKAGE_MANIFEST_SHA256",
        _hash((package_dir / "package-manifest.json").read_bytes()),
    )
    monkeypatch.setattr(
        scorer,
        "EXPECTED_RENDERED_TAXONOMY_SHA256",
        _hash((package_dir / "taxonomy.txt").read_bytes()),
    )


def test_duplicate_review_reports_group_consistency_without_admitting_corpus(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_dir, key_path, reviewer_one, reviewer_two = _build_review(tmp_path)
    _pin_fixture(package_dir, monkeypatch)

    report = scorer.score_duplicate_reviews(
        package_dir=package_dir,
        restricted_key_path=key_path,
        reviewer_one_path=reviewer_one,
        reviewer_two_path=reviewer_two,
    )

    assert report["status"] == "REVIEWS_SCORED_CORPUS_NOT_ADMITTED"
    assert report["interrater_exact_agreement_count"] == 4
    assert report["publisher_label_agreement_counts_not_ground_truth"] == {
        "reviewer_one": 1,
        "reviewer_two": 1,
    }
    assert report["groups_requiring_adjudication"] == ["group-a", "group-b"]
    assert report["corpus_admitted_for_fitting"] is False
    assert report["sealed_evaluation_accessed"] is False


def test_duplicate_review_rejects_incomplete_reviewer_sheet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_dir, key_path, reviewer_one, reviewer_two = _build_review(tmp_path)
    _pin_fixture(package_dir, monkeypatch)
    reviewer_two.write_text("blind_id,audio_file,judgment\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required response columns"):
        scorer.score_duplicate_reviews(
            package_dir=package_dir,
            restricted_key_path=key_path,
            reviewer_one_path=reviewer_one,
            reviewer_two_path=reviewer_two,
        )


def test_duplicate_review_rejects_tampered_package_audio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_dir, key_path, reviewer_one, reviewer_two = _build_review(tmp_path)
    _pin_fixture(package_dir, monkeypatch)
    (package_dir / "audio" / "blind-a1.wav").write_bytes(b"tampered")

    with pytest.raises(ValueError, match="differs from the restricted key"):
        scorer.score_duplicate_reviews(
            package_dir=package_dir,
            restricted_key_path=key_path,
            reviewer_one_path=reviewer_one,
            reviewer_two_path=reviewer_two,
        )


def test_duplicate_review_rejects_unverified_audio_metadata_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package_dir, key_path, reviewer_one, reviewer_two = _build_review(tmp_path)
    manifest_path = package_dir / "package-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["audio_metadata_policy"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    _pin_fixture(package_dir, monkeypatch)

    with pytest.raises(ValueError, match="metadata-stripped"):
        scorer.score_duplicate_reviews(
            package_dir=package_dir,
            restricted_key_path=key_path,
            reviewer_one_path=reviewer_one,
            reviewer_two_path=reviewer_two,
        )

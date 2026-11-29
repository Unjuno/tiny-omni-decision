from pathlib import Path

import pytest

from scripts import audit_perception_mcqa_video_labels as label_audit
from scripts.audit_perception_mcqa_video_labels import select_blinded_rows


def _rows():
    return [
        {
            "sample_id": f"{reasoning}:{index}",
            "video_id": f"video-{index}",
            "reasoning_type": reasoning,
            "question": "What changed?",
            "options": ["left", "right", "same"],
            "target": index % 3,
        }
        for reasoning in ("descriptive", "predictive")
        for index in range(4)
    ]


def test_blinded_sample_is_reproducible_video_disjoint_and_target_remapped():
    rows = _rows()
    media = {
        row["video_id"]: {
            "media_path": f"D:/media/{row['video_id']}.mp4",
            "media_sha256": "a" * 64,
        }
        for row in rows
    }
    first, answer_key = select_blinded_rows(rows, media_by_video=media, per_reasoning_type=2)
    second, second_key = select_blinded_rows(rows, media_by_video=media, per_reasoning_type=2)
    assert first == second
    assert answer_key == second_key
    assert len({row["video_id"] for row in first}) == 4
    assert {row["reasoning_type"] for row in first} == {"descriptive", "predictive"}
    for review, key in zip(first, answer_key, strict=True):
        assert "target" not in review
        assert (
            review["options_shuffled"][key["blinded_target"]]
            == rows[
                int(review["sample_id"].split(":")[1])
                + (0 if review["reasoning_type"] == "descriptive" else 4)
            ]["options"][key["source_target"]]
        )


def test_blinded_sample_fails_closed_on_missing_media_or_too_few_groups():
    rows = _rows()
    with pytest.raises(ValueError, match="no media record"):
        select_blinded_rows(
            rows,
            media_by_video={"video-0": {"media_path": "x", "media_sha256": "a" * 64}},
            per_reasoning_type=1,
        )
    with pytest.raises(ValueError, match="only 2 unselected"):
        select_blinded_rows(
            rows[:2],
            media_by_video={"video-0": {"media_path": "x", "media_sha256": "a" * 64}},
            per_reasoning_type=3,
        )


def test_all_duplicate_normalized_option_rows_are_added_as_supplemental_cases():
    rows = _rows()
    rows.append(
        {
            "sample_id": "duplicate-options:0",
            "video_id": "video-duplicate",
            "reasoning_type": "descriptive",
            "question": "Which object moved?",
            "options": ["red ball", "red-ball", "nothing"],
            "target": 1,
        }
    )
    media = {
        str(row["video_id"]): {
            "media_path": f"D:/media/{row['video_id']}.mp4",
            "media_sha256": "a" * 64,
        }
        for row in rows
    }

    blinded, answer_key = select_blinded_rows(
        rows, media_by_video=media, per_reasoning_type=2
    )

    duplicate_rows = [row for row in blinded if row["sample_id"] == "duplicate-options:0"]
    assert len(duplicate_rows) == 1
    assert "duplicate_normalized_option" in duplicate_rows[0]["audit_strata"]
    assert sum("reasoning_type_stratified_random" in row["audit_strata"] for row in blinded) == 4
    key = next(item for item in answer_key if item["sample_id"] == "duplicate-options:0")
    assert duplicate_rows[0]["options_shuffled"][key["blinded_target"]] == "red-ball"


def test_cli_maps_video_manifest_to_build_argument(monkeypatch, capsys):
    captured = {}

    def fake_build_audit(**kwargs):
        captured.update(kwargs)
        return {"status": "ok"}

    monkeypatch.setattr(label_audit, "build_audit", fake_build_audit)
    monkeypatch.setattr(
        "sys.argv",
        [
            "audit_perception_mcqa_video_labels.py",
            "--corpus-root",
            "corpus",
            "--video-manifest",
            "manifest.json",
            "--media-root",
            "media",
            "--output",
            "out",
        ],
    )

    label_audit.main()

    assert captured == {
        "corpus_root": Path("corpus"),
        "video_manifest_path": Path("manifest.json"),
        "media_root": Path("media"),
        "output": Path("out"),
    }
    assert '"status": "ok"' in capsys.readouterr().out

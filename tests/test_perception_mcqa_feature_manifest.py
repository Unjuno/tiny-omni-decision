import hashlib
import json

import pytest

from scripts.acquire_perception_mcqa_video_media import _canonical_hash
from scripts.prepare_perception_mcqa_feature_manifest import build_feature_manifest


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _fixture(tmp_path):
    corpus_root = tmp_path / "corpus"
    corpus_root.mkdir()
    source_revision = "pinned-revision"
    rows = {
        "train": [{"sample_id": "video_1:1", "video_id": "video_1"}],
        "validation": [{"sample_id": "video_2:1", "video_id": "video_2"}],
    }
    record_hashes = {}
    for split, filename in (("train", "train.jsonl"), ("validation", "validation.jsonl")):
        payload = "".join(json.dumps(row) + "\n" for row in rows[split]).encode()
        (corpus_root / filename).write_bytes(payload)
        record_hashes[split] = {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "count": len(rows[split]),
        }
    _write_json(
        corpus_root / "manifest.json",
        {
            "format": "perception_test_video_text_mcqa_corpus_v1",
            "source_revision": source_revision,
            "records": record_hashes,
        },
    )

    media_paths = []
    for split, video_id, data in (
        ("train", "video_1", b"train video"),
        ("validation", "video_2", b"validation video"),
    ):
        media = tmp_path / f"{video_id}.mp4"
        media.write_bytes(data)
        media_paths.append(
            {
                "split": split,
                "video_id": video_id,
                "path": str(media),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )

    plan = {"format": "test", "status": "PREFLIGHT_PASS"}
    plan["plan_sha256"] = _canonical_hash(plan)
    media_plan_path = tmp_path / "media_plan.json"
    _write_json(media_plan_path, plan)
    acquisition_root = tmp_path / "acquisition"
    acquisition_root.mkdir()
    _write_json(
        acquisition_root / "acquisition_manifest.json",
        {
            "status": "PASS_MEDIA_ACQUISITION",
            "source_revision": source_revision,
            "plan_sha256": plan["plan_sha256"],
            "files": media_paths,
        },
    )
    return corpus_root, acquisition_root, media_plan_path


def test_feature_manifest_binds_complete_split_matched_media(tmp_path):
    corpus_root, acquisition_root, plan_path = _fixture(tmp_path)
    result = build_feature_manifest(
        corpus_root=corpus_root,
        acquisition_root=acquisition_root,
        media_plan_path=plan_path,
        output_path=tmp_path / "feature-manifest.json",
    )
    assert result["counts"]["train"] == {"videos": 1, "questions": 1}
    assert result["counts"]["validation"] == {"videos": 1, "questions": 1}
    assert result["train_validation_video_id_overlap"] == 0
    assert result["train_validation_media_sha256_overlap"] == 0


@pytest.mark.parametrize("tamper", ["media", "plan", "split"])
def test_feature_manifest_fails_closed_on_inconsistent_inputs(tmp_path, tamper):
    corpus_root, acquisition_root, plan_path = _fixture(tmp_path)
    acquisition_path = acquisition_root / "acquisition_manifest.json"
    acquisition = json.loads(acquisition_path.read_text(encoding="utf-8"))
    if tamper == "media":
        (tmp_path / "video_1.mp4").write_bytes(b"changed")
    elif tamper == "plan":
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        plan["status"] = "BLOCKED_STORAGE"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
    else:
        acquisition["files"][0]["split"] = "validation"
        acquisition_path.write_text(json.dumps(acquisition), encoding="utf-8")
    with pytest.raises((ValueError, OSError)):
        build_feature_manifest(
            corpus_root=corpus_root,
            acquisition_root=acquisition_root,
            media_plan_path=plan_path,
            output_path=tmp_path / "result.json",
        )

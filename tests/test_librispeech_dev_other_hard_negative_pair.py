from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.pretrained_reuse import build_librispeech_dev_other_hard_negative_pair as builder
from tiny_omni_decision.audio_hard_negatives import DistractorMatch


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_builder_keeps_paired_ids_targets_order_and_target_position(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact_root = tmp_path / "artifact"
    media = artifact_root / "raw/audio/dev-other/1/10/1-10-1.flac"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"audio-fixture")
    corpus = tmp_path / "input.jsonl"
    row = {
        "id": "openslr/LibriSpeech:1-10-1",
        "modality": "audio",
        "state": "audio",
        "question": "transcript?",
        "options": ["OLD A", "A B", "OLD C", "OLD D"],
        "target": "A B",
        "media": [
            {
                "kind": "audio",
                "path": "raw/audio/dev-other/1/10/1-10-1.flac",
                "sha256": _sha(media),
            }
        ],
        "source_record_id": "1-10-1",
    }
    corpus.write_text(json.dumps(row) + "\n", encoding="utf-8")
    cmudict = tmp_path / "cmudict.dict"
    cmudict.write_text("A AH\nB B\nC K\nD D\n", encoding="latin-1")
    license_file = tmp_path / "cmudict-LICENSE"
    license_file.write_text("fixture license\n", encoding="utf-8")
    monkeypatch.setattr(builder, "CMUDICT_SHA256", _sha(cmudict))
    monkeypatch.setattr(builder, "CMUDICT_LICENSE_SHA256", _sha(license_file))
    monkeypatch.setattr(
        builder,
        "find_hard_distractors",
        lambda *_args, **_kwargs: [
            DistractorMatch("2-20-1", "B A", 0.9, 0.5, 0, 1.0),
            DistractorMatch("3-30-1", "A C", 0.8, 0.5, 0, 1.0),
            DistractorMatch("4-40-1", "A D", 0.7, 0.5, 0, 1.0),
        ],
    )

    output = tmp_path / "output"
    metadata = builder.build_pair(
        corpus=corpus,
        artifact_root=artifact_root,
        cmudict=cmudict,
        cmudict_license=license_file,
        output_dir=output,
    )
    random_lines = (output / "random-paired.jsonl").read_text().splitlines()
    hard_lines = (output / "hard-negative.jsonl").read_text().splitlines()
    random_rows = [json.loads(line) for line in random_lines]
    hard_rows = [json.loads(line) for line in hard_lines]

    assert len(random_rows) == len(hard_rows) == 1
    assert random_rows[0]["id"] == hard_rows[0]["id"] == row["id"]
    assert random_rows[0]["target"] == hard_rows[0]["target"] == row["target"]
    assert random_rows[0]["options"].index(row["target"]) == 1
    assert hard_rows[0]["options"].index(row["target"]) == 1
    assert set(hard_rows[0]["options"]) == {"A B", "B A", "A C", "A D"}
    assert metadata["same_ids_targets_order_and_target_positions"] is True
    assert metadata["model_evaluation_performed"] is False


def test_builder_refuses_to_overwrite_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    cmudict = tmp_path / "cmudict.dict"
    cmudict.write_text("A AH\n", encoding="latin-1")
    license_file = tmp_path / "cmudict-LICENSE"
    license_file.write_text("fixture license\n", encoding="utf-8")
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("{}\n", encoding="utf-8")
    monkeypatch.setattr(builder, "CMUDICT_SHA256", _sha(cmudict))
    monkeypatch.setattr(builder, "CMUDICT_LICENSE_SHA256", _sha(license_file))
    with pytest.raises(FileExistsError):
        builder.build_pair(
            corpus=corpus,
            artifact_root=tmp_path,
            cmudict=cmudict,
            cmudict_license=license_file,
            output_dir=output,
        )

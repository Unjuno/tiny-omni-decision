import json

import numpy as np
import pytest

import scripts.analyze_avps360_probability_ensemble as ensemble


def _row(
    arm: str,
    example_id: str,
    recording: str,
    probabilities: list[float],
    room: str = "room-a",
) -> dict:
    return {
        "arm": arm,
        "example_id": example_id,
        "recording": recording,
        "room": room,
        "target_probabilities": [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "predicted_probabilities": probabilities,
    }


def _fixture_rows() -> list[dict]:
    ids = [
        "rec-a:t0000:class0",
        "rec-b:t0000:class0",
        "rec-a:t0000:class1",
        "rec-b:t0000:class1",
        "rec-c:t0000:class0",
        "rec-d:t0000:class0",
        "rec-c:t0000:class1",
        "rec-d:t0000:class1",
    ]
    rows = []
    for example_id in ids:
        recording = example_id.split(":", 1)[0]
        room = "room-a" if recording in {"rec-a", "rec-b"} else "room-b"
        for arm in ensemble.ARM_NAMES:
            probabilities = [0.65, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
            rows.append(_row(arm, example_id, recording, probabilities, room))
    return rows


def test_alignment_rejects_target_mismatch_and_bad_probability_vectors(monkeypatch):
    rows = _fixture_rows()
    monkeypatch.setattr(ensemble, "EXPECTED_ROWS_PER_ARM", 8)
    ensemble.align_predictions(rows)

    broken = [dict(row) for row in rows]
    broken[-1] = dict(broken[-1], target_probabilities=[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="target mismatch"):
        ensemble.align_predictions(broken)

    broken = [dict(row) for row in rows]
    broken[0] = dict(broken[0], predicted_probabilities=[0.5] * 8)
    with pytest.raises(ValueError, match="do not sum to one"):
        ensemble.align_predictions(broken)


def test_cross_recording_shuffle_preserves_room_class_and_avoids_self_record_donors():
    ids = ["rec-a:t0000:class0", "rec-b:t0000:class0", "rec-a:t0000:class1", "rec-b:t0000:class1"]
    rooms = np.array(["room-a"] * 4)
    recordings = np.array(["rec-a", "rec-b", "rec-a", "rec-b"])
    class_ids = np.array(
        [ensemble.CLASS_IDS[0], ensemble.CLASS_IDS[0], ensemble.CLASS_IDS[1], ensemble.CLASS_IDS[1]]
    )
    donors, receipt = ensemble._cross_recording_derangement(
        ids, rooms, recordings, class_ids, seed=17
    )
    assert np.all(donors >= 0)
    assert np.all(recordings != recordings[donors])
    assert np.array_equal(rooms, rooms[donors])
    assert np.array_equal(class_ids, class_ids[donors])
    assert receipt["eligible_rows"] == 4
    assert receipt["omitted_rows"] == 0


def test_analyze_writes_separate_metrics_and_predictions(tmp_path, monkeypatch):
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in _fixture_rows()), encoding="utf-8")
    output = tmp_path / "new-output"
    monkeypatch.setattr(ensemble, "EXPECTED_INPUT_SHA256", ensemble.sha256_file(source))
    monkeypatch.setattr(ensemble, "EXPECTED_ROWS_PER_ARM", 8)
    monkeypatch.setattr(ensemble, "SHUFFLE_REPLICATES", 5)
    monkeypatch.setattr(ensemble, "ROOM_BOOTSTRAP_REPLICATES", 10)

    result = ensemble.analyze(source, output)
    assert result["examples_per_arm"] == 8
    assert result["metrics"]["probability_average_50_50"]["overall"]["n"] == 8
    assert result["cross_recording_audio_shuffle"]["coverage"]["eligible_rows"] == 8
    assert (output / "ensemble-predictions.jsonl").is_file()
    assert (output / "result.json").is_file()
    with pytest.raises(FileExistsError):
        ensemble.analyze(source, output)

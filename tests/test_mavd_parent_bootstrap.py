from __future__ import annotations

import pytest

from scripts.pretrained_reuse.bootstrap_mavd_parent_recordings import (
    CONDITIONS,
    _paired_rows,
    parent_bootstrap,
)


def _prediction_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    candidates = ("car", "bus", "motorbike", "truck")
    for clip_index in range(540):
        parent = f"recording_{clip_index % 19:02d}"
        clip_id = f"{parent}_{clip_index // 19}"
        site = f"site_{clip_index % 4}"
        for candidate_index, candidate in enumerate(candidates):
            target = int((clip_index + candidate_index) % 5 == 0)
            for condition_index, condition in enumerate(CONDITIONS):
                probability = 0.8 if target else 0.2
                if condition_index == 1:
                    probability = 1 - probability
                rows.append(
                    {
                        "candidate": candidate,
                        "clip_id": clip_id,
                        "condition": condition,
                        "group_id": site,
                        "prediction": int(probability >= 0.5),
                        "probability_yes": probability,
                        "sample_id": f"{clip_id}::{candidate}",
                        "target": target,
                    }
                )
    return rows


def test_paired_parent_bootstrap_is_deterministic_and_records_clusters() -> None:
    paired = _paired_rows(_prediction_rows())
    first = parent_bootstrap(paired, replicates=100, seed=17)
    second = parent_bootstrap(paired, replicates=100, seed=17)

    assert first == second
    assert first["parent_recording_count"] == 19
    assert first["clip_count"] == 540
    assert first["decision_count"] == 2160
    assert (
        first["comparisons"]["joint_single_minus_audio_only"]["point_difference"]["accuracy"] == 0.0
    )


def test_paired_rows_reject_condition_target_mismatch() -> None:
    rows = _prediction_rows()
    rows[0]["target"] = 1 - int(rows[0]["target"])

    with pytest.raises(ValueError, match="target differs"):
        _paired_rows(rows)

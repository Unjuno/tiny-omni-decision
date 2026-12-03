import numpy as np
import pytest

from scripts.package_greatest_hits_blind_review import (
    MODALITIES,
    REVIEWERS,
    _render_html,
    _verify_float32_wav,
    _write_float32_wav,
    public_and_restricted_rows,
)


def _fixture_rows():
    return [
        {
            "parent": f"source-parent-{index}",
            "event_row": index + 2,
            "released_labels": ["wood", "hit", "static"],
        }
        for index in range(21)
    ]


def test_public_review_forms_hide_source_identity_and_targets():
    counter = iter(f"opaque-{index:03d}" for index in range(126))
    public, restricted = public_and_restricted_rows(_fixture_rows(),
                                                    id_factory=lambda _n: next(counter))

    assert set(public) == set(REVIEWERS)
    assert all(len(rows) == 63 for rows in public.values())
    assert all(sum(row["modality"] == modality for row in rows) == 21
               for rows in public.values() for modality in MODALITIES)
    for reviewer, rows in public.items():
        serialized = repr(rows)
        assert "released_labels" not in serialized
        assert "source_index" not in serialized
        assert "source-parent-" not in serialized
        assert all("parent" not in row and "event_row" not in row for row in rows)
        assert all(reviewer not in row["media_file"] for row in rows)
    assert len({row["review_id"] for rows in public.values() for row in rows}) == 126
    assert {row["source_parent"] for row in restricted} == {
        f"source-parent-{index}" for index in range(21)
    }


def test_reviewers_receive_different_randomized_orders():
    public, _ = public_and_restricted_rows(_fixture_rows(),
                                          id_factory=lambda _n: "id")
    orders = [
        [(row["review_id"], row["modality"]) for row in public[reviewer]]
        for reviewer in REVIEWERS
    ]
    assert orders[0] != orders[1]


def test_offline_form_contains_no_source_map_or_answer_key_fields():
    form = [{
        "review_id": "ab12cd34",
        "modality": "audio",
        "media_file": "media/audio/ab12cd34.wav",
    }]
    page = _render_html(form, "reviewer-a")

    assert "source-parent-" not in page
    assert "released_labels" not in page
    assert "answer-key.json" not in page
    assert "Leave the original label unknown" in page
    assert "media/audio/ab12cd34.wav" in page
    assert "https://andrewowens.com/vis/" in page


def test_float32_wav_roundtrips_without_scipy_and_rejects_tampering(tmp_path):
    pcm = np.array([0.0, -0.25, 1.5, -2.0], dtype=np.float32)
    path = tmp_path / "review.wav"

    _write_float32_wav(path, pcm)
    _verify_float32_wav(path, pcm)

    damaged = bytearray(path.read_bytes())
    damaged[-1] ^= 1
    path.write_bytes(damaged)
    with pytest.raises(AssertionError):
        _verify_float32_wav(path, pcm)

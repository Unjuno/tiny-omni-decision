from __future__ import annotations

import io
import wave

import pytest

from scripts.pretrained_reuse.audit_bsd35kcs_review_media_identity import (
    _duplicate_pcm_groups,
    _pcm_identity,
    audit_review_media_identity,
)


def _wav(*, samples: list[int], sample_rate: int = 44_100) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        audio.writeframes(b"".join(sample.to_bytes(2, "little", signed=True) for sample in samples))
    return output.getvalue()


def test_pcm_identity_is_stable_for_same_decoded_waveform() -> None:
    first_hash, first_shape = _pcm_identity(_wav(samples=[0, 100, -100]))
    second_hash, second_shape = _pcm_identity(_wav(samples=[0, 100, -100]))

    assert first_hash == second_hash
    assert first_shape == second_shape


def test_pcm_identity_includes_audio_shape() -> None:
    base_hash, _ = _pcm_identity(_wav(samples=[0, 100, -100]))
    different_rate_hash, _ = _pcm_identity(_wav(samples=[0, 100, -100], sample_rate=22_050))

    assert base_hash != different_rate_hash


def test_duplicate_pcm_groups_flag_cross_class_and_uploader_conflicts() -> None:
    groups, summary = _duplicate_pcm_groups(
        {
            "same-waveform": [
                {
                    "sound_id": "one",
                    "class": "class-a",
                    "uploader": "person-a",
                    "file_sha256": "container-a",
                },
                {
                    "sound_id": "two",
                    "class": "class-b",
                    "uploader": "person-b",
                    "file_sha256": "container-b",
                },
            ]
        }
    )

    assert summary == {
        "duplicate_pcm_groups": 1,
        "duplicate_pcm_excess_rows": 1,
        "cross_class_duplicate_pcm_groups": 1,
        "cross_uploader_duplicate_pcm_groups": 1,
        "container_variant_duplicate_pcm_groups": 1,
    }
    assert groups[0]["sound_ids"] == ["one", "two"]


@pytest.mark.parametrize("payload", [b"", b"not a wav"])
def test_pcm_identity_rejects_invalid_audio(payload: bytes) -> None:
    with pytest.raises(ValueError, match="WAV cannot be decoded as PCM"):
        _pcm_identity(payload)


def test_audit_requires_candidate_writer_to_be_absent(tmp_path) -> None:
    with pytest.raises(ValueError, match="verified non-live"):
        audit_review_media_identity(
            candidate_run_dir=tmp_path / "missing-candidate",
            review_run_dir=tmp_path / "missing-review",
            reserved_ids_file=tmp_path / "missing-ids",
            output_dir=tmp_path / "new-output",
            expected_candidate_manifest_sha256="0" * 64,
            expected_review_manifest_sha256="0" * 64,
            candidate_process_verified_absent=False,
        )


def test_audit_refuses_to_overwrite_output(tmp_path) -> None:
    output_dir = tmp_path / "existing-output"
    output_dir.mkdir()
    with pytest.raises(FileExistsError, match="must be new"):
        audit_review_media_identity(
            candidate_run_dir=tmp_path / "missing-candidate",
            review_run_dir=tmp_path / "missing-review",
            reserved_ids_file=tmp_path / "missing-ids",
            output_dir=output_dir,
            expected_candidate_manifest_sha256="0" * 64,
            expected_review_manifest_sha256="0" * 64,
            candidate_process_verified_absent=True,
        )

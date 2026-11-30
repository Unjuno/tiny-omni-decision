import pytest

from scripts.pretrained_reuse.audit_fleurs_en_us_metadata import audit_metadata, read_tsv


def _row(sentence_id, file_name, transcript, samples=16_000, raw=None):
    return {
        "sentence_id": sentence_id,
        "file_name": file_name,
        "raw_transcription": raw or transcript,
        "transcription": transcript,
        "graphemes": " | ".join(transcript),
        "num_samples": samples,
        "gender": "FEMALE",
    }


def test_audio_readings_stay_grouped_by_sentence_and_cross_split_is_disjoint():
    result = audit_metadata(
        [_row(1, "a.wav", "A sentence.", raw="A sentence."), _row(1, "b.wav", "A sentence")],
        [_row(2, "c.wav", "Another sentence")],
    )

    assert result["train"]["audio_rows"] == 2
    assert result["train"]["unique_sentence_groups"] == 1
    assert result["train"]["sentence_groups_with_transcription_conflicts"] == 0
    assert result["cross_split_overlap"] == {
        "sentence_ids": 0,
        "audio_filenames": 0,
        "normalized_transcriptions": 0,
    }
    assert result["rows_have_speaker_identity"] is False


def test_sentence_level_text_conflict_is_reported_not_hidden():
    result = audit_metadata(
        [_row(1, "a.wav", "A sentence"), _row(1, "b.wav", "A different sentence")],
        [_row(2, "c.wav", "Another sentence")],
    )
    assert result["train"]["sentence_groups_with_transcription_conflicts"] == 1


def test_tsv_parser_fails_closed_on_missing_column_or_blank_field(tmp_path):
    malformed = tmp_path / "train.tsv"
    malformed.write_text("1\ta.wav\tA\ta\ta\t16000\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 7"):
        read_tsv(malformed)

    malformed.write_text("1\ta.wav\tA\ta\ta\t16000\t\n", encoding="utf-8")
    with pytest.raises(ValueError, match="blank required"):
        read_tsv(malformed)

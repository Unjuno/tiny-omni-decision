import json
from pathlib import Path

import pytest

from scripts.audit_librispeech_train_oov_coverage import audit_train_only_oov


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_oov_audit_scans_only_speakers_in_training_manifest(tmp_path: Path) -> None:
    corpus = tmp_path / "LibriSpeech" / "train-clean-100"
    train_jsonl = _write(
        tmp_path / "train.jsonl",
        json.dumps({"sample_id": "100-1-0001", "speaker_id": "100"}) + "\n",
    )
    _write(corpus / "100" / "1" / "100-1.trans.txt", "100-1-0001 ALPHA NOVELWORD BETA\n")
    # This unrelated speaker is deliberately malformed: train-only audit must not open it.
    _write(corpus / "200" / "2" / "200-2.trans.txt", "not a valid row\n")
    cmudict = _write(tmp_path / "cmudict.dict", "ALPHA AE1 L F AH0\nBETA B EY1 T AH0\n")

    report = audit_train_only_oov(
        train_jsonl=train_jsonl,
        corpus_root=corpus,
        cmudict=cmudict,
    )

    assert report["train_speaker_count"] == 1
    assert report["raw_unique_utterance_count"] == 1
    assert report["cmudict_covered_utterance_count"] == 0
    assert report["utterances_with_oov_count"] == 1
    assert report["unique_oov_word_type_count"] == 1
    assert report["top_40_oov_words"] == [["NOVELWORD", 1]]
    assert report["unsupported_basic_english_grapheme_row_count"] == 0


def test_oov_audit_rejects_speaker_mismatch_and_duplicate_train_ids(tmp_path: Path) -> None:
    corpus = tmp_path / "LibriSpeech" / "train-clean-100"
    cmudict = _write(tmp_path / "cmudict.dict", "ALPHA AE1 L F AH0\n")
    transcript = _write(corpus / "100" / "1" / "100-1.trans.txt", "100-1-0001 ALPHA\n")

    train_jsonl = _write(
        tmp_path / "train.jsonl",
        json.dumps({"sample_id": "100-1-0001", "speaker_id": "100"}) + "\n",
    )
    _write(transcript, "200-1-0001 ALPHA\n")
    with pytest.raises(ValueError, match="transcript speaker mismatch"):
        audit_train_only_oov(train_jsonl=train_jsonl, corpus_root=corpus, cmudict=cmudict)

    train_jsonl.write_text(
        "\n".join(
            json.dumps({"sample_id": "100-1-0001", "speaker_id": "100"})
            for _ in range(2)
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate training sample ID"):
        audit_train_only_oov(train_jsonl=train_jsonl, corpus_root=corpus, cmudict=cmudict)

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "pretrained_reuse"))

from build_librispeech_dev_other_content_disjoint import content_disjoint_records  # noqa: E402


def _row(root: Path, sample_id: str, text: str) -> dict[str, object]:
    path = root / "raw" / "audio" / f"{sample_id}.flac"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = f"audio:{sample_id}".encode()
    path.write_bytes(payload)
    media_path = path.relative_to(root).as_posix()
    media_sha256 = hashlib.sha256(payload).hexdigest()
    return {
        "split": "validation",
        "modality": "audio",
        "source_record_id": sample_id,
        "source_target": text,
        "target": text,
        "media": [{"path": media_path, "sha256": media_sha256}],
    }


def test_content_overlap_is_removed_before_distractor_sampling(tmp_path: Path) -> None:
    root = tmp_path / "artifact"
    overlapping = _row(root, "100-1-1", "  THE   SAME SENTENCE ")
    clean = _row(root, "200-2-2", "A different sentence")
    reference = {
        "ids": {"900-9-9"},
        "speakers": {"900"},
        "texts": {"the same sentence"},
        "assets": {"other-audio-hash"},
    }

    records, audit = content_disjoint_records([overlapping, clean], reference, root)

    assert [record["utterance_id"] for record in records] == ["200-2-2"]
    assert audit["input_rows"] == 2
    assert audit["excluded_rows_for_dev_clean_content_overlap"] == 1
    assert audit["retained_rows"] == 1


def test_content_overlap_filter_rejects_media_hash_mismatch(tmp_path: Path) -> None:
    root = tmp_path / "artifact"
    row = _row(root, "200-2-2", "A different sentence")
    row["media"][0]["sha256"] = "0" * 64  # type: ignore[index]
    reference = {"ids": set(), "speakers": set(), "texts": set(), "assets": set()}

    try:
        content_disjoint_records([row], reference, root)
    except ValueError as error:
        assert "SHA-256 mismatch" in str(error)
    else:
        raise AssertionError("media hash mismatch was accepted")

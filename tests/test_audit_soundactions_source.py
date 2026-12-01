import csv
import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from scripts.pretrained_reuse.audit_soundactions_source import (
    audit_soundactions_source,
)


def _csv_bytes(headers: list[str], rows: list[list[str]]) -> bytes:
    from io import StringIO

    stream = StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(headers)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def _fixture_inputs(
    tmp_path: Path,
    *,
    unsafe_member: bool = False,
    corrupt_member: bool = False,
    abstain_rater_c: bool = False,
) -> tuple[Path, ...]:
    overview = tmp_path / "overview.csv"
    statistics = tmp_path / "statistics.json"
    sums = tmp_path / "SHA256SUMS.txt"
    labels_zip = tmp_path / "labels.zip"
    overview.write_bytes(
        _csv_bytes(
            [
                "number",
                "title",
                "duration_s",
                "perception_type",
                "raters_agreeing",
                "wav",
                "mp4",
                "jpg",
                "youtube_url",
            ],
            [
                [
                    str(i),
                    f"title {i}",
                    "2.5",
                    label,
                    str(2 if abstain_rater_c and i == 1 else agree),
                    f"SoundAction {i:03d}.wav",
                    f"SoundAction {i:03d}.mp4",
                    f"SoundAction {i:03d}.jpg",
                    f"https://example.test/{i}",
                ]
                for i, (label, agree) in enumerate(
                    [("impulsive", 3), ("sustained", 2), ("unknown", 1)], start=1
                )
            ],
        )
    )
    statistics.write_text(
        json.dumps(
            {
                "perception_type": {
                    "impulsive": 1,
                    "sustained": 1,
                    "iterative": 0,
                    "unknown": 1,
                }
            }
        ),
        encoding="utf-8",
    )

    rater_headers = ["SoundAction #", "Schaffer mass type"]
    rater_values = {
        "A": [["1", "Impulse"], ["2", "Sustain"], ["3", "impulse"]],
        "B": [["1", "Impulsive"], ["2", "Iterative"], ["3", "iterative"]],
        "C": [
            ["1", "can't tell" if abstain_rater_c else "Impulse"],
            ["2", "Sustain"],
            ["3", "sustain"],
        ],
    }
    members: dict[str, bytes] = {
        f"Labels/SoundActions_labeling_{name}.csv": _csv_bytes(rater_headers, rows)
        for name, rows in rater_values.items()
    }
    members["Labels/SoundActions_labels_master.csv"] = _csv_bytes(
        ["number", "perception_type", "ptype_n_agree"],
        [
            ["1", "impulsive", "2" if abstain_rater_c else "3"],
            ["2", "sustained", "2"],
            ["3", "unknown", "1"],
        ],
    )
    members["Labels/SoundActions_labeling_combined.csv"] = b"Index,PerceptionType\n"
    members["label-corrections.csv"] = _csv_bytes(
        ["number", "title", "column", "deposited", "corrected", "raters_A_B_C"],
        [["2", "title 2", "perception_type", "iterative", "sustained", "S/S/I"]],
    )
    if unsafe_member:
        members["../../outside.csv"] = b"unsafe\n"

    checksums = []
    for name, payload in sorted(members.items()):
        if not name.startswith("../../"):
            checksums.append(f"{hashlib.sha256(payload).hexdigest()}  {name}")
    sums.write_text("\n".join(checksums) + "\n", encoding="utf-8")
    if corrupt_member:
        members["Labels/SoundActions_labeling_A.csv"] = b"corrupted\n"
    with zipfile.ZipFile(labels_zip, "w") as archive:
        for name, payload in members.items():
            archive.writestr(name, payload)
    return overview, statistics, sums, labels_zip


def test_recomputes_consensus_and_preserves_ambiguous_votes(tmp_path: Path) -> None:
    overview, statistics, sums, labels_zip = _fixture_inputs(tmp_path)

    result = audit_soundactions_source(
        overview_path=overview,
        statistics_path=statistics,
        sha256sums_path=sums,
        labels_zip_path=labels_zip,
        expected_count=3,
    )

    assert result["majority_target_counts"] == {
        "impulsive": 1,
        "sustained": 1,
        "unknown": 1,
    }
    assert result["max_rater_agreement_counts"] == {"1": 1, "2": 1, "3": 1}
    assert result["items_with_three_distinct_votes"] == 1
    assert result["corrected_master_mismatches"] == {
        "perception_type": 0,
        "ptype_n_agree": 0,
    }
    assert result["publisher_correction_log"] == {
        "changed_cells": 1,
        "changed_items": 1,
    }
    assert result["downloaded_media"] is False


def test_rejects_unsafe_zip_member(tmp_path: Path) -> None:
    overview, statistics, sums, labels_zip = _fixture_inputs(tmp_path, unsafe_member=True)

    with pytest.raises(ValueError, match="unsafe archive member path"):
        audit_soundactions_source(
            overview_path=overview,
            statistics_path=statistics,
            sha256sums_path=sums,
            labels_zip_path=labels_zip,
            expected_count=3,
        )


def test_rejects_changed_publisher_label_bytes(tmp_path: Path) -> None:
    overview, statistics, sums, labels_zip = _fixture_inputs(tmp_path, corrupt_member=True)

    with pytest.raises(ValueError, match="publisher SHA-256 mismatch"):
        audit_soundactions_source(
            overview_path=overview,
            statistics_path=statistics,
            sha256sums_path=sums,
            labels_zip_path=labels_zip,
            expected_count=3,
        )


def test_refuses_noncontiguous_overview_ids(tmp_path: Path) -> None:
    overview, statistics, sums, labels_zip = _fixture_inputs(tmp_path)
    rows = overview.read_text(encoding="utf-8").splitlines()
    rows[1] = rows[1].replace("1,title 1", "4,title 1")
    overview.write_text("\n".join(rows) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="overview IDs must cover"):
        audit_soundactions_source(
            overview_path=overview,
            statistics_path=statistics,
            sha256sums_path=sums,
            labels_zip_path=labels_zip,
            expected_count=3,
        )


def test_rejects_overview_consensus_that_disagrees_with_rater_votes(
    tmp_path: Path,
) -> None:
    overview, statistics, sums, labels_zip = _fixture_inputs(tmp_path)
    overview.write_text(
        overview.read_text(encoding="utf-8").replace(
            "1,title 1,2.5,impulsive", "1,title 1,2.5,sustained"
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="overview targets disagree"):
        audit_soundactions_source(
            overview_path=overview,
            statistics_path=statistics,
            sha256sums_path=sums,
            labels_zip_path=labels_zip,
            expected_count=3,
        )


def test_excludes_rater_abstentions_from_pairwise_agreement_denominator(
    tmp_path: Path,
) -> None:
    overview, statistics, sums, labels_zip = _fixture_inputs(tmp_path, abstain_rater_c=True)

    result = audit_soundactions_source(
        overview_path=overview,
        statistics_path=statistics,
        sha256sums_path=sums,
        labels_zip_path=labels_zip,
        expected_count=3,
    )

    assert result["rater_abstentions"] == 1
    assert result["pairwise_agreement"]["1-3"] == {
        "same": 1,
        "compared": 2,
        "fraction": 0.5,
    }

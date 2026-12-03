"""Audit whether MAVD auxiliary binary heads form coherent joint probabilities.

This post-hoc diagnostic reads only saved probabilities and identity fields. It
does not read target labels, fit a model, or select a checkpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

CONDITION = "joint_aux"
PARENT_PATTERN = re.compile(r"^(?P<location>.+)_(?P<recording>\d+)_(?P<clip>\d+)$")
PROBABILITY_FIELDS = {
    "audio": "audio_probability",
    "video": "video_probability",
    "joint": "probability_yes",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _probability(row: dict[str, Any], field: str, sample_id: str) -> float:
    value = row.get(field)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric for {sample_id}")
    probability = float(value)
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"{field} must be finite and in [0, 1] for {sample_id}")
    return probability


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    violations = [float(row["violation"]) for row in rows]
    too_low = sum(float(row["joint"]) < float(row["lower"]) - 1e-6 for row in rows)
    too_high = sum(float(row["joint"]) > float(row["upper"]) + 1e-6 for row in rows)
    return {
        "rows": len(rows),
        "outside_bounds_gt_1e-6": sum(value > 1e-6 for value in violations),
        "outside_bounds_gt_0_05": sum(value > 0.05 for value in violations),
        "below_lower_bound": too_low,
        "above_upper_bound": too_high,
        "mean_absolute_violation": sum(violations) / len(rows),
        "maximum_absolute_violation": max(violations),
    }


def audit_probability_coherence(path: Path) -> dict[str, Any]:
    """Measure Frechet-bound violations in saved joint_aux probabilities.

    For binary events A=audio-positive and V=video-positive, any coherent
    joint probability satisfies max(0, P(A)+P(V)-1) <= P(A and V) <=
    min(P(A), P(V)). The audit treats each row as one fixed clip/candidate.
    """
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON at line {line_number}") from error
        if not isinstance(row, dict):
            raise ValueError(f"Expected a JSON object at line {line_number}")
        if row.get("condition") != CONDITION:
            continue
        sample_id = row.get("sample_id")
        clip_id = row.get("clip_id")
        candidate = row.get("candidate")
        site = row.get("group_id")
        if not all(
            isinstance(value, str) and value for value in (sample_id, clip_id, candidate, site)
        ):
            raise ValueError(
                "joint_aux rows require sample, clip, candidate, and site IDs "
                f"at line {line_number}"
            )
        if sample_id in seen:
            raise ValueError(f"Duplicate joint_aux sample_id: {sample_id}")
        seen.add(sample_id)
        match = PARENT_PATTERN.fullmatch(clip_id)
        if match is None:
            raise ValueError(f"Unexpected MAVD clip_id format: {clip_id}")
        audio = _probability(row, PROBABILITY_FIELDS["audio"], sample_id)
        video = _probability(row, PROBABILITY_FIELDS["video"], sample_id)
        joint = _probability(row, PROBABILITY_FIELDS["joint"], sample_id)
        lower = max(0.0, audio + video - 1.0)
        upper = min(audio, video)
        violation = max(lower - joint, joint - upper, 0.0)
        selected.append(
            {
                "sample_id": sample_id,
                "parent_id": f"{match['location']}_{match['recording']}",
                "candidate": candidate,
                "site": site,
                "audio": audio,
                "video": video,
                "joint": joint,
                "lower": lower,
                "upper": upper,
                "violation": violation,
            }
        )
    if not selected:
        raise ValueError(f"No rows found for condition {CONDITION!r}")

    groupings: dict[str, dict[str, list[dict[str, Any]]]] = {
        "candidate": defaultdict(list),
        "site": defaultdict(list),
        "parent_recording": defaultdict(list),
    }
    for row in selected:
        for grouping, key in (
            ("candidate", row["candidate"]),
            ("site", row["site"]),
            ("parent_recording", row["parent_id"]),
        ):
            groupings[grouping][key].append(row)

    return {
        "schema_version": 1,
        "status": "POST_HOC_LABEL_FREE_DEVELOPMENT_OUTPUT_COHERENCE_DIAGNOSTIC_NOT_MODEL_QUALITY",
        "purpose": (
            "Check whether saved audio, video, and conjunction probabilities "
            "can be marginals of one binary joint distribution."
        ),
        "input_file_sha256": sha256_file(path),
        "audit_script_sha256": sha256_file(Path(__file__)),
        "condition": CONDITION,
        "method": (
            "Frechet bounds: max(0, p_audio + p_video - 1) <= p_joint <= "
            "min(p_audio, p_video); violation is distance outside this interval."
        ),
        "truth_labels_read": False,
        "predictions_recomputed": False,
        "selected_rows": len(selected),
        "unique_parent_recordings": len(groupings["parent_recording"]),
        "unique_sites": len(groupings["site"]),
        "overall": _summarize(selected),
        "by_candidate": {
            key: _summarize(value) for key, value in sorted(groupings["candidate"].items())
        },
        "by_site": {key: _summarize(value) for key, value in sorted(groupings["site"].items())},
        "by_parent_recording": {
            key: _summarize(value) for key, value in sorted(groupings["parent_recording"].items())
        },
        "limits": [
            (
                "A violation means the three heads cannot all be interpreted as exact "
                "conditional probabilities of one shared binary joint distribution."
            ),
            (
                "This does not establish which head is inaccurate, whether labels are "
                "correct, or whether auxiliary losses help the Decision task."
            ),
            (
                "The saved predictions are exposed development cross-validation outputs, "
                "not blind evaluation evidence."
            ),
            (
                "The audit does not measure accuracy, calibration against truth, "
                "or causal modality use."
            ),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit_probability_coherence(args.predictions)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()

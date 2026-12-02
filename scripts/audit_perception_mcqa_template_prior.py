"""Measure answer-position shortcuts from Perception Test TRAIN annotations only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SOURCE_REVISION = "3938d2f1ba3a6b502025741cea4cd73c7b3bdfaf"
SOURCE_ARCHIVE_SHA256 = "9eaa6aad3fabdf4cde4955f333cfddf3b9e6839c5abcb271afa410870f640d78"
CLASS_COUNT = 3


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def read_train_rows(archive_path: Path) -> list[dict[str, Any]]:
    if sha256_file(archive_path) != SOURCE_ARCHIVE_SHA256:
        raise ValueError("Perception Test TRAIN annotation archive hash mismatch")
    with zipfile.ZipFile(archive_path) as archive:
        if archive.namelist() != ["all_train.json"]:
            raise ValueError("unexpected annotation members; expected all_train.json only")
        videos = json.loads(archive.read("all_train.json"))

    rows: list[dict[str, Any]] = []
    if not isinstance(videos, dict) or not videos:
        raise ValueError("expected a nonempty video-keyed TRAIN annotation object")
    for video_id, record in videos.items():
        metadata = record.get("metadata", {})
        if metadata.get("split") != "train" or metadata.get("video_id") != video_id:
            raise ValueError("refusing non-TRAIN row or video identity mismatch")
        for question in record.get("mc_question", []):
            options = question.get("options")
            answer_id = question.get("answer_id")
            if (
                not isinstance(options, list)
                or len(options) != CLASS_COUNT
                or type(answer_id) is not int
                or answer_id not in range(CLASS_COUNT)
            ):
                raise ValueError(f"invalid three-choice MCQA target in {video_id}")
            template = normalize_question(question.get("question", ""))
            if not template:
                raise ValueError(f"empty normalized question in {video_id}")
            rows.append({"video_id": video_id, "template": template, "target": answer_id})
    if not rows:
        raise ValueError("no three-choice MCQA rows in TRAIN annotations")
    return rows


def _metrics(probabilities: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    one_hot = np.eye(CLASS_COUNT, dtype=np.float64)[targets]
    ece = 0.0
    for bucket in range(15):
        lower, upper = bucket / 15, (bucket + 1) / 15
        mask = (confidence >= lower) & (
            (confidence < upper) if bucket < 14 else (confidence <= upper)
        )
        if mask.any():
            ece += float(mask.mean()) * abs(
                float((predicted[mask] == targets[mask]).mean())
                - float(confidence[mask].mean())
            )
    return {
        "accuracy": float((predicted == targets).mean()),
        "nll": float(-np.log(probabilities[np.arange(len(targets)), targets]).mean()),
        "brier": float(((probabilities - one_hot) ** 2).sum(axis=1).mean()),
        "ece_15": float(ece),
    }


def evaluate(rows: list[dict[str, Any]], *, alpha: float = 1.0) -> dict[str, Any]:
    if not rows or alpha <= 0:
        raise ValueError("nonempty TRAIN rows and positive Laplace smoothing are required")
    by_template: dict[str, Counter[tuple[str, int]]] = defaultdict(Counter)
    global_by_video: Counter[tuple[str, int]] = Counter()
    template_videos: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        video_id, template, target = row["video_id"], row["template"], row["target"]
        if target not in range(CLASS_COUNT):
            raise ValueError("target outside the three answer positions")
        by_template[template][(video_id, target)] += 1
        global_by_video[(video_id, target)] += 1
        template_videos[template].add(video_id)

    targets: list[int] = []
    template_probs: list[np.ndarray] = []
    global_probs: list[np.ndarray] = []
    per_video_correct: dict[str, list[bool]] = defaultdict(list)
    per_template_correct: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        video_id, template, target = row["video_id"], row["template"], row["target"]
        template_counts = np.full(CLASS_COUNT, alpha, dtype=np.float64)
        for (source_video, answer_position), count in by_template[template].items():
            if source_video != video_id:
                template_counts[answer_position] += count
        global_counts = np.full(CLASS_COUNT, alpha, dtype=np.float64)
        for (source_video, answer_position), count in global_by_video.items():
            if source_video != video_id:
                global_counts[answer_position] += count
        template_probability = template_counts / template_counts.sum()
        global_probability = global_counts / global_counts.sum()
        targets.append(target)
        template_probs.append(template_probability)
        global_probs.append(global_probability)
        per_video_correct[video_id].append(int(template_probability.argmax()) == target)
        per_template_correct[template].append(int(template_probability.argmax()) == target)

    target_array = np.asarray(targets, dtype=np.int64)
    template_probability_array = np.stack(template_probs)
    global_probability_array = np.stack(global_probs)
    return {
        "method": (
            "leave-one-video-out answer-position frequency; Laplace alpha=1; "
            "template-conditioned prior compared with global answer-position prior"
        ),
        "question_count": len(rows),
        "video_count": len(per_video_correct),
        "template_count": len(by_template),
        "answer_position_counts": dict(sorted(Counter(targets).items())),
        "template_video_support": {
            "min": min(map(len, template_videos.values())),
            "median": float(np.median([len(videos) for videos in template_videos.values()])),
            "max": max(map(len, template_videos.values())),
        },
        "template_prior": {
            **_metrics(template_probability_array, target_array),
            "macro_video_accuracy": float(
                np.mean([np.mean(values) for values in per_video_correct.values()])
            ),
            "macro_template_accuracy": float(
                np.mean([np.mean(values) for values in per_template_correct.values()])
            ),
        },
        "global_position_prior": _metrics(global_probability_array, target_array),
        "template_minus_global_accuracy": float(
            _metrics(template_probability_array, target_array)["accuracy"]
            - _metrics(global_probability_array, target_array)["accuracy"]
        ),
        "scope_limits": [
            (
                "TRAIN annotations only; no media, model, validation, test, or sealed audit "
                "was loaded."
            ),
            "Leave-video-out does not establish participant, session, or script independence.",
            (
                "This is an answer-position shortcut diagnostic, not model accuracy or proof "
                "of no leakage."
            ),
            (
                "Questions sharing a video remain correlated; report video-macro accuracy "
                "alongside row metrics."
            ),
        ],
    }


def run(archive_path: Path, output_dir: Path) -> dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite audit output: {output_dir}")
    rows = read_train_rows(archive_path)
    result = {
        "schema_version": 1,
        "status": "TRAIN_ONLY_POSITIONAL_SHORTCUT_DIAGNOSTIC",
        "source": {
            "name": "Google DeepMind Perception Test",
            "revision": SOURCE_REVISION,
            "split": "train only",
            "annotation_archive_sha256": sha256_file(archive_path),
        },
        "audit_code_sha256": sha256_file(Path(__file__)),
        "validation_test_sealed_opened": False,
        "media_or_model_loaded": False,
        "training_or_selection_performed": False,
        "results": evaluate(rows),
    }
    output_dir.mkdir(parents=True)
    (output_dir / "result.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.archive, args.output), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

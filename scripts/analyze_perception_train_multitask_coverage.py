"""Audit co-located Perception Test train annotations without loading media."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any

TASK_FIELDS = (
    "mc_question",
    "grounded_question",
    "action_localisation",
    "sound_localisation",
    "object_tracking",
    "point_tracking",
)


def normalize_question(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _length_summary(values: list[int]) -> dict[str, int] | None:
    nonzero = sorted(value for value in values if value)
    if not nonzero:
        return None
    return {
        "nonempty_videos": len(nonzero),
        "min": nonzero[0],
        "median": median(nonzero),
        "max": nonzero[-1],
        "total_items": sum(nonzero),
    }


def _template_folds(
    videos: dict[str, dict[str, Any]], *, seed: int, fold_count: int
) -> list[dict[str, Any]]:
    rows_by_template: Counter[str] = Counter()
    templates_by_video: dict[str, list[str]] = {}
    for video_id, record in videos.items():
        templates = [
            normalize_question(question["question"]) for question in record.get("mc_question", [])
        ]
        templates_by_video[video_id] = templates
        rows_by_template.update(templates)

    bins: list[list[str]] = [[] for _ in range(fold_count)]
    bin_sizes = [0] * fold_count
    ordered_templates = sorted(
        rows_by_template,
        key=lambda template: (
            -rows_by_template[template],
            hashlib.sha256(f"{seed}:{template}".encode()).hexdigest(),
        ),
    )
    for template in ordered_templates:
        destination = min(range(fold_count), key=lambda index: (bin_sizes[index], index))
        bins[destination].append(template)
        bin_sizes[destination] += rows_by_template[template]

    output = []
    all_video_ids = set(videos)
    for fold_index, held_templates_list in enumerate(bins):
        held_templates = set(held_templates_list)
        validation_video_ids = {
            video_id
            for video_id, templates in templates_by_video.items()
            if any(template in held_templates for template in templates)
        }
        train_video_ids = all_video_ids - validation_video_ids
        train_templates = {
            template
            for video_id in train_video_ids
            for template in templates_by_video[video_id]
            if template not in held_templates
        }
        validation_templates = {
            template
            for video_id in validation_video_ids
            for template in templates_by_video[video_id]
            if template in held_templates
        }
        assert not train_video_ids.intersection(validation_video_ids)
        assert not train_templates.intersection(validation_templates)

        train_questions = sum(
            template not in held_templates
            for video_id in train_video_ids
            for template in templates_by_video[video_id]
        )
        validation_questions = sum(
            template in held_templates
            for video_id in validation_video_ids
            for template in templates_by_video[video_id]
        )
        output.append(
            {
                "fold": fold_index,
                "held_template_count": len(held_templates),
                "train_video_count": len(train_video_ids),
                "validation_video_count": len(validation_video_ids),
                "train_question_count": train_questions,
                "validation_question_count": validation_questions,
                "train_templates": len(train_templates),
                "validation_templates": len(validation_templates),
                "video_overlap": len(train_video_ids.intersection(validation_video_ids)),
                "template_overlap": len(train_templates.intersection(validation_templates)),
            }
        )
    return output


def _template_cooccurrence_component_sizes(videos: dict[str, dict[str, Any]]) -> list[int]:
    parent: dict[str, str] = {}

    def find(item: str) -> str:
        parent.setdefault(item, item)
        if parent[item] != item:
            parent[item] = find(parent[item])
        return parent[item]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    for record in videos.values():
        templates = sorted(
            {normalize_question(question["question"]) for question in record.get("mc_question", [])}
        )
        for template in templates:
            find(template)
        for template in templates[1:]:
            union(templates[0], template)

    return sorted(Counter(find(template) for template in parent).values(), reverse=True)


def analyze(archive: Path, *, source_revision: str, seed: int = 17) -> dict[str, Any]:
    with zipfile.ZipFile(archive) as zipped:
        members = [item.filename for item in zipped.infolist()]
        if members != ["all_train.json"]:
            raise ValueError(f"Unexpected annotation members: {members!r}")
        videos = json.load(zipped.open("all_train.json"))

    if not isinstance(videos, dict) or not videos:
        raise ValueError("Expected a nonempty video-keyed training annotation object")
    if any(record.get("metadata", {}).get("split") != "train" for record in videos.values()):
        raise ValueError("Refusing to analyze annotations not explicitly marked train")

    item_counts = {
        field: [len(record.get(field, [])) for record in videos.values()] for field in TASK_FIELDS
    }
    task_presence = {
        field: sum(bool(record.get(field)) for record in videos.values()) for field in TASK_FIELDS
    }
    combinations = {
        "mc_action": ("mc_question", "action_localisation"),
        "mc_sound": ("mc_question", "sound_localisation"),
        "mc_action_sound": (
            "mc_question",
            "action_localisation",
            "sound_localisation",
        ),
        "mc_action_sound_grounded": (
            "mc_question",
            "action_localisation",
            "sound_localisation",
            "grounded_question",
        ),
    }
    combination_counts = {
        name: sum(all(record.get(field) for field in fields) for record in videos.values())
        for name, fields in combinations.items()
    }

    normalized_video_groups: dict[str, set[str]] = defaultdict(set)
    normalized_row_counts: Counter[str] = Counter()
    answer_positions: Counter[str] = Counter()
    option_counts: Counter[str] = Counter()
    area_counts: Counter[str] = Counter()
    for video_id, record in videos.items():
        for question in record.get("mc_question", []):
            template = normalize_question(question["question"])
            normalized_video_groups[template].add(video_id)
            normalized_row_counts[template] += 1
            answer_positions[str(question.get("answer_id", "UNKNOWN"))] += 1
            option_counts[str(len(question.get("options", [])))] += 1
            area_counts[str(question.get("area", "UNKNOWN"))] += 1

    template_video_counts = sorted(len(groups) for groups in normalized_video_groups.values())
    template_components = _template_cooccurrence_component_sizes(videos)
    questions = sum(item_counts["mc_question"])
    return {
        "schema_version": 1,
        "status": "TRAIN_ANNOTATION_COVERAGE_ONLY_NOT_ADMITTED_FOR_FIT",
        "analysis_code_sha256": sha256_file(Path(__file__)),
        "source": {
            "name": "Google DeepMind Perception Test",
            "revision": source_revision,
            "split": "train only",
            "annotation_archive": archive.name,
            "annotation_archive_sha256": sha256_file(archive),
            "annotation_video_count": len(videos),
            "all_video_metadata_split_train": True,
            "annotation_metadata_fields": sorted(
                {field for record in videos.values() for field in record.get("metadata", {})}
            ),
        },
        "task_coverage": {
            "nonempty_video_counts": task_presence,
            "items_per_video": {
                field: _length_summary(values) for field, values in item_counts.items()
            },
            "co_located_video_counts": combination_counts,
            "mcqa_question_count": questions,
            "mcqa_choice_count_distribution": dict(sorted(option_counts.items())),
            "mcqa_answer_position_counts": dict(sorted(answer_positions.items())),
            "mcqa_area_counts": dict(sorted(area_counts.items())),
        },
        "template_concentration": {
            "normalization": "lowercase ASCII alphanumeric tokens, whitespace collapsed",
            "normalized_question_template_count": len(normalized_video_groups),
            "templates_repeated_across_videos": sum(count > 1 for count in template_video_counts),
            "distinct_video_count_per_template": {
                "min": template_video_counts[0],
                "median": template_video_counts[len(template_video_counts) // 2],
                "max": template_video_counts[-1],
            },
            "video_cooccurrence_component_count": len(template_components),
            "video_cooccurrence_component_sizes_descending": template_components,
            "template_folds": _template_folds(videos, seed=seed, fold_count=5),
        },
        "limits": [
            (
                "Video IDs do not establish independent participant, capture-session, or "
                "script groups."
            ),
            (
                "No media, validation, test, sealed-audit, model, feature, or prediction was "
                "read or evaluated by this script."
            ),
            (
                "Annotation co-location does not prove any MCQA decision requires both audio "
                "and video."
            ),
            (
                "The five template holdouts are feasibility splits, not pooled group-wise "
                "cross-validation; a video may be in another split's training side."
            ),
            "Previously exposed Perception Test cohorts remain excluded from new model selection.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations-zip", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-revision", required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = analyze(args.annotations_zip, source_revision=args.source_revision, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "status": result["status"]}))


if __name__ == "__main__":
    main()

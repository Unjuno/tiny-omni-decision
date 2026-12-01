"""Audit CLEVR-4 source training labels against their scene annotations."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

TAXONOMIES = {
    "color": {
        "gray",
        "red",
        "blue",
        "green",
        "brown",
        "purple",
        "cyan",
        "yellow",
        "pink",
        "orange",
    },
    "shape": {
        "cube",
        "sphere",
        "monkey",
        "cone",
        "torus",
        "star",
        "teapot",
        "diamond",
        "gear",
        "cylinder",
    },
    "texture": {
        "rubber",
        "metal",
        "checkered",
        "emojis",
        "wave",
        "brick",
        "star",
        "circles",
        "zigzag",
        "chessboard",
    },
}


def audit_train_records(
    annotations: dict[str, dict[str, Any]],
    scene_data: dict[str, dict[str, Any]],
    train_ids: list[str],
) -> dict[str, Any]:
    """Check only listed train IDs; do not compute metrics for other splits."""
    if not train_ids or len(train_ids) != len(set(train_ids)):
        raise ValueError("training IDs must be nonempty and unique")
    attribute_support = {key: Counter() for key in TAXONOMIES}
    count_support: Counter[str] = Counter()
    object_counts: Counter[str] = Counter()
    for image_id in train_ids:
        if image_id not in annotations or image_id not in scene_data:
            raise ValueError(f"missing source annotation or scene record: {image_id}")
        labels = annotations[image_id]
        if labels.get("split") != "train":
            raise ValueError(f"non-train annotation requested: {image_id}")
        objects = scene_data[image_id].get("objects")
        if not isinstance(objects, list) or not objects:
            raise ValueError(f"scene has no object list: {image_id}")
        try:
            count = int(labels["count"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid count label: {image_id}") from exc
        if count != len(objects) or str(count) not in {str(i) for i in range(1, 11)}:
            raise ValueError(f"count label disagrees with scene objects: {image_id}")
        count_support[str(count)] += 1
        object_counts[str(len(objects))] += 1
        for taxonomy, object_key in (
            ("color", "color"),
            ("shape", "shape"),
            ("texture", "material"),
        ):
            label = labels.get(taxonomy)
            if label not in TAXONOMIES[taxonomy]:
                raise ValueError(f"out-of-vocabulary {taxonomy} label: {image_id}")
            values = {obj.get(object_key) for obj in objects}
            if values != {label}:
                raise ValueError(f"{taxonomy} label disagrees with scene objects: {image_id}")
            attribute_support[taxonomy][str(label)] += 1
    return {
        "status": "PASS_SOURCE_TRAIN_LABEL_SCENE_CONSISTENCY",
        "training_records": len(train_ids),
        "ordered_training_ids_sha256": hashlib.sha256("\n".join(train_ids).encode()).hexdigest(),
        "unique_training_ids": len(set(train_ids)),
        "count_label_support": dict(sorted(count_support.items(), key=lambda item: int(item[0]))),
        "scene_object_count_support": dict(
            sorted(object_counts.items(), key=lambda item: int(item[0]))
        ),
        "attribute_label_support": {
            taxonomy: dict(sorted(counts.items())) for taxonomy, counts in attribute_support.items()
        },
        "count_equals_scene_object_count": True,
        "attribute_labels_match_every_scene_object": True,
        "non_train_labels_scored": False,
    }


def _read_jsonl_ids(path: Path) -> list[str]:
    ids = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line:
            continue
        row = json.loads(line)
        image_id = row.get("id")
        if not isinstance(image_id, str) or not image_id:
            raise ValueError(f"manifest row {line_number} has no image ID")
        ids.append(image_id)
    return ids


def audit_archive(archive: Path, train_manifest: Path, preflight_path: Path) -> dict[str, Any]:
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if (
        preflight.get("archive_sha512_match") is not True
        or preflight.get("archive_bytes") != archive.stat().st_size
    ):
        raise ValueError("archive does not match the recorded SHA-512 preflight")
    train_ids = _read_jsonl_ids(train_manifest)
    with zipfile.ZipFile(archive) as source:
        annotations = json.loads(source.read("clevr_4_annots.json"))
        scenes = json.loads(source.read("whole_scene_data.json"))
    result = audit_train_records(annotations, scenes, train_ids)
    result["archive"] = str(archive.resolve())
    result["train_manifest"] = str(train_manifest.resolve())
    result["archive_preflight"] = str(preflight_path.resolve())
    result["archive_sha512"] = preflight["archive_sha512_actual"]
    result["archive_sha512_verified_by"] = "existing pinned preflight; not recomputed by this audit"
    result["train_manifest_sha256"] = hashlib.sha256(train_manifest.read_bytes()).hexdigest()
    result["archive_bytes"] = archive.stat().st_size
    result["annotation_record_count"] = len(annotations)
    result["scene_record_count"] = len(scenes)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--archive-preflight", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite output: {output}")
    result = audit_archive(
        args.archive.resolve(strict=True),
        args.train_manifest.resolve(strict=True),
        args.archive_preflight.resolve(strict=True),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

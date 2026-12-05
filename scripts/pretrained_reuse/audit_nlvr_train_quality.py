"""Audit NLVR v1 training labels and group-safe train/development coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PINNED_TRAIN_JSON_SHA256 = "4232e234aa1a9765206c578e60b370230d9ec07517a2b0d8973acc0176c399e2"
PINNED_TRAIN_TREE_SHA = "59c841ba74f0182b85c428e97f6f4b69c8846ffd"


class _DisjointSet:
    def __init__(self, values: set[str]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        root = value
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[value] != value:
            next_value = self.parent[value]
            self.parent[value] = root
            value = next_value
        return root

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            first, second = sorted((left_root, right_root), key=_presentation_key)
            self.parent[second] = first


def _presentation_key(identifier: str) -> tuple[int, str]:
    try:
        return int(identifier), identifier
    except ValueError:
        return 2**63 - 1, identifier


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_sentence(sentence: str) -> str:
    return " ".join(re.findall(r"\w+", sentence.casefold()))


def _canonical_scene(structured_rep: Any) -> str:
    if not isinstance(structured_rep, list) or len(structured_rep) != 3:
        raise ValueError("each NLVR v1 structured_rep must contain exactly three boxes")
    boxes = []
    for box in structured_rep:
        if not isinstance(box, list):
            raise ValueError("each structured_rep box must be a list")
        objects = [json.dumps(item, sort_keys=True, separators=(",", ":")) for item in box]
        boxes.append(tuple(sorted(objects)))
    return json.dumps(sorted(boxes), separators=(",", ":"))


def _canonical_ordered_scene(structured_rep: Any) -> str:
    if not isinstance(structured_rep, list) or len(structured_rep) != 3:
        raise ValueError("each NLVR v1 structured_rep must contain exactly three boxes")
    boxes = []
    for box in structured_rep:
        if not isinstance(box, list):
            raise ValueError("each structured_rep box must be a list")
        objects = [json.dumps(item, sort_keys=True, separators=(",", ":")) for item in box]
        boxes.append(sorted(objects))
    return json.dumps(boxes, separators=(",", ":"))


def _iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number} must contain a JSON object")
            rows.append(row)
    return rows


def _load_train_image_oids(tree_path: Path) -> dict[str, str]:
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    if tree.get("truncated") is not False:
        raise ValueError("the pinned train image tree must be complete (truncated=false)")
    if tree.get("sha") != PINNED_TRAIN_TREE_SHA:
        raise ValueError("the provided Git tree is not the pinned NLVR train tree")
    objects: dict[str, str] = {}
    for entry in tree.get("tree", []):
        name = entry.get("path", "")
        if entry.get("type") == "blob" and name.startswith("images/") and name.endswith(".png"):
            if name in objects:
                raise ValueError(f"duplicate image-tree path: {name}")
            objects[name] = entry["sha"]
    return objects


def _group_split(group_id: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{group_id}".encode()).digest()
    return "development" if int.from_bytes(digest[:8], "big") % 5 == 0 else "train"


def audit(train_json: Path, train_tree: Path, *, seed: int = 17) -> dict[str, Any]:
    train_json_sha256 = _sha256(train_json)
    if train_json_sha256 != PINNED_TRAIN_JSON_SHA256:
        raise ValueError("the provided JSONL is not the pinned NLVR train file")
    rows = _iter_jsonl(train_json)
    image_oids = _load_train_image_oids(train_tree)
    train_image_entries = json.loads(train_tree.read_text(encoding="utf-8"))["tree"]
    png_entries = [
        entry
        for entry in train_image_entries
        if entry.get("type") == "blob"
        and entry.get("path", "").startswith("images/")
        and entry.get("path", "").endswith(".png")
    ]
    row_ids: set[str] = set()
    parent_ids: set[str] = set()
    parent_by_row: dict[str, str] = {}
    norm_by_row: dict[str, str] = {}
    scene_by_row: dict[str, str] = {}
    ordered_scene_by_row: dict[str, str] = {}
    image_oids_by_row: dict[str, tuple[str, ...]] = {}
    labels_by_row: dict[str, str] = {}
    original_positions_by_row: dict[str, int] = {}
    validator_ids: set[str] = set()
    validator_counts: Counter[int] = Counter()
    key_labels: dict[tuple[str, str], set[str]] = defaultdict(set)
    key_rows: dict[tuple[str, str], list[str]] = defaultdict(list)
    ordered_key_labels: dict[tuple[str, str], set[str]] = defaultdict(set)
    sentence_labels: dict[str, set[str]] = defaultdict(set)
    scene_labels: dict[str, set[str]] = defaultdict(set)

    for row in rows:
        identifier = str(row.get("identifier", ""))
        if not identifier or identifier in row_ids:
            raise ValueError(f"missing or duplicate sample identifier: {identifier!r}")
        row_ids.add(identifier)
        pieces = identifier.split("-")
        if len(pieces) != 2 or not all(piece.isdigit() for piece in pieces):
            raise ValueError(f"unexpected NLVR v1 identifier: {identifier}")
        parent_id = pieces[0]
        original_position = int(pieces[1])
        if original_position not in range(4):
            raise ValueError(f"unexpected original presentation position: {identifier}")
        parent_ids.add(parent_id)
        parent_by_row[identifier] = parent_id
        original_positions_by_row[identifier] = original_position

        sentence = row.get("sentence")
        label = str(row.get("label", "")).casefold()
        if not isinstance(sentence, str) or not sentence.strip() or label not in {"true", "false"}:
            raise ValueError(f"invalid sentence or binary label for {identifier}")
        normalized = _normalized_sentence(sentence)
        scene = _canonical_scene(row.get("structured_rep"))
        norm_by_row[identifier] = normalized
        scene_by_row[identifier] = scene
        labels_by_row[identifier] = label
        key = (sentence, scene)
        key_labels[key].add(label)
        key_rows[key].append(identifier)
        ordered_scene = _canonical_ordered_scene(row["structured_rep"])
        ordered_scene_by_row[identifier] = ordered_scene
        ordered_key_labels[(sentence, ordered_scene)].add(label)
        sentence_labels[normalized].add(label)
        scene_labels[scene].add(label)

        directory = str(row.get("directory", ""))
        if not directory.isdigit():
            raise ValueError(f"missing or invalid train image directory for {identifier}")
        paths = tuple(f"images/{directory}/train-{identifier}-{index}.png" for index in range(6))
        missing = [path for path in paths if path not in image_oids]
        if missing:
            raise ValueError(
                f"missing one or more of six train image permutations for {identifier}"
            )
        image_oids_by_row[identifier] = tuple(image_oids[path] for path in paths)

        evals = row.get("evals")
        if not isinstance(evals, dict):
            raise ValueError(f"missing validator map for {identifier}")
        validator_counts[len(evals)] += 1
        validator_ids.update(str(key) for key in evals)

    components = _DisjointSet(parent_ids)

    def union_rows_with_key(key_by_row: dict[str, str]) -> None:
        first_by_key: dict[str, str] = {}
        for row_id, key in key_by_row.items():
            parent_id = parent_by_row[row_id]
            first = first_by_key.setdefault(key, parent_id)
            components.union(first, parent_id)

    union_rows_with_key(parent_by_row)
    union_rows_with_key(norm_by_row)
    union_rows_with_key(scene_by_row)
    oid_to_parent: dict[str, str] = {}
    oid_to_presentations: dict[str, set[str]] = defaultdict(set)
    for row_id, oids in image_oids_by_row.items():
        for oid in oids:
            oid_to_presentations[oid].add(parent_by_row[row_id])
            first = oid_to_parent.setdefault(oid, parent_by_row[row_id])
            components.union(first, parent_by_row[row_id])

    component_rows: dict[str, list[str]] = defaultdict(list)
    component_parents: dict[str, set[str]] = defaultdict(set)
    for row_id in row_ids:
        root = components.find(parent_by_row[row_id])
        component_rows[root].append(row_id)
        component_parents[root].add(parent_by_row[row_id])
    component_ids = {
        root: min(parents, key=_presentation_key) for root, parents in component_parents.items()
    }
    split_by_parent = {
        parent_id: _group_split(component_ids[components.find(parent_id)], seed)
        for parent_id in parent_ids
    }

    def split_stats(split_name: str) -> dict[str, int]:
        selected = [
            row_id for row_id in row_ids if split_by_parent[parent_by_row[row_id]] == split_name
        ]
        selected_parents = {parent_by_row[row_id] for row_id in selected}
        selected_groups = {components.find(parent_by_row[row_id]) for row_id in selected}
        return {
            "rows": len(selected),
            "presentations": len(selected_parents),
            "connected_components": len(selected_groups),
            "true_rows": sum(labels_by_row[row_id] == "true" for row_id in selected),
            "false_rows": sum(labels_by_row[row_id] == "false" for row_id in selected),
            "components_with_true": sum(
                any(labels_by_row[row_id] == "true" for row_id in component_rows[root])
                for root in selected_groups
            ),
            "components_with_false": sum(
                any(labels_by_row[row_id] == "false" for row_id in component_rows[root])
                for root in selected_groups
            ),
        }

    split_by_component = {
        component_ids[root]: _group_split(component_ids[root], seed) for root in component_rows
    }
    sample_component = {
        row_id: component_ids[components.find(parent_by_row[row_id])]
        for row_id in sorted(row_ids, key=lambda value: tuple(map(int, value.split("-"))))
    }
    conflicts = []
    for (sentence, scene), labels in sorted(key_labels.items()):
        if len(labels) < 2:
            continue
        ids = sorted(
            key_rows[(sentence, scene)], key=lambda value: tuple(map(int, value.split("-")))
        )
        opposite_label_pairs = []
        for index, left in enumerate(ids):
            for right in ids[index + 1 :]:
                if labels_by_row[left] == labels_by_row[right]:
                    continue
                opposite_label_pairs.append(
                    {
                        "sample_ids": [left, right],
                        "same_ordered_structured_rep": ordered_scene_by_row[left]
                        == ordered_scene_by_row[right],
                        "shared_png_git_oids": sorted(
                            set(image_oids_by_row[left]) & set(image_oids_by_row[right])
                        ),
                    }
                )
        conflicts.append(
            {
                "sentence": sentence,
                "canonical_scene_sha256": hashlib.sha256(scene.encode()).hexdigest(),
                "labels": sorted(labels),
                "sample_ids": ids,
                "opposite_label_pairs": opposite_label_pairs,
                "parent_ids": sorted(
                    {parent_by_row[row_id] for row_id in ids}, key=_presentation_key
                ),
                "ordered_layout_label_conflict": any(
                    len(ordered_key_labels[(sentence, ordered_scene_by_row[row_id])]) > 1
                    for row_id in ids
                ),
            }
        )

    sample_split = {
        row_id: split_by_parent[parent_by_row[row_id]]
        for row_id in sorted(row_ids, key=lambda value: tuple(map(int, value.split("-"))))
    }
    # The publisher's writing prompt asked for statements true of A/B and
    # false of C/D. Validation subsequently assigned the released label, so
    # this position-only rule is a metadata shortcut baseline, not truth.
    position_shortcut: dict[str, Any] = {}
    for split_name in ("train", "development"):
        selected_ids = [
            row_id for row_id in row_ids
            if split_by_parent[parent_by_row[row_id]] == split_name
        ]
        confusion: dict[str, dict[str, int]] = {
            "predicted_true": {"true": 0, "false": 0},
            "predicted_false": {"true": 0, "false": 0},
        }
        for row_id in selected_ids:
            predicted = "true" if original_positions_by_row[row_id] < 2 else "false"
            confusion[f"predicted_{predicted}"][labels_by_row[row_id]] += 1
        correct = confusion["predicted_true"]["true"] + confusion["predicted_false"]["false"]
        position_shortcut[split_name] = {
            "rows": len(selected_ids),
            "correct": correct,
            "accuracy": correct / len(selected_ids) if selected_ids else None,
            "confusion_predicted_by_observed_final_label": confusion,
        }
    split_values = {"train", "development"}

    def cross_split_overlap(values_by_row: dict[str, Any]) -> int:
        values_by_split = {
            split_name: {
                value
                for row_id, value in values_by_row.items()
                if split_by_parent[parent_by_row[row_id]] == split_name
            }
            for split_name in split_values
        }
        return len(values_by_split["train"] & values_by_split["development"])

    image_oid_by_row = {
        f"{row_id}:{index}": oid
        for row_id, oids in image_oids_by_row.items()
        for index, oid in enumerate(oids)
    }
    image_parent_by_key = {
        f"{row_id}:{index}": parent_by_row[row_id]
        for row_id, oids in image_oids_by_row.items()
        for index, _ in enumerate(oids)
    }
    image_splits = {
        split_name: {
            oid
            for key, oid in image_oid_by_row.items()
            if split_by_parent[image_parent_by_key[key]] == split_name
        }
        for split_name in split_values
    }
    overlaps = {
        "parent_id": cross_split_overlap(parent_by_row),
        "normalized_sentence": cross_split_overlap(norm_by_row),
        "canonical_scene": cross_split_overlap(scene_by_row),
        "png_git_oid": len(image_splits["train"] & image_splits["development"]),
        "sample_id": cross_split_overlap({row_id: row_id for row_id in row_ids}),
    }
    if any(overlaps.values()):
        raise ValueError(f"grouping failed cross-split isolation: {overlaps}")
    sorted_sample_assignment = sorted(sample_split.items())
    split_hash = hashlib.sha256(
        json.dumps(sorted_sample_assignment, separators=(",", ":")).encode()
    ).hexdigest()
    image_oid_counts = Counter(entry["sha"] for entry in png_entries)
    norm_parent_sets: dict[str, set[str]] = defaultdict(set)
    for row_id, normalized in norm_by_row.items():
        norm_parent_sets[normalized].add(parent_by_row[row_id])
    return {
        "source": {
            "repository": "lil-lab/nlvr",
            "revision": "18924841aa96d519cfb8584f0945350f07a6d860",
            "train_json_url": "https://raw.githubusercontent.com/lil-lab/nlvr/18924841aa96d519cfb8584f0945350f07a6d860/nlvr/train/train.json",
            "train_tree_url": "https://api.github.com/repos/lil-lab/nlvr/git/trees/59c841ba74f0182b85c428e97f6f4b69c8846ffd?recursive=1",
            "train_tree_object_sha": PINNED_TRAIN_TREE_SHA,
            "split": "train only",
            "train_json_sha256": train_json_sha256,
            "train_tree_response_sha256": _sha256(train_tree),
            "tree_truncated": False,
            "train_png_files": len(png_entries),
            "train_png_total_bytes": sum(entry.get("size", 0) for entry in png_entries),
            "train_k0_png_files": sum(
                re.search(r"train-\d+-\d+-0\.png$", entry["path"]) is not None
                for entry in png_entries
            ),
            "train_k0_png_bytes": sum(
                entry.get("size", 0)
                for entry in png_entries
                if re.search(r"train-\d+-\d+-0\.png$", entry["path"])
            ),
            "unique_train_png_git_oids": len(set(image_oids.values())),
            "png_git_oids_reused": sum(count > 1 for count in image_oid_counts.values()),
            "png_git_oids_reused_across_presentations": sum(
                len(presentation_ids) > 1 for presentation_ids in oid_to_presentations.values()
            ),
            "writer_identity_field_present": any(
                {"writer_id", "author_id", "participant_id"} & set(row) for row in rows
            ),
        },
        "protocol": {
            "seed": seed,
            "development_fraction": "SHA256(seed:group_id)[:8] mod 5 == 0",
            "atomic_parent": "numeric prefix of identifier n-m",
            "additional_grouping": [
                "normalized sentence (casefolded Unicode word tokens)",
                "three-box structured representation with object and box order canonicalized",
                "all six image permutations by exact Git blob object ID",
            ],
            "media_read": False,
            "official_development_or_test_read": False,
        },
        "counts": {
            "rows": len(rows),
            "unique_sample_ids": len(row_ids),
            "original_presentations": len(parent_ids),
            "connected_components": len(component_rows),
            "largest_component_presentations": max(map(len, component_parents.values())),
            "components_with_one_presentation": sum(
                len(parents) == 1 for parents in component_parents.values()
            ),
            "unique_normalized_sentences": len(set(norm_by_row.values())),
            "normalized_sentences_spanning_presentations": sum(
                len(parents) > 1 for parents in norm_parent_sets.values()
            ),
            "normalized_sentences_with_both_labels": sum(
                len(labels) > 1 for labels in sentence_labels.values()
            ),
            "canonical_scenes_with_both_labels": sum(
                len(labels) > 1 for labels in scene_labels.values()
            ),
            "rows_with_validator_count": {
                str(key): value for key, value in sorted(validator_counts.items())
            },
            "unique_validator_ids_in_train": len(validator_ids),
            "unique_labels": {
                label: sum(value == label for value in labels_by_row.values())
                for label in ("true", "false")
            },
            "conflicting_exact_sentence_and_canonical_scene_keys": len(conflicts),
            "conflicting_exact_sentence_and_ordered_scene_keys": sum(
                len(labels) > 1 for labels in ordered_key_labels.values()
            ),
        },
        "splits": {
            "train": split_stats("train"),
            "development": split_stats("development"),
            "component_assignment": split_by_component,
            "sample_assignment": sample_split,
            "sample_component_assignment": sample_component,
            "cross_split_overlap": {
                **overlaps,
            },
            "sample_assignment_sha256": split_hash,
        },
        "label_conflicts": conflicts,
        "position_only_baseline": {
            "rule": (
                "predict true for original presentation positions A/B (m=0/1), "
                "false for C/D (m=2/3)"
            ),
            "interpretation": (
                "metadata-only agreement with the later final label; not an estimate "
                "of label error or model quality"
            ),
            "split_metrics": position_shortcut,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-json", type=Path, required=True)
    parser.add_argument("--train-tree", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = audit(args.train_json, args.train_tree, seed=args.seed)
    encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2).encode()
    result["audit_sha256"] = hashlib.sha256(encoded).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
